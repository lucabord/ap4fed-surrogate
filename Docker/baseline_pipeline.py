#!/usr/bin/env python3
"""THESIS-ONLY FILE: run and archive the never/random/expert_driven baselines.

Companion to experiment_pipeline.py, reusing its manifest/run_XX/average
layout so results land in thesis-experiments in the same shape. These
baselines never call the LLM (see adaptation.py: None/Random/Expert-Driven
never reach the agent-policy mixins), so there is no per-call agent-metrics
CSV to validate; each run's summary is built from FL performance metrics
instead of LLM telemetry.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "configuration" / "config.json"
PERFORMANCE_DIR = HERE / "performance"
# The compose files only differ in client startup delay and whether HF_TOKEN
# is forwarded (see CHANGELOG); the adaptation policy itself is entirely
# driven by configuration/config.json, so any of them works as generic infra.
COMPOSE_FILE = HERE / "docker-compose.dynamic.voting-based.yml"
DEFAULT_TEMPLATE = HERE / "experiment_configs" / "baseline.json"

BASELINES = {
    "never": "None",
    "random": "Random",
    "expert_driven": "Expert-Driven",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_id", help="Stable ID, e.g. EXP004_BASELINES")
    parser.add_argument("--results-repo", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--baselines", nargs="+", choices=tuple(BASELINES), default=tuple(BASELINES))
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--commit-results", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def validate_template(config: dict) -> None:
    if int(config.get("rounds", 0)) != 10:
        raise ValueError("template must declare exactly 10 FL rounds")
    if int(config.get("clients", 0)) != 5 or int(config.get("clients_per_round", 0)) != 5:
        raise ValueError("template must use 5 clients and 5 clients per round")
    if not COMPOSE_FILE.exists():
        raise ValueError(f"Compose file not found: {COMPOSE_FILE}")


def build_config(template: dict, adaptation: str) -> dict:
    config = copy.deepcopy(template)
    config["adaptation"] = adaptation
    config["LLM"] = "N/A (non-LLM baseline)"
    return config


def run_command(command: list[str], env: dict, log_path: Path, cwd: Path = HERE) -> None:
    with log_path.open("a", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        completed = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Command failed ({completed.returncode}); see {log_path}")


def copy_run_outputs(run_dir: Path, config: dict, log_path: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(log_path, run_dir / "execution.log")
    if not PERFORMANCE_DIR.exists():
        raise RuntimeError("performance directory was not produced")
    for item in PERFORMANCE_DIR.iterdir():
        target = run_dir / item.name
        shutil.copytree(item, target) if item.is_dir() else shutil.copy2(item, target)


def summarize_run(run_dir: Path, run_id: str) -> dict:
    metrics_path = run_dir / "FLwithAP_performance_metrics.csv"
    if not metrics_path.exists():
        raise RuntimeError(f"{run_id}: missing FLwithAP_performance_metrics.csv")
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"{run_id}: performance metrics are empty")

    def last_nonempty(field: str) -> float | None:
        for row in reversed(rows):
            value = (row.get(field) or "").strip()
            if value:
                return float(value)
        return None

    def sum_per_round(field: str) -> float:
        seen_rounds: set[str] = set()
        total = 0.0
        for row in rows:
            value = (row.get(field) or "").strip()
            fl_round = row.get("FL Round")
            if value and fl_round not in seen_rounds:
                seen_rounds.add(fl_round)
                total += float(value)
        return total

    fl_rounds = {int(row["FL Round"]) for row in rows if row.get("FL Round")}
    summary = {
        "run_id": run_id,
        "fl_rounds_completed": max(fl_rounds) if fl_rounds else 0,
        "train_loss": last_nonempty("Train Loss"),
        "train_accuracy": last_nonempty("Train Accuracy"),
        "train_f1": last_nonempty("Train F1"),
        "val_loss": last_nonempty("Val Loss"),
        "val_accuracy": last_nonempty("Val Accuracy"),
        "val_f1": last_nonempty("Val F1"),
        "total_fl_time_s": sum_per_round("Total Time of FL Round"),
        "total_agent_time_s": sum(float(row.get("Agent Time (s)") or 0.0) for row in rows),
    }
    return {key: value for key, value in summary.items() if value is not None}


def write_average(baseline_dir: Path, summaries: list[dict]) -> None:
    average_dir = baseline_dir / "average"
    average_dir.mkdir(exist_ok=True)
    numeric = defaultdict(list)
    for summary in summaries:
        for key, value in summary.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric[key].append(float(value))
    stats = {
        key: {
            "mean": statistics.fmean(values),
            "stddev": statistics.pstdev(values) if len(values) > 1 else 0.0,
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
        }
        for key, values in numeric.items()
    }
    payload = {
        "completed_runs": len(summaries),
        "averages": {key: value["mean"] for key, value in stats.items()},
        "statistics": stats,
        "per_run": summaries,
    }
    (average_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    experiment_root = args.results_repo.resolve() / "experiments" / args.experiment_id
    if experiment_root.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing experiment: {experiment_root}")

    template = load_json(args.template)
    validate_template(template)
    for name in args.baselines:
        print(f"validated baseline: {name} -> adaptation={BASELINES[name]}")
    if args.dry_run:
        return 0

    original_config = CONFIG_PATH.read_bytes()
    experiment_root.mkdir(parents=True, exist_ok=args.resume)
    manifest_path = experiment_root / "manifest.json"
    if args.resume and manifest_path.exists():
        manifest = load_json(manifest_path)
        if manifest.get("experiment_id") != args.experiment_id:
            raise RuntimeError(f"Manifest experiment_id does not match {args.experiment_id}: {manifest_path}")
        manifest.setdefault("resumed_at", []).append(datetime.now(timezone.utc).isoformat())
    else:
        manifest = {
            "experiment_id": args.experiment_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "runs_per_baseline": args.runs,
            "baselines": list(args.baselines),
            "template": str(args.template),
        }
    manifest["status"] = "running"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    try:
        for name in args.baselines:
            adaptation = BASELINES[name]
            baseline_dir = experiment_root / name
            baseline_dir.mkdir(exist_ok=args.resume)
            summaries = []
            build_pending = not args.skip_build
            for number in range(1, args.runs + 1):
                run_id = f"run_{number:02d}"
                run_dir = baseline_dir / run_id
                log_path = baseline_dir / f".{run_id}.log"
                if run_dir.exists():
                    summaries.append(summarize_run(run_dir, run_id))
                    print(f"resume: keeping completed {name}/{run_id}")
                    continue
                if args.resume and log_path.exists():
                    raise RuntimeError(
                        f"Cannot resume: partial log exists for {name}/{run_id}. "
                        f"Delete it before retrying: {log_path}"
                    )
                if PERFORMANCE_DIR.exists():
                    shutil.rmtree(PERFORMANCE_DIR)
                config = build_config(template, adaptation)
                CONFIG_PATH.write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")
                env = os.environ.copy()
                env.update({
                    "AP4FED_EXPERIMENT_ID": args.experiment_id,
                    "AP4FED_RUN_ID": run_id,
                    "AP4FED_GLOBAL_SEED": str(number),
                    "NUM_ROUNDS": str(config["rounds"]),
                })
                command = ["docker", "compose", "-f", str(COMPOSE_FILE), "up"]
                if build_pending:
                    command.append("--build")
                    build_pending = False
                try:
                    run_command(command, env, log_path)
                finally:
                    run_command(["docker", "compose", "-f", str(COMPOSE_FILE), "down"], env, log_path)
                copy_run_outputs(run_dir, config, log_path)
                log_path.unlink()
                summaries.append(summarize_run(run_dir, run_id))
            write_average(baseline_dir, summaries)
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["status"] = "success"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except Exception:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["status"] = "failed"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        CONFIG_PATH.write_bytes(original_config)

    if args.commit_results:
        results_repo = args.results_repo.resolve()
        relative_root = experiment_root.relative_to(results_repo)
        commit_log = Path("/tmp") / f"{args.experiment_id}_git_commit.log"
        run_command(["git", "add", str(relative_root)], os.environ.copy(), commit_log, results_repo)
        run_command(
            ["git", "commit", "-m", f"{args.experiment_id}: add baseline results"],
            os.environ.copy(), commit_log, results_repo,
        )

    print(f"complete: {experiment_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
