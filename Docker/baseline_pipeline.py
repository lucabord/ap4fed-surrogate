#!/usr/bin/env python3
"""THESIS-ONLY FILE: run non-LLM AP4Fed baselines.

This pipeline mirrors ``experiment_pipeline.py`` for baselines that do not call
the LLM: never/no adaptation, random adaptation, and expert-driven adaptation.
Results are archived under ``thesis-experiments`` with separate baseline and
modality folders.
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
COMPOSE_FILE = HERE / "docker-compose.dynamic.voting-based.yml"
FL_METRICS = (
    "Train Loss", "Train Accuracy", "Train F1",
    "Val Loss", "Val Accuracy", "Val F1",
)
BASELINES = {
    "never": "None",
    "random": "Random",
    "expert_driven": "Expert-Driven",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_id", help="Stable ID, e.g. EXP004_BASELINES")
    parser.add_argument("--results-repo", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=10, help="Independent runs per baseline/modality")
    parser.add_argument("--modalities", nargs="+", choices=("testo", "immagine"), default=("testo", "immagine"))
    parser.add_argument("--baselines", nargs="+", choices=tuple(BASELINES), default=tuple(BASELINES))
    parser.add_argument("--config-dir", type=Path, default=HERE / "experiment_configs")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--commit-results", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def git_provenance(repo: Path) -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=repo, text=True, stderr=subprocess.DEVNULL
        ).strip()

    return {
        "branch": git("branch", "--show-current"),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
    }


def validate_template(config: dict, modality: str) -> None:
    if int(config.get("rounds", 0)) != 10:
        raise ValueError(f"{modality}: config must contain exactly 10 FL rounds")
    if int(config.get("clients", 0)) != 5 or int(config.get("clients_per_round", 0)) != 5:
        raise ValueError(f"{modality}: config must use 5 clients and 5 clients per round")
    clients = config.get("client_details", [])
    if len(clients) != 5:
        raise ValueError(f"{modality}: client_details must contain exactly 5 clients")
    datasets = {str(c.get("dataset", "")).upper() for c in clients}
    expected_dataset = {"AGNEWS"} if modality == "testo" else {"FASHIONMNIST"}
    if datasets != expected_dataset:
        raise ValueError(f"{modality}: unexpected datasets {sorted(datasets)}")
    distributions = [str(c.get("data_distribution_type", "")).strip().lower() for c in clients]
    if distributions.count("iid") != 2 or distributions.count("non-iid") != 3:
        raise ValueError(f"{modality}: expected 2 IID clients and 3 non-IID clients")
    if not COMPOSE_FILE.exists():
        raise ValueError(f"Compose file not found: {COMPOSE_FILE}")


def build_config(template: dict, baseline: str) -> dict:
    config = copy.deepcopy(template)
    config["adaptation"] = BASELINES[baseline]
    config["LLM"] = "N/A (non-LLM baseline)"
    config.pop("llm_settings", None)
    return config


def run_command(command: list[str], env: dict, log_path: Path, cwd: Path = HERE) -> None:
    with log_path.open("a", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        completed = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Command failed ({completed.returncode}); see {log_path}")


def number(value: str, field: str, run_id: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{run_id}: invalid numeric value for {field}: {value!r}") from exc


def copy_run_outputs(run_dir: Path, config: dict, log_path: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(log_path, run_dir / "execution.log")
    if not PERFORMANCE_DIR.exists():
        raise RuntimeError("performance directory was not produced")
    for item in PERFORMANCE_DIR.iterdir():
        target = run_dir / item.name
        shutil.copytree(item, target) if item.is_dir() else shutil.copy2(item, target)


def summarize_run(run_dir: Path, run_id: str, config: dict) -> dict:
    performance = run_dir / "FLwithAP_performance_metrics.csv"
    if not performance.exists():
        raise RuntimeError(f"{run_id}: missing FLwithAP_performance_metrics.csv")
    with performance.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"{run_id}: performance metrics are empty")

    rounds = {int(number(row.get("FL Round"), "FL Round", run_id)) for row in rows if row.get("FL Round")}
    expected_rounds = set(range(1, int(config["rounds"]) + 1))
    if rounds != expected_rounds:
        raise RuntimeError(f"{run_id}: expected FL rounds {sorted(expected_rounds)}, found {sorted(rounds)}")

    final_round = max(rounds)
    final_rows = [row for row in rows if row.get("FL Round") and int(float(row["FL Round"])) == final_round]
    summary = {
        "fl_rounds_completed": final_round,
        "agent_attempts": 0,
        "failed_agent_attempts": 0,
        "agent_retry_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "estimated_llm_cost_usd": 0.0,
    }
    for field in FL_METRICS:
        values = [number(row[field], field, run_id) for row in final_rows if row.get(field) not in (None, "")]
        if not values:
            raise RuntimeError(f"{run_id}: missing final {field}")
        summary[field.lower().replace(" ", "_")] = values[-1]

    round_totals = {}
    round_agent_times = {}
    for row in rows:
        if not row.get("FL Round"):
            continue
        round_id = int(float(row["FL Round"]))
        if row.get("Total Time of FL Round") not in (None, ""):
            round_totals[round_id] = number(row["Total Time of FL Round"], "Total Time of FL Round", run_id)
        if row.get("Agent Time (s)") not in (None, ""):
            round_agent_times[round_id] = number(row["Agent Time (s)"], "Agent Time (s)", run_id)
    summary["total_fl_time_s"] = sum(round_totals.values())
    summary["total_agent_time_s"] = sum(round_agent_times.values())
    return summary


def write_average(target_dir: Path, summaries: list[dict]) -> None:
    average_dir = target_dir / "average"
    average_dir.mkdir(exist_ok=True)
    numeric = defaultdict(list)
    for summary in summaries:
        for key, value in summary.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric[key].append(float(value))
    payload = {
        "completed_runs": len(summaries),
        "averages": {key: statistics.mean(values) for key, values in numeric.items()},
        "statistics": {
            key: {
                "mean": statistics.mean(values),
                "stddev": statistics.stdev(values) if len(values) > 1 else 0.0,
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
            }
            for key, values in numeric.items()
        },
        "campaign_totals": {
            key: sum(numeric.get(key, []))
            for key in (
                "prompt_tokens", "completion_tokens", "total_tokens",
                "estimated_llm_cost_usd", "agent_attempts",
                "failed_agent_attempts", "agent_retry_count",
            )
        },
        "per_run": summaries,
    }
    (average_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.runs <= 0:
        raise ValueError("--runs must be a positive integer")
    experiment_root = args.results_repo.resolve() / "experiments" / args.experiment_id
    if experiment_root.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing experiment: {experiment_root}")

    templates = {m: args.config_dir / f"{m}.json" for m in args.modalities}
    for modality, path in templates.items():
        validate_template(load_json(path), modality)
        print(f"validated {modality}: {path}")
    for baseline in args.baselines:
        print(f"validated baseline: {baseline} -> adaptation={BASELINES[baseline]}")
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
            "runs_per_baseline_modality": args.runs,
            "baselines": list(args.baselines),
            "modalities": list(args.modalities),
            "code": git_provenance(HERE.parent),
            "llm": {"model": "N/A (non-LLM baseline)", "provider": "none"},
        }
    manifest["status"] = "running"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    try:
        for baseline in args.baselines:
            for modality, template_path in templates.items():
                template = load_json(template_path)
                config = build_config(template, baseline)
                target_dir = experiment_root / baseline / modality
                target_dir.mkdir(parents=True, exist_ok=args.resume)
                summaries = []
                build_pending = not args.skip_build
                for number in range(1, args.runs + 1):
                    run_id = f"run_{number:02d}"
                    run_dir = target_dir / run_id
                    log_path = target_dir / f".{run_id}.log"
                    if run_dir.exists():
                        try:
                            summaries.append({"run_id": run_id, **summarize_run(run_dir, run_id, config)})
                        except Exception as exc:
                            raise RuntimeError(
                                f"Cannot resume: {baseline}/{modality}/{run_id} exists but is incomplete "
                                f"or corrupt ({exc}). Delete it before retrying: {run_dir}"
                            ) from exc
                        print(f"resume: keeping completed {baseline}/{modality}/{run_id}")
                        continue
                    if args.resume and log_path.exists():
                        raise RuntimeError(
                            f"Cannot resume: partial log exists for {baseline}/{modality}/{run_id}. "
                            f"Delete it before retrying: {log_path}"
                        )
                    if PERFORMANCE_DIR.exists():
                        shutil.rmtree(PERFORMANCE_DIR)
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
                    summaries.append({"run_id": run_id, **summarize_run(run_dir, run_id, config)})
                write_average(target_dir, summaries)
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
