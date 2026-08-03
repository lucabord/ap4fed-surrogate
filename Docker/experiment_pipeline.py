#!/usr/bin/env python3
"""THESIS-ONLY FILE: run and validate a complete AP4Fed campaign.

This file does not exist upstream. It orchestrates the required 10 text and 10
image runs, archives each run separately, supports safe resume, and produces
per-modality telemetry summaries in ``thesis-experiments``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "configuration" / "config.json"
PERFORMANCE_DIR = HERE / "performance"
REQUIRED_AGENT_FIELDS = {
    "Experiment ID", "Run ID", "Timestamp Start", "Timestamp End",
    "Prompt Tokens", "Completion Tokens", "Total Tokens",
    "Agent Latency (ms)", "Agent Model", "Agent Success",
    "Agent Retry Count",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_id", help="Stable ID, e.g. EXP002_C1_CACHE")
    parser.add_argument("--results-repo", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--modalities", nargs="+", choices=("testo", "immagine"), default=("testo", "immagine"))
    parser.add_argument("--config-dir", type=Path, default=HERE / "experiment_configs")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep valid completed runs and continue from missing runs",
    )
    parser.add_argument("--commit-results", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def compose_for(config: dict) -> Path:
    policy = str(config.get("adaptation", "voting")).lower().replace("_", "-")
    aliases = {"voting": "voting-based", "role": "role-based", "debate": "debate-based"}
    policy = aliases.get(policy, policy)
    path = HERE / f"docker-compose.dynamic.{policy}.yml"
    if not path.exists():
        raise ValueError(f"Compose file not found for adaptation={config.get('adaptation')!r}: {path}")
    return path


def validate_config(config: dict, modality: str) -> None:
    if int(config.get("rounds", 0)) != 10:
        raise ValueError(f"{modality}: config must contain exactly 10 FL rounds")
    if int(config.get("clients", 0)) != 5 or int(config.get("clients_per_round", 0)) != 5:
        raise ValueError(f"{modality}: config must use 5 clients and 5 clients per round")
    datasets = {str(c.get("dataset", "")).upper() for c in config.get("client_details", [])}
    is_text = datasets == {"AGNEWS"}
    if (modality == "testo") != is_text:
        raise ValueError(f"{modality}: unexpected datasets {sorted(datasets)}")
    compose_for(config)


def run_command(command: list[str], env: dict, log_path: Path, cwd: Path = HERE) -> None:
    with log_path.open("a", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        completed = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Command failed ({completed.returncode}); see {log_path}")


def copy_run_outputs(run_dir: Path, config_source: Path, log_path: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_source, run_dir / "config.json")
    shutil.copy2(log_path, run_dir / "execution.log")
    if not PERFORMANCE_DIR.exists():
        raise RuntimeError("performance directory was not produced")
    for item in PERFORMANCE_DIR.iterdir():
        target = run_dir / item.name
        shutil.copytree(item, target) if item.is_dir() else shutil.copy2(item, target)


def truthy(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def validate_run(run_dir: Path, experiment_id: str, run_id: str) -> dict:
    performance = run_dir / "FLwithAP_performance_metrics.csv"
    agent_metrics = run_dir / "FLwithAP_agent_metrics.csv"
    if not performance.exists() or not agent_metrics.exists():
        raise RuntimeError(f"{run_id}: missing performance or agent metrics CSV")
    with agent_metrics.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_AGENT_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"{run_id}: missing agent fields: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"{run_id}: agent metrics are empty")
    if any(row["Experiment ID"] != experiment_id or row["Run ID"] != run_id for row in rows):
        raise RuntimeError(f"{run_id}: experiment/run identifiers do not match")
    failed = sum(not truthy(row["Agent Success"]) for row in rows)
    return {
        "agent_calls": len(rows),
        "successful_agent_calls": len(rows) - failed,
        "failed_agent_calls": failed,
        "agent_calls_all_successful": failed == 0,
        "prompt_tokens": sum(int(float(row["Prompt Tokens"] or 0)) for row in rows),
        "completion_tokens": sum(int(float(row["Completion Tokens"] or 0)) for row in rows),
        "total_tokens": sum(int(float(row["Total Tokens"] or 0)) for row in rows),
        "agent_latency_ms": sum(float(row["Agent Latency (ms)"] or 0) for row in rows),
        "agent_retry_count": sum(int(float(row["Agent Retry Count"] or 0)) for row in rows),
    }


def write_average(modality_dir: Path, summaries: list[dict]) -> None:
    average_dir = modality_dir / "average"
    average_dir.mkdir(exist_ok=True)
    numeric = defaultdict(list)
    for summary in summaries:
        for key, value in summary.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric[key].append(float(value))
    payload = {
        "completed_runs": len(summaries),
        "runs_with_all_agent_calls_successful": sum(
            bool(summary["agent_calls_all_successful"]) for summary in summaries
        ),
        "runs_with_agent_failures": sum(
            not bool(summary["agent_calls_all_successful"]) for summary in summaries
        ),
        "averages": {key: sum(values) / len(values) for key, values in numeric.items()},
        "per_run": summaries,
    }
    (average_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.runs != 10:
        raise ValueError("The thesis protocol requires exactly 10 runs")
    experiment_root = args.results_repo.resolve() / "experiments" / args.experiment_id
    experiment_exists = experiment_root.exists()
    if experiment_exists and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing experiment: {experiment_root}")
    configs = {m: args.config_dir / f"{m}.json" for m in args.modalities}
    for modality, path in configs.items():
        config = load_json(path)
        validate_config(config, modality)
        print(f"validated {modality}: {path}")
    if args.dry_run:
        return 0
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is required")

    original_config = CONFIG_PATH.read_bytes()
    experiment_root.mkdir(parents=True, exist_ok=args.resume)
    manifest_path = experiment_root / "manifest.json"
    if args.resume and manifest_path.exists():
        manifest = load_json(manifest_path)
        if manifest.get("experiment_id") != args.experiment_id:
            raise RuntimeError(
                f"Manifest experiment_id does not match {args.experiment_id}: {manifest_path}"
            )
        manifest.setdefault("resumed_at", []).append(datetime.now(timezone.utc).isoformat())
    else:
        manifest = {
            "experiment_id": args.experiment_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "runs_per_modality": args.runs,
            "modalities": list(args.modalities),
        }
    manifest["status"] = "running"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    try:
        for modality, config_source in configs.items():
            config = load_json(config_source)
            compose = compose_for(config)
            modality_dir = experiment_root / modality
            modality_dir.mkdir(exist_ok=args.resume)
            summaries = []
            build_pending = not args.skip_build
            for number in range(1, args.runs + 1):
                run_id = f"run_{number:02d}"
                run_dir = modality_dir / run_id
                log_path = modality_dir / f".{run_id}.log"
                if run_dir.exists():
                    try:
                        summary = validate_run(run_dir, args.experiment_id, run_id)
                    except Exception as exc:
                        raise RuntimeError(
                            f"Cannot resume: {modality}/{run_id} exists but is incomplete "
                            f"or corrupt ({exc}). Delete it before retrying: {run_dir}"
                        ) from exc
                    summaries.append({"run_id": run_id, **summary})
                    print(f"resume: keeping completed {modality}/{run_id}")
                    continue
                if args.resume and log_path.exists():
                    raise RuntimeError(
                        f"Cannot resume: partial log exists for {modality}/{run_id}. "
                        f"Delete it before retrying: {log_path}"
                    )
                if PERFORMANCE_DIR.exists():
                    shutil.rmtree(PERFORMANCE_DIR)
                shutil.copy2(config_source, CONFIG_PATH)
                env = os.environ.copy()
                env.update({
                    "AP4FED_EXPERIMENT_ID": args.experiment_id,
                    "AP4FED_RUN_ID": run_id,
                    "AP4FED_GLOBAL_SEED": str(number),
                    "NUM_ROUNDS": str(config["rounds"]),
                })
                command = ["docker", "compose", "-f", str(compose), "up"]
                if build_pending:
                    command.append("--build")
                    build_pending = False
                try:
                    run_command(command, env, log_path)
                finally:
                    run_command(["docker", "compose", "-f", str(compose), "down"], env, log_path)
                copy_run_outputs(run_dir, config_source, log_path)
                log_path.unlink()
                summaries.append({"run_id": run_id, **validate_run(run_dir, args.experiment_id, run_id)})
            write_average(modality_dir, summaries)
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
        run_command(["git", "commit", "-m", f"{args.experiment_id}: add text and image results"], os.environ.copy(), commit_log, results_repo)
    print(f"complete: {experiment_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
