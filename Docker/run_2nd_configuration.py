#!/usr/bin/env python3
"""Run all experiments for the "2nd_CONFIGURATION" campaign with unique IDs.

This wrapper creates a `2nd_CONFIGURATION` results folder under the repository
`thesis-experiments` directory (searched upward from this script), then runs the
baseline and LLM pipelines sequentially. It ensures experiment IDs do not
collide with existing runs by appending a timestamp suffix when necessary.

Usage (from this folder):
    python run_2nd_configuration.py

Optional flags: `--results-root`, `--runs`, `--skip-build`, `--dry-run`.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent


def find_thesis_experiments_root() -> Path:
    # Walk ancestors looking for thesis-experiments
    for ancestor in (HERE, *HERE.parents):
        candidate = ancestor / "thesis-experiments"
        if candidate.exists() and candidate.is_dir():
            return candidate
    raise RuntimeError("Could not find 'thesis-experiments' directory; provide --results-root")


def ensure_unique_experiment_id(results_root: Path, base_id: str) -> str:
    experiments_root = results_root / "experiments"
    experiments_root.mkdir(parents=True, exist_ok=True)
    candidate = experiments_root / base_id
    if not candidate.exists():
        return base_id
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_id = f"{base_id}_{ts}"
    counter = 1
    while (experiments_root / new_id).exists():
        new_id = f"{base_id}_{ts}_{counter}"
        counter += 1
    return new_id


def run_pipeline(python_script: Path, experiment_id: str, results_root: Path, runs: int, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(python_script), experiment_id, "--results-repo", str(results_root), "--runs", str(runs)]
    cmd.extend(extra_args)
    print("\n-> Running:", " ".join(cmd))
    completed = subprocess.run(cmd)
    if completed.returncode:
        raise RuntimeError(f"Pipeline failed for {experiment_id}: exit {completed.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, help="Path to thesis-experiments (or 2nd_CONFIGURATION parent)")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Locate the thesis-experiments folder if not provided
    parent_results = args.results_root if args.results_root else find_thesis_experiments_root()
    results_root = (parent_results / "2nd_CONFIGURATION").resolve()
    results_root.mkdir(parents=True, exist_ok=True)

    # Pipeline scripts (next to this wrapper)
    baseline_script = HERE / "baseline_pipeline.py"
    experiment_script = HERE / "experiment_pipeline.py"
    if not baseline_script.exists() or not experiment_script.exists():
        raise RuntimeError("Required pipeline scripts not found next to this wrapper")

    runs = args.runs
    extra = []
    if args.skip_build:
        extra.append("--skip-build")
    if args.dry_run:
        extra.append("--dry-run")

    # Define the experiments we want to run
    tasks = [
        (baseline_script, "EXP_BASELINES_DIFF_CONF"),
        (experiment_script, "EXP_LLM_DEBATE_CONF"),
        (experiment_script, "EXP_LLM_VOTING_CONF"),
        (experiment_script, "EXP_LLM_ROLE_CONF"),
    ]

    for script, base_id in tasks:
        unique_id = ensure_unique_experiment_id(results_root, base_id)
        print(f"Preparing run: base={base_id} -> using experiment_id={unique_id}")
        if args.dry_run:
            continue
        run_pipeline(script, unique_id, results_root, runs, extra)

    print("\nAll requested tasks finished successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
