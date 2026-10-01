#!/usr/bin/env python3
"""Run all thesis baselines with one command.

The script orchestrates:
- non-LLM baselines: never, random, expert_driven
- LLM baselines: voting, role, debate

It delegates execution to the existing baseline pipelines and writes temporary
LLM config files so the official experiment_configs are left unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_RESULTS_REPO = REPO_ROOT.parent / "thesis-experiments"
MODALITIES = ("testo", "immagine")
LLM_BASELINES = {
    "debate": "EXP_BASELINES_LLM/EXP_BASELINES_LLM/EXP_LLM_DEBATE",
    "role": "EXP_BASELINES_LLM/EXP_BASELINES_LLM/EXP_LLM_ROLE",
    "voting": "EXP_BASELINES_LLM/EXP_BASELINES_LLM/EXP_LLM_VOTING",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all AP4Fed baseline campaigns.")
    parser.add_argument("--results-repo", type=Path, default=DEFAULT_RESULTS_REPO)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--modalities", nargs="+", choices=MODALITIES, default=list(MODALITIES))
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--no-llm-experiment-id",
        default="EXP_BASELINES/EXP_BASELINES_NO_LLM",
        help="Experiment ID/path used by baseline_pipeline.py.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=("no_llm", "debate", "role", "voting"),
        default=("no_llm", "debate", "role", "voting"),
        help="Subset to run.",
    )
    return parser.parse_args()


def run(command: list[str], *, env: dict[str, str]) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


def build_llm_config_dir(adaptation: str, temp_root: Path) -> Path:
    config_dir = temp_root / f"configs_{adaptation}"
    config_dir.mkdir()
    for modality in MODALITIES:
        source = HERE / "experiment_configs" / f"{modality}.json"
        target = config_dir / f"{modality}.json"
        data = json.loads(source.read_text(encoding="utf-8"))
        data["adaptation"] = adaptation
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return config_dir


def append_common_flags(command: list[str], args: argparse.Namespace) -> list[str]:
    command.extend([
        "--results-repo", str(args.results_repo),
        "--runs", str(args.runs),
        "--modalities", *args.modalities,
    ])
    if args.skip_build:
        command.append("--skip-build")
    if args.resume:
        command.append("--resume")
    if args.dry_run:
        command.append("--dry-run")
    return command


def main() -> int:
    args = parse_args()
    if args.runs <= 0:
        raise ValueError("--runs must be a positive integer")

    env = os.environ.copy()
    if not args.dry_run and any(name in args.only for name in LLM_BASELINES) and not env.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is required for LLM baselines")

    if "no_llm" in args.only:
        command = [
            sys.executable,
            str(HERE / "baseline_pipeline.py"),
            args.no_llm_experiment_id,
            "--baselines", "never", "random", "expert_driven",
        ]
        run(append_common_flags(command, args), env=env)

    with tempfile.TemporaryDirectory(prefix="ap4fed_llm_configs_") as tmp:
        temp_root = Path(tmp)
        for adaptation, experiment_id in LLM_BASELINES.items():
            if adaptation not in args.only:
                continue
            config_dir = build_llm_config_dir(adaptation, temp_root)
            command = [
                sys.executable,
                str(HERE / "experiment_pipeline.py"),
                experiment_id,
                "--config-dir", str(config_dir),
            ]
            run(append_common_flags(command, args), env=env)

    return 0


if __name__ == "__main__":
    sys.exit(main())
