#!/usr/bin/env python3
"""Run the HDH image-parameter experiment campaigns.

By default this runs the six non-LLM baseline cells:
never/random/expert_driven x testo/immagine.

Use ``--suite llm`` or ``--suite all`` to run the LLM policies too. The LLM
commands always pass the expected adaptation explicitly, so ROLE and DEBATE
cannot accidentally reuse the voting compose/config again.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REQUIRED_BRANCH = "baselines_never_random_expdriven_diff_configuration"
LLM_POLICIES = ("voting", "role", "debate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        choices=("baselines", "llm", "all"),
        default="baselines",
        help="Campaign group to run. Default: baselines.",
    )
    parser.add_argument(
        "--results-repo",
        type=Path,
        default=HERE.parent.parent / "thesis-experiments",
        help="Path where experiment outputs are archived.",
    )
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument(
        "--baseline-experiment-id",
        default="EXP_BASELINES_HDH_IMAGE_PARAM",
        help="Experiment ID for the non-LLM baseline campaign.",
    )
    parser.add_argument(
        "--llm-id-suffix",
        default="HDH_IMAGE_PARAM",
        help="Suffix used for generated LLM experiment IDs.",
    )
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--commit-results", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-current-branch",
        action="store_true",
        help="Do not enforce the diff-configuration branch check.",
    )
    return parser.parse_args()


def run(command: list[str]) -> None:
    print("$ " + " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=HERE, check=True)


def current_branch() -> str:
    return subprocess.check_output(
        ["git", "branch", "--show-current"],
        cwd=HERE.parent,
        text=True,
    ).strip()


def common_flags(args: argparse.Namespace) -> list[str]:
    flags = [
        "--results-repo",
        str(args.results_repo),
        "--runs",
        str(args.runs),
    ]
    if args.skip_build:
        flags.append("--skip-build")
    if args.resume:
        flags.append("--resume")
    if args.commit_results:
        flags.append("--commit-results")
    if args.dry_run:
        flags.append("--dry-run")
    return flags


def baseline_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        "baseline_pipeline.py",
        args.baseline_experiment_id,
        *common_flags(args),
    ]


def llm_experiment_id(policy: str, suffix: str) -> str:
    return f"EXP_LLM_{policy.upper()}_{suffix}"


def llm_command(args: argparse.Namespace, policy: str) -> list[str]:
    return [
        sys.executable,
        "experiment_pipeline.py",
        llm_experiment_id(policy, args.llm_id_suffix),
        "--adaptation",
        policy,
        *common_flags(args),
    ]


def main() -> int:
    args = parse_args()
    if args.runs <= 0:
        raise ValueError("--runs must be positive")

    branch = current_branch()
    if branch != REQUIRED_BRANCH and not args.allow_current_branch:
        raise RuntimeError(
            f"Refusing to run on branch {branch!r}; switch to {REQUIRED_BRANCH!r} "
            "or pass --allow-current-branch."
        )

    commands = []
    if args.suite in {"baselines", "all"}:
        commands.append(baseline_command(args))
    if args.suite in {"llm", "all"}:
        for policy in LLM_POLICIES:
            commands.append(llm_command(args, policy))

    for command in commands:
        run(command)

    return 0


if __name__ == "__main__":
    sys.exit(main())
