#!/usr/bin/env python3
"""Run the stage-1 distillation interval/fallback sensitivity campaigns.

Full effective configurations are generated from the audited distillation
templates in a temporary directory; every archived run still receives its
complete ``config.json`` through ``experiment_pipeline.py``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
DEFAULT_RESULTS_REPO = PROJECT_ROOT.parent / "thesis-experiments"
DEFAULT_BASE_CONFIG_DIR = HERE / "experiment_configs" / "distillation"
DEFAULT_PLAN = (
    HERE / "experiment_configs" / "distillation_sensitivity" / "intervals.json"
)
CONFIG_OVERRIDE_FIELDS = {
    "adaptation",
    "distillation_fallback",
    "distillation_teacher_rounds",
    "distillation_uncertainty_low",
    "distillation_uncertainty_high",
    "distillation_regularization_c",
    "distillation_min_votes_per_class",
    "distillation_retrain_policy",
    "distillation_feature_mode",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run [0.45, 0.55], [0.40, 0.60], and [0.35, 0.65] "
            "distillation campaigns for the selected fallback policies."
        )
    )
    parser.add_argument(
        "--results-repo",
        type=Path,
        default=DEFAULT_RESULTS_REPO,
        help=f"Results repository (default: {DEFAULT_RESULTS_REPO})",
    )
    parser.add_argument("--runs", type=int, default=10, help="Runs per modality")
    parser.add_argument(
        "--modalities",
        nargs="+",
        choices=("testo", "immagine"),
        default=("testo", "immagine"),
    )
    parser.add_argument("--base-config-dir", type=Path, default=DEFAULT_BASE_CONFIG_DIR)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument(
        "--experiment-group",
        default="DeepSeek/EXP_DISTILLATION/D1_SENS/NO_INTUITIONS",
        help=(
            "Top-level folder under results_repo/experiments where fallback-specific "
            "distillation campaigns are stored"
        ),
    )
    parser.add_argument(
        "--fallbacks",
        nargs="+",
        choices=("voting", "debate", "role"),
        default=("voting", "debate", "role"),
        help="Distillation fallback policies to run for every uncertainty interval",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Validate completed runs and continue campaigns from missing runs",
    )
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and validate configurations without starting Docker",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def validate_plan(plan: dict) -> None:
    fixed = plan.get("fixed_parameters")
    campaigns = plan.get("campaigns")
    if not isinstance(fixed, dict):
        raise ValueError("Sensitivity plan must contain fixed_parameters")
    if not isinstance(campaigns, list) or len(campaigns) != 3:
        raise ValueError("Sensitivity plan must contain exactly three campaigns")
    unknown_fixed = set(fixed) - CONFIG_OVERRIDE_FIELDS
    if unknown_fixed:
        raise ValueError(f"Unsupported fixed parameters: {sorted(unknown_fixed)}")
    if fixed.get("adaptation") != "distillation":
        raise ValueError("Sensitivity plan must use adaptation=distillation")
    if "distillation_fallback" in fixed:
        fallback = str(fixed["distillation_fallback"]).strip().lower()
        if fallback not in {"voting", "debate", "role"}:
            raise ValueError(f"Invalid fixed distillation_fallback={fallback!r}")
    if int(fixed.get("distillation_teacher_rounds", 0)) != 3:
        raise ValueError("Interval sensitivity must keep teacher_rounds=3")

    experiment_ids = set()
    intervals = set()
    for campaign in campaigns:
        required = {
            "experiment_id",
            "distillation_uncertainty_low",
            "distillation_uncertainty_high",
        }
        missing = required - set(campaign)
        if missing:
            raise ValueError(f"Sensitivity campaign is missing: {sorted(missing)}")
        experiment_id = str(campaign["experiment_id"]).strip()
        if not experiment_id or experiment_id in experiment_ids:
            raise ValueError("Sensitivity experiment IDs must be non-empty and unique")
        experiment_ids.add(experiment_id)
        low = float(campaign["distillation_uncertainty_low"])
        high = float(campaign["distillation_uncertainty_high"])
        if not 0.0 <= low < high <= 1.0:
            raise ValueError(f"Invalid uncertainty interval [{low}, {high}]")
        if not math.isclose(low + high, 1.0, abs_tol=1e-12):
            raise ValueError(f"Uncertainty interval [{low}, {high}] is not symmetric around 0.5")
        intervals.add((low, high))
    if intervals != {(0.45, 0.55), (0.4, 0.6), (0.35, 0.65)}:
        raise ValueError(
            "Stage-1 plan must contain exactly [0.45, 0.55], [0.40, 0.60], and [0.35, 0.65]"
        )


def materialize_campaign_configs(
    base_config_dir: Path,
    target_config_dir: Path,
    modalities: tuple[str, ...] | list[str],
    fixed_parameters: dict,
    campaign: dict,
    fallback: str,
) -> None:
    target_config_dir.mkdir(parents=True, exist_ok=False)
    campaign_overrides = {
        key: value for key, value in campaign.items() if key in CONFIG_OVERRIDE_FIELDS
    }
    for modality in modalities:
        source = base_config_dir / f"{modality}.json"
        if not source.exists():
            raise FileNotFoundError(f"Missing base configuration: {source}")
        config = copy.deepcopy(load_json(source))
        config.update(fixed_parameters)
        config.update(campaign_overrides)
        config["distillation_fallback"] = fallback
        destination = target_config_dir / f"{modality}.json"
        destination.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def build_pipeline_command(
    experiment_id: str,
    results_repo: Path,
    config_dir: Path,
    runs: int,
    modalities: tuple[str, ...] | list[str],
    *,
    resume: bool = False,
    skip_build: bool = False,
    dry_run: bool = False,
    fallback: str = "role",
) -> list[str]:
    command = [
        sys.executable,
        str(HERE / "experiment_pipeline.py"),
        experiment_id,
        "--results-repo",
        str(results_repo),
        "--config-dir",
        str(config_dir),
        "--runs",
        str(runs),
        "--modalities",
        *modalities,
        "--distillation-fallback",
        fallback,
    ]
    if resume:
        command.append("--resume")
    if skip_build:
        command.append("--skip-build")
    if dry_run:
        command.append("--dry-run")
    return command


def main() -> int:
    args = parse_args()
    if args.runs <= 0:
        raise ValueError("--runs must be a positive integer")
    plan = load_json(args.plan.resolve())
    validate_plan(plan)
    results_repo = args.results_repo.resolve()
    base_config_dir = args.base_config_dir.resolve()
    experiment_group = str(args.experiment_group).strip().strip("/")
    if not experiment_group:
        raise ValueError("--experiment-group must be non-empty")

    with tempfile.TemporaryDirectory(prefix="ap4fed-distillation-sensitivity-") as temp:
        temp_root = Path(temp)
        fallbacks = [str(fallback).strip().lower() for fallback in args.fallbacks]
        total_campaigns = len(plan["campaigns"]) * len(fallbacks)
        position = 0
        for campaign in plan["campaigns"]:
            base_experiment_id = str(campaign["experiment_id"])
            low = campaign["distillation_uncertainty_low"]
            high = campaign["distillation_uncertainty_high"]
            for fallback in fallbacks:
                position += 1
                experiment_id = f"{experiment_group}/{fallback}/{base_experiment_id}_{fallback.upper()}"
                config_dir = temp_root / experiment_id
                materialize_campaign_configs(
                    base_config_dir,
                    config_dir,
                    list(args.modalities),
                    plan["fixed_parameters"],
                    campaign,
                    fallback,
                )
                print(
                    f"\n[{position}/{total_campaigns}] {experiment_id}: "
                    f"uncertainty=[{low}, {high}], K=3, fallback={fallback}",
                    flush=True,
                )
                command = build_pipeline_command(
                    experiment_id,
                    results_repo,
                    config_dir,
                    args.runs,
                    list(args.modalities),
                    resume=args.resume,
                    skip_build=args.skip_build,
                    dry_run=args.dry_run,
                    fallback=fallback,
                )
                print(f"$ {shlex.join(command)}", flush=True)
                subprocess.run(command, cwd=PROJECT_ROOT, check=True)
                print(f"Completed: {experiment_id}", flush=True)

    action = "validated" if args.dry_run else "completed"
    print(f"\nAll interval sensitivity campaigns {action} successfully.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
