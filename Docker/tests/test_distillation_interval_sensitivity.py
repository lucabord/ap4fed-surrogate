"""Regression tests for the sequential distillation sensitivity runner."""

import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_distillation_interval_sensitivity as sensitivity


def test_checked_in_stage_one_plan_is_valid():
    plan = sensitivity.load_json(sensitivity.DEFAULT_PLAN)

    sensitivity.validate_plan(plan)

    assert [
        (
            campaign["distillation_uncertainty_low"],
            campaign["distillation_uncertainty_high"],
        )
        for campaign in plan["campaigns"]
    ] == [(0.45, 0.55), (0.4, 0.6), (0.35, 0.65)]


def test_materialized_configs_only_change_distillation_sensitivity_fields(tmp_path):
    plan = sensitivity.load_json(sensitivity.DEFAULT_PLAN)
    campaign = plan["campaigns"][0]
    target = tmp_path / "generated"

    sensitivity.materialize_campaign_configs(
        sensitivity.DEFAULT_BASE_CONFIG_DIR,
        target,
        ["testo", "immagine"],
        plan["fixed_parameters"],
        campaign,
        "debate",
    )

    for modality in ("testo", "immagine"):
        base = sensitivity.load_json(
            sensitivity.DEFAULT_BASE_CONFIG_DIR / f"{modality}.json"
        )
        generated = json.loads((target / f"{modality}.json").read_text())
        assert generated["distillation_uncertainty_low"] == 0.45
        assert generated["distillation_uncertainty_high"] == 0.55
        assert generated["distillation_teacher_rounds"] == 3
        assert generated["distillation_fallback"] == "debate"
        assert generated["distillation_regularization_c"] == 0.1
        assert generated["distillation_min_votes_per_class"] == 2
        for key in set(base) - sensitivity.CONFIG_OVERRIDE_FIELDS:
            assert generated[key] == base[key]


def test_plan_rejects_non_symmetric_interval():
    plan = sensitivity.load_json(sensitivity.DEFAULT_PLAN)
    plan["campaigns"][0]["distillation_uncertainty_high"] = 0.56

    with pytest.raises(ValueError, match="not symmetric"):
        sensitivity.validate_plan(plan)


def test_pipeline_command_contains_sequential_campaign_options(tmp_path):
    command = sensitivity.build_pipeline_command(
        "EXP_TEST",
        tmp_path / "results",
        tmp_path / "configs",
        10,
        ["testo", "immagine"],
        resume=True,
        dry_run=True,
        fallback="voting",
    )

    assert command[2] == "EXP_TEST"
    assert command[command.index("--runs") + 1] == "10"
    assert command[command.index("--distillation-fallback") + 1] == "voting"
    assert "--resume" in command
    assert "--dry-run" in command
