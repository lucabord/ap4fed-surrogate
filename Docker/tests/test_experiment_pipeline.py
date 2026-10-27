"""THESIS-ONLY FILE: regression tests for run validation and FL aggregation."""

import csv
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiment_pipeline


def _write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _valid_run(tmp_path):
    run_dir = tmp_path / "run_01"
    run_dir.mkdir()
    agent_fields = sorted(experiment_pipeline.REQUIRED_AGENT_FIELDS | {
        "FL Round", "Agent Latency (ms)", "Agent Model", "Agent Role",
        "Policy", "Rationale Length", "Request ID",
    })
    agent_rows = []
    for call_number in range(36):
        agent_rows.append({
            "Experiment ID": "EXP_TEST",
            "Run ID": "run_01",
            "FL Round": call_number // 4 + 1,
            "Call ID": f"call_{call_number}",
            "Attempt ID": 1,
            "Timestamp Start": "2026-01-01T00:00:00+00:00",
            "Timestamp End": "2026-01-01T00:00:01+00:00",
            "Prompt Tokens": 100,
            "Completion Tokens": 20,
            "Total Tokens": 120,
            "Agent Latency (ms)": 1000,
            "Agent Model": "model",
            "Agent Success": True,
            "Agent Retry Count": 0,
            "Agent Role": "agent",
            "Agent ID": call_number % 4,
            "Policy": "voting",
            "Rationale Length": 10,
            "Max Output Tokens": 2048,
            "Finish Reason": "stop",
            "Provider": "deepinfra",
            "Request ID": f"request_{call_number}",
            "Error Type": "",
            "Error Message": "",
        })
    _write_csv(run_dir / "FLwithAP_agent_metrics.csv", agent_fields, agent_rows)

    performance_fields = [
        "FL Round", "Train Loss", "Train Accuracy", "Train F1",
        "Val Loss", "Val Accuracy", "Val F1",
        "Total Time of FL Round", "Agent Time (s)",
    ]
    performance_rows = [{
        "FL Round": round_id,
        "Train Loss": 0.2,
        "Train Accuracy": 0.9,
        "Train F1": 0.9,
        "Val Loss": 0.3,
        "Val Accuracy": 0.85,
        "Val F1": 0.84,
        "Total Time of FL Round": 10,
        "Agent Time (s)": 2 if round_id < 10 else 0,
    } for round_id in range(1, 11)]
    _write_csv(run_dir / "FLwithAP_performance_metrics.csv", performance_fields, performance_rows)
    return run_dir


def _write_distillation_decisions(run_dir, surrogate_rounds=()):
    fields = sorted(experiment_pipeline.REQUIRED_DISTILLATION_FIELDS)
    rows = []
    training_examples = 0
    for round_id in range(1, 10):
        source = "SURROGATE" if round_id in surrogate_rounds else "LLM_FALLBACK"
        before = training_examples
        if source == "LLM_FALLBACK":
            training_examples += 1
        if round_id <= 3:
            reason = "teacher_phase"
        elif source == "SURROGATE":
            reason = "NONE"
        else:
            reason = "model_not_ready"
        row = {field: "" for field in fields}
        row.update({
            "round": round_id,
            "decision_source": source,
            "fallback_reason": reason,
            "fallback_strategy": "voting",
            "teacher_phase": str(round_id <= 3).lower(),
            "state_valid": "true",
            "training_examples_before": before,
            "training_examples_after": training_examples,
            "training_example_added": str(source == "LLM_FALLBACK").lower(),
            "models_ready": str(source == "SURROGATE").lower(),
            "distillation_teacher_rounds": 3,
            "uncertainty_low": 0.4,
            "uncertainty_high": 0.6,
            "regularization_c": 0.1,
            "min_votes_per_class": 2,
            "retrain_policy": "every_llm_label",
            "feature_mode": "paper_3",
            "decision_cs": "OFF",
            "decision_mc": "ON",
            "decision_hdh": "OFF",
            "teacher_prob_cs_on": 0.0 if source == "LLM_FALLBACK" else "",
            "teacher_prob_mc_on": 1.0 if source == "LLM_FALLBACK" else "",
            "teacher_prob_hdh_on": 0.0 if source == "LLM_FALLBACK" else "",
            "teacher_confidence_cs": 1.0 if source == "LLM_FALLBACK" else "",
            "teacher_confidence_mc": 1.0 if source == "LLM_FALLBACK" else "",
            "teacher_confidence_hdh": 1.0 if source == "LLM_FALLBACK" else "",
            "teacher_signal_status": "hard_label" if source == "LLM_FALLBACK" else "",
            "teacher_signal_skip_training": "false",
            "confidence_cs": 0.9 if source == "SURROGATE" else "",
            "confidence_mc": 0.9 if source == "SURROGATE" else "",
            "confidence_hdh": 0.8 if source == "SURROGATE" else "",
            "surrogate_reasoning_time_seconds": 0.01,
            "fallback_llm_time_seconds": 0 if source == "SURROGATE" else 2.0,
            "total_decision_time_seconds": 0.01 if source == "SURROGATE" else 2.01,
        })
        rows.append(row)
    _write_csv(run_dir / "FLwithAP_distillation_decisions.csv", fields, rows)


def test_validate_run_and_write_average(tmp_path):
    run_dir = _valid_run(tmp_path)
    config = {"rounds": 10, "adaptation": "voting"}

    summary = experiment_pipeline.validate_run(run_dir, "EXP_TEST", "run_01", config)
    assert summary["logical_agent_calls"] == 36
    assert summary["val_accuracy"] == 0.85
    assert summary["total_fl_time_s"] == 100

    experiment_pipeline.write_average(tmp_path, [summary, summary])
    payload = json.loads((tmp_path / "average" / "summary.json").read_text())
    assert payload["statistics"]["val_accuracy"]["mean"] == 0.85
    assert payload["statistics"]["val_accuracy"]["stddev"] == 0.0


def test_validate_run_records_failed_logical_call_without_rejecting(tmp_path):
    run_dir = _valid_run(tmp_path)
    metrics = run_dir / "FLwithAP_agent_metrics.csv"
    rows = list(csv.DictReader(metrics.open(newline="", encoding="utf-8")))
    rows[0]["Agent Success"] = "False"
    _write_csv(metrics, rows[0].keys(), rows)

    summary = experiment_pipeline.validate_run(
        run_dir, "EXP_TEST", "run_01", {"rounds": 10, "adaptation": "voting"}
    )

    assert summary["failed_logical_agent_calls"] == 1
    assert summary["agent_calls_all_successful"] is False


def test_validate_distillation_run_with_surrogate_handoff(tmp_path):
    run_dir = _valid_run(tmp_path)
    metrics = run_dir / "FLwithAP_agent_metrics.csv"
    agent_rows = list(csv.DictReader(metrics.open(newline="", encoding="utf-8")))
    agent_rows = [row for row in agent_rows if int(row["FL Round"]) != 4]
    _write_csv(metrics, agent_rows[0].keys(), agent_rows)
    _write_distillation_decisions(run_dir, surrogate_rounds={4})
    config = {
        "rounds": 10,
        "adaptation": "distillation",
        "distillation_teacher_rounds": 3,
    }

    summary = experiment_pipeline.validate_run(run_dir, "EXP_TEST", "run_01", config)

    assert summary["adaptive_decisions"] == 9
    assert summary["surrogate_decisions"] == 1
    assert summary["llm_fallbacks"] == 8
    assert summary["surrogate_decision_rate"] == pytest.approx(1 / 9)
    assert summary["final_training_examples"] == 8


def test_validate_distillation_rejects_training_on_surrogate_prediction(tmp_path):
    run_dir = _valid_run(tmp_path)
    metrics = run_dir / "FLwithAP_agent_metrics.csv"
    agent_rows = list(csv.DictReader(metrics.open(newline="", encoding="utf-8")))
    agent_rows = [row for row in agent_rows if int(row["FL Round"]) != 4]
    _write_csv(metrics, agent_rows[0].keys(), agent_rows)
    _write_distillation_decisions(run_dir, surrogate_rounds={4})
    decisions = run_dir / "FLwithAP_distillation_decisions.csv"
    rows = list(csv.DictReader(decisions.open(newline="", encoding="utf-8")))
    rows[3]["training_examples_after"] = str(int(rows[3]["training_examples_before"]) + 1)
    _write_csv(decisions, rows[0].keys(), rows)

    with pytest.raises(RuntimeError, match="invalid surrogate update"):
        experiment_pipeline.validate_run(
            run_dir,
            "EXP_TEST",
            "run_01",
            {"rounds": 10, "adaptation": "distillation", "distillation_teacher_rounds": 3},
        )


def test_validate_distillation_rejects_fallback_strategy_mismatch(tmp_path):
    run_dir = _valid_run(tmp_path)
    _write_distillation_decisions(run_dir)
    agent_rows = list(csv.DictReader(
        (run_dir / "FLwithAP_agent_metrics.csv").open(newline="", encoding="utf-8")
    ))

    with pytest.raises(RuntimeError, match="fallback strategy mismatch"):
        experiment_pipeline.validate_distillation_run(
            run_dir,
            "run_01",
            {
                "rounds": 10,
                "adaptation": "distillation",
                "distillation_teacher_rounds": 3,
                "distillation_fallback": "debate",
            },
            agent_rows,
        )


def test_distillation_fallback_selects_matching_compose():
    for fallback, compose_name in (
        ("voting", "docker-compose.dynamic.voting-based.yml"),
        ("role", "docker-compose.dynamic.role-based.yml"),
        ("debate", "docker-compose.dynamic.debate-based.yml"),
    ):
        assert experiment_pipeline.compose_for({
            "adaptation": "distillation",
            "distillation_fallback": fallback,
        }).name == compose_name


def test_distillation_templates_preserve_cache_c1_client_setup():
    expected_clients = [
        (1, "non-IID", "Same Data", "No"),
        (2, "non-IID", "New Data", "No"),
        (3, "IID", "New Data", "Yes"),
        (4, "non-IID", "New Data", "Yes"),
        (5, "IID", "Same Data", "No"),
    ]

    for modality in ("testo", "immagine"):
        config = experiment_pipeline.load_json(
            ROOT / "experiment_configs" / "distillation" / f"{modality}.json"
        )
        actual_clients = [
            (
                client["client_id"],
                client["data_distribution_type"],
                client["data_persistence_type"],
                client["delay_combobox"],
            )
            for client in config["client_details"]
        ]

        assert actual_clients == expected_clients
        assert config["patterns"]["heterogeneous_data_handler"]["enabled"] is False
        assert config["distillation_fallback"] == "role"


def test_effective_config_persists_distillation_fallback_override(tmp_path):
    runtime_config = tmp_path / "config.json"
    config = {
        "adaptation": "distillation",
        "distillation_fallback": "debate",
    }

    experiment_pipeline.write_effective_config(runtime_config, config)

    assert experiment_pipeline.load_json(runtime_config) == config
    assert experiment_pipeline.load_json(runtime_config)["distillation_fallback"] == "debate"
