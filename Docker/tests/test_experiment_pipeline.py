"""Regression tests for strict run validation and FL aggregation."""

import csv
import json
import sys
from pathlib import Path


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


def test_validate_caching_run_and_summary(tmp_path):
    run_dir = _valid_run(tmp_path)
    agent_metrics = run_dir / "FLwithAP_agent_metrics.csv"
    agent_rows = list(csv.DictReader(agent_metrics.open(newline="", encoding="utf-8")))[:20]
    _write_csv(agent_metrics, agent_rows[0].keys(), agent_rows)

    fields = list(experiment_pipeline.CACHING_DECISION_FIELDS)
    uniform_weights = [1.0 / 12] * 12
    threshold = 0.667
    caching_rows = []
    for round_id in range(1, 10):
        is_fallback = round_id <= 5
        row = {field: "" for field in fields}
        row.update({
            "round": round_id,
            "decision_source": "LLM_FALLBACK" if is_fallback else "CACHE",
            "fallback_reason": "cold_start" if is_fallback else "NONE",
            "fallback_strategy": "voting",
            "cache_updated": "YES" if is_fallback else "NO",
            "confidence_round": 0.0 if is_fallback else 0.9,
            "cache_size_before": round_id - 1 if is_fallback else 5,
            "cache_size_after": round_id if is_fallback else 5,
            "cold_start_rounds": 5,
            "confidence_threshold": threshold,
            "state_valid": "true",
            "missing_state_features": "",
            "decision_cs": "OFF",
            "decision_mc": "ON",
            "decision_hdh": "OFF",
            "decision_selection_value": "",
            "surrogate_reasoning_time_seconds": 0.001,
            "fallback_llm_time_seconds": 1.0 if is_fallback else 0.0,
            "total_decision_time_seconds": 1.001 if is_fallback else 0.001,
        })
        for suffix in ("cs", "hdh", "mc"):
            row[f"confidence_{suffix}"] = 0.0 if is_fallback else 0.9
            row[f"distance_{suffix}"] = -1.0 if is_fallback else 0.1
            row[f"nearest_round_{suffix}"] = "" if is_fallback else 5
            row[f"feature_weights_{suffix}"] = json.dumps(uniform_weights)
        for feature in experiment_pipeline.CACHING_FEATURE_NAMES:
            row[f"state_{feature}"] = 1.0
            row[f"state_norm_{feature}"] = 0.5 if round_id > 1 else ""
        caching_rows.append(row)
    _write_csv(run_dir / "FLwithAP_caching_decisions.csv", fields, caching_rows)

    config = {
        "rounds": 10,
        "adaptation": "caching",
        "caching_fallback": "voting",
        "caching_confidence_threshold": threshold,
    }
    summary = experiment_pipeline.validate_run(run_dir, "EXP_TEST", "run_01", config)

    assert summary["adaptive_decisions"] == 9
    assert summary["cache_hits"] == 4
    assert summary["llm_fallbacks"] == 5
    assert summary["valid_llm_cache_insertions"] == 5
    assert summary["final_cache_size"] == 5
    assert summary["cache_hit_rate"] == 4 / 9
