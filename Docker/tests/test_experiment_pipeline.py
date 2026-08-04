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
            "Provider": "nscale",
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


def test_validate_run_rejects_failed_logical_call(tmp_path):
    run_dir = _valid_run(tmp_path)
    metrics = run_dir / "FLwithAP_agent_metrics.csv"
    rows = list(csv.DictReader(metrics.open(newline="", encoding="utf-8")))
    rows[0]["Agent Success"] = "False"
    _write_csv(metrics, rows[0].keys(), rows)

    try:
        experiment_pipeline.validate_run(
            run_dir, "EXP_TEST", "run_01", {"rounds": 10, "adaptation": "voting"}
        )
    except RuntimeError as exc:
        assert "logical agent calls failed" in str(exc)
    else:
        raise AssertionError("failed logical call should invalidate the run")
