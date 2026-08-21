"""THESIS-ONLY FILE: tests for teacher/fallback/surrogate D1 decisions."""

import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent_policy_distillation
from agent_policy_distillation import DistillationAgentPolicyMixin
from surrogate_caching import CachingNearestNeighbor
from surrogate_distillation import PATTERNS, ProgressiveLogisticDistiller


def _aggregate(value=1.0):
    return {
        "mean_f1": value,
        "mean_training_time": 10.0 + value,
        "mean_comm_time": 2.0 + value,
        "mean_total_time_excl_agent": 15.0 + value,
        "mean_jsd": 0.2 + value / 100.0,
        "training_time_stats": {"count": 5, "min": 8.0, "max": 14.0},
        "comm_time_stats": {"count": 5, "min": 1.0, "max": 4.0},
    }


def _base_config(cpus=(5, 5, 5, 3, 3)):
    return {
        "patterns": {
            "client_selector": {
                "enabled": False,
                "params": {
                    "selection_strategy": "Resource-Based",
                    "selection_criteria": "CPU",
                    "selection_value": 3,
                },
            },
            "message_compressor": {"enabled": False, "params": {}},
            "heterogeneous_data_handler": {"enabled": False, "params": {}},
        },
        "client_details": [
            {"client_id": index, "cpu": cpu}
            for index, cpu in enumerate(cpus, start=1)
        ],
    }


def _prediction(*, uncertain=False, fixed_patterns=()):
    probabilities = {
        "client_selector": 0.9,
        "message_compressor": 0.1,
        "heterogeneous_data_handler": 0.8,
    }
    for pattern in fixed_patterns:
        probabilities[pattern] = None
    return {
        "decision": {
            "client_selector": "ON",
            "message_compressor": "OFF",
            "heterogeneous_data_handler": "ON",
        },
        "probabilities": probabilities,
        "confidences": {
            pattern: None if value is None else max(value, 1 - value)
            for pattern, value in probabilities.items()
        },
        "ready": {pattern: True for pattern in PATTERNS},
        "operationally_ready": True,
        "models_ready": True,
        "not_ready_patterns": [],
        "fixed_patterns": list(fixed_patterns),
        "learned_patterns": [pattern for pattern in PATTERNS if pattern not in fixed_patterns],
        "uncertain_patterns": ["message_compressor"] if uncertain else [],
    }


class Harness(DistillationAgentPolicyMixin):
    def __init__(self):
        self.default_config = {
            "distillation_fallback": "voting",
        }
        self.total_rounds = 10
        self._last_round_agg = _aggregate(2.0)
        self._previous_round_agg = _aggregate(1.0)
        self._distillation_state_builder = CachingNearestNeighbor(1, 0.0)
        self._distillation_surrogate = ProgressiveLogisticDistiller(teacher_rounds=3)
        self.csv_rows = []
        self.fallback_calls = 0

    def _read_previous_ap_state(self):
        return {pattern: "OFF" for pattern in PATTERNS}

    def _run_distillation_fallback(self, fallback_strategy, base_config, current_round):
        self.fallback_calls += 1
        config = _base_config()
        config["patterns"]["message_compressor"]["enabled"] = True
        if fallback_strategy == "debate":
            self._last_debate_agent_decisions = [
                {
                    "client_selector": "OFF",
                    "message_compressor": "OFF",
                    "heterogeneous_data_handler": "OFF",
                },
                {
                    "client_selector": "OFF",
                    "message_compressor": "ON",
                    "heterogeneous_data_handler": "OFF",
                },
                {
                    "client_selector": "OFF",
                    "message_compressor": "ON",
                    "heterogeneous_data_handler": "OFF",
                },
            ]
        return config, ["[Fallback] voting"]

    def _fix_selection_value(self, value, config=None):
        cpus = [int(client["cpu"]) for client in (config or {}).get("client_details", [])]
        if len(cpus) < 2:
            return None
        valid = [
            threshold
            for threshold in range(max(cpus))
            if sum(cpu > threshold for cpu in cpus) >= 2
            and sum(cpu <= threshold for cpu in cpus) >= 1
        ]
        try:
            candidate = int(value)
        except (TypeError, ValueError):
            candidate = None
        return candidate if candidate in valid else (valid[0] if valid else None)

    def _append_distillation_csv(self, row):
        self.csv_rows.append(row)


def test_uncertain_probability_triggers_one_valid_llm_fallback(monkeypatch):
    harness = Harness()
    monkeypatch.setattr(
        harness._distillation_surrogate, "predict", lambda *_args: _prediction(uncertain=True)
    )

    _, logs = harness._decide_distillation(_base_config(), 4)

    assert harness.fallback_calls == 1
    assert harness._distillation_surrogate.training_example_count == 1
    assert harness.csv_rows[0]["fallback_reason"] == "uncertain_prediction"
    assert "[Decision Source] LLM_FALLBACK" in logs


def test_debate_fallback_trains_on_vote_array_and_logs_soft_target():
    harness = Harness()
    harness.default_config["distillation_fallback"] = "debate"

    harness._decide_distillation(_base_config(), 1)

    example = harness._distillation_surrogate.examples[0]
    assert example.teacher_votes["client_selector"] == (0, 0, 0)
    assert example.teacher_votes["message_compressor"] == (0, 1, 1)
    assert example.teacher_votes["heterogeneous_data_handler"] == (0, 0, 0)
    assert harness.csv_rows[0]["teacher_votes_mc"] == "0,1,1"
    assert harness.csv_rows[0]["teacher_prob_mc_on"] == 2 / 3


def test_confident_prediction_uses_surrogate_without_training(monkeypatch):
    harness = Harness()
    monkeypatch.setattr(
        harness._distillation_surrogate, "predict", lambda *_args: _prediction(uncertain=False)
    )

    config, logs = harness._decide_distillation(_base_config(), 4)

    assert harness.fallback_calls == 0
    assert harness._distillation_surrogate.training_example_count == 0
    assert config["patterns"]["client_selector"]["enabled"] is True
    assert config["patterns"]["message_compressor"]["enabled"] is False
    assert harness.csv_rows[0]["decision_source"] == "SURROGATE"
    assert "[Decision Source] SURROGATE" in logs


def test_fixed_and_learned_patterns_use_surrogate_without_llm(monkeypatch):
    harness = Harness()
    monkeypatch.setattr(
        harness._distillation_surrogate,
        "predict",
        lambda *_args: _prediction(fixed_patterns=("client_selector",)),
    )

    config, _ = harness._decide_distillation(_base_config(), 4)

    assert harness.fallback_calls == 0
    assert harness.csv_rows[0]["decision_source"] == "SURROGATE"
    assert harness.csv_rows[0]["fixed_patterns"] == "client_selector"
    assert harness.csv_rows[0]["learned_patterns"] == (
        "message_compressor,heterogeneous_data_handler"
    )
    assert harness.csv_rows[0]["prob_cs_on"] == ""
    assert harness.csv_rows[0]["confidence_cs"] == ""
    assert config["patterns"]["client_selector"]["enabled"] is True


def test_invalid_state_falls_back_without_training():
    harness = Harness()
    harness._last_round_agg = {}

    harness._decide_distillation(_base_config(), 4)

    assert harness.fallback_calls == 1
    assert harness._distillation_surrogate.training_example_count == 0
    assert harness.csv_rows[0]["fallback_reason"] == "missing_state_feature"
    assert harness.csv_rows[0]["state_valid"] == "false"


def test_cs_is_forced_off_when_no_safe_selection_value_exists():
    harness = Harness()
    logs = []

    config, applied = harness._apply_distillation_decision(
        _base_config(cpus=(5, 5, 5, 5, 5)),
        {
            "client_selector": "ON",
            "message_compressor": "OFF",
            "heterogeneous_data_handler": "OFF",
        },
        logs,
    )

    assert applied["client_selector"] == "OFF"
    assert config["patterns"]["client_selector"]["enabled"] is False
    assert any("forced OFF" in line for line in logs)


def test_csv_is_written_with_exactly_the_expected_fields(tmp_path, monkeypatch):
    path = tmp_path / "distillation.csv"
    monkeypatch.setattr(agent_policy_distillation, "DISTILLATION_DECISIONS_CSV_FILE", str(path))
    harness = Harness()
    row = {field: "" for field in harness.CSV_FIELDS}

    DistillationAgentPolicyMixin._append_distillation_csv(harness, row)

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert reader.fieldnames == harness.CSV_FIELDS
    assert set(rows[0]) == set(harness.CSV_FIELDS)
