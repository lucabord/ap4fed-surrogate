"""THESIS-ONLY FILE: tests for teacher/fallback/surrogate D1 decisions."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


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
        self.debate_skip_training = False

    def _read_previous_ap_state(self):
        return {pattern: "OFF" for pattern in PATTERNS}

    def _run_distillation_fallback(self, fallback_strategy, base_config, current_round):
        self.fallback_calls += 1
        config = _base_config()
        config["patterns"]["message_compressor"]["enabled"] = True
        if fallback_strategy == "voting":
            self._last_distillation_teacher_signal = {
                "strategy": "voting",
                "status": "majority",
                "probabilities": {
                    "client_selector": 0.0,
                    "message_compressor": 2 / 3,
                    "heterogeneous_data_handler": 0.0,
                },
                "confidences": {
                    "client_selector": 1.0,
                    "message_compressor": 2 / 3,
                    "heterogeneous_data_handler": 1.0,
                },
                "skip_training": False,
            }
        elif fallback_strategy == "role":
            self._last_distillation_teacher_signal = {
                "strategy": "role",
                "status": "specialist_merge",
                "probabilities": {
                    "client_selector": 0.0,
                    "message_compressor": 1.0,
                    "heterogeneous_data_handler": 0.0,
                },
                "confidences": {
                    "client_selector": 0.91,
                    "message_compressor": 0.72,
                    "heterogeneous_data_handler": 0.83,
                },
                "skip_training": False,
            }
        elif fallback_strategy == "debate" and self.debate_skip_training:
            config = _base_config()
            self._last_distillation_teacher_signal = {
                "strategy": "debate",
                "status": "no_unanimous_consensus",
                "probabilities": {},
                "confidences": {},
                "skip_training": True,
            }
        elif fallback_strategy == "debate":
            self._last_distillation_teacher_signal = {
                "strategy": "debate",
                "status": "unanimous",
                "consensus_turn": 2,
                "probabilities": {
                    "client_selector": 0.0,
                    "message_compressor": 1.0,
                    "heterogeneous_data_handler": 0.0,
                },
                "confidences": {
                    "client_selector": 0.8,
                    "message_compressor": 0.8,
                    "heterogeneous_data_handler": 0.8,
                },
                "skip_training": False,
            }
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


def test_debate_fallback_trains_on_final_applied_decision_only():
    harness = Harness()
    harness.default_config["distillation_fallback"] = "debate"

    harness._decide_distillation(_base_config(), 1)

    example = harness._distillation_surrogate.examples[0]
    assert example.teacher_votes["client_selector"] == (0,)
    assert example.teacher_votes["message_compressor"] == (1,)
    assert example.teacher_votes["heterogeneous_data_handler"] == (0,)
    assert harness.csv_rows[0]["teacher_votes_mc"] == "1"
    assert harness.csv_rows[0]["teacher_prob_mc_on"] == 1.0
    assert harness.csv_rows[0]["teacher_confidence_mc"] == 0.8
    assert harness.csv_rows[0]["teacher_signal_status"] == "unanimous"
    assert harness.csv_rows[0]["teacher_signal_consensus_turn"] == 2


def test_voting_fallback_uses_majority_share_as_teacher_confidence():
    harness = Harness()
    harness.default_config["distillation_fallback"] = "voting"

    harness._decide_distillation(_base_config(), 1)

    example = harness._distillation_surrogate.examples[0]
    assert example.teacher_confidences["message_compressor"] == 2 / 3
    assert example.teacher_probabilities["message_compressor"] == 2 / 3
    assert harness.csv_rows[0]["teacher_confidence_mc"] == 2 / 3
    assert harness.csv_rows[0]["teacher_signal_status"] == "majority"


def test_role_fallback_uses_specialist_reported_confidence():
    harness = Harness()
    harness.default_config["distillation_fallback"] = "role"

    harness._decide_distillation(_base_config(), 1)

    example = harness._distillation_surrogate.examples[0]
    assert example.teacher_confidences["client_selector"] == 0.91
    assert example.teacher_confidences["message_compressor"] == 0.72
    assert example.teacher_confidences["heterogeneous_data_handler"] == 0.83
    assert harness.csv_rows[0]["teacher_confidence_mc"] == 0.72
    assert harness.csv_rows[0]["teacher_signal_status"] == "specialist_merge"


@pytest.mark.parametrize("confidences", [(0.91, 0.72, 0.83), (0.0, 0.5, 1.0)])
def test_role_json_confidences_reach_student(monkeypatch, confidences):
    import agent_prompting
    from agent_policy_role import RoleAgentPolicyMixin

    reported = dict(zip(PATTERNS, confidences))

    def role_response(*_args, role, **_kwargs):
        decision = {pattern: "ON" if pattern == role else "OFF" for pattern in PATTERNS}
        decision.update(selection_value=3, confidence=reported[role], rationale="Evidence")
        return {"content": json.dumps(decision)}

    # Keep the real Role policy and JSON parser; replace only external services.
    monkeypatch.setitem(sys.modules, "adaptation", SimpleNamespace(
        PATTERNS=PATTERNS,
        _append_agent_log=None,
        _sa_aggregate_round=None,
        _sa_build_prompt=lambda *_args: "",
        _sa_call_ollama=None,
        _sa_call_with_retry=role_response,
        _sa_generate_with_retry=None,
        _sa_latest_round_csv=None,
        _sa_mode_from_policy=None,
        _sa_parse_output=agent_prompting._sa_parse_output,
    ))
    monkeypatch.setenv("AGENT_LOG_TO_FILE", "0")

    class RoleHarness(Harness, RoleAgentPolicyMixin):
        _run_distillation_fallback = DistillationAgentPolicyMixin._run_distillation_fallback

        def update_json(self, _config):
            pass

        def update_config(self, _config):
            pass

    harness = RoleHarness()
    harness.default_config["distillation_fallback"] = "role"
    harness.sa_model = "test-model"
    harness.sa_ollama_urls = []
    harness._decide_distillation(_base_config(), 1)

    example = harness._distillation_surrogate.examples[0]
    assert example.teacher_confidences == {
        pattern: max(1e-6, value) for pattern, value in reported.items()
    }
    assert [harness.csv_rows[0]["teacher_confidence_" + key] for key in ("cs", "mc", "hdh")] == list(confidences)


def test_debate_no_consensus_fallback_does_not_train():
    harness = Harness()
    harness.default_config["distillation_fallback"] = "debate"
    harness.debate_skip_training = True

    harness._decide_distillation(_base_config(), 1)

    assert harness._distillation_surrogate.training_example_count == 0
    assert harness.csv_rows[0]["training_example_added"] == "false"
    assert harness.csv_rows[0]["teacher_signal_skip_training"] == "true"
    assert harness.csv_rows[0]["teacher_signal_status"] == "no_unanimous_consensus"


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


@pytest.mark.parametrize(
    "max_turns,consensus_turn,expected_weight",
    [(5, 1, 1.0), (5, 2, 0.8), (5, 5, 0.2), (3, 2, 2 / 3), (5, None, None)],
)
def test_real_debate_consensus_weight_reaches_student_and_csv(
    monkeypatch, max_turns, consensus_turn, expected_weight
):
    import agent_prompting
    from agent_policy_debate import DebateAgentPolicyMixin

    calls = []

    def debate_response(*_args, role, agent_id, **_kwargs):
        turn = int(role.rsplit("_", 1)[1])
        calls.append((turn, agent_id))
        agrees = consensus_turn is not None and turn >= consensus_turn
        decision = {
            "client_selector": "OFF",
            "message_compressor": "ON" if agrees or agent_id != 3 else "OFF",
            "heterogeneous_data_handler": "OFF",
            "rationale": "Metric evidence",
        }
        return {"content": json.dumps(decision)}

    # Run the real debate, JSON parser, distillation policy and example storage.
    monkeypatch.setitem(sys.modules, "adaptation", SimpleNamespace(
        PATTERNS=PATTERNS,
        _append_agent_log=None,
        _sa_aggregate_round=None,
        _sa_build_prompt=lambda *_args: "",
        _sa_call_ollama=None,
        _sa_call_with_retry=debate_response,
        _sa_generate_with_retry=None,
        _sa_latest_round_csv=None,
        _sa_mode_from_policy=None,
        _sa_parse_output=agent_prompting._sa_parse_output,
    ))
    monkeypatch.setenv("AGENT_LOG_TO_FILE", "0")
    monkeypatch.setenv("DEBATE_TURNS", str(max_turns))

    class DebateHarness(Harness, DebateAgentPolicyMixin):
        _run_distillation_fallback = DistillationAgentPolicyMixin._run_distillation_fallback

        def update_json(self, _config):
            pass

        def update_config(self, _config):
            pass

    harness = DebateHarness()
    harness.default_config["distillation_fallback"] = "debate"
    harness.sa_model = "test-model"
    harness.sa_ollama_urls = []
    harness._decide_distillation(_base_config(), 1)

    assert len(calls) == 3 * (consensus_turn or max_turns)
    row = harness.csv_rows[0]
    if consensus_turn is None:
        assert harness._distillation_surrogate.training_example_count == 0
        assert row["teacher_signal_status"] == "no_unanimous_consensus"
        assert row["teacher_signal_skip_training"] == "true"
        assert row["training_example_added"] == "false"
        return

    example = harness._distillation_surrogate.examples[0]
    assert example.labels == {
        "client_selector": 0,
        "message_compressor": 1,
        "heterogeneous_data_handler": 0,
    }
    assert example.teacher_confidences == {
        pattern: expected_weight for pattern in PATTERNS
    }
    assert row["teacher_signal_status"] == "unanimous"
    assert row["teacher_signal_consensus_turn"] == consensus_turn
    assert row["training_example_added"] == "true"
    assert [row["teacher_confidence_" + key] for key in ("cs", "mc", "hdh")] == [
        expected_weight
    ] * 3
