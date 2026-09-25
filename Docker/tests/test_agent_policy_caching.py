"""THESIS-ONLY FILE: regression tests for cache insertion and fallback routing."""

import copy
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent_policy_caching
from agent_policy_caching import CachingAgentPolicyMixin
from surrogate_caching import CachingNearestNeighbor


def _aggregate():
    return {
        "mean_f1": 0.8,
        "mean_comm_time": 2.0,
        "mean_total_time_excl_agent": 20.0,
        "mean_jsd": 0.3,
    }


def _base_config():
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
            {"cpu": 5}, {"cpu": 5}, {"cpu": 5}, {"cpu": 3}, {"cpu": 3}
        ],
    }


class FakeCachingPolicy(CachingAgentPolicyMixin):
    def __init__(self, fallback="voting", aggregate=None):
        self.default_config = {"caching_fallback": fallback}
        self.total_rounds = 10
        self._caching_surrogate = CachingNearestNeighbor(1, 0.5)
        self._last_round_agg = aggregate if aggregate is not None else _aggregate()
        self._previous_round_agg = {}
        self.fallback_calls = []

    def _read_previous_ap_state(self):
        return {
            "client_selector": "OFF",
            "message_compressor": "OFF",
            "heterogeneous_data_handler": "OFF",
        }

    def _fallback(self, strategy, config):
        self.fallback_calls.append(strategy)
        result = copy.deepcopy(config)
        result["patterns"]["message_compressor"]["enabled"] = True
        return result, [f"{strategy} telemetry"]

    def _decide_voting(self, config, _round):
        return self._fallback("voting", config)

    def _decide_role(self, config, _round):
        return self._fallback("role", config)

    def _decide_debate(self, config, _round):
        return self._fallback("debate", config)

    def _fix_selection_value(self, value, _config):
        return 3 if value is not None else None


def test_cache_hit_does_not_reinsert_or_call_fallback(tmp_path, monkeypatch):
    output = tmp_path / "FLwithAP_caching_decisions.csv"
    monkeypatch.setattr(agent_policy_caching, "CACHING_DECISIONS_CSV_FILE", str(output))
    policy = FakeCachingPolicy()

    first, _ = policy._decide_caching(_base_config(), 1)
    second, _ = policy._decide_caching(_base_config(), 1)

    assert first["patterns"]["message_compressor"]["enabled"] is True
    assert second["patterns"]["message_compressor"]["enabled"] is True
    assert policy.fallback_calls == ["voting"]
    assert len(policy._caching_surrogate.cache) == 1
    rows = list(csv.DictReader(output.open(newline="", encoding="utf-8")))
    assert [row["decision_source"] for row in rows] == ["LLM_FALLBACK", "CACHE"]
    assert [row["cache_updated"] for row in rows] == ["YES", "NO"]


def test_invalid_state_falls_back_without_cache_insertion(tmp_path, monkeypatch):
    output = tmp_path / "FLwithAP_caching_decisions.csv"
    monkeypatch.setattr(agent_policy_caching, "CACHING_DECISIONS_CSV_FILE", str(output))
    invalid = _aggregate()
    invalid["mean_f1"] = float("nan")
    policy = FakeCachingPolicy(aggregate=invalid)

    policy._decide_caching(_base_config(), 1)

    assert policy.fallback_calls == ["voting"]
    assert policy._caching_surrogate.cache == []
    row = next(csv.DictReader(output.open(newline="", encoding="utf-8")))
    assert row["fallback_reason"] == "missing_state_feature"
    assert row["cache_updated"] == "NO"
    assert "f1" in row["missing_state_features"]


def test_configured_fallback_strategies_are_reused(tmp_path, monkeypatch):
    for strategy in ("voting", "role", "debate"):
        output = tmp_path / f"{strategy}.csv"
        monkeypatch.setattr(agent_policy_caching, "CACHING_DECISIONS_CSV_FILE", str(output))
        policy = FakeCachingPolicy(fallback=strategy)

        policy._decide_caching(_base_config(), 1)

        assert policy.fallback_calls == [strategy]


def test_logged_normalized_state_excludes_current_round(tmp_path, monkeypatch):
    output = tmp_path / "FLwithAP_caching_decisions.csv"
    monkeypatch.setattr(agent_policy_caching, "CACHING_DECISIONS_CSV_FILE", str(output))
    policy = FakeCachingPolicy()
    policy._caching_surrogate = CachingNearestNeighbor(5, 0.5)

    policy._decide_caching(_base_config(), 1)
    policy._last_round_agg = dict(_aggregate(), mean_comm_time=4.0)
    policy._previous_round_agg = _aggregate()
    policy._decide_caching(_base_config(), 2)

    rows = list(csv.DictReader(output.open(newline="", encoding="utf-8")))
    # Round 1: empty pre-query cache -> no normalized state is logged.
    assert rows[0]["state_norm_comm_time"] == ""
    # Round 2: cache holds only round 1 (comm_time=2.0, MAD=0), so the current
    # comm_time=4.0 must be clipped to +10; including round 2 itself would not.
    assert float(rows[1]["state_norm_comm_time"]) == 10.0
