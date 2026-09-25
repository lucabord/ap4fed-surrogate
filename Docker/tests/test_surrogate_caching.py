"""THESIS-ONLY FILE: tests for the within-run C2 KNN Expert-Driven MAD surrogate."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptation_metrics import _sa_aggregate_round
from surrogate_caching import CachingNearestNeighbor


def _aggregate(value=1.0):
    return {
        "mean_f1": 0.8 + value / 100,
        "mean_comm_time": 2.0 + value,
        "mean_total_time_excl_agent": 20.0 + value,
        "mean_jsd": 0.3 + value / 100,
    }


def test_build_state_vector_has_exact_order_and_round_one_zero_deltas():
    surrogate = CachingNearestNeighbor()
    state, missing = surrogate.build_state_vector(
        _aggregate(), {}, 1, 10,
        {"client_selector": "ON", "message_compressor": "OFF", "heterogeneous_data_handler": "ON"},
    )

    assert missing == []
    assert len(state) == 12
    assert state[0:4] == [0.0] * 4  # Tier 1 deltas are zero at round 1
    f1, jsd, total_round_time, comm_time = state[4:8]
    assert math.isclose(f1, 0.81)
    assert math.isclose(jsd, 0.31)
    assert math.isclose(total_round_time, 21.0)
    assert math.isclose(comm_time, 3.0)
    assert state[8:] == [0.1, 1.0, 1.0, 0.0]  # round_progress, cs, hdh, mc


def test_missing_previous_value_invalidates_later_round():
    surrogate = CachingNearestNeighbor()
    previous = _aggregate()
    previous["mean_jsd"] = float("nan")

    flags = {"client_selector": "OFF", "message_compressor": "OFF", "heterogeneous_data_handler": "OFF"}
    state, missing = surrogate.build_state_vector(
        _aggregate(2), previous, 2, 10, flags
    )

    assert state is None
    assert missing == ["previous_jsd"]


def test_domain_weights_match_the_specified_table():
    surrogate = CachingNearestNeighbor()

    expected = {
        "client_selector": {
            "f1_delta": 0.316, "total_round_time_delta": 0.316, "jsd_delta": 0.0,
            "comm_time_delta": 0.0, "f1": 0.105, "jsd": 0.0, "total_round_time": 0.105,
            "comm_time": 0.0, "round_progress": 0.053, "cs_active": 0.105,
            "hdh_active": 0.0, "mc_active": 0.0,
        },
        "heterogeneous_data_handler": {
            "f1_delta": 0.316, "total_round_time_delta": 0.0, "jsd_delta": 0.316,
            "comm_time_delta": 0.0, "f1": 0.105, "jsd": 0.105, "total_round_time": 0.0,
            "comm_time": 0.0, "round_progress": 0.053, "cs_active": 0.0,
            "hdh_active": 0.105, "mc_active": 0.0,
        },
        "message_compressor": {
            "f1_delta": 0.0, "total_round_time_delta": 0.0, "jsd_delta": 0.0,
            "comm_time_delta": 0.545, "f1": 0.0, "jsd": 0.0, "total_round_time": 0.0,
            "comm_time": 0.182, "round_progress": 0.091, "cs_active": 0.0,
            "hdh_active": 0.0, "mc_active": 0.182,
        },
    }
    for pattern, expected_weights in expected.items():
        actual = dict(zip(surrogate.FEATURE_NAMES, surrogate.weights[pattern]))
        for feature, value in expected_weights.items():
            assert math.isclose(actual[feature], value, abs_tol=5e-4), (pattern, feature)
        assert math.isclose(float(np.sum(surrogate.weights[pattern])), 1.0, abs_tol=1e-9)


def test_weights_are_never_recomputed_from_cache_entries():
    surrogate = CachingNearestNeighbor(cold_start_rounds=1)
    before = {p: w.copy() for p, w in surrogate.weights.items()}
    state = [0.5] * 12
    surrogate.add_entry(state, {"client_selector": "OFF"}, 1)
    surrogate.add_entry([1.0] * 12, {"client_selector": "ON"}, 2)

    for pattern in surrogate.PATTERNS:
        assert np.array_equal(before[pattern], surrogate.weights[pattern])


def test_query_never_inserts_and_replays_per_pattern_nearest_neighbor():
    surrogate = CachingNearestNeighbor(cold_start_rounds=2, confidence_threshold=0.5)
    # state_a: message_compressor-relevant dims far from state_b; everything else close.
    state_a = [0.0, 0.0, 0.0, -0.9, 0.5, 0.5, 10.0, 1.0, 0.1, 0.0, 0.0, 0.0]
    state_b = [0.0, 0.0, 0.0, 0.9, 0.5, 0.5, 10.0, 50.0, 0.2, 0.0, 0.0, 0.0]
    decision_a = {"client_selector": "OFF", "heterogeneous_data_handler": "OFF", "message_compressor": "ON"}
    decision_b = {"client_selector": "OFF", "heterogeneous_data_handler": "OFF", "message_compressor": "OFF"}
    surrogate.add_entry(state_a, decision_a, 1)
    assert surrogate.query(state_a).retrieval_possible is False
    assert len(surrogate.cache) == 1  # query() never inserts

    surrogate.add_entry(state_b, decision_b, 2)
    assert len(surrogate.cache) == 2

    result = surrogate.query(state_b)
    assert result.retrieval_possible is True
    assert result.per_pattern["message_compressor"].nearest_entry.round_number == 2
    assert result.per_pattern["message_compressor"].distance == 0.0
    assert result.confidence_round == min(m.confidence for m in result.per_pattern.values())
    assert len(surrogate.cache) == 2  # still never inserts


def test_normalize_state_groups_are_applied_correctly():
    surrogate = CachingNearestNeighbor(cold_start_rounds=1)
    surrogate.add_entry([0.0, 10.0, 0.0, 5.0, 0.5, 0.5, 10.0, 5.0, 0.1, 0.0, 0.0, 0.0], {}, 1)
    surrogate.add_entry([0.0, 20.0, 0.0, 5.0, 0.5, 0.5, 20.0, 5.0, 0.2, 1.0, 0.0, 0.0], {}, 2)

    query = [1.0, 30.0, -1.0, 5.5, 0.9, 0.1, 30.0, 5.0, 0.3, 1.0, 1.0, 0.0]
    normalized = surrogate.normalize_state(query)
    values = dict(zip(surrogate.FEATURE_NAMES, normalized))

    assert math.isclose(values["f1"], 0.9)  # identity
    assert math.isclose(values["jsd"], 0.1)  # identity
    assert math.isclose(values["f1_delta"], 1.0)  # (1.0+1)/2
    assert math.isclose(values["jsd_delta"], 0.0)  # (-1.0+1)/2
    assert math.isclose(values["round_progress"], 0.3)  # untouched
    assert values["cs_active"] == 1.0 and values["hdh_active"] == 1.0  # untouched flags
    # comm_time_delta has zero variance/MAD across the 2 cached entries (both 5.0):
    # clipped to the MAX_ZSCORE bound instead of exploding.
    assert values["comm_time_delta"] == surrogate.MAX_ZSCORE


def test_degenerate_mad_is_clipped_not_exploded():
    surrogate = CachingNearestNeighbor(cold_start_rounds=1)
    constant_comm_time = 7.0
    for round_id in range(1, 4):
        surrogate.add_entry(
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 10.0, constant_comm_time, 0.1, 0.0, 0.0, 0.0],
            {}, round_id,
        )
    query = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 10.0, constant_comm_time + 0.001, 0.1, 0.0, 0.0, 0.0]
    normalized = surrogate.normalize_state(query)
    comm_time_index = surrogate.FEATURE_NAMES.index("comm_time")
    assert normalized[comm_time_index] == surrogate.MAX_ZSCORE


def test_round_aggregation_means_finite_jsd_and_excludes_agent_time():
    frame = pd.DataFrame({
        "Client ID": ["client-1", "client-2", "client-3"],
        "FL Round": [2, 2, 2],
        "Training Time": [10.0, 20.0, 30.0],
        "Communication Time": [1.0, 2.0, 3.0],
        "JSD": [0.2, float("nan"), 0.4],
        "Val F1": [float("nan"), float("nan"), 0.8],
        "Total Time of FL Round": [float("nan"), float("nan"), 55.0],
        "Agent Time (s)": [0.0, 0.0, 5.0],
    })

    aggregate = _sa_aggregate_round(frame)

    assert math.isclose(aggregate["mean_jsd"], 0.3)
    assert aggregate["mean_total_time"] == 55.0
    assert aggregate["mean_total_time_excl_agent"] == 50.0
    assert aggregate["training_time_stats"]["count"] == 3
