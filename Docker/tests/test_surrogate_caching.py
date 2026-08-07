"""THESIS-ONLY FILE: tests for the within-run adaptive nearest-neighbor surrogate."""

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
        "mean_training_time": 10.0 + value,
        "mean_comm_time": 2.0 + value,
        "mean_total_time_excl_agent": 20.0 + value,
        "mean_jsd": 0.3 + value / 100,
        "training_time_stats": {"count": 5, "mean": 10.0 + value, "min": 8.0, "max": 14.0},
        "comm_time_stats": {"count": 5, "mean": 2.0 + value, "min": 1.0, "max": 4.0},
    }


def test_build_state_vector_has_exact_order_and_round_one_zero_deltas():
    surrogate = CachingNearestNeighbor()
    state, missing = surrogate.build_state_vector(
        _aggregate(), {}, 1, 10,
        {"client_selector": "ON", "message_compressor": "OFF", "heterogeneous_data_handler": "ON"},
    )

    assert missing == []
    assert len(state) == 19
    assert state[9:14] == [0.0] * 5
    assert state[14:] == [0.1, 1.0, 0.0, 1.0, 5.0]


def test_missing_previous_value_invalidates_later_round():
    surrogate = CachingNearestNeighbor()
    previous = _aggregate()
    previous["mean_jsd"] = float("nan")

    state, missing = surrogate.build_state_vector(
        _aggregate(2), previous, 2, 10, {}
    )

    assert state is None
    assert missing == ["previous_mean_jsd"]


def test_query_replays_nearest_authoritative_decision_without_inserting():
    surrogate = CachingNearestNeighbor(cold_start_rounds=2, confidence_threshold=0.5)
    state_a = list(np.linspace(1.0, 19.0, 19))
    state_b = list(np.linspace(2.0, 20.0, 19))
    decision_a = {"client_selector": "OFF", "message_compressor": "ON", "heterogeneous_data_handler": "OFF"}
    decision_b = {"client_selector": "ON", "selection_value": 3, "message_compressor": "OFF", "heterogeneous_data_handler": "ON"}
    surrogate.add_entry(state_a, decision_a, 1)
    assert surrogate.query(state_a) == (None, 0.0, False, -1.0, None)
    surrogate.add_entry(state_b, decision_b, 2)

    decision, confidence, used_cache, distance, nearest_round = surrogate.query(state_b)

    assert decision == decision_b
    assert confidence == 1.0
    assert used_cache is True
    assert distance == 0.0
    assert nearest_round == 2
    assert len(surrogate.cache) == 2


def test_identical_cache_states_keep_uniform_nonzero_weights():
    surrogate = CachingNearestNeighbor(cold_start_rounds=2)
    state = [1.0] * 19
    surrogate.add_entry(state, {"client_selector": "OFF"}, 1)
    surrogate.add_entry(state, {"client_selector": "OFF"}, 2)

    assert all(weight > 0.0 and math.isfinite(weight) for weight in surrogate.weights)
    assert np.allclose(surrogate.weights, np.full(19, 1.0 / 19))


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
