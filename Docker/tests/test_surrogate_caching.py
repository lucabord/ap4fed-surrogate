"""THESIS-ONLY FILE: regression tests for the shared C1 state vector contract."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from surrogate_caching import CachingNearestNeighbor


def test_state_vector_keeps_the_original_19_feature_order():
    builder = CachingNearestNeighbor(1, 0.0)
    aggregate = {
        "mean_f1": 0.8,
        "mean_training_time": 10.0,
        "mean_comm_time": 2.0,
        "mean_total_time_excl_agent": 15.0,
        "mean_jsd": 0.2,
        "training_time_stats": {"count": 5, "min": 8.0, "max": 12.0},
        "comm_time_stats": {"count": 5, "min": 1.0, "max": 3.0},
    }

    state, missing = builder.build_state_vector(
        aggregate, {}, 1, 10,
        {
            "client_selector": "OFF",
            "message_compressor": "ON",
            "heterogeneous_data_handler": "OFF",
        },
    )

    assert missing == []
    assert len(state) == 19
    values = dict(zip(builder.FEATURE_NAMES, state))
    assert values["round_progress"] == 0.1
    assert values["mc_active"] == 1.0
    assert values["n_participating_clients"] == 5.0
