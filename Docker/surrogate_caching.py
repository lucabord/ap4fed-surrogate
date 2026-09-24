"""THESIS-ONLY FILE: within-run nearest-neighbor cache for authoritative LLM decisions."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class CacheEntry:
    state: List[float]
    decision: Dict
    round_number: int


class CachingNearestNeighbor:
    """A run-local 1-NN surrogate with regularized adaptive weights."""

    FEATURE_NAMES = [
        "mean_f1", "mean_training_time", "training_time_min", "training_time_max",
        "mean_comm_time", "comm_time_min", "comm_time_max",
        "mean_total_time_excl_agent", "mean_jsd",
        "f1_delta", "training_time_delta", "comm_time_delta", "total_time_delta", "jsd_delta",
        "round_progress", "cs_active", "mc_active", "hdh_active",
        "n_participating_clients",
    ]

    MAX_ZSCORE = 10.0

    def __init__(self, cold_start_rounds: int = 5, confidence_threshold: float = 0.5):
        if int(cold_start_rounds) < 1:
            raise ValueError("cold_start_rounds must be at least 1")
        if not 0.0 <= float(confidence_threshold) <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.cold_start_rounds = int(cold_start_rounds)
        self.confidence_threshold = float(confidence_threshold)
        self.cache: List[CacheEntry] = []
        self.weights = np.full(len(self.FEATURE_NAMES), 1.0 / len(self.FEATURE_NAMES), dtype=float)
        self.running_mean = np.zeros(len(self.FEATURE_NAMES), dtype=float)
        self.running_std = np.ones(len(self.FEATURE_NAMES), dtype=float)

    def _validated_state(self, state_vector: List[float]) -> np.ndarray:
        values = np.asarray(state_vector, dtype=float)
        if values.shape != (len(self.FEATURE_NAMES),):
            raise ValueError(f"state vector must contain exactly {len(self.FEATURE_NAMES)} features")
        if not np.all(np.isfinite(values)):
            raise ValueError("state vector contains a non-finite value")
        return values

    def add_entry(self, state_vector: List[float], final_decision: Dict, round_number: int) -> None:
        values = self._validated_state(state_vector)
        self.cache.append(
            CacheEntry(values.tolist(), copy.deepcopy(final_decision), int(round_number))
        )
        self._update_normalization()
        self._compute_weights()

    def query(
        self, state_vector: List[float]
    ) -> Tuple[Optional[Dict], float, bool, float, Optional[int]]:
        query = self._validated_state(state_vector)
        if len(self.cache) < self.cold_start_rounds:
            return None, 0.0, False, -1.0, None

        query_normalized = self._normalize(query.tolist())
        nearest = None
        nearest_distance = math.inf
        for entry in self.cache:
            cached_normalized = self._normalize(entry.state)
            distance = self._weighted_distance(query_normalized, cached_normalized)
            if distance < nearest_distance:
                nearest = entry
                nearest_distance = distance

        if nearest is None or not math.isfinite(nearest_distance):
            return None, 0.0, False, -1.0, None
        confidence = 1.0 / (1.0 + nearest_distance)
        if confidence < self.confidence_threshold:
            return None, confidence, False, nearest_distance, nearest.round_number
        return (
            copy.deepcopy(nearest.decision),
            confidence,
            True,
            nearest_distance,
            nearest.round_number,
        )

    def _compute_weights(self) -> None:
        n_features = len(self.FEATURE_NAMES)
        uniform = np.full(n_features, 1.0 / n_features, dtype=float)
        if len(self.cache) < 2:
            self.weights = uniform
            return

        values = np.asarray([entry.state for entry in self.cache], dtype=float)
        std = np.std(values, axis=0)
        mean_abs = np.mean(np.abs(values), axis=0)
        raw = np.clip(std / (mean_abs + 1e-8), 0.0, 10.0)
        if not np.all(np.isfinite(raw)) or np.sum(raw) <= 1e-8:
            self.weights = uniform
            return

        adaptive = raw / np.sum(raw)
        alpha = 0.5
        self.weights = alpha * adaptive + (1.0 - alpha) * uniform

    def _update_normalization(self) -> None:
        if not self.cache:
            self.running_mean = np.zeros(len(self.FEATURE_NAMES), dtype=float)
            self.running_std = np.ones(len(self.FEATURE_NAMES), dtype=float)
            return
        values = np.asarray([entry.state for entry in self.cache], dtype=float)
        self.running_mean = np.mean(values, axis=0)
        self.running_std = np.std(values, axis=0)

    def _normalize(self, state_vector: List[float]) -> List[float]:
        values = self._validated_state(state_vector)
        z = (values - self.running_mean) / (self.running_std + 1e-8)
        return np.clip(z, -self.MAX_ZSCORE, self.MAX_ZSCORE).tolist()

    def _weighted_distance(self, a: List[float], b: List[float]) -> float:
        left = self._validated_state(a)
        right = self._validated_state(b)
        return float(np.sqrt(np.sum(self.weights * np.square(left - right))))

    def build_state_vector(
        self,
        current_agg,
        previous_agg,
        current_round,
        total_rounds,
        current_pattern_state,
    ):
        """Return a valid 19-feature state, or the exact missing feature names."""
        missing = []

        def required(name, val):
            try:
                number = float(val)
                if not np.isfinite(number):
                    raise ValueError
                return number
            except (TypeError, ValueError, OverflowError):
                missing.append(name)
                return None

        current_agg = current_agg or {}
        current_pattern_state = current_pattern_state or {}
        tr_stats = current_agg.get("training_time_stats") or {}
        cm_stats = current_agg.get("comm_time_stats") or {}

        mean_f1 = required("mean_f1", current_agg.get("mean_f1"))
        mean_tr = required("mean_training_time", current_agg.get("mean_training_time"))
        tr_min = required("training_time_min", tr_stats.get("min"))
        tr_max = required("training_time_max", tr_stats.get("max"))
        mean_comm = required("mean_comm_time", current_agg.get("mean_comm_time"))
        cm_min = required("comm_time_min", cm_stats.get("min"))
        cm_max = required("comm_time_max", cm_stats.get("max"))
        mean_tt = required(
            "mean_total_time_excl_agent", current_agg.get("mean_total_time_excl_agent")
        )
        mean_jsd = required("mean_jsd", current_agg.get("mean_jsd"))
        n_clients = required("n_participating_clients", tr_stats.get("count"))

        if int(current_round) == 1:
            deltas = [0.0] * 5
        else:
            previous_agg = previous_agg or {}
            prev_values = [
                required("previous_mean_f1", previous_agg.get("mean_f1")),
                required("previous_mean_training_time", previous_agg.get("mean_training_time")),
                required("previous_mean_comm_time", previous_agg.get("mean_comm_time")),
                required(
                    "previous_mean_total_time_excl_agent",
                    previous_agg.get("mean_total_time_excl_agent"),
                ),
                required("previous_mean_jsd", previous_agg.get("mean_jsd")),
            ]
            deltas = [
                mean_f1 - prev_values[0] if mean_f1 is not None and prev_values[0] is not None else None,
                mean_tr - prev_values[1] if mean_tr is not None and prev_values[1] is not None else None,
                mean_comm - prev_values[2] if mean_comm is not None and prev_values[2] is not None else None,
                mean_tt - prev_values[3] if mean_tt is not None and prev_values[3] is not None else None,
                mean_jsd - prev_values[4] if mean_jsd is not None and prev_values[4] is not None else None,
            ]

        progress_value = current_round / total_rounds if total_rounds else None
        round_progress = required("round_progress", progress_value)
        cs_on = 1.0 if str(current_pattern_state.get("client_selector", "OFF")).upper() == "ON" else 0.0
        mc_on = 1.0 if str(current_pattern_state.get("message_compressor", "OFF")).upper() == "ON" else 0.0
        hdh_on = 1.0 if str(current_pattern_state.get("heterogeneous_data_handler", "OFF")).upper() == "ON" else 0.0

        if missing:
            return None, sorted(set(missing))
        return [
            mean_f1, mean_tr, tr_min, tr_max, mean_comm, cm_min, cm_max, mean_tt, mean_jsd,
            *deltas, round_progress, cs_on, mc_on, hdh_on, n_clients,
        ], []
