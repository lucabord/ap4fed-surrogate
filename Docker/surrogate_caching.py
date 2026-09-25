"""THESIS-ONLY FILE: within-run nearest-neighbor cache for authoritative LLM decisions.

C2 - KNN Expert-Driven MAD: a run-local, strictly online 1-NN surrogate over a
12-feature Expert-Driven state representation, hybrid normalization (fixed
range for bounded metrics, median/MAD for unbounded ones), and a fixed
per-pattern domain-prior weight vector (no data-driven weighting component).
No information ever crosses runs: the cache starts empty at the beginning of
every run, and all normalization statistics are computed exclusively from the
entries already in cache at query time.
"""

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


@dataclass(frozen=True)
class PatternMatch:
    """Result of a single per-pattern k=1 retrieval."""

    nearest_entry: Optional[CacheEntry]
    distance: float  # -1.0 when no retrieval was possible
    confidence: float  # 0.0 when no retrieval was possible


@dataclass(frozen=True)
class QueryResult:
    """Result of querying the cache for all three architectural patterns."""

    cache_size: int
    retrieval_possible: bool
    per_pattern: Dict[str, PatternMatch]
    confidence_round: float
    # Query state normalized with the pre-query cache statistics; None when no
    # retrieval was possible.
    query_normalized: Optional[List[float]] = None


# Sez. 3 - base tier weights for the per-pattern domain prior. Named
# constants (not buried unnamed inside the weight computation) so a future
# sensitivity analysis can sweep them without touching the retrieval logic.
TIER_PRIMARY_DRIVER = 3.0     # Tier A: the delta feature is the pattern's direct driver
TIER_DRIVER_LEVEL = 1.0       # Tier B: absolute level of the pattern's driver
TIER_OWN_FLAG = 1.0           # Tier C: the pattern's own ON/OFF flag
TIER_TEMPORAL_CONTEXT = 0.5   # Tier D: round_progress
TIER_UNRELATED = 0.0          # Tier E: no theoretical link to the pattern's rule


class CachingNearestNeighbor:
    """A run-local, strictly online 1-NN surrogate over an Expert-Driven state."""

    FEATURE_NAMES = [
        "f1_delta", "total_round_time_delta", "jsd_delta", "comm_time_delta",
        "f1", "jsd", "total_round_time", "comm_time",
        "round_progress", "cs_active", "hdh_active", "mc_active",
    ]

    PATTERNS = ("client_selector", "heterogeneous_data_handler", "message_compressor")

    # Sez. 2 - normalization groups.
    FIXED_RANGE_IDENTITY = {"f1", "jsd"}                    # already in [0,1]
    FIXED_RANGE_SIGNED = {"f1_delta", "jsd_delta"}          # theoretical [-1,1] -> [0,1]
    ROBUST_MAD = {
        "total_round_time", "comm_time",
        "total_round_time_delta", "comm_time_delta",
    }  # no known bound -> median/MAD over the current cache
    NO_NORMALIZATION = {"round_progress", "cs_active", "hdh_active", "mc_active"}

    MAX_ZSCORE = 10.0
    MAD_SCALE = 1.4826
    MAD_EPSILON = 1e-6

    # Sez. 3 - per-pattern feature tiers (Expert-Driven baseline rules).
    FEATURE_TIERS: Dict[str, Dict[str, float]] = {
        "client_selector": {
            "f1_delta": TIER_PRIMARY_DRIVER,
            "total_round_time_delta": TIER_PRIMARY_DRIVER,
            "jsd_delta": TIER_UNRELATED,
            "comm_time_delta": TIER_UNRELATED,
            "f1": TIER_DRIVER_LEVEL,
            "jsd": TIER_UNRELATED,
            "total_round_time": TIER_DRIVER_LEVEL,
            "comm_time": TIER_UNRELATED,
            "round_progress": TIER_TEMPORAL_CONTEXT,
            "cs_active": TIER_OWN_FLAG,
            "hdh_active": TIER_UNRELATED,
            "mc_active": TIER_UNRELATED,
        },
        "heterogeneous_data_handler": {
            "f1_delta": TIER_PRIMARY_DRIVER,
            "total_round_time_delta": TIER_UNRELATED,
            "jsd_delta": TIER_PRIMARY_DRIVER,
            "comm_time_delta": TIER_UNRELATED,
            "f1": TIER_DRIVER_LEVEL,
            "jsd": TIER_DRIVER_LEVEL,
            "total_round_time": TIER_UNRELATED,
            "comm_time": TIER_UNRELATED,
            "round_progress": TIER_TEMPORAL_CONTEXT,
            "cs_active": TIER_UNRELATED,
            "hdh_active": TIER_OWN_FLAG,
            "mc_active": TIER_UNRELATED,
        },
        "message_compressor": {
            "f1_delta": TIER_UNRELATED,
            "total_round_time_delta": TIER_UNRELATED,
            "jsd_delta": TIER_UNRELATED,
            "comm_time_delta": TIER_PRIMARY_DRIVER,
            "f1": TIER_UNRELATED,
            "jsd": TIER_UNRELATED,
            "total_round_time": TIER_UNRELATED,
            "comm_time": TIER_DRIVER_LEVEL,
            "round_progress": TIER_TEMPORAL_CONTEXT,
            "cs_active": TIER_UNRELATED,
            "hdh_active": TIER_UNRELATED,
            "mc_active": TIER_OWN_FLAG,
        },
    }

    def __init__(self, cold_start_rounds: int = 5, confidence_threshold: float = 0.667):
        if int(cold_start_rounds) < 1:
            raise ValueError("cold_start_rounds must be at least 1")
        if not 0.0 <= float(confidence_threshold) <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.cold_start_rounds = int(cold_start_rounds)
        self.confidence_threshold = float(confidence_threshold)
        self.cache: List[CacheEntry] = []
        # Fixed domain-prior weights, one vector per pattern, computed once
        # and never updated during the run (Sez. 3: no data-driven component).
        self.weights: Dict[str, np.ndarray] = self._build_domain_weights()

    def _build_domain_weights(self) -> Dict[str, np.ndarray]:
        weights: Dict[str, np.ndarray] = {}
        for pattern, tier_map in self.FEATURE_TIERS.items():
            raw = np.array([tier_map[name] for name in self.FEATURE_NAMES], dtype=float)
            total = float(raw.sum())
            weights[pattern] = raw / total if total > 0 else raw
        return weights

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

    def _cache_feature_values(self, feature_index: int) -> np.ndarray:
        return np.array([entry.state[feature_index] for entry in self.cache], dtype=float)

    def normalize_state(self, state_vector: List[float]) -> List[float]:
        """Normalize a state using only the entries already in cache (Sez. 2).

        Median/MAD statistics are recomputed from ``self.cache`` on every call,
        never including the query itself or any future observation, so this
        method is safe to call for both the query state and any cached entry
        at retrieval time without violating the online constraint.
        """
        values = self._validated_state(state_vector)
        normalized = np.empty_like(values)
        for i, name in enumerate(self.FEATURE_NAMES):
            x = values[i]
            if name in self.FIXED_RANGE_IDENTITY:
                normalized[i] = x
            elif name in self.FIXED_RANGE_SIGNED:
                normalized[i] = (x + 1.0) / 2.0
            elif name in self.ROBUST_MAD:
                cache_values = self._cache_feature_values(i)
                median = float(np.median(cache_values))
                mad = float(np.median(np.abs(cache_values - median)))
                z = (x - median) / (self.MAD_SCALE * mad + self.MAD_EPSILON)
                normalized[i] = float(np.clip(z, -self.MAX_ZSCORE, self.MAX_ZSCORE))
            else:
                normalized[i] = x  # NO_NORMALIZATION: round_progress, ON/OFF flags
        return normalized.tolist()

    def _weighted_distance(self, pattern: str, a: List[float], b: List[float]) -> float:
        left = np.asarray(a, dtype=float)
        right = np.asarray(b, dtype=float)
        w = self.weights[pattern]
        return float(np.sqrt(np.sum(w * np.square(left - right))))

    def query(self, state_vector: List[float]) -> QueryResult:
        """Independent k=1 retrieval per pattern (Sez. 4); no aggregation over
        more than one neighbor, no partial hits computed here - the caller
        decides hit/fallback from ``confidence_round`` against its threshold.
        """
        query_values = self._validated_state(state_vector)
        cache_size = len(self.cache)
        if cache_size < self.cold_start_rounds:
            empty = {
                pattern: PatternMatch(nearest_entry=None, distance=-1.0, confidence=0.0)
                for pattern in self.PATTERNS
            }
            return QueryResult(
                cache_size=cache_size, retrieval_possible=False,
                per_pattern=empty, confidence_round=0.0,
            )

        query_normalized = self.normalize_state(query_values.tolist())
        cached_normalized = [self.normalize_state(entry.state) for entry in self.cache]

        per_pattern: Dict[str, PatternMatch] = {}
        for pattern in self.PATTERNS:
            nearest: Optional[CacheEntry] = None
            nearest_distance = math.inf
            for entry, entry_normalized in zip(self.cache, cached_normalized):
                distance = self._weighted_distance(pattern, query_normalized, entry_normalized)
                if distance < nearest_distance:
                    nearest = entry
                    nearest_distance = distance
            if nearest is None or not math.isfinite(nearest_distance):
                per_pattern[pattern] = PatternMatch(None, -1.0, 0.0)
            else:
                confidence = 1.0 / (1.0 + nearest_distance)
                per_pattern[pattern] = PatternMatch(nearest, nearest_distance, confidence)

        confidence_round = min(match.confidence for match in per_pattern.values())
        return QueryResult(
            cache_size=cache_size, retrieval_possible=True,
            per_pattern=per_pattern, confidence_round=confidence_round,
            query_normalized=query_normalized,
        )

    def build_state_vector(
        self,
        current_agg,
        previous_agg,
        current_round,
        total_rounds,
        current_pattern_state,
    ):
        """Return a valid 12-feature Expert-Driven state, or the exact missing feature names."""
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

        f1 = required("f1", current_agg.get("mean_f1"))
        jsd = required("jsd", current_agg.get("mean_jsd"))
        # Excludes the agent's own reasoning time: including it would make the
        # caching layer's state depend on its own past hit/fallback behavior
        # (circular leakage), not on a property of the FL system itself.
        total_round_time = required(
            "total_round_time", current_agg.get("mean_total_time_excl_agent")
        )
        comm_time = required("comm_time", current_agg.get("mean_comm_time"))

        if int(current_round) == 1:
            f1_delta = total_round_time_delta = jsd_delta = comm_time_delta = 0.0
        else:
            previous_agg = previous_agg or {}
            prev_f1 = required("previous_f1", previous_agg.get("mean_f1"))
            prev_jsd = required("previous_jsd", previous_agg.get("mean_jsd"))
            prev_total_round_time = required(
                "previous_total_round_time", previous_agg.get("mean_total_time_excl_agent")
            )
            prev_comm_time = required("previous_comm_time", previous_agg.get("mean_comm_time"))
            f1_delta = (
                f1 - prev_f1 if f1 is not None and prev_f1 is not None else None
            )
            total_round_time_delta = (
                total_round_time - prev_total_round_time
                if total_round_time is not None and prev_total_round_time is not None
                else None
            )
            jsd_delta = (
                jsd - prev_jsd if jsd is not None and prev_jsd is not None else None
            )
            comm_time_delta = (
                comm_time - prev_comm_time
                if comm_time is not None and prev_comm_time is not None
                else None
            )

        progress_value = current_round / total_rounds if total_rounds else None
        round_progress = required("round_progress", progress_value)
        cs_on = 1.0 if str(current_pattern_state.get("client_selector", "OFF")).upper() == "ON" else 0.0
        hdh_on = 1.0 if str(current_pattern_state.get("heterogeneous_data_handler", "OFF")).upper() == "ON" else 0.0
        mc_on = 1.0 if str(current_pattern_state.get("message_compressor", "OFF")).upper() == "ON" else 0.0

        if missing:
            return None, sorted(set(missing))
        return [
            f1_delta, total_round_time_delta, jsd_delta, comm_time_delta,
            f1, jsd, total_round_time, comm_time,
            round_progress, cs_on, hdh_on, mc_on,
        ], []
