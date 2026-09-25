"""THESIS-ONLY FILE: caching policy backed by authoritative within-run LLM labels.

C2 - KNN Expert-Driven MAD: independent per-pattern k=1 retrieval, no partial
hits (all three patterns are reused together or none is), confidence_round
aggregated by minimum across the three per-pattern confidences.
"""

from __future__ import annotations

import copy
import csv
import json
import os
import time
from typing import Dict, List, Tuple

from adaptation_settings import CACHING_DECISIONS_CSV_FILE
from surrogate_caching import CachingNearestNeighbor


class CachingAgentPolicyMixin:
    CSV_FIELDS = [
        "round", "decision_source", "fallback_reason", "fallback_strategy", "cache_updated",
        "confidence_round",
        "confidence_cs", "confidence_hdh", "confidence_mc",
        "distance_cs", "distance_hdh", "distance_mc",
        "nearest_round_cs", "nearest_round_hdh", "nearest_round_mc",
        "cache_size_before", "cache_size_after", "cold_start_rounds", "confidence_threshold",
        "state_valid", "missing_state_features",
        *(f"state_{name}" for name in CachingNearestNeighbor.FEATURE_NAMES),
        *(f"state_norm_{name}" for name in CachingNearestNeighbor.FEATURE_NAMES),
        "feature_weights_cs", "feature_weights_hdh", "feature_weights_mc",
        "decision_cs", "decision_mc", "decision_hdh", "decision_selection_value",
        "surrogate_reasoning_time_seconds", "fallback_llm_time_seconds", "total_decision_time_seconds",
    ]

    def _configured_caching_fallback(self) -> str:
        configured = str(self.default_config.get("caching_fallback", "voting")).lower().strip()
        if "role" in configured:
            return "role"
        if "debate" in configured:
            return "debate"
        return "voting"

    def _run_caching_fallback(
        self, fallback_strategy: str, base_config: Dict, current_round: int
    ) -> Tuple[Dict, List[str]]:
        if fallback_strategy == "role":
            return self._decide_role(base_config, current_round)
        if fallback_strategy == "debate":
            return self._decide_debate(base_config, current_round)
        return self._decide_voting(base_config, current_round)

    @staticmethod
    def _decision_from_config(config: Dict) -> Dict:
        patterns = config.get("patterns") or {}
        decision = {}
        for pattern in (
            "client_selector", "message_compressor", "heterogeneous_data_handler"
        ):
            decision[pattern] = "ON" if patterns.get(pattern, {}).get("enabled") else "OFF"
        if decision["client_selector"] == "ON":
            decision["selection_value"] = (
                patterns.get("client_selector", {}).get("params", {}).get("selection_value")
            )
        return decision

    def _apply_caching_decision(
        self, base_config: Dict, decision: Dict, logs: List[str]
    ) -> Tuple[Dict, Dict]:
        applied = {
            pattern: "ON" if str(decision.get(pattern, "OFF")).upper() == "ON" else "OFF"
            for pattern in (
                "client_selector", "message_compressor", "heterogeneous_data_handler"
            )
        }
        new_config = copy.deepcopy(base_config)
        patterns = new_config.setdefault("patterns", {})
        for pattern, state in applied.items():
            patterns.setdefault(pattern, {})["enabled"] = state == "ON"

        if applied["client_selector"] == "ON":
            selection_value = self._fix_selection_value(
                decision.get("selection_value"), base_config
            )
            if selection_value is None:
                applied["client_selector"] = "OFF"
                patterns["client_selector"]["enabled"] = False
                logs.append(
                    "[Caching Override] CS requested ON but no safe selection_value exists; CS forced OFF."
                )
            else:
                base_params = (
                    base_config.get("patterns", {})
                    .get("client_selector", {})
                    .get("params", {})
                )
                patterns["client_selector"]["params"] = {
                    "selection_strategy": base_params.get("selection_strategy", "Resource-Based"),
                    "selection_criteria": base_params.get("selection_criteria", "CPU"),
                    "selection_value": selection_value,
                }
                applied["selection_value"] = selection_value
        return new_config, applied

    def _append_caching_csv(self, row: Dict) -> None:
        path = os.path.abspath(CACHING_DECISIONS_CSV_FILE)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_header = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.CSV_FIELDS, extrasaction="raise")
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    @staticmethod
    def _fmt(value, spec: str) -> str:
        try:
            return format(float(value), spec)
        except (TypeError, ValueError):
            return "N/A"

    def _decide_caching(self, base_config: Dict, current_round: int) -> Tuple[Dict, List[str]]:
        surrogate = self._caching_surrogate
        fallback_strategy = self._configured_caching_fallback()
        logs: List[str] = [
            f"[ROUND {current_round}] C2 KNN Expert-Driven MAD caching policy executed "
            f"(fallback={fallback_strategy}, K={surrogate.cold_start_rounds}, "
            f"threshold={surrogate.confidence_threshold})"
        ]

        surrogate_started = time.perf_counter()
        current_agg = getattr(self, "_last_round_agg", {}) or {}
        previous_agg = getattr(self, "_previous_round_agg", {}) or {}
        current_pattern_state = self._read_previous_ap_state()
        state_vector, missing = surrogate.build_state_vector(
            current_agg,
            previous_agg,
            current_round,
            self.total_rounds,
            current_pattern_state,
        )
        cache_size_before = len(surrogate.cache)
        weights_used = {p: surrogate.weights[p].copy().tolist() for p in surrogate.PATTERNS}

        state_valid = state_vector is not None
        result = surrogate.query(state_vector) if state_valid else None
        # Normalized state for logging, computed strictly from the cache as it
        # was before this round (never including the current state). With an
        # empty cache the median/MAD features are undefined, so none is logged.
        normalized_vector = None
        if result is not None and result.query_normalized is not None:
            normalized_vector = result.query_normalized
        elif state_valid and cache_size_before > 0:
            normalized_vector = surrogate.normalize_state(state_vector)
        surrogate_reasoning_time = time.perf_counter() - surrogate_started

        is_hit = False
        if not state_valid:
            fallback_reason = "missing_state_feature"
        elif cache_size_before < surrogate.cold_start_rounds:
            fallback_reason = "cold_start"
        elif result.confidence_round < surrogate.confidence_threshold:
            fallback_reason = "low_confidence"
        else:
            fallback_reason = "NONE"
            is_hit = True

        # No partial hits: either all three patterns are reused together from
        # their respective nearest neighbor, or none is and the full
        # multi-agent fallback strategy decides the round.
        decision = None
        if is_hit:
            decision = {}
            for pattern in surrogate.PATTERNS:
                nearest_decision = result.per_pattern[pattern].nearest_entry.decision
                decision[pattern] = nearest_decision.get(pattern, "OFF")
            if decision.get("client_selector") == "ON":
                cs_decision = result.per_pattern["client_selector"].nearest_entry.decision
                decision["selection_value"] = cs_decision.get("selection_value")

        fallback_logs: List[str] = []
        fallback_llm_time = 0.0
        cache_updated = False
        if not is_hit:
            fallback_started = time.perf_counter()
            fallback_config, fallback_logs = self._run_caching_fallback(
                fallback_strategy, base_config, current_round
            )
            fallback_llm_time = time.perf_counter() - fallback_started
            decision = self._decision_from_config(fallback_config)

        new_config, applied_decision = self._apply_caching_decision(
            base_config, decision or {}, logs
        )
        if not is_hit and state_valid:
            surrogate.add_entry(state_vector, applied_decision, current_round)
            cache_updated = True
        total_decision_time = surrogate_reasoning_time + fallback_llm_time
        self.adaptation_time = total_decision_time
        cache_size_after = len(surrogate.cache)

        if state_valid:
            raw = dict(zip(surrogate.FEATURE_NAMES, state_vector))
            logs.append(
                "[State Vector] (12 features, Expert-Driven) VALID | "
                f"dF1={raw['f1_delta']:+.4f}, dTotalRoundTime={raw['total_round_time_delta']:+.2f}, "
                f"dJSD={raw['jsd_delta']:+.4f}, dCommTime={raw['comm_time_delta']:+.2f} | "
                f"F1={raw['f1']:.4f}, JSD={raw['jsd']:.4f}, "
                f"TotalRoundTime={raw['total_round_time']:.2f}, CommTime={raw['comm_time']:.2f} | "
                f"Progress={raw['round_progress']:.3f}, "
                f"CS={'ON' if raw['cs_active'] else 'OFF'}, "
                f"HDH={'ON' if raw['hdh_active'] else 'OFF'}, "
                f"MC={'ON' if raw['mc_active'] else 'OFF'}"
            )
            if result is not None and result.retrieval_possible:
                for pattern in surrogate.PATTERNS:
                    match = result.per_pattern[pattern]
                    logs.append(
                        f"[Retrieval:{pattern}] nearest_round={match.nearest_entry.round_number}, "
                        f"distance={match.distance:.4f}, confidence={match.confidence:.4f}"
                    )
                logs.append(
                    f"[Confidence Round] {result.confidence_round:.4f} "
                    f"(threshold: {surrogate.confidence_threshold})"
                )
        else:
            logs.append(
                f"[State Vector] (12 features, Expert-Driven) INVALID (missing={','.join(missing)})"
            )

        logs.extend(fallback_logs)
        logs.extend([
            f"[Cache Size] {cache_size_after} entries "
            f"(cold_start_rounds={surrogate.cold_start_rounds})",
            f"[Decision Source] {'CACHE' if is_hit else 'LLM_FALLBACK'}",
            f"[Fallback Reason] {fallback_reason}",
            f"[Cache Updated] {'YES' if cache_updated else 'NO'}",
            f"[Decision] CS={applied_decision['client_selector']}, "
            f"MC={applied_decision['message_compressor']}, "
            f"HDH={applied_decision['heterogeneous_data_handler']}",
            f"[Surrogate Reasoning Time] {surrogate_reasoning_time:.4f}s",
            f"[Fallback LLM Time] {fallback_llm_time:.2f}s",
            f"[Total Decision Time] {total_decision_time:.2f}s",
        ])

        def pattern_value(pattern_key: str, attr: str, default):
            if result is None or not result.retrieval_possible:
                return default
            return getattr(result.per_pattern[pattern_key], attr)

        def nearest_round_value(pattern_key: str):
            if result is None or not result.retrieval_possible:
                return ""
            entry = result.per_pattern[pattern_key].nearest_entry
            return entry.round_number if entry is not None else ""

        state_columns = {f"state_{name}": "" for name in surrogate.FEATURE_NAMES}
        state_norm_columns = {f"state_norm_{name}": "" for name in surrogate.FEATURE_NAMES}
        if state_valid:
            state_columns.update(
                {f"state_{name}": value for name, value in zip(surrogate.FEATURE_NAMES, state_vector)}
            )
        if normalized_vector is not None:
            state_norm_columns.update(
                {f"state_norm_{name}": value for name, value in zip(surrogate.FEATURE_NAMES, normalized_vector)}
            )

        confidence_round = (
            result.confidence_round if result is not None and result.retrieval_possible else 0.0
        )

        self._append_caching_csv({
            "round": current_round,
            "decision_source": "CACHE" if is_hit else "LLM_FALLBACK",
            "fallback_reason": fallback_reason,
            "fallback_strategy": fallback_strategy,
            "cache_updated": "YES" if cache_updated else "NO",
            "confidence_round": confidence_round,
            "confidence_cs": pattern_value("client_selector", "confidence", 0.0),
            "confidence_hdh": pattern_value("heterogeneous_data_handler", "confidence", 0.0),
            "confidence_mc": pattern_value("message_compressor", "confidence", 0.0),
            "distance_cs": pattern_value("client_selector", "distance", -1.0),
            "distance_hdh": pattern_value("heterogeneous_data_handler", "distance", -1.0),
            "distance_mc": pattern_value("message_compressor", "distance", -1.0),
            "nearest_round_cs": nearest_round_value("client_selector"),
            "nearest_round_hdh": nearest_round_value("heterogeneous_data_handler"),
            "nearest_round_mc": nearest_round_value("message_compressor"),
            "cache_size_before": cache_size_before,
            "cache_size_after": cache_size_after,
            "cold_start_rounds": surrogate.cold_start_rounds,
            "confidence_threshold": surrogate.confidence_threshold,
            "state_valid": "true" if state_valid else "false",
            "missing_state_features": ",".join(missing),
            **state_columns,
            **state_norm_columns,
            "feature_weights_cs": json.dumps(weights_used["client_selector"], separators=(",", ":")),
            "feature_weights_hdh": json.dumps(weights_used["heterogeneous_data_handler"], separators=(",", ":")),
            "feature_weights_mc": json.dumps(weights_used["message_compressor"], separators=(",", ":")),
            "decision_cs": applied_decision["client_selector"],
            "decision_mc": applied_decision["message_compressor"],
            "decision_hdh": applied_decision["heterogeneous_data_handler"],
            "decision_selection_value": applied_decision.get("selection_value", ""),
            "surrogate_reasoning_time_seconds": surrogate_reasoning_time,
            "fallback_llm_time_seconds": fallback_llm_time,
            "total_decision_time_seconds": total_decision_time,
        })
        return new_config, logs
