"""THESIS-ONLY FILE: caching policy backed by authoritative within-run LLM labels."""

from __future__ import annotations

import copy
import csv
import json
import os
import time
from typing import Dict, List, Tuple

from adaptation_settings import CACHING_DECISIONS_CSV_FILE


class CachingAgentPolicyMixin:
    CSV_FIELDS = [
        "round", "decision_source", "fallback_reason", "fallback_strategy", "cache_updated",
        "confidence", "distance_to_nearest", "nearest_round",
        "cache_size_before", "cache_size_after", "cold_start_rounds", "confidence_threshold",
        "state_valid", "missing_state_features",
        "state_mean_f1", "state_mean_training_time", "state_training_time_min", "state_training_time_max",
        "state_mean_comm_time", "state_comm_time_min", "state_comm_time_max",
        "state_mean_total_time_excl_agent", "state_mean_jsd",
        "state_f1_delta", "state_training_time_delta", "state_comm_time_delta",
        "state_total_time_delta", "state_jsd_delta",
        "state_round_progress", "state_cs_active", "state_mc_active", "state_hdh_active",
        "state_n_participating_clients",
        "feature_weights",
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
            f"[ROUND {current_round}] Caching policy executed "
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
        weights_used = surrogate.weights.copy().tolist()
        decision = None
        confidence = 0.0
        used_cache = False
        distance = -1.0
        nearest_round = None
        if state_vector is not None:
            decision, confidence, used_cache, distance, nearest_round = surrogate.query(state_vector)
        surrogate_reasoning_time = time.perf_counter() - surrogate_started

        state_valid = state_vector is not None
        if not state_valid:
            fallback_reason = "missing_state_feature"
        elif used_cache:
            fallback_reason = "NONE"
        elif cache_size_before < surrogate.cold_start_rounds:
            fallback_reason = "cold_start"
        else:
            fallback_reason = "low_confidence"

        fallback_logs: List[str] = []
        fallback_llm_time = 0.0
        cache_updated = False
        if not used_cache:
            fallback_started = time.perf_counter()
            fallback_config, fallback_logs = self._run_caching_fallback(
                fallback_strategy, base_config, current_round
            )
            fallback_llm_time = time.perf_counter() - fallback_started
            decision = self._decision_from_config(fallback_config)

        new_config, applied_decision = self._apply_caching_decision(
            base_config, decision or {}, logs
        )
        if not used_cache and state_valid:
            surrogate.add_entry(state_vector, applied_decision, current_round)
            cache_updated = True
        total_decision_time = surrogate_reasoning_time + fallback_llm_time
        self.adaptation_time = total_decision_time
        cache_size_after = len(surrogate.cache)

        if state_valid:
            values = dict(zip(surrogate.FEATURE_NAMES, state_vector))
            logs.extend([
                "[State Vector] (19 features) VALID",
                "  Current: "
                f"F1={values['mean_f1']:.4f}, TrainTime={values['mean_training_time']:.2f} "
                f"[min={values['training_time_min']:.2f}, max={values['training_time_max']:.2f}], "
                f"CommTime={values['mean_comm_time']:.2f} "
                f"[min={values['comm_time_min']:.2f}, max={values['comm_time_max']:.2f}], "
                f"FLTimeExclAgent={values['mean_total_time_excl_agent']:.2f}, "
                f"MeanJSD={values['mean_jsd']:.4f}",
                "  Deltas: "
                f"dF1={values['f1_delta']:+.4f}, dTrain={values['training_time_delta']:+.2f}, "
                f"dComm={values['comm_time_delta']:+.2f}, "
                f"dFLTime={values['total_time_delta']:+.2f}, dJSD={values['jsd_delta']:+.4f}",
                "  Context: "
                f"Progress={values['round_progress']:.3f}, "
                f"CS={'ON' if values['cs_active'] else 'OFF'}, "
                f"MC={'ON' if values['mc_active'] else 'OFF'}, "
                f"HDH={'ON' if values['hdh_active'] else 'OFF'}, "
                f"ParticipatingClients={int(values['n_participating_clients'])}",
            ])
        else:
            logs.append(
                f"[State Vector] (19 features) INVALID (missing={','.join(missing)})"
            )

        logs.extend(fallback_logs)
        logs.extend([
            f"[Cache Size] {cache_size_after} entries "
            f"(cold_start_rounds={surrogate.cold_start_rounds})",
            f"[Decision Source] {'CACHE' if used_cache else 'LLM_FALLBACK'}",
            f"[Fallback Reason] {fallback_reason}",
            f"[Cache Updated] {'YES' if cache_updated else 'NO'}",
            f"[Confidence] {confidence:.4f} (threshold: {surrogate.confidence_threshold})",
            (
                f"[Nearest Neighbor] Round {nearest_round}, distance={distance:.4f}"
                if nearest_round is not None and distance >= 0.0
                else "[Nearest Neighbor] N/A"
            ),
            "[Feature Weights] [" + ", ".join(f"{weight:.4f}" for weight in weights_used) + "]",
            f"[Decision] CS={applied_decision['client_selector']}, "
            f"MC={applied_decision['message_compressor']}, "
            f"HDH={applied_decision['heterogeneous_data_handler']}",
            f"[Surrogate Reasoning Time] {surrogate_reasoning_time:.4f}s",
            f"[Fallback LLM Time] {fallback_llm_time:.2f}s",
            f"[Total Decision Time] {total_decision_time:.2f}s",
        ])

        state_columns = {f"state_{name}": "" for name in surrogate.FEATURE_NAMES}
        if state_valid:
            state_columns.update(
                {f"state_{name}": value for name, value in zip(surrogate.FEATURE_NAMES, state_vector)}
            )
        self._append_caching_csv({
            "round": current_round,
            "decision_source": "CACHE" if used_cache else "LLM_FALLBACK",
            "fallback_reason": fallback_reason,
            "fallback_strategy": fallback_strategy,
            "cache_updated": "YES" if cache_updated else "NO",
            "confidence": confidence,
            "distance_to_nearest": distance,
            "nearest_round": nearest_round if nearest_round is not None else "",
            "cache_size_before": cache_size_before,
            "cache_size_after": cache_size_after,
            "cold_start_rounds": surrogate.cold_start_rounds,
            "confidence_threshold": surrogate.confidence_threshold,
            "state_valid": "true" if state_valid else "false",
            "missing_state_features": ",".join(missing),
            **state_columns,
            "feature_weights": json.dumps(weights_used, separators=(",", ":")),
            "decision_cs": applied_decision["client_selector"],
            "decision_mc": applied_decision["message_compressor"],
            "decision_hdh": applied_decision["heterogeneous_data_handler"],
            "decision_selection_value": applied_decision.get("selection_value", ""),
            "surrogate_reasoning_time_seconds": surrogate_reasoning_time,
            "fallback_llm_time_seconds": fallback_llm_time,
            "total_decision_time_seconds": total_decision_time,
        })
        return new_config, logs
