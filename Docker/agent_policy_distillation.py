"""THESIS-ONLY FILE: progressive handoff to run-local logistic models."""

from __future__ import annotations

import copy
import csv
import os
import time
from typing import Dict, List, Optional, Tuple

from adaptation_settings import DISTILLATION_DECISIONS_CSV_FILE
from surrogate_caching import CachingNearestNeighbor
from surrogate_distillation import PATTERNS


STATE_FEATURE_NAMES = CachingNearestNeighbor.FEATURE_NAMES + ["number_of_lowspec_clients"]


class DistillationAgentPolicyMixin:
    CSV_FIELDS = [
        "round", "decision_source", "fallback_reason", "fallback_strategy",
        "teacher_phase", "state_valid", "missing_state_features",
        "training_examples_before", "training_examples_after", "models_ready",
        "not_ready_patterns", "fixed_patterns", "learned_patterns", "uncertain_patterns",
        "distillation_teacher_rounds",
        "uncertainty_low", "uncertainty_high", "regularization_c",
        "min_votes_per_class", "retrain_policy",
        "feature_mode", "decision_cs", "decision_mc", "decision_hdh",
        "decision_selection_value", "prob_cs_on", "prob_mc_on", "prob_hdh_on",
        "confidence_cs", "confidence_mc", "confidence_hdh", "selected_features_cs",
        "selected_features_mc", "selected_features_hdh",
        "teacher_votes_cs", "teacher_votes_mc", "teacher_votes_hdh",
        "teacher_prob_cs_on", "teacher_prob_mc_on", "teacher_prob_hdh_on",
        "teacher_confidence_cs", "teacher_confidence_mc", "teacher_confidence_hdh",
        "teacher_signal_status", "teacher_signal_skip_training",
        "teacher_signal_consensus_turn", "training_example_added",
        *[f"state_{name}" for name in STATE_FEATURE_NAMES],
        "surrogate_reasoning_time_seconds", "fallback_llm_time_seconds",
        "total_decision_time_seconds",
    ]

    def _configured_distillation_fallback(self) -> str:
        configured = str(self.default_config.get("distillation_fallback", "voting")).lower().strip()
        return configured if configured in {"voting", "role", "debate"} else "voting"

    def _run_distillation_fallback(
        self, fallback_strategy: str, base_config: Dict, current_round: int
    ) -> Tuple[Dict, List[str]]:
        self._last_distillation_teacher_signal = {}
        if fallback_strategy == "role":
            return self._decide_role(base_config, current_round)
        if fallback_strategy == "debate":
            return self._decide_debate(base_config, current_round)
        return self._decide_voting(base_config, current_round)

    @staticmethod
    def _label_probability(value: str) -> float:
        return 1.0 if str(value).strip().upper() == "ON" else 0.0

    def _distillation_teacher_signal(self, applied_decision: Dict) -> Dict:
        signal = getattr(self, "_last_distillation_teacher_signal", {}) or {}
        raw_probabilities = signal.get("probabilities") or {}
        raw_confidences = signal.get("confidences") or {}
        probabilities = {}
        confidences = {}
        for pattern in PATTERNS:
            hard_probability = self._label_probability(applied_decision.get(pattern, "OFF"))
            try:
                probability = float(raw_probabilities.get(pattern, hard_probability))
            except (TypeError, ValueError):
                probability = hard_probability
            if not 0.0 <= probability <= 1.0:
                probability = hard_probability
            majority_label = 1.0 if probability >= 0.5 else 0.0
            if majority_label != hard_probability:
                probability = hard_probability
            probabilities[pattern] = probability

            try:
                confidence = float(raw_confidences.get(pattern, max(probability, 1.0 - probability)))
            except (TypeError, ValueError):
                confidence = max(probability, 1.0 - probability)
            if not 0.0 <= confidence <= 1.0:
                confidence = max(probability, 1.0 - probability)
            confidences[pattern] = confidence
        return {
            "status": str(signal.get("status", "hard_label")),
            "skip_training": bool(signal.get("skip_training", False)),
            "consensus_turn": signal.get("consensus_turn", ""),
            "probabilities": probabilities,
            "confidences": confidences,
        }

    @staticmethod
    def _decision_from_distillation_config(config: Dict) -> Dict:
        patterns = config.get("patterns") or {}
        decision = {
            pattern: "ON" if patterns.get(pattern, {}).get("enabled") else "OFF"
            for pattern in PATTERNS
        }
        if decision["client_selector"] == "ON":
            decision["selection_value"] = (
                patterns.get("client_selector", {}).get("params", {}).get("selection_value")
            )
        return decision

    @staticmethod
    def _number_of_lowspec_clients(base_config: Dict) -> Optional[int]:
        details = base_config.get("client_details") or []
        if not details:
            return None
        cpus = []
        for client in details:
            if not isinstance(client, dict):
                return None
            try:
                cpu = int(client.get("cpu"))
            except (TypeError, ValueError):
                return None
            if cpu <= 0:
                return None
            cpus.append(cpu)
        high_spec_cpu = max(cpus)
        return sum(cpu < high_spec_cpu for cpu in cpus)

    def _apply_distillation_decision(
        self, base_config: Dict, decision: Dict, logs: List[str]
    ) -> Tuple[Dict, Dict]:
        applied = {
            pattern: "ON" if str(decision.get(pattern, "OFF")).upper() == "ON" else "OFF"
            for pattern in PATTERNS
        }
        new_config = copy.deepcopy(base_config)
        patterns = new_config.setdefault("patterns", {})
        for pattern, state in applied.items():
            patterns.setdefault(pattern, {})["enabled"] = state == "ON"

        if applied["client_selector"] == "ON":
            selection_value = decision.get("selection_value")
            if selection_value is None:
                latest_labeled = self._distillation_surrogate.latest_selection_value()
                try:
                    latest_as_int = int(latest_labeled)
                except (TypeError, ValueError):
                    latest_as_int = None
                if (
                    latest_as_int is not None
                    and self._fix_selection_value(latest_as_int, base_config) == latest_as_int
                ):
                    selection_value = latest_as_int
            if selection_value is None:
                selection_value = (
                    base_config.get("patterns", {})
                    .get("client_selector", {})
                    .get("params", {})
                    .get("selection_value")
                )
            selection_value = self._fix_selection_value(selection_value, base_config)
            if selection_value is None:
                applied["client_selector"] = "OFF"
                patterns["client_selector"]["enabled"] = False
                logs.append(
                    "[Distillation Override] CS requested ON but no safe selection_value exists; CS forced OFF."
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

    def _append_distillation_csv(self, row: Dict) -> None:
        path = os.path.abspath(DISTILLATION_DECISIONS_CSV_FILE)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_header = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.CSV_FIELDS, extrasaction="raise")
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    @staticmethod
    def _format_probability(value: Optional[float]) -> str:
        return "N/A" if value is None else f"{value:.4f}"

    def _decide_distillation(
        self, base_config: Dict, current_round: int
    ) -> Tuple[Dict, List[str]]:
        started = time.perf_counter()
        surrogate = self._distillation_surrogate
        fallback_strategy = self._configured_distillation_fallback()
        teacher_phase = current_round <= surrogate.teacher_rounds
        logs: List[str] = [
            f"[ROUND {current_round}] Distillation policy executed "
            f"(fallback={fallback_strategy}, K={surrogate.teacher_rounds}, "
            f"feature_mode={surrogate.feature_mode}, "
            f"uncertainty=[{surrogate.uncertainty_low}, {surrogate.uncertainty_high}])"
        ]

        surrogate_started = time.perf_counter()
        current_pattern_state = self._read_previous_ap_state()
        state_vector, missing = self._distillation_state_builder.build_state_vector(
            getattr(self, "_last_round_agg", {}) or {},
            getattr(self, "_previous_round_agg", {}) or {},
            current_round,
            self.total_rounds,
            current_pattern_state,
        )
        low_spec_clients = self._number_of_lowspec_clients(base_config)
        if low_spec_clients is None:
            missing = sorted(set(missing + ["number_of_lowspec_clients"]))
            state_vector = None
        state_valid = state_vector is not None
        training_before = surrogate.training_example_count
        readiness_before = surrogate.readiness()
        prediction = {
            "decision": {},
            "probabilities": {pattern: None for pattern in PATTERNS},
            "confidences": {pattern: None for pattern in PATTERNS},
            "ready": readiness_before,
            "models_ready": all(readiness_before.values()),
            "not_ready_patterns": [p for p, ready in readiness_before.items() if not ready],
            "fixed_patterns": [],
            "learned_patterns": [],
            "uncertain_patterns": [],
        }

        use_surrogate = False
        if teacher_phase:
            fallback_reason = "teacher_phase"
        elif not state_valid:
            fallback_reason = "missing_state_feature"
        else:
            prediction = surrogate.predict(state_vector, low_spec_clients)
            if prediction["not_ready_patterns"]:
                fallback_reason = "model_not_ready"
            elif not prediction["learned_patterns"]:
                fallback_reason = "model_not_ready"
            elif prediction["uncertain_patterns"]:
                fallback_reason = "uncertain_prediction"
            else:
                fallback_reason = "NONE"
                use_surrogate = True
        surrogate_reasoning_time = time.perf_counter() - surrogate_started

        fallback_logs: List[str] = []
        fallback_llm_time = 0.0
        teacher_votes = {pattern: tuple() for pattern in PATTERNS}
        teacher_signal = {
            "status": "",
            "skip_training": False,
            "consensus_turn": "",
            "probabilities": {pattern: None for pattern in PATTERNS},
            "confidences": {pattern: None for pattern in PATTERNS},
        }
        training_example_added = False
        if use_surrogate:
            decision = prediction["decision"]
        else:
            fallback_started = time.perf_counter()
            fallback_config, fallback_logs = self._run_distillation_fallback(
                fallback_strategy, base_config, current_round
            )
            fallback_llm_time = time.perf_counter() - fallback_started
            decision = self._decision_from_distillation_config(fallback_config)

        post_started = time.perf_counter()
        new_config, applied_decision = self._apply_distillation_decision(
            base_config, decision, logs
        )
        if not use_surrogate:
            teacher_signal = self._distillation_teacher_signal(applied_decision)
        if not use_surrogate and state_valid and not teacher_signal["skip_training"]:
            teacher_votes = surrogate.build_teacher_votes(applied_decision)
            surrogate.add_llm_example(
                state_vector,
                applied_decision,
                current_round,
                low_spec_clients,
                teacher_phase=teacher_phase,
                end_teacher_phase=teacher_phase and current_round == surrogate.teacher_rounds,
                teacher_votes=teacher_votes,
                teacher_probabilities=teacher_signal["probabilities"],
                teacher_confidences=teacher_signal["confidences"],
            )
            training_example_added = True
        surrogate_reasoning_time += time.perf_counter() - post_started
        training_after = surrogate.training_example_count
        total_decision_time = time.perf_counter() - started
        self.adaptation_time = total_decision_time

        probabilities = prediction["probabilities"]
        confidences = prediction["confidences"]
        not_ready = prediction["not_ready_patterns"]
        fixed = prediction["fixed_patterns"]
        learned = prediction["learned_patterns"]
        uncertain = prediction["uncertain_patterns"]
        teacher_probabilities = {
            pattern: (
                sum(teacher_votes[pattern]) / len(teacher_votes[pattern])
                if teacher_votes[pattern]
                else None
            )
            for pattern in PATTERNS
        }
        teacher_confidences = teacher_signal["confidences"]
        logs.extend(fallback_logs)
        logs.extend([
            f"[State Vector] {'VALID' if state_valid else 'INVALID'}"
            + ("" if state_valid else f" (missing={','.join(missing)})"),
            f"[Teacher Phase] {'YES' if teacher_phase else 'NO'}",
            f"[Training Examples] before={training_before} after={training_after}",
            "[Model Readiness] "
            + "; ".join(
                f"{label}={'READY' if prediction['ready'][pattern] else 'NOT_READY'}"
                for label, pattern in (
                    ("CS", "client_selector"),
                    ("MC", "message_compressor"),
                    ("HDH", "heterogeneous_data_handler"),
                )
            ),
            f"[Fixed Patterns] {','.join(fixed) if fixed else 'NONE'}",
            f"[Learned Patterns] {','.join(learned) if learned else 'NONE'}",
            "[Probabilities] "
            f"CS_ON={self._format_probability(probabilities['client_selector'])}; "
            f"MC_ON={self._format_probability(probabilities['message_compressor'])}; "
            f"HDH_ON={self._format_probability(probabilities['heterogeneous_data_handler'])}",
            f"[Uncertain Patterns] {','.join(uncertain) if uncertain else 'NONE'}",
            "[Teacher Soft Targets] "
            f"CS_ON={self._format_probability(teacher_probabilities['client_selector'])}; "
            f"MC_ON={self._format_probability(teacher_probabilities['message_compressor'])}; "
            f"HDH_ON={self._format_probability(teacher_probabilities['heterogeneous_data_handler'])}",
            "[Teacher Confidence] "
            f"CS={self._format_probability(teacher_confidences['client_selector'])}; "
            f"MC={self._format_probability(teacher_confidences['message_compressor'])}; "
            f"HDH={self._format_probability(teacher_confidences['heterogeneous_data_handler'])}; "
            f"status={teacher_signal['status']}; "
            f"skip_training={teacher_signal['skip_training']}",
            f"[Decision Source] {'SURROGATE' if use_surrogate else 'LLM_FALLBACK'}",
            f"[Fallback Reason] {fallback_reason}",
            f"[Decision] CS={applied_decision['client_selector']}; "
            f"MC={applied_decision['message_compressor']}; "
            f"HDH={applied_decision['heterogeneous_data_handler']}",
            f"[Selected Features] CS={','.join(surrogate.selected_features('client_selector'))}; "
            f"MC={','.join(surrogate.selected_features('message_compressor'))}; "
            f"HDH={','.join(surrogate.selected_features('heterogeneous_data_handler'))}",
            f"[Surrogate Reasoning Time] {surrogate_reasoning_time:.4f}s",
            f"[Fallback LLM Time] {fallback_llm_time:.4f}s",
            f"[Total Decision Time] {total_decision_time:.4f}s",
        ])

        state_columns = {f"state_{name}": "" for name in STATE_FEATURE_NAMES}
        if state_valid:
            state_columns.update({
                **{
                    f"state_{name}": value
                    for name, value in zip(CachingNearestNeighbor.FEATURE_NAMES, state_vector)
                },
                "state_number_of_lowspec_clients": low_spec_clients,
            })
        self._append_distillation_csv({
            "round": current_round,
            "decision_source": "SURROGATE" if use_surrogate else "LLM_FALLBACK",
            "fallback_reason": fallback_reason,
            "fallback_strategy": fallback_strategy,
            "teacher_phase": "true" if teacher_phase else "false",
            "state_valid": "true" if state_valid else "false",
            "missing_state_features": ",".join(missing),
            "training_examples_before": training_before,
            "training_examples_after": training_after,
            "models_ready": "true" if prediction["models_ready"] else "false",
            "not_ready_patterns": ",".join(not_ready),
            "fixed_patterns": ",".join(fixed),
            "learned_patterns": ",".join(learned),
            "uncertain_patterns": ",".join(uncertain),
            "distillation_teacher_rounds": surrogate.teacher_rounds,
            "uncertainty_low": surrogate.uncertainty_low,
            "uncertainty_high": surrogate.uncertainty_high,
            "regularization_c": surrogate.regularization_c,
            "min_votes_per_class": surrogate.min_votes_per_class,
            "retrain_policy": surrogate.retrain_policy,
            "feature_mode": surrogate.feature_mode,
            "decision_cs": applied_decision["client_selector"],
            "decision_mc": applied_decision["message_compressor"],
            "decision_hdh": applied_decision["heterogeneous_data_handler"],
            "decision_selection_value": applied_decision.get("selection_value", ""),
            "prob_cs_on": probabilities["client_selector"] if probabilities["client_selector"] is not None else "",
            "prob_mc_on": probabilities["message_compressor"] if probabilities["message_compressor"] is not None else "",
            "prob_hdh_on": probabilities["heterogeneous_data_handler"] if probabilities["heterogeneous_data_handler"] is not None else "",
            "confidence_cs": confidences["client_selector"] if confidences["client_selector"] is not None else "",
            "confidence_mc": confidences["message_compressor"] if confidences["message_compressor"] is not None else "",
            "confidence_hdh": confidences["heterogeneous_data_handler"] if confidences["heterogeneous_data_handler"] is not None else "",
            "selected_features_cs": ",".join(surrogate.selected_features("client_selector")),
            "selected_features_mc": ",".join(surrogate.selected_features("message_compressor")),
            "selected_features_hdh": ",".join(surrogate.selected_features("heterogeneous_data_handler")),
            "teacher_votes_cs": ",".join(str(value) for value in teacher_votes["client_selector"]),
            "teacher_votes_mc": ",".join(str(value) for value in teacher_votes["message_compressor"]),
            "teacher_votes_hdh": ",".join(str(value) for value in teacher_votes["heterogeneous_data_handler"]),
            "teacher_prob_cs_on": teacher_signal["probabilities"]["client_selector"] if teacher_signal["probabilities"]["client_selector"] is not None else "",
            "teacher_prob_mc_on": teacher_signal["probabilities"]["message_compressor"] if teacher_signal["probabilities"]["message_compressor"] is not None else "",
            "teacher_prob_hdh_on": teacher_signal["probabilities"]["heterogeneous_data_handler"] if teacher_signal["probabilities"]["heterogeneous_data_handler"] is not None else "",
            "teacher_confidence_cs": teacher_confidences["client_selector"] if teacher_confidences["client_selector"] is not None else "",
            "teacher_confidence_mc": teacher_confidences["message_compressor"] if teacher_confidences["message_compressor"] is not None else "",
            "teacher_confidence_hdh": teacher_confidences["heterogeneous_data_handler"] if teacher_confidences["heterogeneous_data_handler"] is not None else "",
            "teacher_signal_status": teacher_signal["status"],
            "teacher_signal_skip_training": "true" if teacher_signal["skip_training"] else "false",
            "teacher_signal_consensus_turn": teacher_signal["consensus_turn"],
            "training_example_added": "true" if training_example_added else "false",
            **state_columns,
            "surrogate_reasoning_time_seconds": surrogate_reasoning_time,
            "fallback_llm_time_seconds": fallback_llm_time,
            "total_decision_time_seconds": total_decision_time,
        })
        return new_config, logs
