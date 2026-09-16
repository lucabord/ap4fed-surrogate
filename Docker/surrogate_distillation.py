"""THESIS-ONLY FILE: run-local distillation of coordinated LLM decisions."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from surrogate_caching import CachingNearestNeighbor


PATTERNS = (
    "client_selector",
    "message_compressor",
    "heterogeneous_data_handler",
)

PATTERN_FEATURES_PAPER_3 = {
    "client_selector": [
        "training_time_delta",
        "round_progress",
        "number_of_lowspec_clients",
    ],
    "message_compressor": [
        "comm_time_delta",
        "mean_total_time_excl_agent",
        "mean_comm_time",
    ],
    "heterogeneous_data_handler": [
        "mean_jsd",
        "f1_delta",
        "jsd_delta",
    ],
}

PATTERN_FEATURES_INTERACTION_6 = {
    pattern: features + ["cs_active", "mc_active", "hdh_active"]
    for pattern, features in PATTERN_FEATURES_PAPER_3.items()
}

FEATURE_MODES = {
    "paper_3": PATTERN_FEATURES_PAPER_3,
    "interaction_6": PATTERN_FEATURES_INTERACTION_6,
}


@dataclass(frozen=True)
class DistillationExample:
    state: Dict[str, float]
    labels: Dict[str, int]
    teacher_votes: Dict[str, Tuple[int, ...]]
    teacher_probabilities: Dict[str, float]
    teacher_confidences: Dict[str, float]
    round_number: int
    selection_value: Optional[int] = None


class ProgressiveLogisticDistiller:
    """Train one strongly regularized logistic classifier per AP pattern."""

    def __init__(
        self,
        teacher_rounds: int = 3,
        uncertainty_low: float = 0.4,
        uncertainty_high: float = 0.6,
        regularization_c: float = 0.1,
        min_votes_per_class: int = 2,
        retrain_policy: str = "every_llm_label",
        feature_mode: str = "paper_3",
    ):
        if int(teacher_rounds) < 1:
            raise ValueError("teacher_rounds must be at least 1")
        if not 0.0 <= float(uncertainty_low) < float(uncertainty_high) <= 1.0:
            raise ValueError("uncertainty bounds must satisfy 0 <= low < high <= 1")
        if not math.isfinite(float(regularization_c)) or float(regularization_c) <= 0.0:
            raise ValueError("regularization_c must be positive")
        if int(min_votes_per_class) < 1:
            raise ValueError("min_votes_per_class must be at least 1")
        if retrain_policy not in {"fallback_only", "every_llm_label"}:
            raise ValueError("invalid retrain_policy")
        if feature_mode not in FEATURE_MODES:
            raise ValueError("invalid feature_mode")

        self.teacher_rounds = int(teacher_rounds)
        self.uncertainty_low = float(uncertainty_low)
        self.uncertainty_high = float(uncertainty_high)
        self.regularization_c = float(regularization_c)
        self.min_votes_per_class = int(min_votes_per_class)
        self.retrain_policy = retrain_policy
        self.feature_mode = feature_mode
        self.pattern_features = copy.deepcopy(FEATURE_MODES[feature_mode])
        self.examples: List[DistillationExample] = []
        self.models: Dict[str, Optional[Pipeline]] = {pattern: None for pattern in PATTERNS}
        # A one-class label is usable as a conservative fixed decision, but is
        # not counted as a learned logistic model.
        self.fixed_labels: Dict[str, Optional[int]] = {pattern: None for pattern in PATTERNS}
        self.last_retrained_example_count = 0

    @property
    def training_example_count(self) -> int:
        return len(self.examples)

    def selected_features(self, pattern: str) -> List[str]:
        return list(self.pattern_features[pattern])

    def _state_context(
        self, state_vector: List[float], number_of_lowspec_clients: int
    ) -> Dict[str, float]:
        values = np.asarray(state_vector, dtype=float)
        expected = len(CachingNearestNeighbor.FEATURE_NAMES)
        if values.shape != (expected,):
            raise ValueError(f"state vector must contain exactly {expected} features")
        if not np.all(np.isfinite(values)):
            raise ValueError("state vector contains a non-finite value")
        try:
            low_spec = float(number_of_lowspec_clients)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("number_of_lowspec_clients must be finite") from exc
        if not math.isfinite(low_spec) or low_spec < 0 or not low_spec.is_integer():
            raise ValueError("number_of_lowspec_clients must be a non-negative integer")
        context = dict(zip(CachingNearestNeighbor.FEATURE_NAMES, values.tolist()))
        context["number_of_lowspec_clients"] = low_spec
        return context

    @staticmethod
    def _binary_labels(final_llm_decision: Dict) -> Dict[str, int]:
        labels = {}
        for pattern in PATTERNS:
            value = str(final_llm_decision.get(pattern, "")).strip().upper()
            if value not in {"ON", "OFF"}:
                raise ValueError(f"invalid LLM label for {pattern}: {value!r}")
            labels[pattern] = 1 if value == "ON" else 0
        return labels

    @classmethod
    def build_teacher_votes(
        cls,
        final_llm_decision: Dict,
        teacher_decisions: Optional[Sequence[Dict]] = None,
    ) -> Dict[str, Tuple[int, ...]]:
        """Return valid per-agent votes, falling back to the applied hard label.

        If the vote majority differs from the decision that was actually applied
        (for example after a safety override), the applied label remains the
        authoritative target for that pattern.
        """
        hard_labels = cls._binary_labels(final_llm_decision)
        votes: Dict[str, Tuple[int, ...]] = {}
        for pattern in PATTERNS:
            valid = []
            for decision in teacher_decisions or ():
                if not isinstance(decision, dict):
                    continue
                value = str(decision.get(pattern, "")).strip().upper()
                if value in {"ON", "OFF"}:
                    valid.append(1 if value == "ON" else 0)
            if valid:
                on_count = sum(valid)
                off_count = len(valid) - on_count
                majority = 1 if on_count > off_count else 0 if off_count > on_count else None
                if majority is None or majority == hard_labels[pattern]:
                    votes[pattern] = tuple(valid)
                    continue
            votes[pattern] = (hard_labels[pattern],)
        return votes

    def add_llm_example(
        self,
        state_vector: List[float],
        final_llm_decision: Dict,
        round_number: int,
        number_of_lowspec_clients: int,
        *,
        teacher_phase: bool,
        end_teacher_phase: bool = False,
        teacher_votes: Optional[Dict[str, Sequence[int]]] = None,
        teacher_probabilities: Optional[Dict[str, float]] = None,
        teacher_confidences: Optional[Dict[str, float]] = None,
    ) -> None:
        """Store one authoritative LLM label and retrain according to policy."""
        context = self._state_context(state_vector, number_of_lowspec_clients)
        labels = self._binary_labels(final_llm_decision)
        normalized_votes = {}
        normalized_probabilities = {}
        normalized_confidences = {}
        for pattern in PATTERNS:
            try:
                raw_votes = tuple(
                    int(value) for value in (teacher_votes or {}).get(pattern, ())
                )
            except (TypeError, ValueError):
                raw_votes = ()
            if raw_votes and all(value in {0, 1} for value in raw_votes):
                normalized_votes[pattern] = raw_votes
            else:
                normalized_votes[pattern] = (labels[pattern],)
            try:
                probability = float((teacher_probabilities or {}).get(pattern))
            except (TypeError, ValueError):
                probability = float(labels[pattern])
            if not math.isfinite(probability):
                probability = float(labels[pattern])
            normalized_probabilities[pattern] = min(1.0, max(0.0, probability))

            try:
                confidence = float((teacher_confidences or {}).get(pattern))
            except (TypeError, ValueError):
                confidence = 1.0
            if not math.isfinite(confidence):
                confidence = 1.0
            normalized_confidences[pattern] = min(1.0, max(1e-6, confidence))
        selection_value = None
        if labels["client_selector"] == 1:
            try:
                selection_value = int(final_llm_decision.get("selection_value"))
            except (TypeError, ValueError):
                selection_value = None
        self.examples.append(
            DistillationExample(
                state=context,
                labels=labels,
                teacher_votes=normalized_votes,
                teacher_probabilities=normalized_probabilities,
                teacher_confidences=normalized_confidences,
                round_number=int(round_number),
                selection_value=selection_value,
            )
        )
        should_retrain = self.retrain_policy == "every_llm_label"
        if self.retrain_policy == "fallback_only":
            should_retrain = not teacher_phase or end_teacher_phase
        if should_retrain:
            self.retrain()

    def retrain(self) -> None:
        for pattern in PATTERNS:
            labels_for_pattern = [example.labels[pattern] for example in self.examples]
            on_count = sum(labels_for_pattern)
            off_count = len(labels_for_pattern) - on_count
            enough_examples = len(self.examples) >= self.teacher_rounds
            enough_votes = min(on_count, off_count) >= self.min_votes_per_class
            if not enough_examples or not enough_votes:
                self.models[pattern] = None
                if enough_examples and on_count != off_count:
                    self.fixed_labels[pattern] = 1 if on_count > off_count else 0
                else:
                    self.fixed_labels[pattern] = None
                continue
            self.fixed_labels[pattern] = None
            features = self.pattern_features[pattern]
            matrix = []
            labels = []
            sample_weights = []
            for example in self.examples:
                row = [example.state[name] for name in features]
                matrix.append(row)
                labels.append(example.labels[pattern])
                sample_weights.append(example.teacher_confidences[pattern])
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(
                    C=self.regularization_c,
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=0,
                )),
            ])
            model.fit(matrix, labels, classifier__sample_weight=sample_weights)
            self.models[pattern] = model
        self.last_retrained_example_count = len(self.examples)

    def readiness(self) -> Dict[str, bool]:
        return {pattern: self.models[pattern] is not None for pattern in PATTERNS}

    def operational_readiness(self) -> Dict[str, bool]:
        return {
            pattern: self.models[pattern] is not None or self.fixed_labels[pattern] is not None
            for pattern in PATTERNS
        }

    def fixed_patterns(self) -> List[str]:
        return [pattern for pattern in PATTERNS if self.fixed_labels[pattern] is not None]

    def learned_patterns(self) -> List[str]:
        return [pattern for pattern in PATTERNS if self.models[pattern] is not None]

    def predict(
        self, state_vector: List[float], number_of_lowspec_clients: int
    ) -> Dict:
        context = self._state_context(state_vector, number_of_lowspec_clients)
        ready = self.operational_readiness()
        decisions = {}
        probabilities = {}
        confidences = {}
        uncertain_patterns = []
        not_ready_patterns = []
        fixed_patterns = []
        learned_patterns = []

        for pattern in PATTERNS:
            model = self.models[pattern]
            if model is None:
                fixed_label = self.fixed_labels[pattern]
                if fixed_label is None:
                    not_ready_patterns.append(pattern)
                    probabilities[pattern] = None
                    confidences[pattern] = None
                else:
                    fixed_patterns.append(pattern)
                    probabilities[pattern] = None
                    confidences[pattern] = None
                    decisions[pattern] = "ON" if fixed_label else "OFF"
                continue
            learned_patterns.append(pattern)
            features = self.pattern_features[pattern]
            row = [[context[name] for name in features]]
            classes = list(model.named_steps["classifier"].classes_)
            on_index = classes.index(1)
            probability_on = float(model.predict_proba(row)[0][on_index])
            probabilities[pattern] = probability_on
            confidences[pattern] = max(probability_on, 1.0 - probability_on)
            decisions[pattern] = "ON" if probability_on >= 0.5 else "OFF"
            if self.uncertainty_low <= probability_on <= self.uncertainty_high:
                uncertain_patterns.append(pattern)

        operationally_ready = all(ready.values())
        models_ready = operationally_ready and bool(learned_patterns)
        return {
            "decision": decisions,
            "probabilities": probabilities,
            "confidences": confidences,
            "ready": ready,
            "operationally_ready": operationally_ready,
            "models_ready": models_ready,
            "not_ready_patterns": not_ready_patterns,
            "uncertain_patterns": uncertain_patterns,
            "fixed_patterns": fixed_patterns,
            "learned_patterns": learned_patterns,
        }

    def latest_selection_value(self) -> Optional[int]:
        for example in reversed(self.examples):
            if example.labels["client_selector"] == 1 and example.selection_value is not None:
                return example.selection_value
        return None
