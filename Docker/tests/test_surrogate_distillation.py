"""THESIS-ONLY FILE: tests for the progressive per-pattern logistic distiller."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from surrogate_caching import CachingNearestNeighbor
from surrogate_distillation import PATTERNS, ProgressiveLogisticDistiller


def _state(offset=0.0):
    return [float(index) + offset for index in range(len(CachingNearestNeighbor.FEATURE_NAMES))]


def _decision(state):
    return {
        "client_selector": state,
        "message_compressor": state,
        "heterogeneous_data_handler": state,
        **({"selection_value": 3} if state == "ON" else {}),
    }


class _ProbabilityModel:
    def __init__(self, probability_on):
        self.probability_on = probability_on
        self.classes_ = [0, 1]
        self.named_steps = {"classifier": self}

    def predict_proba(self, _row):
        return [[1.0 - self.probability_on, self.probability_on]]


def test_models_are_not_ready_with_only_one_observed_class():
    distiller = ProgressiveLogisticDistiller()
    distiller.add_llm_example(
        _state(), _decision("OFF"), 1, 2, teacher_phase=True
    )

    assert distiller.readiness() == {
        "client_selector": False,
        "message_compressor": False,
        "heterogeneous_data_handler": False,
    }


def test_default_uncertainty_interval_is_40_to_60_percent():
    distiller = ProgressiveLogisticDistiller()

    assert distiller.uncertainty_low == 0.4
    assert distiller.uncertainty_high == 0.6


def test_uncertainty_interval_includes_40_and_60_percent_boundaries():
    distiller = ProgressiveLogisticDistiller()

    for probability, expected_uncertain in (
        (0.399, False),
        (0.4, True),
        (0.6, True),
        (0.601, False),
    ):
        distiller.models = {
            pattern: _ProbabilityModel(probability)
            for pattern in PATTERNS
        }

        prediction = distiller.predict(_state(), 2)

        expected = list(PATTERNS) if expected_uncertain else []
        assert prediction["uncertain_patterns"] == expected


def test_models_become_ready_after_both_classes_are_observed():
    distiller = ProgressiveLogisticDistiller()
    for round_number, state in enumerate(("OFF", "ON", "OFF", "ON"), start=1):
        distiller.add_llm_example(
            _state(float(round_number)), _decision(state), round_number, 2,
            teacher_phase=round_number <= 3,
        )

    assert all(distiller.readiness().values())
    prediction = distiller.predict(_state(0.5), 2)
    assert set(prediction["probabilities"]) == set(distiller.models)


def test_one_class_pattern_is_fixed_but_does_not_count_as_learned_model():
    distiller = ProgressiveLogisticDistiller()
    decision = {
        "client_selector": "ON",
        "message_compressor": "OFF",
        "heterogeneous_data_handler": "OFF",
        "selection_value": 3,
    }
    distiller.add_llm_example(_state(), decision, 1, 2, teacher_phase=True)

    early_prediction = distiller.predict(_state(0.5), 2)
    assert early_prediction["fixed_patterns"] == []
    assert set(early_prediction["not_ready_patterns"]) == set(PATTERNS)

    distiller.add_llm_example(_state(1.0), decision, 2, 2, teacher_phase=True)
    distiller.add_llm_example(_state(2.0), decision, 3, 2, teacher_phase=True)

    prediction = distiller.predict(_state(0.5), 2)

    assert prediction["operationally_ready"] is True
    assert prediction["models_ready"] is False
    assert prediction["fixed_patterns"] == list(PATTERNS)
    assert prediction["learned_patterns"] == []
    assert prediction["decision"]["client_selector"] == "ON"
    assert all(value is None for value in prediction["probabilities"].values())
    assert all(value is None for value in prediction["confidences"].values())


def test_fixed_pattern_can_coexist_with_learned_patterns():
    distiller = ProgressiveLogisticDistiller()
    for round_number, state in enumerate(("OFF", "ON", "OFF", "ON"), start=1):
        distiller.add_llm_example(
            _state(float(round_number)),
            {
                "client_selector": "ON",
                "message_compressor": state,
                "heterogeneous_data_handler": state,
                "selection_value": 3,
            },
            round_number,
            2,
            teacher_phase=True,
        )

    prediction = distiller.predict(_state(0.5), 2)

    assert prediction["fixed_patterns"] == ["client_selector"]
    assert set(prediction["learned_patterns"]) == {
        "message_compressor", "heterogeneous_data_handler"
    }
    assert prediction["not_ready_patterns"] == []
    assert prediction["operationally_ready"] is True
    assert prediction["models_ready"] is True
    assert prediction["probabilities"]["client_selector"] is None
    assert prediction["confidences"]["client_selector"] is None


def test_fallback_only_defers_training_until_end_of_teacher_phase():
    distiller = ProgressiveLogisticDistiller(
        retrain_policy="fallback_only", min_votes_per_class=1
    )
    distiller.add_llm_example(
        _state(), _decision("OFF"), 1, 2, teacher_phase=True
    )
    distiller.add_llm_example(
        _state(1.0), _decision("ON"), 2, 2, teacher_phase=True
    )
    assert not any(distiller.readiness().values())

    distiller.add_llm_example(
        _state(2.0), _decision("OFF"), 3, 2,
        teacher_phase=True, end_teacher_phase=True,
    )
    assert all(distiller.readiness().values())


def test_teacher_vote_array_preserves_agent_disagreement():
    final_decision = _decision("ON")
    teacher_decisions = [
        {
            "client_selector": "ON",
            "message_compressor": "OFF",
            "heterogeneous_data_handler": "OFF",
        },
        _decision("ON"),
        _decision("ON"),
    ]

    votes = ProgressiveLogisticDistiller.build_teacher_votes(
        final_decision, teacher_decisions
    )

    assert votes["client_selector"] == (1, 1, 1)
    assert votes["message_compressor"] == (0, 1, 1)
    assert votes["heterogeneous_data_handler"] == (0, 1, 1)


def test_applied_safety_override_remains_authoritative_teacher_target():
    final_decision = _decision("OFF")
    teacher_decisions = [_decision("ON"), _decision("ON"), _decision("OFF")]

    votes = ProgressiveLogisticDistiller.build_teacher_votes(
        final_decision, teacher_decisions
    )

    assert all(pattern_votes == (0,) for pattern_votes in votes.values())


def test_invalid_teacher_response_is_excluded_instead_of_counted_as_off():
    votes = ProgressiveLogisticDistiller.build_teacher_votes(
        _decision("ON"),
        [_decision("OFF"), {}, _decision("ON")],
    )

    assert all(pattern_votes == (0, 1) for pattern_votes in votes.values())


def test_feature_modes_expose_only_the_configured_subsets():
    paper = ProgressiveLogisticDistiller(feature_mode="paper_3")
    interaction = ProgressiveLogisticDistiller(feature_mode="interaction_6")

    assert all(len(paper.selected_features(pattern)) == 3 for pattern in paper.models)
    assert all(len(interaction.selected_features(pattern)) == 6 for pattern in interaction.models)
    assert interaction.selected_features("client_selector")[-3:] == [
        "cs_active", "mc_active", "hdh_active",
    ]
