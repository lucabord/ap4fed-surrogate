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


def test_models_become_ready_after_both_classes_are_observed():
    distiller = ProgressiveLogisticDistiller()
    distiller.add_llm_example(
        _state(), _decision("OFF"), 1, 2, teacher_phase=True
    )
    distiller.add_llm_example(
        _state(1.0), _decision("ON"), 2, 2, teacher_phase=True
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
    for round_number, state in enumerate(("OFF", "ON", "OFF"), start=1):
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
    distiller = ProgressiveLogisticDistiller(retrain_policy="fallback_only")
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


def test_feature_modes_expose_only_the_configured_subsets():
    paper = ProgressiveLogisticDistiller(feature_mode="paper_3")
    interaction = ProgressiveLogisticDistiller(feature_mode="interaction_6")

    assert all(len(paper.selected_features(pattern)) == 3 for pattern in paper.models)
    assert all(len(interaction.selected_features(pattern)) == 6 for pattern in interaction.models)
    assert interaction.selected_features("client_selector")[-3:] == [
        "cs_active", "mc_active", "hdh_active",
    ]
