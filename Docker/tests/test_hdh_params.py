import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import taskA


def test_hdh_params_are_parsed_from_config():
    config = {
        "patterns": {
            "heterogeneous_data_handler": {
                "enabled": True,
                "params": {
                    "mode": "image",
                    "non_iid_alpha_override": 0.6,
                    "class_skew": True,
                    "skew_degree": 0.6,
                    "augmentation_intensity": "medium",
                },
            }
        }
    }

    params = taskA.get_hdh_params(config)

    assert params["enabled"] is True
    assert params["mode"] == "image"
    assert params["non_iid_alpha_override"] == 0.6
    assert params["class_skew"] is True
    assert params["skew_degree"] == 0.6
    assert params["augmentation_intensity"] == "medium"
    assert taskA._hdh_applies_to_dataset(params, "FashionMNIST") is True
    assert taskA._hdh_applies_to_dataset(params, "AGNEWS") is False


def test_gan_intensity_changes_runtime_settings():
    assert taskA._gan_settings_for_intensity("low") == {
        "epochs": 1,
        "batch_size": 32,
        "latent_dim": 100,
    }
    assert taskA._gan_settings_for_intensity("medium") == {
        "epochs": 2,
        "batch_size": 32,
        "latent_dim": 128,
    }
    assert taskA._gan_settings_for_intensity("high") == {
        "epochs": 3,
        "batch_size": 64,
        "latent_dim": 128,
    }
