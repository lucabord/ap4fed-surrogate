#!/usr/bin/env python3
"""Run the C2 KNN Expert-Driven MAD sensitivity campaign: role, then voting,
then debate, each swept across a grid of confidence thresholds (tau).

15 experiments in total (3 fallback strategies x 5 thresholds). The grid
brackets the provisional default (0.667 = 2/3) on both sides: since
confidence_round is the MINIMUM of three independent per-pattern
confidences (Sez. 5), it is stochastically lower than any single-pattern
confidence would be, so the useful range skips very high values (which would
almost never let all three patterns agree) in favor of denser coverage
around the default.
"""

import json
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONFIG_DIR = HERE / "experiment_configs" / "caching"
RESULTS_REPO = HERE.parent.parent / "thesis-experiments"
FALLBACK_STRATEGIES = ("role", "voting", "debate")
THRESHOLDS = (0.2,) #(0.5, 0.6, 0.667, 0.75, 0.85)


def configure(strategy: str, threshold: float) -> None:
    for name in ("testo.json", "immagine.json"):
        path = CONFIG_DIR / name
        config = json.loads(path.read_text(encoding="utf-8"))
        config["adaptation"] = "caching"
        config["caching_fallback"] = strategy
        config["caching_confidence_threshold"] = threshold
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is required")

    for strategy in FALLBACK_STRATEGIES:
        for threshold in THRESHOLDS:
            configure(strategy, threshold)
            label = round(threshold * 100)
            experiment_id = f"EXP_CACHING/EXP_C2/{strategy}/EXP_C2_KNN_EXPERT_DRIVEN_MAD_{strategy.upper()}_T{label:02d}"
            command = [
                sys.executable,
                str(HERE / "experiment_pipeline.py"),
                experiment_id,
                "--results-repo",
                str(RESULTS_REPO),
                "--config-dir",
                str(CONFIG_DIR),
                "--runs",
                "10",
                "--modalities",
                "testo",
                "immagine",
                # Always resume: experiment_pipeline.py's resume is crash-safe
                # (it keeps only fully-validated completed runs and
                # automatically discards/retries anything left partial by a
                # kill/crash), so this is correct both for a brand-new
                # experiment_id and for continuing one interrupted mid-way,
                # with no manual cleanup ever required.
                "--resume",
            ]
            print(
                f"\n=== Starting {experiment_id} (fallback={strategy}, "
                f"threshold={threshold:.3f}) ===",
                flush=True,
            )
            subprocess.run(command, check=True, env=os.environ.copy())
            print(f"=== Completed {experiment_id} ===", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
