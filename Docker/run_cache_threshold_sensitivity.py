#!/usr/bin/env python3
"""Run the Cache sensitivity campaign sequentially: role, then voting, then debate."""

import json
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONFIG_DIR = HERE / "experiment_configs" / "caching"
RESULTS_REPO = HERE.parent.parent / "thesis-experiments"
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6)
FALLBACK_STRATEGIES = ("role", "voting", "debate")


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
            label = int(threshold * 100)
            experiment_id = f"EXP_CACHING/EXP_C1/{strategy}/EXP_C1_CACHE_{strategy.upper()}_T{label:02d}"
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
                # Always resume: experiment_pipeline.py's resume is crash-safe (it
                # keeps only fully-validated completed runs and automatically
                # discards/retries anything left partial by a kill/crash), so this
                # is correct both for a brand-new experiment_id and for continuing
                # one interrupted mid-way, with no manual cleanup ever required.
                "--resume",
            ]
            print(
                f"\n=== Starting {experiment_id} (fallback={strategy}, threshold={threshold:.2f}) ===",
                flush=True,
            )
            subprocess.run(command, check=True, env=os.environ.copy())
            print(f"=== Completed {experiment_id} ===", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
