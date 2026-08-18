#!/usr/bin/env python3
"""Run the Cache+Debate sensitivity campaign sequentially."""

import json
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONFIG_DIR = HERE / "experiment_configs" / "caching"
RESULTS_REPO = HERE.parent.parent / "thesis-experiments"
THRESHOLDS = (0.2, 0.3, 0.4)


def configure(threshold: float) -> None:
    for name in ("testo.json", "immagine.json"):
        path = CONFIG_DIR / name
        config = json.loads(path.read_text(encoding="utf-8"))
        config["adaptation"] = "caching"
        config["caching_fallback"] = "debate"
        config["caching_confidence_threshold"] = threshold
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is required")

    for threshold in THRESHOLDS:
        configure(threshold)
        label = int(threshold * 100)
        experiment_id = f"EXP_C1_CACHE_DEBATE_T{label:02d}"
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
        ]
        if (RESULTS_REPO / "experiments" / experiment_id).exists():
            command.append("--resume")
        print(f"\n=== Starting {experiment_id} (threshold={threshold:.2f}) ===", flush=True)
        subprocess.run(command, check=True, env=os.environ.copy())
        print(f"=== Completed {experiment_id} ===", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
