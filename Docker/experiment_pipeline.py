#!/usr/bin/env python3
"""THESIS-ONLY FILE: run and validate a complete AP4Fed campaign.

This file does not exist upstream. It orchestrates the requested text and image
runs, archives each run separately, supports safe resume, and produces
per-modality telemetry summaries in ``thesis-experiments``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "configuration" / "config.json"
PERFORMANCE_DIR = HERE / "performance"
REQUIRED_AGENT_FIELDS = {
    "Experiment ID", "Run ID", "Timestamp Start", "Timestamp End",
    "Prompt Tokens", "Completion Tokens", "Total Tokens",
    "Agent Latency (ms)", "Agent Model", "Agent Success",
    "Agent Retry Count",
    "Call ID", "Attempt ID", "Agent ID", "Max Output Tokens",
    "Finish Reason", "Provider", "Error Type", "Error Message",
}
FL_METRICS = (
    "Train Loss", "Train Accuracy", "Train F1",
    "Val Loss", "Val Accuracy", "Val F1",
)
MODEL_RESULTS_DIR = "Qwen_32B"
CACHING_FEATURE_NAMES = [
    "f1_delta", "total_round_time_delta", "jsd_delta", "comm_time_delta",
    "f1", "jsd", "total_round_time", "comm_time",
    "round_progress", "cs_active", "hdh_active", "mc_active",
]
CACHING_DECISION_FIELDS = [
    "round", "decision_source", "fallback_reason", "fallback_strategy", "cache_updated",
    "confidence_round",
    "confidence_cs", "confidence_hdh", "confidence_mc",
    "distance_cs", "distance_hdh", "distance_mc",
    "nearest_round_cs", "nearest_round_hdh", "nearest_round_mc",
    "cache_size_before", "cache_size_after", "cold_start_rounds", "confidence_threshold",
    "state_valid", "missing_state_features",
    *(f"state_{name}" for name in CACHING_FEATURE_NAMES),
    *(f"state_norm_{name}" for name in CACHING_FEATURE_NAMES),
    "feature_weights_cs", "feature_weights_hdh", "feature_weights_mc",
    "decision_cs", "decision_mc", "decision_hdh",
    "decision_selection_value", "surrogate_reasoning_time_seconds",
    "fallback_llm_time_seconds", "total_decision_time_seconds",
]
CACHING_PATTERN_SUFFIXES = {"client_selector": "cs", "heterogeneous_data_handler": "hdh", "message_compressor": "mc"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_id", help="Stable ID, e.g. EXP002_C1_CACHE")
    parser.add_argument("--results-repo", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=10, help="Independent runs per modality")
    parser.add_argument("--modalities", nargs="+", choices=("testo", "immagine"), default=("testo", "immagine"))
    parser.add_argument("--config-dir", type=Path, default=HERE / "experiment_configs")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep valid completed runs and continue from missing runs",
    )
    parser.add_argument("--commit-results", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json_atomic(path: Path, data: dict) -> None:
    """Write JSON via a temp file + rename so a kill mid-write can never corrupt ``path``."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def compose_for(config: dict) -> Path:
    policy = str(config.get("adaptation", "voting")).lower().replace("_", "-")
    aliases = {
        "voting": "voting-based",
        "role": "role-based",
        "debate": "debate-based",
        "caching": "voting-based",
    }
    policy = aliases.get(policy, policy)
    path = HERE / f"docker-compose.dynamic.{policy}.yml"
    if not path.exists():
        raise ValueError(f"Compose file not found for adaptation={config.get('adaptation')!r}: {path}")
    return path


def validate_config(config: dict, modality: str) -> None:
    if int(config.get("rounds", 0)) != 10:
        raise ValueError(f"{modality}: config must contain exactly 10 FL rounds")
    if int(config.get("clients", 0)) != 5 or int(config.get("clients_per_round", 0)) != 5:
        raise ValueError(f"{modality}: config must use 5 clients and 5 clients per round")
    clients = config.get("client_details", [])
    if len(clients) != 5:
        raise ValueError(f"{modality}: client_details must contain exactly 5 clients")
    datasets = {str(c.get("dataset", "")).upper() for c in clients}
    expected_dataset = {"AGNEWS"} if modality == "testo" else {"FASHIONMNIST"}
    if datasets != expected_dataset:
        raise ValueError(f"{modality}: unexpected datasets {sorted(datasets)}")
    distributions = [str(c.get("data_distribution_type", "")).strip().lower() for c in clients]
    if distributions.count("iid") != 2 or distributions.count("non-iid") != 3:
        raise ValueError(f"{modality}: expected 2 IID clients and 3 non-IID clients")
    settings = config.get("llm_settings") or {}
    max_tokens = int(settings.get("max_output_tokens", 0))
    if not 1 <= max_tokens <= 4096:
        raise ValueError(f"{modality}: max_output_tokens must be between 1 and 4096")
    if int(settings.get("timeout_seconds", 0)) <= 0:
        raise ValueError(f"{modality}: timeout_seconds must be positive")
    if int(settings.get("max_retries", -1)) < 0:
        raise ValueError(f"{modality}: max_retries cannot be negative")
    for field in ("input_cost_per_million_usd", "output_cost_per_million_usd"):
        if float(settings.get(field, -1)) < 0:
            raise ValueError(f"{modality}: {field} cannot be negative")
    adaptation = str(config.get("adaptation", "")).lower().strip()
    if adaptation == "caching":
        fallback = str(config.get("caching_fallback", "voting")).lower().strip()
        if fallback not in {"voting", "role", "debate"}:
            raise ValueError(f"{modality}: invalid caching_fallback={fallback!r}")
        cold_start = int(config.get("caching_cold_start_rounds", 5))
        if not 1 <= cold_start < int(config["rounds"]):
            raise ValueError(
                f"{modality}: caching_cold_start_rounds must be between 1 and rounds - 1"
            )
        threshold = float(config.get("caching_confidence_threshold", 0.667))
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                f"{modality}: caching_confidence_threshold must be between 0 and 1"
            )
    compose_for(config)


def run_command(command: list[str], env: dict, log_path: Path, cwd: Path = HERE) -> None:
    with log_path.open("a", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        completed = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Command failed ({completed.returncode}); see {log_path}")


def copy_run_outputs(staging_dir: Path, config_source: Path, log_path: Path) -> None:
    """Copy a completed run's outputs into ``staging_dir`` (never the final run_id path).

    The caller only renames staging_dir to its final name after validate_run()
    confirms the copy is complete, so a kill/crash mid-copy can never leave a
    partially-populated directory under the final run_id name.
    """
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)
    shutil.copy2(config_source, staging_dir / "config.json")
    shutil.copy2(log_path, staging_dir / "execution.log")
    if not PERFORMANCE_DIR.exists():
        raise RuntimeError("performance directory was not produced")
    for item in PERFORMANCE_DIR.iterdir():
        target = staging_dir / item.name
        shutil.copytree(item, target) if item.is_dir() else shutil.copy2(item, target)


def truthy(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def number(value: str, field: str, run_id: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{run_id}: invalid numeric value for {field}: {value!r}") from exc


def expected_logical_calls(config: dict) -> int | None:
    decision_rounds = int(config["rounds"]) - 1
    policy = str(config.get("adaptation", "")).lower()
    if "voting" in policy:
        return decision_rounds * 4
    if "role" in policy:
        return decision_rounds * 3
    if "single" in policy:
        return decision_rounds
    return None


def _validate_caching_rows(
    run_dir: Path, run_id: str, config: dict, calls_by_round: dict[int, set[str]]
) -> dict:
    path = run_dir / "FLwithAP_caching_decisions.csv"
    if not path.exists():
        raise RuntimeError(f"{run_id}: missing FLwithAP_caching_decisions.csv")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        if fields != CACHING_DECISION_FIELDS:
            expected_set = set(CACHING_DECISION_FIELDS)
            actual_set = set(fields)
            missing = sorted(expected_set - actual_set)
            unexpected = sorted(actual_set - expected_set)
            raise RuntimeError(
                f"{run_id}: invalid caching CSV columns or order; "
                f"missing={missing}, unexpected={unexpected}"
            )
        decision_rows = list(reader)

    expected_rounds = list(range(1, int(config["rounds"])))
    actual_rounds = [int(number(row["round"], "round", run_id)) for row in decision_rows]
    if actual_rounds != expected_rounds:
        raise RuntimeError(
            f"{run_id}: expected caching decision rounds {expected_rounds}, found {actual_rounds}"
        )

    fallback_strategy = str(config.get("caching_fallback", "voting")).lower().strip()
    configured_cold_start = int(config.get("caching_cold_start_rounds", 5))
    configured_threshold = float(config.get("caching_confidence_threshold", 0.667))
    confidence_values = []
    distance_values: dict[str, list[float]] = {"cs": [], "hdh": [], "mc": []}
    previous_cache_size = 0
    for row, round_id in zip(decision_rows, actual_rounds):
        source = row["decision_source"]
        reason = row["fallback_reason"]
        updated = row["cache_updated"]
        state_valid = truthy(row["state_valid"])
        before = int(number(row["cache_size_before"], "cache_size_before", run_id))
        after = int(number(row["cache_size_after"], "cache_size_after", run_id))
        if row["cache_updated"] not in {"YES", "NO"}:
            raise RuntimeError(f"{run_id}: invalid cache_updated value in round {round_id}")
        if row["state_valid"] not in {"true", "false"}:
            raise RuntimeError(f"{run_id}: invalid state_valid value in round {round_id}")
        if before != previous_cache_size:
            raise RuntimeError(f"{run_id}: discontinuous cache size in round {round_id}")
        previous_cache_size = after
        if row["fallback_strategy"] != fallback_strategy:
            raise RuntimeError(f"{run_id}: fallback strategy mismatch in round {round_id}")
        if int(number(row["cold_start_rounds"], "cold_start_rounds", run_id)) != configured_cold_start:
            raise RuntimeError(f"{run_id}: cold-start setting mismatch in round {round_id}")
        row_threshold = number(row["confidence_threshold"], "confidence_threshold", run_id)
        if not math.isclose(row_threshold, configured_threshold, abs_tol=1e-12):
            raise RuntimeError(f"{run_id}: confidence threshold mismatch in round {round_id}")
        if source not in {"CACHE", "LLM_FALLBACK"}:
            raise RuntimeError(f"{run_id}: invalid decision source in round {round_id}")
        if reason not in {"NONE", "cold_start", "low_confidence", "missing_state_feature"}:
            raise RuntimeError(f"{run_id}: invalid fallback reason in round {round_id}")
        should_update = source == "LLM_FALLBACK" and state_valid
        if (updated == "YES") != should_update:
            raise RuntimeError(f"{run_id}: invalid cache_updated invariant in round {round_id}")
        expected_after = before + 1 if should_update else before
        if after != expected_after:
            raise RuntimeError(f"{run_id}: invalid cache size transition in round {round_id}")
        if source == "CACHE" and (reason != "NONE" or updated != "NO"):
            raise RuntimeError(f"{run_id}: cache hit has fallback metadata in round {round_id}")
        if source == "LLM_FALLBACK" and reason == "NONE":
            raise RuntimeError(f"{run_id}: fallback reason missing in round {round_id}")
        if state_valid != (reason != "missing_state_feature"):
            raise RuntimeError(f"{run_id}: state validity/reason mismatch in round {round_id}")
        if state_valid and row["missing_state_features"]:
            raise RuntimeError(f"{run_id}: valid state lists missing features in round {round_id}")
        if not state_valid and not row["missing_state_features"]:
            raise RuntimeError(f"{run_id}: invalid state omits missing features in round {round_id}")
        if reason == "cold_start" and before >= configured_cold_start:
            raise RuntimeError(f"{run_id}: cold-start fallback after cache warm-up in round {round_id}")
        if reason == "low_confidence" and before < configured_cold_start:
            raise RuntimeError(f"{run_id}: low-confidence fallback before cache warm-up in round {round_id}")
        for field in ("decision_cs", "decision_mc", "decision_hdh"):
            if row[field] not in {"ON", "OFF"}:
                raise RuntimeError(f"{run_id}: invalid final decision in {field}, round {round_id}")
        selection_value = row["decision_selection_value"]
        if row["decision_cs"] == "ON":
            parsed_selection = number(selection_value, "decision_selection_value", run_id)
            if not parsed_selection.is_integer():
                raise RuntimeError(f"{run_id}: non-integer selection_value in round {round_id}")
        elif selection_value != "":
            raise RuntimeError(f"{run_id}: CS is OFF with selection_value in round {round_id}")

        for suffix in ("cs", "hdh", "mc"):
            weights = json.loads(row[f"feature_weights_{suffix}"])
            if (
                len(weights) != len(CACHING_FEATURE_NAMES)
                or not all(math.isfinite(float(value)) and float(value) >= 0.0 for value in weights)
                or not math.isclose(sum(float(value) for value in weights), 1.0, rel_tol=1e-6, abs_tol=1e-6)
            ):
                raise RuntimeError(f"{run_id}: invalid feature_weights_{suffix} in round {round_id}")
        if state_valid:
            for feature in CACHING_FEATURE_NAMES:
                value = number(row[f"state_{feature}"], f"state_{feature}", run_id)
                if not math.isfinite(value):
                    raise RuntimeError(f"{run_id}: non-finite state feature in round {round_id}")
                # Normalization uses only the pre-query cache: with an empty
                # cache the median/MAD features are undefined and none is logged.
                if before == 0:
                    if row[f"state_norm_{feature}"] != "":
                        raise RuntimeError(
                            f"{run_id}: normalized state logged with an empty cache in round {round_id}"
                        )
                    continue
                norm_value = number(
                    row[f"state_norm_{feature}"], f"state_norm_{feature}", run_id
                )
                if not math.isfinite(norm_value) or abs(norm_value) > 10.0 + 1e-9:
                    raise RuntimeError(f"{run_id}: invalid normalized state feature in round {round_id}")
        else:
            if any(row[f"state_{feature}"] != "" for feature in CACHING_FEATURE_NAMES):
                raise RuntimeError(f"{run_id}: invalid state contains imputed features in round {round_id}")
            if any(row[f"state_norm_{feature}"] != "" for feature in CACHING_FEATURE_NAMES):
                raise RuntimeError(f"{run_id}: invalid state contains imputed normalized features in round {round_id}")

        surrogate_time = number(
            row["surrogate_reasoning_time_seconds"], "surrogate_reasoning_time_seconds", run_id
        )
        fallback_time = number(
            row["fallback_llm_time_seconds"], "fallback_llm_time_seconds", run_id
        )
        total_time = number(
            row["total_decision_time_seconds"], "total_decision_time_seconds", run_id
        )
        if min(surrogate_time, fallback_time, total_time) < 0.0 or not math.isclose(
            surrogate_time + fallback_time, total_time, rel_tol=1e-6, abs_tol=1e-6
        ):
            raise RuntimeError(f"{run_id}: invalid caching timing in round {round_id}")

        round_calls = calls_by_round.get(round_id, set())
        if source == "CACHE" and round_calls:
            raise RuntimeError(f"{run_id}: cache hit round {round_id} contains agent calls")
        if source == "LLM_FALLBACK":
            if fallback_strategy == "voting" and len(round_calls) != 4:
                raise RuntimeError(f"{run_id}: voting fallback round {round_id} must have 4 calls")
            if fallback_strategy == "role" and len(round_calls) != 3:
                raise RuntimeError(f"{run_id}: role fallback round {round_id} must have 3 calls")
            if fallback_strategy == "debate" and (
                not round_calls or len(round_calls) % 3 != 0
            ):
                raise RuntimeError(
                    f"{run_id}: debate fallback round {round_id} must have complete 3-call turns"
                )

        retrieval_attempted = reason in {"NONE", "low_confidence"}
        pattern_confidences = {}
        for pattern, suffix in CACHING_PATTERN_SUFFIXES.items():
            distance = number(row[f"distance_{suffix}"], f"distance_{suffix}", run_id)
            confidence = number(row[f"confidence_{suffix}"], f"confidence_{suffix}", run_id)
            if not 0.0 <= confidence <= 1.0 or distance < -1.0:
                raise RuntimeError(
                    f"{run_id}: invalid {suffix} confidence/distance in round {round_id}"
                )
            nearest_round_field = row[f"nearest_round_{suffix}"]
            if distance >= 0.0 and nearest_round_field == "":
                raise RuntimeError(f"{run_id}: nearest round missing for {suffix} in round {round_id}")
            if distance < 0.0 and nearest_round_field != "":
                raise RuntimeError(
                    f"{run_id}: nearest round present without a distance for {suffix} in round {round_id}"
                )
            if retrieval_attempted and distance < 0.0:
                raise RuntimeError(
                    f"{run_id}: missing {suffix} retrieval despite attempted round {round_id}"
                )
            if not retrieval_attempted and distance >= 0.0:
                raise RuntimeError(
                    f"{run_id}: unexpected {suffix} retrieval in round {round_id} (reason={reason})"
                )
            pattern_confidences[pattern] = confidence
            if distance >= 0.0:
                distance_values[suffix].append(distance)

        confidence_round = number(row["confidence_round"], "confidence_round", run_id)
        if not 0.0 <= confidence_round <= 1.0:
            raise RuntimeError(f"{run_id}: invalid confidence_round in round {round_id}")
        if retrieval_attempted:
            expected_round_confidence = min(pattern_confidences.values())
            if not math.isclose(confidence_round, expected_round_confidence, rel_tol=1e-9, abs_tol=1e-9):
                raise RuntimeError(
                    f"{run_id}: confidence_round is not min(per-pattern confidence) in round {round_id}"
                )
        elif confidence_round != 0.0:
            raise RuntimeError(
                f"{run_id}: confidence_round set without an attempted retrieval in round {round_id}"
            )
        if source == "CACHE" and confidence_round < configured_threshold:
            raise RuntimeError(f"{run_id}: cache hit below confidence threshold in round {round_id}")
        if reason == "low_confidence" and confidence_round >= configured_threshold:
            raise RuntimeError(f"{run_id}: low-confidence fallback at/above threshold in round {round_id}")
        # No partial hits: a hit is only valid if every pattern individually
        # cleared the threshold too (implied by confidence_round == min(...)
        # above, checked again explicitly for a direct, readable invariant).
        if source == "CACHE" and any(c < configured_threshold for c in pattern_confidences.values()):
            raise RuntimeError(f"{run_id}: partial cache hit detected in round {round_id}")
        if retrieval_attempted:
            confidence_values.append(confidence_round)

    cache_hits = sum(row["decision_source"] == "CACHE" for row in decision_rows)
    llm_fallbacks = len(decision_rows) - cache_hits
    mean_distance = {
        suffix: statistics.mean(values) if values else 0.0
        for suffix, values in distance_values.items()
    }
    return {
        "adaptive_decisions": len(decision_rows),
        "cache_hits": cache_hits,
        "llm_fallbacks": llm_fallbacks,
        "cold_start_fallbacks": sum(row["fallback_reason"] == "cold_start" for row in decision_rows),
        "low_confidence_fallbacks": sum(row["fallback_reason"] == "low_confidence" for row in decision_rows),
        "missing_state_fallbacks": sum(
            row["fallback_reason"] == "missing_state_feature" for row in decision_rows
        ),
        "valid_llm_cache_insertions": sum(row["cache_updated"] == "YES" for row in decision_rows),
        "cache_hit_rate": cache_hits / len(decision_rows) if decision_rows else 0.0,
        "final_cache_size": int(number(decision_rows[-1]["cache_size_after"], "cache_size_after", run_id)),
        "mean_confidence_round": statistics.mean(confidence_values) if confidence_values else 0.0,
        "mean_distance_cs": mean_distance["cs"],
        "mean_distance_hdh": mean_distance["hdh"],
        "mean_distance_mc": mean_distance["mc"],
        "total_surrogate_reasoning_time_s": sum(
            number(row["surrogate_reasoning_time_seconds"], "surrogate time", run_id)
            for row in decision_rows
        ),
        "total_fallback_llm_time_s": sum(
            number(row["fallback_llm_time_seconds"], "fallback time", run_id)
            for row in decision_rows
        ),
        "total_caching_decision_time_s": sum(
            number(row["total_decision_time_seconds"], "decision time", run_id)
            for row in decision_rows
        ),
    }


def validate_run(run_dir: Path, experiment_id: str, run_id: str, config: dict) -> dict:
    performance = run_dir / "FLwithAP_performance_metrics.csv"
    agent_metrics = run_dir / "FLwithAP_agent_metrics.csv"
    if not performance.exists() or not agent_metrics.exists():
        raise RuntimeError(f"{run_id}: missing performance or agent metrics CSV")
    with agent_metrics.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_AGENT_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"{run_id}: missing agent fields: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"{run_id}: agent metrics are empty")
    if any(row["Experiment ID"] != experiment_id or row["Run ID"] != run_id for row in rows):
        raise RuntimeError(f"{run_id}: experiment/run identifiers do not match")
    for row in rows:
        if not row["Call ID"] or not row["Agent ID"]:
            raise RuntimeError(f"{run_id}: Call ID and Agent ID are required")
        prompt = number(row["Prompt Tokens"], "Prompt Tokens", run_id)
        completion = number(row["Completion Tokens"], "Completion Tokens", run_id)
        total = number(row["Total Tokens"], "Total Tokens", run_id)
        if abs((prompt + completion) - total) > 0.001:
            raise RuntimeError(f"{run_id}: inconsistent token totals in {row['Call ID']}")
        try:
            datetime.fromisoformat(row["Timestamp Start"])
            datetime.fromisoformat(row["Timestamp End"])
        except ValueError as exc:
            raise RuntimeError(f"{run_id}: invalid agent timestamp") from exc

    calls = defaultdict(list)
    for row in rows:
        calls[row["Call ID"]].append(row)
    expected = expected_logical_calls(config)
    if expected is not None and len(calls) != expected:
        raise RuntimeError(f"{run_id}: expected {expected} logical agent calls, found {len(calls)}")
    failed_calls = sum(not any(truthy(row["Agent Success"]) for row in attempts) for attempts in calls.values())
    calls_by_round = defaultdict(set)
    for row in rows:
        if row.get("FL Round") not in (None, ""):
            calls_by_round[int(number(row["FL Round"], "FL Round", run_id))].add(row["Call ID"])

    with performance.open(newline="", encoding="utf-8") as handle:
        performance_rows = list(csv.DictReader(handle))
    if not performance_rows:
        raise RuntimeError(f"{run_id}: performance metrics are empty")
    rounds = {int(number(row.get("FL Round"), "FL Round", run_id)) for row in performance_rows if row.get("FL Round")}
    expected_rounds = set(range(1, int(config["rounds"]) + 1))
    if rounds != expected_rounds:
        raise RuntimeError(f"{run_id}: expected FL rounds {sorted(expected_rounds)}, found {sorted(rounds)}")

    final_round = max(rounds)
    final_rows = [row for row in performance_rows if row.get("FL Round") and int(float(row["FL Round"])) == final_round]
    fl_summary = {}
    for field in FL_METRICS:
        values = [number(row[field], field, run_id) for row in final_rows if row.get(field) not in (None, "")]
        if not values:
            raise RuntimeError(f"{run_id}: missing final {field}")
        fl_summary[field.lower().replace(" ", "_")] = values[-1]

    round_totals = {}
    round_agent_times = {}
    for row in performance_rows:
        if not row.get("FL Round"):
            continue
        round_id = int(float(row["FL Round"]))
        if row.get("Total Time of FL Round") not in (None, ""):
            round_totals[round_id] = number(row["Total Time of FL Round"], "Total Time of FL Round", run_id)
        if row.get("Agent Time (s)") not in (None, ""):
            round_agent_times[round_id] = number(row["Agent Time (s)"], "Agent Time (s)", run_id)

    failed_attempts = sum(not truthy(row["Agent Success"]) for row in rows)
    prompt_tokens = sum(int(float(row["Prompt Tokens"] or 0)) for row in rows)
    completion_tokens = sum(int(float(row["Completion Tokens"] or 0)) for row in rows)
    settings = config.get("llm_settings") or {}
    estimated_cost = (
        prompt_tokens * float(settings.get("input_cost_per_million_usd", 0))
        + completion_tokens * float(settings.get("output_cost_per_million_usd", 0))
    ) / 1_000_000
    caching_summary = {}
    if str(config.get("adaptation", "")).lower().strip() == "caching":
        caching_summary = _validate_caching_rows(run_dir, run_id, config, calls_by_round)

    return {
        "logical_agent_calls": len(calls),
        "agent_attempts": len(rows),
        "failed_agent_attempts": failed_attempts,
        "agent_calls_all_successful": failed_calls == 0,
        "failed_logical_agent_calls": failed_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "estimated_llm_cost_usd": estimated_cost,
        "agent_latency_ms": sum(float(row["Agent Latency (ms)"] or 0) for row in rows),
        "agent_retry_count": len(rows) - len(calls),
        "truncated_attempts": sum(str(row["Finish Reason"]).lower() == "length" for row in rows),
        "total_fl_time_s": sum(round_totals.values()),
        "total_agent_time_s": sum(round_agent_times.values()),
        **caching_summary,
        **fl_summary,
    }


def write_average(modality_dir: Path, summaries: list[dict]) -> None:
    average_dir = modality_dir / "average"
    average_dir.mkdir(exist_ok=True)
    numeric = defaultdict(list)
    for summary in summaries:
        for key, value in summary.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric[key].append(float(value))
    payload = {
        "completed_runs": len(summaries),
        "runs_with_all_agent_calls_successful": sum(
            bool(summary["agent_calls_all_successful"]) for summary in summaries
        ),
        "runs_with_agent_failures": sum(
            not bool(summary["agent_calls_all_successful"]) for summary in summaries
        ),
        "averages": {key: statistics.mean(values) for key, values in numeric.items()},
        "statistics": {
            key: {
                "mean": statistics.mean(values),
                "stddev": statistics.stdev(values) if len(values) > 1 else 0.0,
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
            }
            for key, values in numeric.items()
        },
        "campaign_totals": {
            key: sum(numeric.get(key, []))
            for key in (
                "prompt_tokens", "completion_tokens", "total_tokens",
                "estimated_llm_cost_usd", "agent_attempts",
                "failed_agent_attempts", "agent_retry_count",
            )
        },
        "per_run": summaries,
    }
    write_json_atomic(average_dir / "summary.json", payload)


def git_provenance(repo: Path) -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=repo, text=True, stderr=subprocess.DEVNULL
        ).strip()

    return {
        "branch": git("branch", "--show-current"),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
    }


def main() -> int:
    args = parse_args()
    if args.runs <= 0:
        raise ValueError("--runs must be a positive integer")
    experiment_root = args.results_repo.resolve() / "experiments" / MODEL_RESULTS_DIR / args.experiment_id
    experiment_exists = experiment_root.exists()
    if experiment_exists and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing experiment: {experiment_root}")
    configs = {m: args.config_dir / f"{m}.json" for m in args.modalities}
    for modality, path in configs.items():
        config = load_json(path)
        validate_config(config, modality)
        print(f"validated {modality}: {path}")
    if args.dry_run:
        return 0
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is required")

    original_config = CONFIG_PATH.read_bytes()
    experiment_root.mkdir(parents=True, exist_ok=args.resume)
    manifest_path = experiment_root / "manifest.json"
    if args.resume and manifest_path.exists():
        manifest = load_json(manifest_path)
        if manifest.get("experiment_id") != args.experiment_id:
            raise RuntimeError(
                f"Manifest experiment_id does not match {args.experiment_id}: {manifest_path}"
            )
        manifest.setdefault("resumed_at", []).append(datetime.now(timezone.utc).isoformat())
    else:
        manifest = {
            "experiment_id": args.experiment_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "runs_per_modality": args.runs,
            "modalities": list(args.modalities),
            "code": git_provenance(HERE.parent),
            "llm": {
                "model": load_json(configs[args.modalities[0]]).get("LLM"),
                "provider": "deepinfra",
                **(load_json(configs[args.modalities[0]]).get("llm_settings") or {}),
            },
        }
    first_config = load_json(configs[args.modalities[0]])
    if str(first_config.get("adaptation", "")).lower().strip() == "caching":
        manifest.update({
            "caching_variant": "C2 KNN Expert-Driven MAD",
            "caching_fallback": first_config.get("caching_fallback", "voting"),
            "caching_cold_start_rounds": int(
                first_config.get("caching_cold_start_rounds", 5)
            ),
            "caching_confidence_threshold": float(
                first_config.get("caching_confidence_threshold", 0.667)
            ),
            "caching_feature_names": CACHING_FEATURE_NAMES,
            "caching_retrieval": "independent k=1 per pattern (client_selector, "
                                  "heterogeneous_data_handler, message_compressor); "
                                  "confidence_round = min(per-pattern confidence)",
            "caching_weighting": "fixed per-pattern domain-prior tiers, no data-driven component",
            "caching_insertion_rule": "valid LLM fallback decisions only; cache hits are never inserted",
        })
    manifest["status"] = "running"
    write_json_atomic(manifest_path, manifest)
    try:
        for modality, config_source in configs.items():
            config = load_json(config_source)
            compose = compose_for(config)
            modality_dir = experiment_root / modality
            modality_dir.mkdir(exist_ok=args.resume)
            summaries = []
            build_pending = not args.skip_build
            for number in range(1, args.runs + 1):
                run_id = f"run_{number:02d}"
                run_dir = modality_dir / run_id
                log_path = modality_dir / f".{run_id}.log"
                if run_dir.exists():
                    try:
                        summary = validate_run(run_dir, args.experiment_id, run_id, config)
                    except Exception as exc:
                        raise RuntimeError(
                            f"Cannot resume: {modality}/{run_id} exists but is incomplete "
                            f"or corrupt ({exc}). Delete it before retrying: {run_dir}"
                        ) from exc
                    summaries.append({"run_id": run_id, **summary})
                    print(f"resume: keeping completed {modality}/{run_id}")
                    continue
                # No committed result for this run_id yet. Anything left behind by a
                # previous kill/crash (staged output, a partial log, orphaned
                # containers) is safe to discard automatically: copy_run_outputs()
                # only ever writes into a staging dir, and run_dir (the final path
                # checked above) is only created by an atomic rename after
                # validate_run() succeeds on that staging dir. So run_dir existing
                # is the sole source of truth for "this run is done" - nothing
                # "completed" can be lost by cleaning up here.
                staging_dir = modality_dir / f".{run_id}.partial"
                if staging_dir.exists():
                    shutil.rmtree(staging_dir)
                    print(f"resume: discarding incomplete staged output for {modality}/{run_id}")
                if log_path.exists():
                    log_path.unlink()
                run_command(
                    ["docker", "compose", "-f", str(compose), "down", "--remove-orphans"],
                    os.environ.copy(), log_path,
                )
                if PERFORMANCE_DIR.exists():
                    shutil.rmtree(PERFORMANCE_DIR)
                shutil.copy2(config_source, CONFIG_PATH)
                env = os.environ.copy()
                env.update({
                    "AP4FED_EXPERIMENT_ID": args.experiment_id,
                    "AP4FED_RUN_ID": run_id,
                    "AP4FED_GLOBAL_SEED": str(number),
                    "NUM_ROUNDS": str(config["rounds"]),
                    "AP4FED_MAX_OUTPUT_TOKENS": str(config["llm_settings"]["max_output_tokens"]),
                    "AP4FED_LLM_TIMEOUT_SECONDS": str(config["llm_settings"]["timeout_seconds"]),
                    "AGENT_MAX_RETRIES": str(config["llm_settings"]["max_retries"]),
                })
                command = ["docker", "compose", "-f", str(compose), "up"]
                if build_pending:
                    command.append("--build")
                    build_pending = False
                try:
                    run_command(command, env, log_path)
                finally:
                    run_command(["docker", "compose", "-f", str(compose), "down"], env, log_path)
                copy_run_outputs(staging_dir, config_source, log_path)
                log_path.unlink()
                summary = validate_run(staging_dir, args.experiment_id, run_id, config)
                staging_dir.rename(run_dir)
                summaries.append({"run_id": run_id, **summary})
            write_average(modality_dir, summaries)
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["status"] = "success"
        write_json_atomic(manifest_path, manifest)
    except Exception:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["status"] = "failed"
        write_json_atomic(manifest_path, manifest)
        raise
    finally:
        CONFIG_PATH.write_bytes(original_config)

    if args.commit_results:
        results_repo = args.results_repo.resolve()
        relative_root = experiment_root.relative_to(results_repo)
        commit_log = Path("/tmp") / f"{args.experiment_id}_git_commit.log"
        run_command(["git", "add", str(relative_root)], os.environ.copy(), commit_log, results_repo)
        run_command(["git", "commit", "-m", f"{args.experiment_id}: add text and image results"], os.environ.copy(), commit_log, results_repo)
    print(f"complete: {experiment_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
