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
DISTILLATION_STATE_FEATURES = (
    "mean_f1", "mean_training_time", "training_time_min", "training_time_max",
    "mean_comm_time", "comm_time_min", "comm_time_max",
    "mean_total_time_excl_agent", "mean_jsd", "f1_delta", "training_time_delta",
    "comm_time_delta", "total_time_delta", "jsd_delta", "round_progress",
    "cs_active", "mc_active", "hdh_active", "n_participating_clients",
    "number_of_lowspec_clients",
)
REQUIRED_DISTILLATION_FIELDS = {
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
    "surrogate_reasoning_time_seconds", "fallback_llm_time_seconds",
    "total_decision_time_seconds",
    *{f"state_{name}" for name in DISTILLATION_STATE_FEATURES},
}
FL_METRICS = (
    "Train Loss", "Train Accuracy", "Train F1",
    "Val Loss", "Val Accuracy", "Val F1",
)
MODEL_RESULTS_DIR = "Qwen_32B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_id", help="Stable ID, e.g. EXP002_C1_CACHE")
    parser.add_argument("--results-repo", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=10, help="Independent runs per modality")
    parser.add_argument("--modalities", nargs="+", choices=("testo", "immagine"), default=("testo", "immagine"))
    parser.add_argument("--config-dir", type=Path, default=HERE / "experiment_configs")
    parser.add_argument(
        "--distillation-fallback",
        choices=("voting", "role", "debate"),
        help="D1 fallback policy used when the surrogate cannot decide",
    )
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


def write_effective_config(path: Path, config: dict) -> None:
    """Persist the validated config, including any command-line overrides."""
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def compose_for(config: dict) -> Path:
    policy = str(config.get("adaptation", "voting")).lower().replace("_", "-")
    if policy == "distillation":
        policy = str(config.get("distillation_fallback", "voting")).lower().strip()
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
    policy = str(config.get("adaptation", "")).strip().lower()
    if policy == "distillation":
        fallback = str(config.get("distillation_fallback", "voting")).strip().lower()
        if fallback not in {"voting", "role", "debate"}:
            raise ValueError(f"{modality}: invalid distillation_fallback={fallback!r}")
        teacher_rounds = int(config.get("distillation_teacher_rounds", 3))
        if not 1 <= teacher_rounds < int(config["rounds"]):
            raise ValueError(f"{modality}: distillation_teacher_rounds must satisfy 1 <= K < rounds")
        uncertainty_low = float(config.get("distillation_uncertainty_low", 0.4))
        uncertainty_high = float(config.get("distillation_uncertainty_high", 0.6))
        if not 0.0 <= uncertainty_low < uncertainty_high <= 1.0:
            raise ValueError(f"{modality}: invalid distillation uncertainty interval")
        regularization_c = float(config.get("distillation_regularization_c", 0.1))
        if not math.isfinite(regularization_c) or regularization_c <= 0.0:
            raise ValueError(f"{modality}: distillation_regularization_c must be positive")
        if int(config.get("distillation_min_votes_per_class", 2)) < 1:
            raise ValueError(f"{modality}: distillation_min_votes_per_class must be at least 1")
        retrain_policy = str(
            config.get("distillation_retrain_policy", "every_llm_label")
        ).strip()
        if retrain_policy not in {"fallback_only", "every_llm_label"}:
            raise ValueError(f"{modality}: invalid distillation_retrain_policy={retrain_policy!r}")
        feature_mode = str(config.get("distillation_feature_mode", "paper_3")).strip()
        if feature_mode not in {"paper_3", "interaction_6"}:
            raise ValueError(f"{modality}: invalid distillation_feature_mode={feature_mode!r}")
    compose_for(config)


def run_command(command: list[str], env: dict, log_path: Path, cwd: Path = HERE) -> None:
    with log_path.open("a", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        completed = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Command failed ({completed.returncode}); see {log_path}")


def copy_run_outputs(
    run_dir: Path,
    config_source: Path,
    log_path: Path,
    config_payload: dict | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    if config_payload is None:
        shutil.copy2(config_source, run_dir / "config.json")
    else:
        (run_dir / "config.json").write_text(
            json.dumps(config_payload, indent=2) + "\n", encoding="utf-8"
        )
    shutil.copy2(log_path, run_dir / "execution.log")
    if not PERFORMANCE_DIR.exists():
        raise RuntimeError("performance directory was not produced")
    for item in PERFORMANCE_DIR.iterdir():
        target = run_dir / item.name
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


def validate_distillation_run(
    run_dir: Path, run_id: str, config: dict, agent_rows: list[dict]
) -> dict:
    decisions_path = run_dir / "FLwithAP_distillation_decisions.csv"
    if not decisions_path.exists():
        raise RuntimeError(f"{run_id}: missing FLwithAP_distillation_decisions.csv")
    with decisions_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_DISTILLATION_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"{run_id}: missing distillation fields: {sorted(missing)}")
        rows = list(reader)

    adaptive_decisions = int(config["rounds"]) - 1
    if len(rows) != adaptive_decisions:
        raise RuntimeError(
            f"{run_id}: expected {adaptive_decisions} distillation rows, found {len(rows)}"
        )
    row_rounds = [int(number(row["round"], "round", run_id)) for row in rows]
    expected_rounds = list(range(1, adaptive_decisions + 1))
    if row_rounds != expected_rounds:
        raise RuntimeError(
            f"{run_id}: expected ordered distillation rounds {expected_rounds}, found {row_rounds}"
        )

    teacher_rounds = min(
        int(config.get("distillation_teacher_rounds", 3)), adaptive_decisions
    )
    expected_fallback = str(config.get("distillation_fallback", "voting")).strip().lower()
    previous_after = 0
    valid_sources = {"SURROGATE", "LLM_FALLBACK"}
    valid_reasons = {
        "teacher_phase", "missing_state_feature", "model_not_ready",
        "uncertain_prediction", "NONE",
    }
    for row in rows:
        round_id = int(float(row["round"]))
        source = row["decision_source"]
        reason = row["fallback_reason"]
        if row["fallback_strategy"].strip().lower() != expected_fallback:
            raise RuntimeError(
                f"{run_id}: fallback strategy mismatch in round {round_id}: "
                f"expected {expected_fallback}, found {row['fallback_strategy']}"
            )
        if source not in valid_sources or reason not in valid_reasons:
            raise RuntimeError(f"{run_id}: invalid distillation source/reason in round {round_id}")
        before = int(number(row["training_examples_before"], "training_examples_before", run_id))
        after = int(number(row["training_examples_after"], "training_examples_after", run_id))
        if before != previous_after:
            raise RuntimeError(f"{run_id}: discontinuous training example count in round {round_id}")
        state_valid = truthy(row["state_valid"])
        teacher_phase = truthy(row["teacher_phase"])
        training_added = truthy(row["training_example_added"])
        if teacher_phase != (round_id <= teacher_rounds):
            raise RuntimeError(f"{run_id}: incorrect teacher phase marker in round {round_id}")
        if teacher_phase and (source != "LLM_FALLBACK" or reason != "teacher_phase"):
            raise RuntimeError(f"{run_id}: teacher round {round_id} must use the LLM fallback")
        if source == "SURROGATE":
            if reason != "NONE" or not state_valid or after != before:
                raise RuntimeError(f"{run_id}: invalid surrogate update in round {round_id}")
        elif state_valid:
            expected_after = before + 1 if training_added else before
            if after != expected_after:
                raise RuntimeError(f"{run_id}: invalid LLM fallback label count in round {round_id}")
        elif after != before:
            raise RuntimeError(f"{run_id}: invalid state must not add a label in round {round_id}")
        previous_after = after

    agent_rounds = {
        int(number(row["FL Round"], "FL Round", run_id))
        for row in agent_rows
        if row.get("FL Round") not in (None, "")
    }
    surrogate_rounds = {
        int(row["round"]) for row in rows if row["decision_source"] == "SURROGATE"
    }
    fallback_rounds = {
        int(row["round"]) for row in rows if row["decision_source"] == "LLM_FALLBACK"
    }
    unexpected_calls = surrogate_rounds & agent_rounds
    missing_calls = fallback_rounds - agent_rounds
    if unexpected_calls:
        raise RuntimeError(f"{run_id}: surrogate rounds created LLM calls: {sorted(unexpected_calls)}")
    if missing_calls:
        raise RuntimeError(f"{run_id}: LLM fallback rounds lack telemetry: {sorted(missing_calls)}")

    def count_reason(reason: str) -> int:
        return sum(row["fallback_reason"] == reason for row in rows)

    def mean_optional(field: str) -> float:
        values = [number(row[field], field, run_id) for row in rows if row.get(field) not in (None, "")]
        return statistics.mean(values) if values else 0.0

    surrogate_decisions = len(surrogate_rounds)
    return {
        "adaptive_decisions": adaptive_decisions,
        "surrogate_decisions": surrogate_decisions,
        "llm_fallbacks": len(fallback_rounds),
        "teacher_phase_fallbacks": count_reason("teacher_phase"),
        "model_not_ready_fallbacks": count_reason("model_not_ready"),
        "uncertain_prediction_fallbacks": count_reason("uncertain_prediction"),
        "missing_state_fallbacks": count_reason("missing_state_feature"),
        "surrogate_decision_rate": surrogate_decisions / adaptive_decisions,
        "final_training_examples": previous_after,
        "mean_cs_confidence": mean_optional("confidence_cs"),
        "mean_mc_confidence": mean_optional("confidence_mc"),
        "mean_hdh_confidence": mean_optional("confidence_hdh"),
        "mean_teacher_cs_on": mean_optional("teacher_prob_cs_on"),
        "mean_teacher_mc_on": mean_optional("teacher_prob_mc_on"),
        "mean_teacher_hdh_on": mean_optional("teacher_prob_hdh_on"),
        "mean_teacher_cs_confidence": mean_optional("teacher_confidence_cs"),
        "mean_teacher_mc_confidence": mean_optional("teacher_confidence_mc"),
        "mean_teacher_hdh_confidence": mean_optional("teacher_confidence_hdh"),
        "total_surrogate_reasoning_time_s": sum(
            number(row["surrogate_reasoning_time_seconds"], "surrogate_reasoning_time_seconds", run_id)
            for row in rows
        ),
        "total_fallback_llm_time_s": sum(
            number(row["fallback_llm_time_seconds"], "fallback_llm_time_seconds", run_id)
            for row in rows
        ),
        "total_distillation_decision_time_s": sum(
            number(row["total_decision_time_seconds"], "total_decision_time_seconds", run_id)
            for row in rows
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
    distillation_summary = {}
    if str(config.get("adaptation", "")).strip().lower() == "distillation":
        distillation_summary = validate_distillation_run(run_dir, run_id, config, rows)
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
        **distillation_summary,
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
    (average_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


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
    effective_configs = {}
    for modality, path in configs.items():
        config = load_json(path)
        if args.distillation_fallback is not None:
            if str(config.get("adaptation", "")).strip().lower() != "distillation":
                raise ValueError(
                    "--distillation-fallback can only be used with adaptation=distillation"
                )
            config["distillation_fallback"] = args.distillation_fallback
        validate_config(config, modality)
        effective_configs[modality] = config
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
        first_effective_config = effective_configs[args.modalities[0]]
        manifest = {
            "experiment_id": args.experiment_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "runs_per_modality": args.runs,
            "modalities": list(args.modalities),
            "distillation_fallback": first_effective_config.get("distillation_fallback"),
            "code": git_provenance(HERE.parent),
            "llm": {
                "model": first_effective_config.get("LLM"),
                "provider": "deepinfra",
                **(first_effective_config.get("llm_settings") or {}),
            },
        }
    manifest["status"] = "running"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    try:
        for modality, config_source in configs.items():
            config = effective_configs[modality]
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
                if args.resume and log_path.exists():
                    raise RuntimeError(
                        f"Cannot resume: partial log exists for {modality}/{run_id}. "
                        f"Delete it before retrying: {log_path}"
                    )
                if PERFORMANCE_DIR.exists():
                    shutil.rmtree(PERFORMANCE_DIR)
                write_effective_config(CONFIG_PATH, config)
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
                copy_run_outputs(run_dir, config_source, log_path, config)
                log_path.unlink()
                summaries.append({"run_id": run_id, **validate_run(run_dir, args.experiment_id, run_id, config)})
            write_average(modality_dir, summaries)
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["status"] = "success"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except Exception:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["status"] = "failed"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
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
