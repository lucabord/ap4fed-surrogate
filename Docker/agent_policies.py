# THESIS CHANGE: the upstream mixin only combines policies. This fork also
# buffers and persists per-agent telemetry required by the thesis protocol.
import csv
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from adaptation_settings import AGENT_METRICS_CSV_FILE
from agent_policy_debate import DebateAgentPolicyMixin
# THESIS CHANGE: expose the thesis-only D1 policy through the shared manager.
from agent_policy_distillation import DistillationAgentPolicyMixin
from agent_policy_role import RoleAgentPolicyMixin
from agent_policy_single import SingleAgentPolicyMixin
from agent_policy_voting import VotingAgentPolicyMixin


class AgentPolicyMixin(
    SingleAgentPolicyMixin,
    VotingAgentPolicyMixin,
    RoleAgentPolicyMixin,
    DebateAgentPolicyMixin,
    DistillationAgentPolicyMixin,
):
    # THESIS CHANGE: all methods below belong to the telemetry extension and
    # are shared by single, voting, role-based, and debate-based policies.
    def _init_agent_metrics(self) -> None:
        """Initialize the in-memory buffer used to collect agent metrics."""
        
        # Create the buffer only once, preserving metrics already collected
        if not hasattr(self, "_agent_metrics_rows"):
            self._agent_metrics_rows = []

    def _record_agent_metric(
        self,
        *,
        round_id: Optional[int],
        policy: str,
        role: str,
        agent_id: Optional[int] = None,
        model: Optional[str] = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        latency_ms: Optional[float] = None,
        success: bool = True,
        retry_count: int = 0,
        rationale_length: int = 0,
        timestamp_start: Optional[str] = None,
        timestamp_end: Optional[str] = None,
        call_id: str = "",
        attempt_id: int = 1,
        max_output_tokens: int = 0,
        finish_reason: str = "",
        provider: str = "",
        request_id: str = "",
        error_type: str = "",
        error_message: str = "",
    ) -> None:
        """Add the telemetry of one agent call to the in-memory buffer."""

        self._init_agent_metrics()
        timestamp_start = timestamp_start or datetime.now(timezone.utc).isoformat()
        timestamp_end = timestamp_end or timestamp_start
        self._agent_metrics_rows.append(
            {
                "Experiment ID": os.environ.get("AP4FED_EXPERIMENT_ID") or os.environ.get("EXPERIMENT_ID") or "default_experiment",
                "FL Round": round_id if round_id is not None else "",
                "Run ID": os.environ.get("AP4FED_RUN_ID") or os.environ.get("RUN_ID") or "default_run",
                "Call ID": call_id,
                "Attempt ID": int(attempt_id or 1),
                "Timestamp Start": timestamp_start,
                "Timestamp End": timestamp_end,
                "Prompt Tokens": int(prompt_tokens or 0),
                "Completion Tokens": int(completion_tokens or 0),
                "Total Tokens": int(total_tokens or 0),
                "Agent Latency (ms)": round(float(latency_ms or 0.0), 3),
                "Agent Model": model or "",
                "Agent Success": bool(success),
                "Agent Retry Count": int(retry_count or 0),
                "Agent Role": role or "",
                "Agent ID": agent_id if agent_id is not None else "",
                "Policy": policy or "",
                "Rationale Length": int(rationale_length or 0),
                "Max Output Tokens": int(max_output_tokens or 0),
                "Finish Reason": finish_reason or "",
                "Provider": provider or "",
                "Request ID": request_id or "",
                "Error Type": error_type or "",
                "Error Message": error_message or "",
            }
        )
        
    def _flush_agent_metrics(self, current_round: Optional[int] = None) -> None:
        """Write the buffered agent metrics to the experiment CSV."""
        self._init_agent_metrics()
        if not getattr(self, "_agent_metrics_rows", None):
            return
        agent_metrics_path = os.path.abspath(AGENT_METRICS_CSV_FILE)
        os.makedirs(os.path.dirname(agent_metrics_path), exist_ok=True)
        fieldnames = [
            "Experiment ID",
            "FL Round",
            "Run ID",
            "Call ID",
            "Attempt ID",
            "Timestamp Start",
            "Timestamp End",
            "Prompt Tokens",
            "Completion Tokens",
            "Total Tokens",
            "Agent Latency (ms)",
            "Agent Model",
            "Agent Success",
            "Agent Retry Count",
            "Agent Role",
            "Agent ID",
            "Policy",
            "Rationale Length",
            "Max Output Tokens",
            "Finish Reason",
            "Provider",
            "Request ID",
            "Error Type",
            "Error Message",
        ]
        write_header = not os.path.exists(agent_metrics_path)
        with open(agent_metrics_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            for row in self._agent_metrics_rows:
                if current_round is not None and row.get("FL Round") in ("", None):
                    row = dict(row)
                    row["FL Round"] = current_round
                writer.writerow(row)
        self._agent_metrics_rows = []
