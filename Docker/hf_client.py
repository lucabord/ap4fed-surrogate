"""THESIS-ONLY FILE: Hugging Face inference adapter with call telemetry.

The original AP4Fed Docker workflow talks to Ollama. This fork uses the HF
router and returns token counts, UTC timestamps, latency, and model metadata to
the policy layer when ``return_metadata`` is enabled.
"""

import json
import os
import time
import urllib.request
import urllib.error
from datetime import datetime, timezone
from typing import Optional, Dict, Any, Union

# Fallback used when AP4FED_MAX_OUTPUT_TOKENS is not explicitly configured.
DEFAULT_MAX_OUTPUT_TOKENS = 2048
# Explicit configurations may request more, up to this safety limit.
MAX_OUTPUT_TOKENS_LIMIT = 20000

#provider
PROVIDER = "deepinfra"
ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"


class HFCallError(RuntimeError):
    """HF failure carrying the telemetry collected before the error."""

    def __init__(self, message: str, metadata: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.metadata = metadata or {}


def _bounded_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    if not minimum <= parsed <= maximum:
        raise ValueError(f"value must be between {minimum} and {maximum}: {parsed}")
    return parsed


def _sa_call_hf(
    model: str,
    prompt: str,
    force_json: bool = True,
    options: Optional[Dict[str, Any]] = None,
    return_metadata: bool = False,
) -> Union[str, Dict[str, Any]]:
    """Call the HuggingFace router chat completion endpoint and return the response string.

    Parameters
    - model: model id to call (e.g. "gpt-4o")
    - prompt: user prompt to send
    - force_json: if True, attempt to parse and return a JSON object when present
    - options: optional parameters (e.g. temperature, top_p, num_predict)

    Requires the `HF_TOKEN` environment variable to be set.
    Returns the content string (or JSON string when `force_json` is satisfied).
    """

    timestamp_start = datetime.now(timezone.utc).isoformat()
    start_time = time.perf_counter()

    # get the token from the environment variable HF_TOKEN
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set. Export the environment variable before running.")

    max_output_tokens = _bounded_int(
        os.environ.get("AP4FED_MAX_OUTPUT_TOKENS"),
        default=DEFAULT_MAX_OUTPUT_TOKENS,
        minimum=1,
        maximum=MAX_OUTPUT_TOKENS_LIMIT,
    )
    timeout_seconds = _bounded_int(
        os.environ.get("AP4FED_LLM_TIMEOUT_SECONDS"),
        default=180,
        minimum=1,
        maximum=600,
    )

    # call the HuggingFace API; the ":provider" suffix pins the inference provider
    url = ROUTER_URL
    routed_model = model if ":" in model else f"{model}:{PROVIDER}"

    # build the payload for the API request
    payload = {
        "model": routed_model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_output_tokens,
    }
    if options:
        if "temperature" in options:
            payload["temperature"] = options["temperature"]
        if "top_p" in options:
            payload["top_p"] = options["top_p"]
        if "num_predict" in options:
            # map legacy `num_predict` to `max_tokens` if provided
            payload["max_tokens"] = _bounded_int(
                options["num_predict"], default=max_output_tokens,
                minimum=1, maximum=MAX_OUTPUT_TOKENS_LIMIT,
            )
        if "max_output_tokens" in options:
            payload["max_tokens"] = _bounded_int(
                options["max_output_tokens"], default=max_output_tokens,
                minimum=1, maximum=MAX_OUTPUT_TOKENS_LIMIT,
            )

    def metadata(**extra: Any) -> Dict[str, Any]:
        base = {
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "latency_ms": (time.perf_counter() - start_time) * 1000,
            "success": False,
            "model": model,
            "provider": PROVIDER,
            "max_output_tokens": payload["max_tokens"],
            "finish_reason": "",
            "request_id": "",
            "timestamp_start": timestamp_start,
            "timestamp_end": datetime.now(timezone.utc).isoformat(),
        }
        base.update(extra)
        return base

    # send the request to the HuggingFace API
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            out = json.loads(resp.read().decode("utf-8"))
            request_id = resp.headers.get("Inference-Id", "") if getattr(resp, "headers", None) else ""
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        raise HFCallError(f"HF API error {e.code}: {err_body}", metadata()) from e
    except Exception as e:
        raise HFCallError(f"HF API unreachable: {e}", metadata()) from e

    # check for errors in the response
    if isinstance(out, dict) and "error" in out:
        raise HFCallError(str(out["error"]), metadata(request_id=request_id))

    usage = {}
    if isinstance(out, dict):
        usage = out.get("usage") or {}

    usage_metrics = {
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
    }

    # check for the content of the response
    try:
        choice = out["choices"][0]
        msg = choice["message"]
        finish_reason = str(choice.get("finish_reason") or "")
        content = msg.get("content")
        if content is None:
            reasoning = msg.get("reasoning_content") or ""
            raise HFCallError(
                f"HF API response missing content. Reasoning: {reasoning[:200]}...",
                metadata(
                    usage=usage_metrics,
                    finish_reason=finish_reason,
                    request_id=request_id,
                ),
            )
        content = content.strip()
    except (KeyError, IndexError, TypeError):
        content = json.dumps(out)
        finish_reason = ""

    latency_ms = (time.perf_counter() - start_time) * 1000

    if return_metadata:
        return {
            "content": content,
            "usage": usage_metrics,
            "latency_ms": latency_ms,
            "success": True,
            "model": model,
            "provider": PROVIDER,
            "max_output_tokens": payload["max_tokens"],
            "finish_reason": finish_reason,
            "request_id": request_id,
            "timestamp_start": timestamp_start,
            "timestamp_end": datetime.now(timezone.utc).isoformat(),
        }

    if force_json and content:
        # First, try to parse the whole content as JSON.
        try:
            obj = json.loads(content)
            if isinstance(obj, (dict, list)):
                return json.dumps(obj, ensure_ascii=False)
        except Exception:
            pass

        # Fallback: try to extract a JSON object delimited by braces.
        try:
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1:
                candidate = content[start:end + 1]
                obj = json.loads(candidate)
                if isinstance(obj, dict) and any(
                    k in obj for k in ("client_selector", "message_compressor", "heterogeneous_data_handler")
                ):
                    return json.dumps(obj, ensure_ascii=False)
        except Exception:
            pass

    return content
