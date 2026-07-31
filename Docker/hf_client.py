import json
import os
import time
import urllib.request
import urllib.error
from datetime import datetime, timezone
from typing import Optional, Dict, Any, Union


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
    start_time = time.time()

    # get the token from the environment variable HF_TOKEN
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set. Export the environment variable before running.")

    # call the HuggingFace API
    url = "https://router.huggingface.co/nscale/v1/chat/completions"

    # build the payload for the API request
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 800,
    }
    if options:
        if "temperature" in options:
            payload["temperature"] = options["temperature"]
        if "top_p" in options:
            payload["top_p"] = options["top_p"]
        if "num_predict" in options:
            # map legacy `num_predict` to `max_tokens` if provided
            payload["max_tokens"] = options["num_predict"]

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
        with urllib.request.urlopen(req, timeout=180) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        success = True
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        success = False
        latency_ms = int((time.time() - start_time) * 1000)
        if return_metadata:
            return {
                "content": "",
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "latency_ms": latency_ms,
                "success": success,
                "model": model,
                "timestamp_start": timestamp_start,
                "timestamp_end": datetime.now(timezone.utc).isoformat(),
            }
        raise RuntimeError(f"HF API error {e.code}: {err_body}")
    except Exception as e:
        success = False
        latency_ms = int((time.time() - start_time) * 1000)
        if return_metadata:
            return {
                "content": "",
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "latency_ms": latency_ms,
                "success": success,
                "model": model,
                "timestamp_start": timestamp_start,
                "timestamp_end": datetime.now(timezone.utc).isoformat(),
            }
        raise RuntimeError(f"HF API unreachable: {e}")

    # check for errors in the response
    if isinstance(out, dict) and "error" in out:
        raise RuntimeError(str(out["error"]))

    usage = {}
    if isinstance(out, dict):
        usage = out.get("usage") or {}

    # check for the content of the response
    try:
        msg = out["choices"][0]["message"]
        content = msg.get("content")
        if content is None:
            # check if the response was truncated due to max_tokens being too low
            reasoning = msg.get("reasoning_content") or ""
            raise RuntimeError(
                f"HF API response missing content. Reasoning: {reasoning[:200]}..."
            )
        content = content.strip()
    except (KeyError, IndexError, TypeError):
        content = json.dumps(out)

    usage_metrics = {
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
    }

    latency_ms = int((time.time() - start_time) * 1000)

    if return_metadata:
        return {
            "content": content,
            "usage": usage_metrics,
            "latency_ms": latency_ms,
            "success": success,
            "model": model,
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