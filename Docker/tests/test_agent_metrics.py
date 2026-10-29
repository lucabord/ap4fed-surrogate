"""THESIS-ONLY FILE: regression tests for HF metadata and retry telemetry."""

import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_hf_client_returns_usage_metrics(monkeypatch):
    import hf_client

    monkeypatch.setenv("HF_TOKEN", "test-token")

    class FakeResponse:
        def __init__(self):
            self._payload = {
                "choices": [{"message": {"content": '{"client_selector": "ON"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 123, "completion_tokens": 45, "total_tokens": 168},
            }
            self.headers = {"Inference-Id": "request-1"}

        def read(self):
            return json.dumps(self._payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    class FakeRequest:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class FakeUrlLib:
        def __init__(self):
            self.request_obj = None

        def urlopen(self, req, timeout=180):
            self.request_obj = req
            return FakeResponse()

    monkeypatch.setattr(hf_client.urllib.request, "Request", FakeRequest)
    fake_urllib = FakeUrlLib()
    monkeypatch.setattr(hf_client.urllib.request, "urlopen", fake_urllib.urlopen)

    result = hf_client._sa_call_hf("model", "prompt", force_json=True, return_metadata=True)
    assert fake_urllib.request_obj.args[0] == "https://router.huggingface.co/v1/chat/completions"
    assert json.loads(fake_urllib.request_obj.kwargs["data"])["model"] == "model:deepinfra"
    assert result["model"] == "model"
    assert result["content"] == '{"client_selector": "ON"}'
    assert result["usage"]["prompt_tokens"] == 123
    assert result["usage"]["completion_tokens"] == 45
    assert result["usage"]["total_tokens"] == 168
    assert result["success"] is True
    assert result["max_output_tokens"] == 2048
    assert result["finish_reason"] == "stop"
    assert result["provider"] == "deepinfra"
    assert result["request_id"] == "request-1"
    assert result["timestamp_start"] <= result["timestamp_end"]


def test_generate_retries_and_records_final_attempt(monkeypatch):
    import agent_prompting

    calls = []

    def fake_call(*args, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("temporary failure")
        return {
            "content": '{"client_selector":"OFF","message_compressor":"OFF","heterogeneous_data_handler":"OFF"}',
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "latency_ms": 12.5,
            "success": True,
            "model": "model",
            "timestamp_start": "2026-01-01T00:00:00+00:00",
            "timestamp_end": "2026-01-01T00:00:01+00:00",
        }

    class Sink:
        def __init__(self):
            self.rows = []

        def _record_agent_metric(self, **row):
            self.rows.append(row)

    monkeypatch.setenv("AGENT_MAX_RETRIES", "2")
    monkeypatch.setattr(agent_prompting, "_sa_call_ollama", fake_call)
    monkeypatch.setattr(agent_prompting.time, "sleep", lambda *_: None)
    sink = Sink()

    agent_prompting._sa_generate_with_retry(
        "model", "few", {}, 1, {}, {}, [], metrics_sink=sink, round_id=2
    )

    assert len(calls) == 3
    assert [row["success"] for row in sink.rows] == [False, False, True]
    assert [row["attempt_id"] for row in sink.rows] == [1, 2, 3]
    assert sink.rows[-1]["success"] is True
    assert sink.rows[-1]["retry_count"] == 2


def test_generate_uses_one_shot_by_default(monkeypatch):
    import agent_prompting

    calls = []

    def fake_call(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("upstream-style failure")

    class Sink:
        def __init__(self):
            self.rows = []

        def _record_agent_metric(self, **row):
            self.rows.append(row)

    monkeypatch.delenv("AGENT_MAX_RETRIES", raising=False)
    monkeypatch.setattr(agent_prompting, "_sa_call_ollama", fake_call)
    sink = Sink()

    try:
        agent_prompting._sa_generate_with_retry(
            "model", "few", {}, 1, {}, {}, [], metrics_sink=sink, round_id=2
        )
    except RuntimeError as exc:
        assert "upstream-style failure" in str(exc)
    else:
        raise AssertionError("one-shot failure should propagate to the AP4Fed policy")

    assert len(calls) == 1
    assert len(sink.rows) == 1
    assert sink.rows[0]["success"] is False
    assert sink.rows[0]["retry_count"] == 0


def test_generate_preserves_upstream_parse_fallback(monkeypatch):
    import agent_prompting

    def fake_call(*args, **kwargs):
        return {
            "content": "not json",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "latency_ms": 12.5,
            "success": True,
            "model": "model",
            "timestamp_start": "2026-01-01T00:00:00+00:00",
            "timestamp_end": "2026-01-01T00:00:01+00:00",
            "finish_reason": "length",
        }

    class Sink:
        def __init__(self):
            self.rows = []

        def _record_agent_metric(self, **row):
            self.rows.append(row)

    monkeypatch.delenv("AGENT_MAX_RETRIES", raising=False)
    monkeypatch.setattr(agent_prompting, "_sa_call_ollama", fake_call)
    sink = Sink()

    decisions, rationale = agent_prompting._sa_generate_with_retry(
        "model", "few", {}, 1, {}, {}, [], metrics_sink=sink, round_id=2
    )

    assert decisions["client_selector"] == "OFF"
    assert decisions["message_compressor"] == "OFF"
    assert decisions["heterogeneous_data_handler"] == "OFF"
    assert "not json" in rationale
    assert sink.rows[0]["success"] is True
    assert sink.rows[0]["finish_reason"] == "length"


def test_hf_missing_content_preserves_usage(monkeypatch):
    import hf_client

    monkeypatch.setenv("HF_TOKEN", "test-token")

    class FakeResponse:
        headers = {}

        def read(self):
            return json.dumps({
                "choices": [{
                    "message": {"content": None, "reasoning_content": "thinking"},
                    "finish_reason": "length",
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 2048, "total_tokens": 2148},
            }).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    monkeypatch.setattr(hf_client.urllib.request, "urlopen", lambda *_args, **_kwargs: FakeResponse())

    try:
        hf_client._sa_call_hf("model", "prompt", return_metadata=True)
    except hf_client.HFCallError as exc:
        assert exc.metadata["usage"]["completion_tokens"] == 2048
        assert exc.metadata["finish_reason"] == "length"
        assert exc.metadata["max_output_tokens"] == 2048
    else:
        raise AssertionError("missing content should raise HFCallError")
