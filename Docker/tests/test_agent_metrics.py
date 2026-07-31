import importlib.util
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
                "choices": [{"message": {"content": '{"client_selector": "ON"}'}}],
                "usage": {"prompt_tokens": 123, "completion_tokens": 45, "total_tokens": 168},
            }

        def read(self):
            return str(self._payload).replace("'", '"').encode("utf-8")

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
    monkeypatch.setattr(hf_client.urllib.request, "urlopen", FakeUrlLib().urlopen)

    result = hf_client._sa_call_hf("model", "prompt", force_json=True)
    assert result["content"] == '{"client_selector": "ON"}'
    assert result["usage"]["prompt_tokens"] == 123
    assert result["usage"]["completion_tokens"] == 45
    assert result["usage"]["total_tokens"] == 168
