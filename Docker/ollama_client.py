from typing import List

from hf_client import _sa_call_hf


def _sa_call_ollama(model: str, prompt: str, base_urls: List[str], force_json: bool = True, options: dict = None) -> str:
    del base_urls
    return _sa_call_hf(model, prompt, force_json=force_json, options=options)
