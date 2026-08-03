"""THESIS CHANGE: preserve the upstream Ollama interface while routing to HF.

Keeping this adapter avoids invasive changes in the policy modules. ``base_urls``
is intentionally ignored because inference is performed by the HF router.
"""

from typing import List

from hf_client import _sa_call_hf


def _sa_call_ollama(
    model: str,
    prompt: str,
    base_urls: List[str],
    force_json: bool = True,
    options: dict = None,
    return_metadata: bool = False,
):
    del base_urls
    return _sa_call_hf(model, prompt, force_json=force_json, options=options, return_metadata=return_metadata)
