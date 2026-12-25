"""Auxiliary calls to the ChatGPT Codex backend carry the owning session's cache-routing headers, and only there."""

from types import SimpleNamespace

import pytest

import agent.auxiliary_client as aux
from agent.context_compressor import ContextCompressor

CODEX = "https://chatgpt.com/backend-api/codex"
MODEL = "gpt-5.5"
MESSAGES = [{"role": "system", "content": "Summarize."}, {"role": "user", "content": "A fictional log."}]


class _Responses:
    def __init__(self):
        self.sent = []

    def create(self, **kwargs):
        self.sent.append(kwargs)
        item = SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="ok")])
        return iter([
            SimpleNamespace(type="response.output_item.done", item=item),
            SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed", id="r", usage=None)),
        ])


def _client(base_url=CODEX):
    responses = _Responses()
    return aux.CodexAuxiliaryClient(SimpleNamespace(responses=responses, base_url=base_url, api_key="fake"), MODEL), responses.sent


def _as_session(session_id, call):
    token = aux.set_runtime_main("openai-codex", MODEL, base_url=CODEX, session_id=session_id)
    try:
        call()
    finally:
        aux.reset_runtime_main(token)


@pytest.mark.parametrize("base_url,sends", [(CODEX, True), ("https://api.openai.com/v1", False), ("https://proxy.example/v1", False)])
def test_shared_client_sends_each_session_its_own_headers_and_only_to_codex(base_url, sends):
    client, sent = _client(base_url)
    for session_id in ("sess-A", "sess-B", ""):
        _as_session(session_id, lambda: client.chat.completions.create(model=MODEL, messages=MESSAGES))
    headers = [kwargs.get("extra_headers") or {} for kwargs in sent]
    expected = [
        {"session_id": session_id, "x-client-request-id": kwargs["prompt_cache_key"]} if sends and session_id else {}
        for session_id, kwargs in zip(("sess-A", "sess-B", ""), sent, strict=True)
    ]
    assert headers == expected


@pytest.mark.parametrize("summarize", [
    lambda c: c._call_summary_llm(MESSAGES, 0.0), lambda c: c._micro_summarize_one("user: hi"),
], ids=["compression", "micro"])
@pytest.mark.parametrize("base_url", [CODEX, "https://api.openai.com/v1"])
def test_compaction_scopes_keys_only_on_codex(monkeypatch, summarize, base_url):
    client, sent = _client(base_url)
    monkeypatch.setattr(aux, "_resolve_task_provider_model", lambda *_a, **_k: ("openai-codex", MODEL, None, None, None))
    monkeypatch.setattr(aux, "_get_cached_client", lambda *_a, **_k: (client, MODEL))
    for session_id in ("sess-A", "sess-B"):
        compressor = ContextCompressor(MODEL, provider="openai-codex", base_url=CODEX, quiet_mode=True, config_context_length=200_000)
        compressor.bind_session_state(None, session_id)
        _as_session(session_id, lambda: summarize(compressor))
    first, second = sent
    assert (first["prompt_cache_key"] != second["prompt_cache_key"]) == (base_url == CODEX)
    expected = ["sess-A", "sess-B"] if base_url == CODEX else [None, None]
    assert [(kwargs.get("extra_headers") or {}).get("session_id") for kwargs in sent] == expected
