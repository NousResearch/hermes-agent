"""Helper calls to the ChatGPT Codex backend carry the cache-routing headers the main call sends, and only there."""

from types import SimpleNamespace

import pytest

from agent import auxiliary_client as aux
from agent.transports.codex import ResponsesApiTransport

CODEX = "https://chatgpt.com/backend-api/codex"
MESSAGES = [{"role": "system", "content": "Advise."}, {"role": "user", "content": "hi"}]


@pytest.mark.parametrize("base_url, to_codex", [(CODEX, True), ("https://api.openai.com/v1", False)])
def test_helper_call_sends_the_main_calls_cache_headers(base_url, to_codex):
    main = ResponsesApiTransport().build_kwargs(
        model="gpt-5.5", messages=MESSAGES, tools=None, session_id="sess-A", base_url=CODEX, is_codex_backend=True)
    adapter = aux._CodexCompletionsAdapter(SimpleNamespace(base_url=base_url), "gpt-5.5")
    token = aux.set_runtime_main("openai-codex", "gpt-5.5", base_url=CODEX, session_id="sess-A")
    try:
        helper, _, _ = adapter._build_responses_kwargs({"messages": MESSAGES, "extra_headers": {"X-Mine": "1"}})
    finally:
        aux.reset_runtime_main(token)
    assert main["extra_headers"]["session_id"] == "sess-A"
    assert helper["extra_headers"] == {**(main["extra_headers"] if to_codex else {}), "X-Mine": "1"}
