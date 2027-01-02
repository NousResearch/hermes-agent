"""Per-provider ``session_affinity_header`` (#86241, #104449).

A custom provider entry may name a header that carries Hermes' conversation id so a
session-aware proxy can correlate the requests of one agent loop. Off unless configured.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from agent import auxiliary_client as aux
from agent.chat_completion_helpers import build_api_kwargs
from run_agent import AIAgent

_MSGS = [{"role": "user", "content": "hello"}]
_BASE = "http://localhost:4000/v1"
_HEADER = "x-litellm-session-id"


def _agent(session_id, api_mode="chat_completions"):
    agent = AIAgent(
        api_key="test-key", base_url=_BASE, model="claude-3-5-sonnet", provider="litellm-lan",
        api_mode=api_mode, quiet_mode=True, skip_context_files=True, skip_memory=True,
        session_id=session_id,
    )
    agent._anthropic_base_url = _BASE
    return agent


def _providers(with_header: bool):
    entry = {"name": "litellm-lan", "provider_key": "litellm-lan", "base_url": _BASE}
    if with_header:
        entry["session_affinity_header"] = _HEADER
    return patch("hermes_cli.config.get_compatible_custom_providers", return_value=[entry])


def _aux_headers(session_id):
    token = aux.set_runtime_main("litellm-lan", "claude-3-5-sonnet", base_url=_BASE, session_id=session_id)
    try:
        return aux._build_call_kwargs("litellm-lan", "claude-3-5-sonnet", _MSGS, base_url=_BASE).get("extra_headers") or {}
    finally:
        aux._RUNTIME_MAIN_CONTEXT.reset(token)


def test_configured_header_carries_one_value_per_conversation_on_every_path():
    with _providers(True):
        chat = build_api_kwargs(_agent("sess-A"), _MSGS)["extra_headers"][_HEADER]
        anthropic = build_api_kwargs(_agent("sess-A", api_mode="anthropic_messages"), _MSGS)["extra_headers"][_HEADER]
        assert chat == anthropic == _aux_headers("sess-A")[_HEADER] == "sess-A"
        assert build_api_kwargs(_agent("sess-B"), _MSGS)["extra_headers"][_HEADER] == "sess-B"
        # A caller-pinned value is preserved.
        pinned = _agent("sess-A")
        pinned.request_overrides = {"extra_headers": {_HEADER: "pinned-by-caller"}}
        assert build_api_kwargs(pinned, _MSGS)["extra_headers"][_HEADER] == "pinned-by-caller"


def test_unconfigured_provider_sends_no_session_header():
    with _providers(False):
        for agent in (_agent("sess-A"), _agent("sess-A", api_mode="anthropic_messages")):
            headers = build_api_kwargs(agent, _MSGS).get("extra_headers") or {}
            assert _HEADER not in headers and "x-opencode-session" not in headers
        assert _HEADER not in _aux_headers("sess-A")


def test_extra_headers_name_the_conversation_and_the_person_on_every_path():
    """``{{session.id}}`` / ``{{user.id}}`` differ per request, so no client is built with them (#116779)."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from hermes_cli.config import get_custom_provider_extra_headers

    entry = {"name": "litellm-lan", "provider_key": "litellm-lan", "base_url": _BASE, "extra_headers": {
        "X-Team": "ops", "AH-Thread-Id": "{{session.id}}", "x-litellm-end-user-id": "{{ user.id }}",
        "x-portkey-metadata": '{"_user": "{{user.id}}", "chat": "{{session.id}}"}'}}

    def sent(user_id):
        tokens = set_session_vars(platform="slack", user_id=user_id)
        try:
            agents = [_agent("sess-A", mode) for mode in ("chat_completions", "anthropic_messages", "codex_responses")]
            return [build_api_kwargs(agent, _MSGS)["extra_headers"] for agent in agents] + [_aux_headers("sess-A")]
        finally:
            clear_session_vars(tokens)

    with patch("hermes_cli.config.get_compatible_custom_providers", return_value=[entry]):
        for headers in sent('U1"\r\nX-Admin: 1'):
            assert headers["AH-Thread-Id"] == "sess-A"
            assert headers["x-litellm-end-user-id"] == "U1%22%0D%0AX-Admin:%201"
            assert json.loads(headers["x-portkey-metadata"]) == {"_user": "U1%22%0D%0AX-Admin:%201", "chat": "sess-A"}
        for headers in sent(""):  # nobody to name
            assert "x-litellm-end-user-id" not in headers
            assert json.loads(headers["x-portkey-metadata"]) == {"_user": "", "chat": "sess-A"}
        assert get_custom_provider_extra_headers(_BASE) == {"X-Team": "ops"}


@pytest.mark.parametrize("order", [("tagged", "plain"), ("plain", "tagged")])
def test_placeholder_headers_stay_with_their_own_account(order):
    """Two accounts on one URL: only the one whose entry names the sender is told who it is, helper calls too."""
    from agent.auxiliary_client import _build_call_kwargs
    from gateway.session_context import clear_session_vars, set_session_vars

    entries = {
        "tagged": {"api": _BASE, "api_key": "sk-tagged", "extra_headers": {"x-user": "{{user.id}}"}},
        "plain": {"api": _BASE, "api_key": "sk-plain"}}
    config = {"providers": {name: entries[name] for name in order}}
    tokens = set_session_vars(platform="slack", user_id="U1")
    try:
        with patch("hermes_cli.config.load_config_readonly", return_value=config), \
                patch("agent.credential_pool.providers._load_config_safe", return_value=config):
            for name, expected in (("tagged", "U1"), ("plain", None)):
                agent = _agent("sess-A", "chat_completions")
                agent.requested_provider, agent.api_key = f"custom:{name}", f"sk-{name}"
                main = build_api_kwargs(agent, _MSGS)
                aux = _build_call_kwargs("custom", "m", _MSGS, base_url=_BASE, api_key=f"sk-{name}")
                assert [k.get("extra_headers", {}).get("x-user") for k in (main, aux)] == [expected] * 2
    finally:
        clear_session_vars(tokens)
