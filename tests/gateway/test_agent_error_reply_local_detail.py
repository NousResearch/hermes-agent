"""A turn that raises on the gateway keeps its real cause for a local client (CLI, TUI, Desktop),
whose panel otherwise read ``Details: ⚠️ Something went wrong and I couldn't finish this reply.``
Messaging platforms keep the sanitized apology: raw exception text never reaches a chat."""

import asyncio
from types import SimpleNamespace

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_results import execution_result


def _committed_error(platform, err=None, agent=None):
    runner = object.__new__(GatewayRunner)

    async def stop_typing(event, source):
        return None

    runner._hmwa_stop_typing_for_turn = stop_typing
    runner._session_state = lambda key: SimpleNamespace(turn=SimpleNamespace(agent=agent))
    source = SessionSource(platform=platform, chat_id="c", user_id="u")
    prepared = runner._PreparedTurn([], "", None, None, None, None)
    err = err or ImportError("The 'anthropic' package is required for the Anthropic provider: restart Hermes")
    captured = {}
    token = execution_result.set(captured)
    try:
        asyncio.run(runner._hmwa_agent_error_reply(
            err, MessageEvent(text="x", source=source), source, None, "k", prepared,
        ))
    finally:
        execution_result.reset(token)
    return captured["result"]["error"]


def test_local_client_sees_the_raised_cause_and_chat_keeps_the_apology():
    from hermes_cli.cli_chat_error_copy import chat_error_response

    panel = chat_error_response(_committed_error(Platform.LOCAL), provider="anthropic")
    assert "Details: ImportError: The 'anthropic' package is required" in panel, panel

    chat = _committed_error(Platform.TELEGRAM)
    assert "anthropic" not in chat and "ImportError" not in chat, chat


def test_a_storage_refusal_keeps_its_published_class_name_for_a_local_client():
    from persistence.core.errors import AuthorityRefusal

    assert _committed_error(Platform.LOCAL, AuthorityRefusal("session_busy")) == "RuntimeStoreError: session_busy"


def test_a_key_the_provider_repeats_is_masked_for_a_local_client():
    import httpx
    import openai

    key = "custom-token-" + "8a3f9cQ2" * 2
    request = httpx.Request("POST", "https://llm.example/v1", headers={"Authorization": f"Bearer {key}"})
    err = openai.AuthenticationError(f"bad key {key}", response=httpx.Response(401, request=request), body=None)
    assert _committed_error(Platform.LOCAL, err) == "AuthenticationError: bad key ***"
    agent = SimpleNamespace(provider="custom", api_key=key)  # an error that carries no request
    assert _committed_error(Platform.LOCAL, RuntimeError(f"bad key {key}"), agent) == "RuntimeError: bad key ***"


def test_a_refusal_that_repeats_the_agents_key_is_answered_without_it():
    key = "custom-token-" + "8a3f9cQ2" * 2
    runner = object.__new__(GatewayRunner)

    async def stop_typing(event, source):
        return None

    runner._hmwa_stop_typing_for_turn = stop_typing
    runner.session_store = None  # nothing to store: the turn has no message text
    agent = SimpleNamespace(provider="custom", api_key=key)
    runner._session_state = lambda session_key: SimpleNamespace(turn=SimpleNamespace(agent=agent))
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c", user_id="u")
    err = RuntimeError(f"Content Exists Risk (key {key})")
    err.status_code = 400
    reply = asyncio.run(runner._hmwa_agent_error_reply(
        err, MessageEvent(text="x", source=source), source, None, "k",
        runner._PreparedTurn([], "", None, None, None, None)))
    assert "Content Exists Risk (key ***)" in reply
