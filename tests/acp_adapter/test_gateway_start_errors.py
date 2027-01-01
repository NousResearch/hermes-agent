"""A request that fails before a turn runs reaches the editor with its reason, not as a bare "Internal error"."""
from unittest.mock import AsyncMock

import pytest

from hermes_cli.gateway_client import NOT_SENT, GatewayClientError, GatewayRPCError, GatewayUnavailableError
from tests.acp_adapter.test_gateway_prompt_content import _dispatch, _dispatched_agent

PROMPT = ("session/prompt", {"sessionId": "s", "prompt": [{"type": "text", "text": "hi"}]})
NEW = ("session/new", {"cwd": "/", "mcpServers": []})
STARTING = GatewayUnavailableError("Gateway starting: deadline", "starting", "deadline")
MAYBE = "may already have reached it"


@pytest.mark.asyncio
@pytest.mark.parametrize("request_, failing, error, code, says, never_says", [
    (PROMPT, "submit", TimeoutError(), "gateway_timeout", MAYBE, "not sent"),
    (PROMPT, "submit", GatewayRPCError("storage_unavailable"), "storage_unavailable", MAYBE, "not accept"),
    (PROMPT, "submit", GatewayRPCError("session_busy"), "session_busy", "did not accept", "may already"),
    (PROMPT, "submit", GatewayClientError(NOT_SENT), "gateway_connection", "nothing was sent", "may already"),
    (PROMPT, "accepted", GatewayClientError("session_replay_gap"), "session_replay_gap", MAYBE, "not accept"),
    (PROMPT, "repeat-submit", GatewayClientError(NOT_SENT), "gateway_connection", MAYBE, "nothing was sent"),
    (PROMPT, "repeat-connect", STARTING, "gateway_unavailable", MAYBE, "try again"),
    (PROMPT, "connect", TimeoutError(), "gateway_timeout", "was not sent", "may already"),
    (PROMPT, "connect", STARTING, "gateway_unavailable", "was not sent", "deadline"),
    (("session/prompt", {**PROMPT[1], "sessionId": "gone"}), None, None, "not_found", "cannot find this chat", "not_found"),
    (NEW, "connect", GatewayRPCError("request_failed"), "config_invalid", "config.yaml has a formatting error", "message"),
], ids=["no-answer-after-sending", "storage-failed-after-sending", "busy", "closing-socket", "replay-gap",
        "repeat-on-closing-socket", "repeat-cannot-reconnect", "no-answer-before-sending", "gateway-not-ready",
        "unknown-session", "broken-config"])
async def test_a_failed_start_says_why_and_whether_the_message_was_sent(
        tmp_path, monkeypatch, request_, failing, error, code, says, never_says):
    agent, connection, wire = _dispatched_agent(tmp_path, monkeypatch)
    (tmp_path / "config.yaml").write_text("model: [unclosed\n" if code == "config_invalid" else "", encoding="utf-8")
    repeat, _, step = (failing or "").rpartition("-")
    try:
        if repeat:  # the first send got no answer: Hermes may hold it, whatever happens to the repeat
            agent._gateway.rpc = AsyncMock(side_effect=TimeoutError())
            await _dispatch(connection, *request_)
        if step == "submit":
            agent._gateway.rpc = AsyncMock(side_effect=error)
        elif step == "connect":
            agent._client = AsyncMock(side_effect=error)
        elif step == "accepted":
            agent._after_ack = AsyncMock(side_effect=error)
        rpc_code, _result = await _dispatch(connection, *request_)
    finally:
        await connection.close()
    answer = wire.frames[-1]["error"]
    assert rpc_code == answer["code"] == -32603
    assert says in answer["message"] and never_says not in answer["message"], answer
    surface = answer["data"]["error_surface"]
    assert (surface["layer"], surface["code"], surface["message"]) == ("gateway", code, answer["message"])
    if says == MAYBE:
        assert surface["retryable"] is False  # a client must not resend it by itself
    assert answer["data"]["details"] == (str(error or "not_found") or answer["message"])
