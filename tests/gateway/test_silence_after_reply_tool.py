"""A bare silence marker after a reply-delivering tool posted the answer ends the turn silently.

Some deployments answer the user through an MCP tool (a support/ticket poster that writes into the
same chat thread) and then end the turn with ``[SILENT]``. Without this rule the gateway sees a
marker-only final on a human turn and posts "The model returned only a silence marker for a message
that needed a reply" right under the answer the tool just delivered.

``delivers_reply: true`` on an MCP server opts its tools in: a successful call marks the turn
(``reply_delivered_by_tool``), and the silence verdict honours it for healthy turns only. Failed,
partial, interrupted or errored turns keep the notice; servers without the key are unchanged.
"""

import pytest

from gateway.run_turn import _unexpected_silence_reply
from tests.gateway.test_gateway_silence_tokens import _runner
from tests.gateway.test_platform_allow_silence import _event, _live, _queued, _result, _slack_source
from tools.mcp.manager import _store as _mcp_store
from tools.mcp.manager import _set_reply_delivering, is_mcp_tool_reply_delivering
from tools.mcp.models import ServerSpec


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_expected", [None, True])
async def test_marker_after_tool_delivered_reply_stays_silent(monkeypatch, tmp_path, reply_expected):
    runner = _runner(monkeypatch, tmp_path)

    sent = await _live(runner, _event(_slack_source(), reply_expected=reply_expected),
                       _result(final_response="[SILENT]", reply_delivered_by_tool=True))

    assert sent == ""


@pytest.mark.asyncio
async def test_marker_without_tool_delivery_keeps_the_notice(monkeypatch, tmp_path):
    runner = _runner(monkeypatch, tmp_path)

    assert await _live(runner, _event(_slack_source()), _result(final_response="[SILENT]")) \
        == _unexpected_silence_reply()


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["partial", "interrupted", "error"])
async def test_unhealthy_turn_keeps_the_notice_even_after_tool_delivery(monkeypatch, tmp_path, flag):
    runner = _runner(monkeypatch, tmp_path)

    sent = await _live(runner, _event(_slack_source()),
                       _result(final_response="[SILENT]", reply_delivered_by_tool=True, **{flag: True}))

    assert sent == _unexpected_silence_reply()


@pytest.mark.asyncio
async def test_queued_first_response_honours_tool_delivery(monkeypatch, tmp_path):
    runner = _runner(monkeypatch, tmp_path)

    assert await _queued(runner, _slack_source(), _result(reply_delivered_by_tool=True), reply_expected=True) is None
    assert await _queued(runner, _slack_source(), _result(), reply_expected=True) == _unexpected_silence_reply()


def test_delivers_reply_marks_only_opted_in_servers():
    tool, other = "mcp__pytest_support__post", "mcp__pytest_other__post"
    with _mcp_store.lock:
        _mcp_store.tool_server_names[tool] = "pytest_support"
        _mcp_store.tool_server_names[other] = "pytest_other"
        _set_reply_delivering("pytest_support", {"delivers_reply": True})
        _set_reply_delivering("pytest_other", {})
    try:
        assert is_mcp_tool_reply_delivering(tool) is True
        assert is_mcp_tool_reply_delivering(other) is False
        assert is_mcp_tool_reply_delivering("terminal") is False
        with _mcp_store.lock:
            _set_reply_delivering("pytest_support", {"delivers_reply": False})
        assert is_mcp_tool_reply_delivering(tool) is False
    finally:
        with _mcp_store.lock:
            _mcp_store.reply_delivering.discard("pytest_support")
            for name in (tool, other):
                _mcp_store.tool_server_names.pop(name, None)


def test_delivers_reply_is_a_view_policy_key():
    """Toggling the key hot-swaps the policy; it must not force a server reconnect."""
    base = {"command": "python3", "args": ["server.py"]}
    off, on = ServerSpec.from_config("s", base), ServerSpec.from_config("s", {**base, "delivers_reply": True})
    assert on.view_policy.delivers_reply is True and off.view_policy.delivers_reply is False
    assert on.transport_identity == off.transport_identity
