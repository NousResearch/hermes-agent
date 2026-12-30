"""A real gateway: a one-to-one messaging chat asks a teammate with ``message_agent`` and the teammate's
answer comes back to that chat, also after ``/new`` (``agent.bot_mode_messaging_dms``, #168594)."""

from __future__ import annotations

import pytest

from tests.e2e.core.chaos._gateway_harness import GatewayProc
from tests.e2e.core.chaos._helpers import chaos_config, new_tag
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall

DEADLINE_S = 120.0
CHAT = "owner-dm"


def _script(record):
    body = record["body"]
    last = body["messages"][-1]
    text = str(last.get("content") or "")
    if last["role"] == "tool":
        return Text("handed over")
    if "Message from 🤖" in text and "PING" in text:
        return Text("PONG-FROM-PEER")
    if "PONG-FROM-PEER" in text:  # the completion notification that wakes the sender
        return Text("RELAYED: PONG-FROM-PEER")
    if any(t["function"]["name"] == "message_agent" for t in body.get("tools") or ()):
        return ToolCall("message_agent", {"target": "peer", "message": "PING"})
    return Text("NO-TEAMMATE-TOOL")


@pytest.fixture
def gateway(tmp_path, request):
    srv = FakeLLMServer(script=_script, aux=_script)
    srv.start()
    gw = GatewayProc(tmp_path, srv.base_url, tag=new_tag())
    config = gw.hermes_home / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace(
        "agent:\n", f"agent:\n  bot_mode_messaging_dms: {request.param}\n", 1), encoding="utf-8")
    peer = gw.hermes_home / "profiles" / "peer"
    peer.mkdir(parents=True)
    (peer / "config.yaml").write_text(chaos_config(srv.base_url), encoding="utf-8")
    (peer / ".env").write_text("OPENAI_API_KEY=sk-fake-peer\n", encoding="utf-8")
    (peer / "profile.yaml").write_text("ui_meta: {hermes-bots: {title: Reviewer}}\n", encoding="utf-8")
    try:
        gw.start()
        yield gw
    finally:
        gw.stop()
        srv.stop()


def _expect(gw, text, since):
    sent = gw.wait_for(lambda e: e.ev == "send" and text in (e.data.get("text") or ""), DEADLINE_S, text, since=since)
    assert sent is not None, f"{text!r} never sent; got {gw.sends_since(since)}\n{gw.log_tail()}"
    assert sent.data.get("chat") == CHAT


@pytest.mark.parametrize("gateway", ["true"], indirect=True)
def test_teammate_reply_returns_to_the_originating_dm_also_after_new(gateway):
    for reset in (False, True):
        if reset:
            since = gateway.mark()
            msg = gateway.send_user("/new", chat=CHAT)
            assert gateway.wait_for(lambda e: e.ev == "complete" and e.data.get("id") == msg, DEADLINE_S, "/new", since=since)
        since = gateway.mark()
        gateway.send_user("ask the reviewer", chat=CHAT)
        _expect(gateway, "RELAYED: PONG-FROM-PEER", since)


@pytest.mark.parametrize("gateway", ["false"], indirect=True)
def test_without_the_opt_in_the_dm_has_no_teammate_tool(gateway):
    since = gateway.mark()
    gateway.send_user("ask the reviewer", chat=CHAT)
    _expect(gateway, "NO-TEAMMATE-TOOL", since)
