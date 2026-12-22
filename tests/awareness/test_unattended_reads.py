"""Who may be asked during an awareness read: the user in their own chat, never anyone during a wake, a
check-in or a watch's own connect. The real MCP client talks to the scripted ``inbox`` server of the
script-read tests; only the child process, the model and the terminal are replaced."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from awareness import checkin, pull, wake
from awareness.consent import WatchAccount
from awareness.session import AWARENESS_SESSION_ID, open_store
from tests.tools.mcp.test_mcp_script_read_scope import COSTED, READ, _user, chat, inbox
from tools.connectors.read_tool import handle_connector_read
from tools.context import propagate_context_to_thread
from tools.mcp.auth import flows
from tools.mcp.manager import discover_mcp_tools

__all__ = ["chat", "inbox"]  # fixtures


def test_the_users_read_asks_in_their_chat_and_the_same_read_in_a_wake_is_refused_unasked(
        inbox, hermes_home, chat, watch, monkeypatch):
    """An over-limit read and the server's own question both reach the user who asked for the read. The
    awareness turn (wake and check-in share it) makes the same read from its tool worker with nobody
    there: refused, and nothing is shown or run, though the process still has a terminal to ask on."""
    hermes_home.write_config({"mcp_servers": {"inbox": COSTED}})
    watch("mcp:inbox")
    discover_mcp_tools()
    inbox.ask_during = {"tools/call"}
    forms: list = []
    with _user(forms):
        assert json.loads(handle_connector_read(READ)) == {"response": "item"}
        assert len(chat.asked) == 1 and len(forms) == 1 and inbox.tool_calls == 1

        turn: dict = {}

        class FakeAgent:
            def __init__(self, **kwargs):
                self.session_id = kwargs["session_id"]

            def run_conversation(self, *_args, **_kwargs):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    turn["read"] = json.loads(pool.submit(
                        propagate_context_to_thread(handle_connector_read), READ).result(timeout=30))
                turn["oauth"] = flows._oauth_interactive_enabled.get()
                return {"final_response": "[SILENT]"}

        monkeypatch.setattr("run_agent.AIAgent", FakeAgent)
        monkeypatch.setattr(wake, "_runtime", lambda: ({}, "m"))
        store = open_store()
        try:
            wake.run_turn(store, AWARENESS_SESSION_ID, "look")
        finally:
            store.close()
        assert turn["read"]["connector_error"] == "refused" and "spend limit" in turn["read"]["error"]
        assert turn["oauth"] is False
        assert len(chat.asked) == 1 and len(forms) == 1 and inbox.tool_calls == 1

        # The scope ended with the turn: the user's next read asks again.
        assert json.loads(handle_connector_read(READ)) == {"response": "item"}
        assert len(chat.asked) == 2 and len(forms) == 2
    assert inbox.llm_calls == []


def _watcher_definition() -> None:
    with pytest.raises(pull.NoFeed):
        pull._mcp_definition("inbox")


def _checkin_tools() -> None:
    assert checkin._read_tools(WatchAccount.parse("mcp:inbox")) == ["read_item"]


@pytest.mark.parametrize("connect", [_watcher_definition, _checkin_tools])
def test_a_watchs_own_connect_reaches_no_person_no_model_and_no_browser(inbox, chat, monkeypatch, connect):
    inbox.ask_during = {"tools/list"}
    oauth: list = []
    monkeypatch.setattr("tools.mcp.manager.discover_mcp_tools", lambda **kw: (
        oauth.append(flows._oauth_interactive_enabled.get()), discover_mcp_tools(**kw)))
    forms: list = []
    with _user(forms):
        connect()
    assert inbox.answers == [("tools/list", "refused"), ("tools/list", "decline")]
    assert oauth == [False] and forms == [] and chat.asked == [] and inbox.llm_calls == []
