"""``middleware.llm_request`` veto withholds a prompt even when merged with an unanswered user message (#181940)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from agent.turn_context import PRE_LLM_BLOCK_WITHHELD_PROMPT, _withhold_blocked_prompt
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from session_rules.turns import withheld_prompt_text
from tests.fixtures.storage_read import conversation, transcript_rows

SECRET = "TOP-SECRET-TOKEN-181940"


class _Provider(BaseHTTPRequestHandler):
    chat_requests: list[dict] = []

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        if "messages" in req:
            type(self).chat_requests.append(req)
        if req.get("stream") is True:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, finish in (({"role": "assistant", "content": "OK"}, None), ({}, "stop")):
                chunk = {"id": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        body = json.dumps({
            "id": "m",
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a, **kw):
        pass


@pytest.fixture()
def provider_url():
    _Provider.chat_requests = []
    srv = HTTPServer(("127.0.0.1", 0), _Provider)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def _agent(provider_url: str, store, session_id: str = "s-merged"):
    from run_agent import AIAgent

    return AIAgent(
        api_key="test-key", base_url=provider_url, provider="openai-compat", model="test-model",
        max_iterations=4, enabled_toolsets=[], quiet_mode=True, skip_context_files=True,
        skip_memory=True, save_trajectories=False, platform="cli", session_db=store,
        persistence=store, session_id=session_id,
    )


def test_llm_request_veto_withholds_merged_prompt_from_db_and_next_provider_request(
    provider_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When history ends with an unanswered user message and ``middleware.llm_request`` vetoes
    the next turn, the blocked prompt's own DB row is rewritten to the withheld placeholder
    (leaving the unanswered row intact) so the next allowed turn never sends the blocked text."""
    from hermes_cli import plugins
    from tests.hermes_cli.plugin_host_support import _home_with_plugins

    source = """
from hermes_sdk import Plugin, middleware
plugin = Plugin()

@plugin.middleware(middleware.llm_request)
def check(ctx, event):
    if event.task_id == 'block-me':
        return middleware.BlockRequest(message='Blocked by middleware')
"""
    home = _home_with_plugins(tmp_path, monkeypatch, {"policy-veto": source}, isolation="in_process")
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        with open_persistence(profile_scope(home=home)) as store:
            store.sessions.create(NewSession(session_id="s-merged", source="cli"))
            store.messages.append("s-merged", NewMessage(role="user", content="earlier unanswered question"))

            hist_before = conversation(store, "s-merged")
            agent1 = _agent(provider_url, store)
            try:
                res1 = agent1.run_conversation(
                    f"do not send {SECRET}", conversation_history=hist_before, task_id="block-me",
                )
            finally:
                agent1.close()

            assert not _Provider.chat_requests
            assert res1["final_response"] == "Blocked by middleware"
            assert res1["api_calls"] == 0 and res1["failed"] is False

            rows = transcript_rows(store, "s-merged")
            assert [(r["role"], r["content"]) for r in rows] == [
                ("user", "earlier unanswered question"),
                ("user", PRE_LLM_BLOCK_WITHHELD_PROMPT),
                ("assistant", "Blocked by middleware"),
            ]
            conv = conversation(store, "s-merged")
            assert withheld_prompt_text(conv[1]) == f"do not send {SECRET}"

            agent2 = _agent(provider_url, store)
            try:
                res2 = agent2.run_conversation("allowed follow up", conversation_history=conv, task_id="allow-me")
            finally:
                agent2.close()

            assert res2["final_response"] == "OK"
            assert len(_Provider.chat_requests) == 1
            wire = json.dumps(_Provider.chat_requests[0]["messages"])
            assert SECRET not in wire
            assert "earlier unanswered question" in wire
            assert PRE_LLM_BLOCK_WITHHELD_PROMPT in wire
    finally:
        manager.unload()


def test_withhold_falls_back_to_message_uid_when_staged_lacks_row_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even without ``_row_id`` on the merged dict or staged dict, ``_withhold_blocked_prompt``
    locates and rewrites the blocked turn's DB row by ``_current_turn_message_uid``."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    from run_agent import AIAgent

    typed = f"secret ask {SECRET}"
    store = open_persistence(profile_scope(home=tmp_path), eager=True)
    try:
        store.sessions.create(NewSession(session_id="s-uid", source="cli"))
        store.messages.append("s-uid", NewMessage(role="user", content="earlier", message_uid="uid-1"))
        store.messages.append("s-uid", NewMessage(role="user", content=typed, message_uid="uid-2"))
        agent = AIAgent(
            api_key="test-key", base_url="http://127.0.0.1:9/v1", provider="openai-compat", model="test-model",
            enabled_toolsets=[], quiet_mode=True, skip_context_files=True, skip_memory=True,
            save_trajectories=False, platform="cli", persistence=store, session_id="s-uid",
        )
        try:
            agent._current_turn_message_uid = "uid-2"
            agent._current_turn_staged = None
            merged = {
                "role": "user",
                "content": f"earlier\n\n{typed}",
                "message_uid": "uid-1",
                "_absorbed_message_uids": ["uid-2"],
                "_merged_turn_prefix": "earlier",
            }
            _withhold_blocked_prompt(agent, merged, typed)
        finally:
            agent.close()

        stored = [m.as_openai_message() for m in store.messages.read_conversation("s-uid")]
        assert [(m["role"], m["content"]) for m in stored] == [
            ("user", "earlier"),
            ("user", PRE_LLM_BLOCK_WITHHELD_PROMPT),
        ]
        assert withheld_prompt_text(stored[1]) == typed
    finally:
        store.close()
