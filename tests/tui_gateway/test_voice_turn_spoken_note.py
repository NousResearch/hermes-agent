"""A Desktop chained Voice Chat turn (``prompt.submit`` with ``voice_turn: true``) reaches the model
with the spoken-reply note on its user message; a typed turn in the same session does not.

A real agent talks HTTP to a loopback provider, so the assertion is on the request the model saw.
"""

from __future__ import annotations

import time

import pytest

from agent.voice_turn_route import VOICE_TURN_NOTE
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests.tui_gateway import test_tui_gateway_server as _base
from tui_gateway import server


def _last_user_text(body: dict) -> str:
    content = next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
    return content if isinstance(content, str) else "".join(p.get("text", "") for p in content)


def _wait_until_idle(session: dict) -> None:
    deadline = time.monotonic() + 30
    while session.get("running") and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not session.get("running"), "the turn never finished"


@pytest.mark.parametrize("voice_first", [True, False])
def test_only_the_voice_turn_carries_the_spoken_reply_note(tmp_path, monkeypatch, voice_first):
    with FakeLLMServer([Text("one"), Text("two")]) as llm:
        home = write_hermes_home(tmp_path / ".hermes", llm.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(
            model="fake-model", provider="custom", base_url=llm.base_url, api_key="sk-fake-e2e",
            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
        )
        monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
        monkeypatch.setattr(server, "_get_db", lambda: None)
        server._sessions["sid_voice_note"] = _base._session(agent=agent)
        try:
            for voice_turn in (voice_first, not voice_first):
                params = {"session_id": "sid_voice_note", "text": "what's the weather in Lisbon"}
                if voice_turn:
                    params["voice_turn"] = True
                resp = server.handle_request({"id": "1", "method": "prompt.submit", "params": params})
                assert resp is not None and resp.get("result"), resp
                _wait_until_idle(server._sessions["sid_voice_note"])
        finally:
            server._sessions.pop("sid_voice_note", None)

        users = [_last_user_text(body) for body in llm.main_requests()]
        assert [VOICE_TURN_NOTE in text for text in users] == [voice_first, not voice_first]
        assert all("what's the weather in Lisbon" in text for text in users)


def test_voice_turn_starts_with_the_answer_instead_of_a_spoken_preamble(tmp_path, monkeypatch):
    """Desktop speaks its own acknowledgement while the model works; a model-written "I'll check that
    now." on top of it was a second filler for the same wait."""
    with FakeLLMServer([Text("one")]) as llm:
        home = write_hermes_home(tmp_path / ".hermes", llm.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(
            model="fake-model", provider="custom", base_url=llm.base_url, api_key="sk-fake-e2e",
            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
        )
        monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
        monkeypatch.setattr(server, "_get_db", lambda: None)
        server._sessions["sid_voice_preamble"] = _base._session(agent=agent)
        try:
            params = {"session_id": "sid_voice_preamble", "text": "what is 17 times 23", "voice_turn": True}
            resp = server.handle_request({"id": "1", "method": "prompt.submit", "params": params})
            assert resp is not None and resp.get("result"), resp
            _wait_until_idle(server._sessions["sid_voice_preamble"])
        finally:
            server._sessions.pop("sid_voice_preamble", None)

        (user,) = [_last_user_text(body).lower() for body in llm.main_requests()]
        assert "before your first tool call" not in user
        assert "do not announce what you are about to do" in user
        assert "start with the answer" in user
