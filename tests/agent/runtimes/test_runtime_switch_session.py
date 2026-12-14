"""One session switching Hermes -> Codex -> Hermes -> Codex keeps one transcript and never reuses a stale thread.

Real ``AIAgent``, real session storage and the real ``CodexAppServerSession`` (its JSON-RPC client is a stand-in that
answers ``thread/start`` / ``thread/resume`` and records them); the Hermes turns' model call is the stand-in
(``_interruptible_api_call``). The switch is the in-place ``AIAgent.switch_model`` the CLI and TUI apply for
``/model --runtime``; the gateway's evict-and-rebuild path is the second test.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.transports import codex_app_server_session as session_mod
from agent.transports.codex_app_server_session import CodexAppServerSession, TurnResult
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import transcript_rows

SID = "sess-runtime-switch"
SEED_HEADER = "Prior conversation from this Hermes session"


class _WireClient:
    """App-server stand-in: ``thread/start`` -> a fresh id, ``thread/resume`` -> the requested id."""

    instances: "list[_WireClient]" = []
    counter = 0

    def __init__(self, **kwargs):
        self.requests: list[tuple[str, dict]] = []
        self.closed = False
        _WireClient.instances.append(self)

    def initialize(self, **kwargs):
        return {}

    def request(self, method, params=None, timeout=30.0):
        params = params or {}
        self.requests.append((method, params))
        if method == "thread/resume":
            return {"thread": {"id": params["threadId"]}}
        _WireClient.counter += 1
        return {"thread": {"id": f"thread-{_WireClient.counter}"}}

    def close(self):
        self.closed = True


def _codex_turn(self, user_input, **kwargs):
    return TurnResult(final_text=f"codex: {user_input}", thread_id=self._thread_id, turn_id="turn-1",
                      projected_messages=[{"role": "assistant", "content": f"codex: {user_input}"}])


@pytest.fixture
def db(monkeypatch, tmp_path):
    monkeypatch.setattr(session_mod, "CodexAppServerClient", _WireClient)
    monkeypatch.setattr(CodexAppServerSession, "run_turn", _codex_turn)
    _WireClient.instances, _WireClient.counter = [], 0
    store = open_persistence(profile_scope(home=Path(tmp_path)))
    yield store
    store.close()


def _agent(db, api_mode):
    from run_agent import AIAgent
    with patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="stub", base_url="https://stub.invalid/v1", provider="openai", model="gpt-5.5",
                        api_mode=api_mode, quiet_mode=True, skip_context_files=True, skip_memory=True,
                        persistence=db, session_id=SID)
    agent._spawn_background_review = lambda **kw: None
    return agent


class _HermesModel:
    """The Hermes loop's model call: answers each request and keeps the messages it was sent."""

    def __init__(self):
        self.sent: list[list[dict]] = []

    def __call__(self, api_kwargs):
        self.sent.append(list(api_kwargs.get("messages") or []))
        text = f"hermes: {self.sent[-1][-1]['content']}"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None),
                                                        finish_reason="stop")], model="gpt-5.5", usage=None)


def _switch(agent, api_mode):
    with patch("agent.process_bootstrap.OpenAI"):
        agent.switch_model(new_model=agent.model, new_provider=agent.provider, api_key="stub",
                           base_url="https://stub.invalid/v1", api_mode=api_mode)


def _texts(db):
    return [(row["role"], row["content"]) for row in transcript_rows(db, SID)]


def _thread_calls(client):
    return [(method, params.get("threadId")) for method, params in client.requests if method.startswith("thread/")]


def test_hermes_codex_hermes_codex_on_one_live_agent(db):
    agent, model = _agent(db, "chat_completions"), _HermesModel()
    history: list = []
    with patch.object(agent, "_interruptible_api_call", side_effect=model):
        history = agent.run_conversation("one", conversation_history=history)["messages"]

        _switch(agent, "codex_app_server")
        history = agent.run_conversation("two", conversation_history=history)["messages"]
        first = _WireClient.instances[0]
        start = dict(first.requests)["thread/start"]
        # A thread started on a session with history is seeded from the transcript, the Hermes turn included.
        assert SEED_HEADER in start["developerInstructions"] and "hermes: one" in start["developerInstructions"]
        assert db.sessions.get_model_config_value(SID, "codex_thread_id") == "thread-1"

        _switch(agent, "chat_completions")
        history = agent.run_conversation("three", conversation_history=history)["messages"]
        # The first Hermes turn after Codex closed the app-server and dropped the binding its thread no longer earns.
        assert first.closed and db.sessions.get_model_config_value(SID, "codex_thread_id") is None
        # Hermes reads the Codex turn from the shared transcript, once.
        assert [m["content"] for m in model.sent[-1] if m["role"] != "system"].count("codex: two") == 1

        _switch(agent, "codex_app_server")
        agent.run_conversation("four", conversation_history=history)

    second = _WireClient.instances[1]
    # Never a resume of the thread that missed turn three: a new thread, seeded with everything so far.
    assert _thread_calls(second) == [("thread/start", None)]
    seed = dict(second.requests)["thread/start"]["developerInstructions"]
    assert all(text in seed for text in ("hermes: one", "codex: two", "hermes: three"))
    assert db.sessions.get_model_config_value(SID, "codex_thread_id") == "thread-2"
    assert _texts(db) == [("user", "one"), ("assistant", "hermes: one"), ("user", "two"), ("assistant", "codex: two"),
                          ("user", "three"), ("assistant", "hermes: three"), ("user", "four"),
                          ("assistant", "codex: four")]


def test_rebuilt_agents_hand_the_session_over_and_a_turnless_round_trip_keeps_the_thread(db):
    """The gateway evicts the cached agent on a switch and builds the next one for the session from its stored
    transcript: the same hand-over happens on the first turn of the agent built for the other runtime."""
    def history():
        return [{"role": role, "content": content} for role, content in _texts(db)]

    codex = _agent(db, "codex_app_server")
    codex.run_conversation("one", conversation_history=[])
    codex.close()
    # Codex -> Hermes -> Codex with no Hermes turn in between: the stored thread is still the session's latest.
    again = _agent(db, "codex_app_server")
    again.run_conversation("two", conversation_history=history())
    again.close()
    assert _thread_calls(_WireClient.instances[1]) == [("thread/resume", "thread-1")]

    hermes, model = _agent(db, "chat_completions"), _HermesModel()
    with patch.object(hermes, "_interruptible_api_call", side_effect=model):
        hermes.run_conversation("three", conversation_history=history())
    assert db.sessions.get_model_config_value(SID, "codex_thread_id") is None

    back = _agent(db, "codex_app_server")
    back.run_conversation("four", conversation_history=history())
    assert _thread_calls(_WireClient.instances[2]) == [("thread/start", None)]
    assert "hermes: three" in dict(_WireClient.instances[2].requests)["thread/start"]["developerInstructions"]
    assert [content for _, content in _texts(db)] == [
        "one", "codex: one", "two", "codex: two", "three", "hermes: three", "four", "codex: four"]
