"""A `--max-budget-usd` turn makes no paid call its ceiling does not tally, and a turn refused before
anything is sent leaves a resumed history as it was."""
from __future__ import annotations

import sqlite3
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest


@pytest.mark.parametrize("ceiling", [None, 2.0])
def test_budgeted_turn_never_starts_the_model_title_call(ceiling, monkeypatch):
    from agent import title_generator, turn_context
    from agent.spend_ceiling import bind

    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    monkeypatch.setattr(title_generator, "_auto_title_enabled", lambda: True)
    monkeypatch.setattr(title_generator, "_model_title_upgrade_enabled", lambda: True)
    monkeypatch.setattr(title_generator, "title_upgrade_must_wait_for_turn", lambda _rt: True)  # never started
    spawned = []
    monkeypatch.setattr("agent.memory_provider.spawn_context_thread",
                        lambda *a, **k: spawned.append(a) or SimpleNamespace(ident=None))
    agent = SimpleNamespace(platform="tui", session_id="s1", model="unknown-model", provider="custom",
                            base_url="http://127.0.0.1:9/v1", api_key="k", api_mode="chat_completions",
                            _session_db=MagicMock(), _session_db_created=True)
    agent._session_db.get_session_title.return_value = ""
    bind(agent, ceiling, True)
    turn_context._maybe_title_session_at_turn_start(agent, [{"role": "user", "content": "Fix the login page"}])
    assert bool(spawned) is (ceiling is None)


class _RecordingMemory:
    def __init__(self):
        self.calls: list[str] = []

    def __getattr__(self, name):
        def _record(*_a, **_k):
            self.calls.append(name)
            return ""
        return _record


@pytest.mark.parametrize("runtime", ["strict_unpriced", "codex_app_server"])
def test_turn_refused_before_send_leaves_no_trace(runtime, monkeypatch, tmp_path):
    """Nothing was sent, so nothing is kept: no memory provider sees the prompt, SQLite never stores it,
    and neither the returned history nor its stored replay suffix carries it or re-plays an older answer."""
    from agent.spend_ceiling import bind
    from hermes_cli.gateway_agent import GatewayAgent, _Turn
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from session_rules.results import compact_result

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("agent.usage_pricing.has_known_pricing", lambda *a, **k: False)
    db = open_persistence(profile_scope(home=tmp_path / "home"))
    agent = AIAgent(api_key="k", base_url="http://127.0.0.1:9/v1", provider="openai-compat", model="test-model",
                    max_iterations=3, enabled_toolsets=["todo"], quiet_mode=True, skip_context_files=True,
                    skip_memory=True, platform="cli", session_db=db, persistence=db)
    agent._memory_manager = memory = _RecordingMemory()
    if runtime == "codex_app_server":
        agent.api_mode = "codex_app_server"
    bind(agent, 1.0, runtime == "strict_unpriced")
    history = [{"role": "user", "content": "earlier ask"}, {"role": "assistant", "content": "earlier answer"}]

    result = agent.run_conversation("SECRET prompt", conversation_history=list(history), task_id="t")

    assert result["spend_ceiling"]["stop"] in ("unpriced", "unenforceable") and result["api_calls"] == 0
    assert not {"sync_all", "queue_prefetch_all", "prefetch_all", "on_turn_start"} & set(memory.calls)
    stored_text = []
    for path in (tmp_path / "home").rglob("*.db"):
        with sqlite3.connect(path) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='messages'").fetchone():
                stored_text += [str(c) for (c,) in conn.execute("SELECT content FROM messages")]
    assert stored_text is not None and not any("SECRET" in c for c in stored_text), "the unsent prompt was stored"
    assert [(m["role"], m["content"]) for m in result["messages"]] == [(m["role"], m["content"]) for m in history]
    stored = compact_result({"result": result}, user_message="SECRET prompt")["result"]
    assert stored["messages"] == [], "the previous turn's answer replays as the refused turn's output"
    client = object.__new__(GatewayAgent)
    client.__dict__.update(_session_id="s-1", _turn=None, _pending_cli_user_message=None)
    out = client._result(list(history), "SECRET prompt", {"_receipt": {"outcome": "complete", "result": stored}},
                         _Turn("s-1"))
    assert out["messages"] == history, "the CLI rebuilt the unsent prompt into its history"


def test_unenforceable_refusal_returns_the_resumed_history(monkeypatch):
    from agent import conversation_loop
    from agent.spend_ceiling import bind

    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "answer"}]
    agent = SimpleNamespace(api_mode="codex_app_server", model="gpt-5", session_estimated_cost_usd=0.0,
                            session_api_calls=0)
    bind(agent, 1.0, False)
    monkeypatch.setattr("agent.agent_runtime_helpers.note_turn_persisted", lambda _a: None)
    s: Any = SimpleNamespace(conversation_history=history, messages=[*history, {"role": "user", "content": "new"}],
                             current_turn_user_idx=len(history))
    result = conversation_loop._turn_without_loop(agent, s, "")
    assert result is not None
    assert result["spend_ceiling"]["stop"] == "unenforceable"
    assert result["messages"] == history
