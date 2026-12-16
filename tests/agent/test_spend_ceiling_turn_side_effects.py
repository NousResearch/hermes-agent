"""A `--max-budget-usd` turn makes no paid call its ceiling does not tally, and a turn refused before
anything is sent leaves a resumed history as it was."""
from __future__ import annotations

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


def test_unenforceable_refusal_returns_the_resumed_history(monkeypatch):
    from agent import conversation_loop
    from agent.spend_ceiling import bind

    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "answer"}]
    agent = SimpleNamespace(api_mode="codex_app_server", model="gpt-5", session_estimated_cost_usd=0.0,
                            session_api_calls=0)
    bind(agent, 1.0, False)
    monkeypatch.setattr("agent.agent_runtime_helpers.note_turn_persisted", lambda _a: None)
    s: Any = SimpleNamespace(conversation_history=history, messages=[*history, {"role": "user", "content": "new"}])
    result = conversation_loop._turn_without_loop(agent, s, "")
    assert result is not None
    assert result["spend_ceiling"]["stop"] == "unenforceable"
    assert result["messages"] == history
