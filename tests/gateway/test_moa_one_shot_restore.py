"""One-shot model overrides (``/moa <prompt>``, ``/model --once``) are restored after their turn.

This exercises the real ``GatewayRunner`` helper the message-handling ``finally`` and the eviction
path call; without the restore every later message silently fans out through MoA.
"""

from gateway.run import GatewayRunner

KEY = "agent:main:telegram:dm:999"
PRIOR = {"provider": "openrouter", "model": "gpt-4"}


def _runner_with_pending_once():
    runner = object.__new__(GatewayRunner)
    runner._evict_cached_agent = lambda session_key: None
    state = runner._session_state(KEY)
    state.conversation.model_override = {"provider": "moa", "model": "default"}
    state.conversation.one_turn_restore = {"had_override": True, "override": dict(PRIOR)}
    return runner, state


def test_restore_puts_the_prior_override_back_and_notes_it():
    runner, state = _runner_with_pending_once()
    assert not hasattr(runner, "_pending_model_notes")
    gen = runner._begin_session_run_generation(KEY)

    runner._restore_pending_one_turn_model_override(KEY, gen)

    assert state.conversation.model_override == PRIOR
    assert state.conversation.one_turn_restore is None
    assert "one-turn model override has ended" in runner._pending_model_notes[KEY]
