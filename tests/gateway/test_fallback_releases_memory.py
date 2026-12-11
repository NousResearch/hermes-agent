"""Cache retirement must follow the generation that owns the turn."""
from types import SimpleNamespace
from unittest.mock import Mock

from gateway.turn_context import TurnContext
from tests.gateway.test_agent_cache import _make_runner
from tests.gateway.test_signature_change_releases_memory import ResourceAgent, no_source_updater


def test_successful_fallback_keeps_release_owner_until_turn_settles():
    runner = _make_runner()
    key = 'agent:main:telegram:dm:fallback-release'
    old = ResourceAgent()
    old.model = 'fallback'
    old._provider_fallback_active = True
    generation = runner._begin_session_run_generation(key)
    state = runner._session_state(key)
    state.turn.agent = old
    runner._agent_cache[key] = (old, 'signature', 0, 'session')
    runner._persist_active_agents = Mock()
    runner._spawn_release_thread = lambda target, args, *a, **kw: target(*args)
    try:
        runner._run_agent_evict_on_fallback(TurnContext(
            session_key=key, run_generation=generation, agent_holder=[old],
            result_holder=[{'failed': False}],
        ))
        assert key not in runner._agent_cache
        assert state.turn.retired_agents == [old], 'fallback dropped cache ownership without arranging release'
        assert old.releases == 0  # never release resources before turn settlement
        runner._release_running_agent_state(key)
        assert old.releases == 1
        assert not old.provider.writer.is_alive()
    finally:
        old.cleanup()


def test_stale_fallback_does_not_retire_newer_turn():
    """A late successful fallback must leave its successor's cache and workers intact."""
    runner = _make_runner()
    key = 'agent:main:telegram:dm:stale-fallback'
    old = SimpleNamespace(model='fallback', _provider_fallback_active=True)
    successor = ResourceAgent()
    generation = runner._begin_session_run_generation(key)
    successor_generation = runner._begin_session_run_generation(key)
    runner._session_state(key).turn.agent = successor
    runner._agent_cache[key] = (successor, 'current', 0, 'session')
    runner._persist_active_agents = Mock()
    runner._spawn_release_thread = lambda target, args, *a, **kw: target(*args)
    try:
        runner._run_agent_evict_on_fallback(TurnContext(
            session_key=key, run_generation=generation, agent_holder=[old],
            result_holder=[{'failed': False}],
        ))
        runner._release_running_agent_state(key, run_generation=successor_generation)
        assert successor.releases == 0, 'stale fallback retired the successor'
        assert runner._agent_cache[key][0] is successor
        assert successor.provider.writer.is_alive()
    finally:
        successor.cleanup()
