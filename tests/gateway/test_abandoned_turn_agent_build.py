"""A turn closed while its worker is still constructing the agent must neither cache that agent nor run
it: the next message gets its own agent, and the late build cannot clobber it (#174417 review)."""

import threading
from types import SimpleNamespace

import pytest

from gateway.run_turn_followup_ack import _cancel_abandoned_tasks
from gateway.run_turn_runner import TurnRunner
from gateway.turn_context import TurnAbandoned, TurnContext
from tests.gateway.test_agent_cache import _make_runner

SK = "agent:main:telegram:dm:1"
ROUTE = {"model": "m", "runtime": {}}


def _turn(runner, generation):
    ctx = TurnContext(session_key=SK, session_id="s1", run_generation=generation, user_config={},
                      enabled_toolsets=[])
    return TurnRunner(runner, ctx)


def _close(turn, runner):
    # The loop hop is synchronous here; the flag itself is set before it either way.
    owner = SimpleNamespace(get_loop=lambda: SimpleNamespace(call_soon_threadsafe=lambda fn: fn()))
    _cancel_abandoned_tasks(owner, [], turn._ctx, runner)


@pytest.fixture
def runner():
    r = _make_runner()
    r._idle_compact_after_for_source = lambda *_: 0
    r._release_evicted_agent_soft = lambda *_: None
    return r


def test_closing_during_construction_keeps_the_late_agent_out_of_the_cache(runner):
    first = _turn(runner, 1)
    building, release = threading.Event(), threading.Event()
    late_agent, outcome = SimpleNamespace(name="late"), {}

    def slow_build(*_):
        building.set()
        assert release.wait(5)
        return late_agent

    first._build_fresh_agent = slow_build

    def work():
        try:
            outcome["agent"] = first._resolve_turn_agent(ROUTE, "telegram", "", 10, None, {})
        except TurnAbandoned:
            outcome["abandoned"] = True

    worker = threading.Thread(target=work)
    worker.start()
    assert building.wait(5)
    _close(first, runner)  # agent_holder[0] is still None: nothing to interrupt

    second = _turn(runner, 2)
    second._build_fresh_agent = lambda *_: SimpleNamespace(name="second")
    second_agent, reused = second._resolve_turn_agent(ROUTE, "telegram", "", 10, None, {})
    assert not reused and second_agent.name == "second"

    release.set()
    worker.join(5)
    assert outcome == {"abandoned": True}  # never reaches the conversation
    assert runner._agent_cache[SK][0] is second_agent  # and never overwrote the new turn's agent


def test_closed_turn_does_not_touch_the_cache_on_lookup(runner):
    turn = _turn(runner, 1)
    newer = SimpleNamespace(name="newer")
    runner._agent_cache[SK] = (newer, "other-sig", 0, "s1")
    turn._ctx.abandoned.set()
    turn._build_fresh_agent = lambda *_: pytest.fail("an abandoned turn must not build")
    with pytest.raises(TurnAbandoned):
        turn._resolve_turn_agent(ROUTE, "telegram", "", 10, None, {})
    assert runner._agent_cache[SK][0] is newer  # a signature mismatch would otherwise evict it
