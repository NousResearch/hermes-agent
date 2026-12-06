"""RED-ON-BASE proof: the stale-thinking consumers must see what the wire carries.

These tests use ONLY the API that exists on ``upstream/main``. They compare each
consumer against the GROUND TRUTH — the agent's own route, which upstream already
computes correctly — so on the base commit they fail with a WRONG ANSWER (not an
import error).

Before this change:

* the tail-budget walk called ``stale_thinking_reaches_wire`` directly, so it never
  saw a carrier the runtime rejected, and it never saw the must-echo opt-in;
* the compressor's route facts are a snapshot, so a rejection recorded mid-session
  was invisible to it.
"""

from types import SimpleNamespace

import pytest

from agent.message_sanitization import (
    R,
    RC,
    reasoning_replay_route,
)

# A route that replays both text carriers, so a single rejection cannot empty it.
_MULTI = ("ollama-cloud", "https://ollama.com/v1")
# A route that replays exactly one of them, so a rejection DOES empty it.
_SINGLE = ("fireworks", "https://api.fireworks.ai/inference/v1")


def _ground_truth(agent):
    """What the wire carries, per the agent's own route (upstream already correct)."""
    route = agent._reasoning_replay_route()
    if route.carriers is None:
        # Same shape as stale_thinking_reaches_wire's carriers-is-None branch.
        return (agent.api_mode or "") != "codex_responses" and route.pad
    return bool(route.carriers & {RC, R})


class _Agent:
    """Minimal agent stub: a route plus a rejection set."""

    def __init__(self, *, provider="fireworks", base_url="https://api.fireworks.ai/inference/v1",
                 model="m", api_mode="chat_completions", rejected=frozenset(),
                 echo_opt_in=False):
        self.api_mode = api_mode
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self._rejected = rejected
        self._echo_opt_in = echo_opt_in
        self.session_id = None
        self._reasoning_replay_route = self._route

    def _route(self):
        return reasoning_replay_route(
            self.api_mode, self.provider, self.model, self.base_url,
            echo_opt_in=self._echo_opt_in, rejected=self._rejected,
        )

    def _reasoning_echo_opt_in(self):
        return self._echo_opt_in


def _compressor(provider, base_url, model="m", api_mode="chat_completions"):
    """A compressor instance carrying only its route facts (upstream's shape)."""
    from agent.context_compressor import ContextCompressor

    compressor = ContextCompressor.__new__(ContextCompressor)
    compressor._stale_thinking_on_wire_provider = None
    compressor.api_mode = api_mode
    compressor.provider = provider
    compressor.model = model
    compressor.base_url = base_url
    return compressor




# ── the tail-budget walk ─────────────────────────────────────────────────────


def test_the_tail_walk_sees_a_rejected_carrier():
    """RED ON BASE: the walk counted a carrier the runtime had rejected."""
    from agent.turn_context import _agent_stale_thinking_on_wire

    provider, base_url = _SINGLE
    agent = _Agent(provider=provider, base_url=base_url, rejected=frozenset({RC}))

    assert _ground_truth(agent) is False
    assert _agent_stale_thinking_on_wire(agent) is False


def test_the_tail_walk_sees_the_must_echo_opt_in():
    """RED ON BASE: the walk fixed echo_opt_in to False, the route honours it."""
    from agent.turn_context import _agent_stale_thinking_on_wire

    provider, base_url = _SINGLE
    agent = _Agent(provider=provider, base_url=base_url, echo_opt_in=True)

    assert _ground_truth(agent) is True
    assert _agent_stale_thinking_on_wire(agent) is True


def test_the_tail_walk_sees_the_must_echo_opt_in_on_a_pad_route():
    """RED ON BASE: on a pad route the two consumers disagree when the opt-in is set.

    ``codex_responses`` has no carrier set (``carriers is None``), so the answer comes
    from the route's ``pad`` flag. The agent's route honours ``echo_opt_in``; the walk
    did not pass it, so it fixed the answer to "no pad".
    """
    from agent.turn_context import _agent_stale_thinking_on_wire

    agent = _Agent(provider="custom", base_url="http://localhost:9999",
                   api_mode="responses", echo_opt_in=True)

    assert agent._route().carriers is None, "fixture precondition: a pad route"
    assert agent._route().pad is True
    assert _ground_truth(agent) is True
    assert _agent_stale_thinking_on_wire(agent) is True


def test_the_tail_walk_is_conservative_when_the_route_facts_are_missing():
    from agent.turn_context import _agent_stale_thinking_on_wire

    class _Broken:
        @property
        def api_mode(self):
            raise RuntimeError("no route facts")

    assert _agent_stale_thinking_on_wire(_Broken()) is True


# ── the compression TRIGGER estimate ─────────────────────────────────────────


def test_the_compressor_snapshot_alone_cannot_see_a_rejection():
    """The compressor's own route facts carry no rejection set — that is the gap.

    This documents WHY the compressor needs the agent-bound evaluator: with only its
    snapshot route facts it cannot know about a mid-session rejection.
    """
    provider, base_url = _SINGLE
    agent = _Agent(provider=provider, base_url=base_url, rejected=frozenset({RC}))
    compressor = _compressor(provider, base_url)

    assert _ground_truth(agent) is False
    # Without the evaluator the compressor answers from its snapshot -> wrong.
    assert compressor._stale_thinking_on_wire() is True


def test_the_compressor_sees_the_must_echo_opt_in():
    """RED ON BASE: the compressor's snapshot route facts fixed echo_opt_in to False."""
    provider, base_url = _SINGLE
    agent = _Agent(provider=provider, base_url=base_url, echo_opt_in=True)
    compressor = _compressor(provider, base_url)

    assert _ground_truth(agent) is True
    assert compressor._stale_thinking_on_wire() is True
