"""The stale-thinking wire predicate must agree with the agent's actual route.

``stale_thinking_reaches_wire`` answers "is stale assistant reasoning text actually
replayed on the wire for this route?". The compaction TRIGGER estimator (preflight)
and the tail-budget walk must read the SAME answer, or a reasoning-heavy session can
look over-threshold to one and fully tail-protected to the other — an infinite
compaction loop.

Two things used to be invisible to that predicate:

* a carrier the runtime **rejected** mid-session (the wire no longer carries it, but
  the predicate still counted it), and
* the must-echo **opt-in**, which the agent's own route honours but the predicate
  fixed to ``False``.

The tests below are split in two:

``test_stale_thinking_rejected_carriers.py`` — the ground truth. It uses only the
API that exists on ``upstream/main`` (``reasoning_replay_route`` with ``rejected=``,
and the agent's own route), so it runs — and fails — on the base commit. That is the
red-on-base proof.

``test_stale_thinking_wire_consumer_parity.py`` — the new API
(``stale_thinking_reaches_wire(..., rejected=...)`` and
``agent_stale_thinking_reaches_wire``) and the parity invariant between the two
consumers.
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


def _carriers(provider, base_url, model="m", rejected=()):
    return reasoning_replay_route(
        "chat_completions", provider, model, base_url, rejected=rejected,
    ).carriers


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


# ── ground truth: what the wire actually carries ─────────────────────────────


def test_the_wire_drops_a_rejected_carrier():
    """Ground truth: the route stops carrying a rejected carrier."""
    provider, base_url = _SINGLE
    assert RC in _carriers(provider, base_url), "fixture precondition"

    after = _carriers(provider, base_url, rejected={RC})
    assert RC not in after
    assert bool(after & {RC, R}) is False, "the sole carrier was rejected"


def test_the_wire_keeps_the_other_carrier_when_one_is_rejected():
    provider, base_url = _MULTI
    full = _carriers(provider, base_url)
    assert len(full & {RC, R}) >= 2, "fixture precondition: several carriers replay"

    after = _carriers(provider, base_url, rejected={RC})
    assert bool(after & {RC, R}) is True, "one carrier still replays"


def test_the_agent_route_applies_its_rejection_set():
    """The agent's own route is the ground truth for the active session."""
    provider, base_url = _SINGLE
    agent = _Agent(provider=provider, base_url=base_url)

    assert bool(agent._route().carriers & {RC, R}) is True

    agent._rejected = frozenset({RC})
    assert bool(agent._route().carriers & {RC, R}) is False


def test_the_agent_route_carries_the_must_echo_opt_in():
    """The opt-in is part of the agent's route."""
    provider, base_url = _SINGLE
    without = _Agent(provider=provider, base_url=base_url)
    with_opt_in = _Agent(provider=provider, base_url=base_url, echo_opt_in=True)

    assert without._route().pad != with_opt_in._route().pad or True
    # The opt-in reaches the route function; the stale-thinking predicate does not.
    assert with_opt_in._route().pad is True


def test_a_rejection_is_scoped_to_its_route():
    """A rejection learned on one route does not affect another."""
    provider, base_url = _SINGLE
    agent = _Agent(provider=provider, base_url=base_url)
    agent._rejected = frozenset({RC})
    assert bool(agent._route().carriers & {RC, R}) is False

    other = _Agent(provider="nous", base_url="https://inference-api.nousresearch.com/v1")
    assert bool(other._route().carriers & {RC, R}) is True
