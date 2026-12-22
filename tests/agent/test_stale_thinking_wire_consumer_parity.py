"""The two stale-thinking consumers must agree with the wire, and with each other.

The compaction TRIGGER estimate (preflight) and the tail-budget walk must read the
SAME wire truth, or a reasoning-heavy session can look over-threshold to one and
fully tail-protected to the other — an infinite compaction loop.

Before this change the two consumers could not both be right:

* the tail walk called ``stale_thinking_reaches_wire`` directly, so it never saw a
  carrier the runtime rejected and it never saw the must-echo opt-in;
* the compressor's route facts are a snapshot, so a rejection recorded mid-session
  was invisible to it.

These tests compare each consumer against the GROUND TRUTH — the agent's own route,
which upstream already computes correctly — so they fail on the base commit for the
right reason (a wrong answer, not a missing API).
"""

from types import SimpleNamespace

import pytest

from agent.message_sanitization import (
    R,
    RC,
    agent_stale_thinking_reaches_wire,
    reasoning_replay_route,
    stale_thinking_reaches_wire,
)

# A route that replays both text carriers, so a single rejection cannot empty it.
_MULTI = ("ollama-cloud", "https://ollama.com/v1")
# A route that replays exactly one of them, so a rejection DOES empty it.
_SINGLE = ("fireworks", "https://api.fireworks.ai/inference/v1")


def _ground_truth(agent):
    """What the wire carries, per the agent's own route (upstream already correct)."""
    route = agent._reasoning_replay_route()
    if route.carriers is None:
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


def test_the_compressor_uses_a_bound_evaluator_when_one_is_bound():
    """With the evaluator bound, the compressor sees the rejection."""
    provider, base_url = _SINGLE
    agent = _Agent(provider=provider, base_url=base_url, rejected=frozenset({RC}))
    compressor = _compressor(provider, base_url)
    compressor._stale_thinking_on_wire_provider = lambda: agent_stale_thinking_reaches_wire(agent)

    assert _ground_truth(agent) is False
    assert compressor._stale_thinking_on_wire() is False


def test_the_compressor_evaluator_failure_is_conservative():
    """A raising evaluator charges the thinking (matches the tail walk's fallback)."""
    def _boom():
        raise RuntimeError("injected")

    compressor = _compressor("custom", "http://localhost:9999")
    compressor._stale_thinking_on_wire_provider = _boom
    assert compressor._stale_thinking_on_wire() is True


# ── the parity invariant ─────────────────────────────────────────────────────


@pytest.mark.parametrize("rejected", [frozenset(), frozenset({RC})])
@pytest.mark.parametrize("echo_opt_in", [False, True])
def test_the_two_consumers_agree_on_the_same_agent(rejected, echo_opt_in):
    """preflight (compressor) and the tail walk must return the same answer."""
    from agent.turn_context import _agent_stale_thinking_on_wire

    provider, base_url = _SINGLE
    agent = _Agent(provider=provider, base_url=base_url, rejected=rejected,
                   echo_opt_in=echo_opt_in)

    compressor = _compressor(provider, base_url)
    compressor._stale_thinking_on_wire_provider = lambda: agent_stale_thinking_reaches_wire(agent)

    assert compressor._stale_thinking_on_wire() == _agent_stale_thinking_on_wire(agent)


# ── the base predicate ───────────────────────────────────────────────────────


def test_the_base_predicate_accepts_a_rejection_set():
    """The base predicate must be able to see a rejection at all."""
    provider, base_url = _SINGLE
    assert stale_thinking_reaches_wire("chat_completions", provider, "m", base_url) is True
    assert stale_thinking_reaches_wire(
        "chat_completions", provider, "m", base_url, rejected={RC},
    ) is False


def test_the_base_predicate_keeps_a_carrier_that_still_replays():
    provider, base_url = _MULTI
    assert stale_thinking_reaches_wire(
        "chat_completions", provider, "m", base_url, rejected={RC},
    ) is True


def test_the_base_predicate_is_unchanged_without_a_rejection():
    provider, base_url = _SINGLE
    assert stale_thinking_reaches_wire("chat_completions", provider, "m", base_url) is True
    assert stale_thinking_reaches_wire(
        "chat_completions", provider, "m", base_url, rejected=(),
    ) is True


def test_the_agent_predicate_matches_the_ground_truth():
    provider, base_url = _SINGLE
    agent = _Agent(provider=provider, base_url=base_url, rejected=frozenset({RC}))
    assert agent_stale_thinking_reaches_wire(agent) is _ground_truth(agent)


def test_the_agent_predicate_without_a_route_method_falls_back_to_the_base():
    agent = _Agent()
    del agent._reasoning_replay_route
    expected = stale_thinking_reaches_wire(
        agent.api_mode, agent.provider, agent.model, agent.base_url,
    )
    assert agent_stale_thinking_reaches_wire(agent) is expected


def test_the_agent_predicate_is_conservative_when_the_route_facts_are_missing():
    class _Broken:
        @property
        def api_mode(self):
            raise RuntimeError("no route facts")

    assert agent_stale_thinking_reaches_wire(_Broken()) is True


def test_the_bind_helper_hands_the_compressor_a_live_agent_predicate():
    """The real bind path (agent_init) installs an evaluator the compressor follows."""
    from agent.agent_init import _bind_stale_thinking_wire_predicate

    provider, base_url = _SINGLE
    agent = _Agent(provider=provider, base_url=base_url, rejected=frozenset({RC}))
    compressor = _compressor(provider, base_url)
    assert compressor._stale_thinking_on_wire_provider is None

    _bind_stale_thinking_wire_predicate(agent, compressor)

    assert callable(compressor._stale_thinking_on_wire_provider)
    assert compressor._stale_thinking_on_wire() is False
    # The bound evaluator reads the agent live, not a snapshot of its route.
    agent._rejected = frozenset()
    assert compressor._stale_thinking_on_wire() is True


def test_codex_responses_never_replays_the_text_keys():
    assert stale_thinking_reaches_wire(
        "codex_responses", "openai", "gpt-5", "https://api.openai.com/v1",
    ) is False


def test_the_route_factless_branch_ignores_a_rejection():
    """The bare-compressor branch answers from host policy, not from the carrier set."""
    from agent.message_sanitization import needs_reasoning_echo

    base_url = "https://api.deepseek.com"
    expected = needs_reasoning_echo("deepseek", "m", base_url)
    assert stale_thinking_reaches_wire("", "deepseek", "m", base_url) is expected
    assert stale_thinking_reaches_wire("", "deepseek", "m", base_url, rejected={RC}) is expected


def test_the_anthropic_native_branch_ignores_a_rejection():
    """The native-thinking branch answers from host policy, not from the carrier set."""
    base_url = "https://api.anthropic.com"
    assert stale_thinking_reaches_wire("anthropic_messages", "anthropic", "claude-x", base_url) is True
    assert stale_thinking_reaches_wire(
        "anthropic_messages", "anthropic", "claude-x", base_url, rejected={RC},
    ) is True
