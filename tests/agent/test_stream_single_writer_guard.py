"""Regression tests for the best-effort single-writer fence accessors.

The streaming paths in ``chat_completion_helpers`` and ``codex_runtime`` reach
the #65991 single-writer fence through :mod:`agent.stream_single_writer` instead
of calling ``agent._claim_stream_writer()`` directly. That indirection exists so
an agent object that doesn't expose the fence (a version-skewed checkout, a
duck-typed agent, a test double) degrades to "no fence" rather than aborting the
whole turn with ``'AIAgent' object has no attribute '_claim_stream_writer'`` —
the exact AttributeError that killed a cron job.

These tests assert the fence's *contract*: it may drop a provably superseded
stream, but it must never fence (or crash) the sole legitimate writer.
"""

import run_agent
from agent.stream_single_writer import claim_stream_writer, stream_writer_is_current




class _RaisingFenceAgent:
    """An agent whose fence methods exist but blow up when called."""

    def _claim_stream_writer(self):
        raise RuntimeError("boom")

    def _stream_writer_is_current(self, token):
        raise RuntimeError("boom")


def _real_agent():
    """A real AIAgent without running the heavy __init__ (fields self-heal)."""
    return object.__new__(run_agent.AIAgent)








def test_claim_swallows_fence_exceptions():
    assert claim_stream_writer(_RaisingFenceAgent()) == 0




def test_real_agent_fence_still_supersedes_and_preserves_sole_writer():
    agent = _real_agent()

    first = claim_stream_writer(agent)
    assert first > 0
    # Sole writer so far — still current.
    assert stream_writer_is_current(agent, first) is True

    # A newer attempt claims the sink: the older token is now superseded, the
    # newer one is current. The fence drops only the provably stale writer.
    second = claim_stream_writer(agent)
    assert second > first
    assert stream_writer_is_current(agent, first) is False
    assert stream_writer_is_current(agent, second) is True


def test_admitted_claim_uses_declared_contract_once_and_legacy_claimer_checks_first():
    """No signature probing: an agent declaring ``_claim_stream_writer_admitted`` gets the gate (one call);
    a legacy zero-argument claimer is gated first and never invoked when refused."""
    from agent.stream_single_writer import REFUSED_WRITER_TOKEN

    gates = []

    class Declared:
        def _claim_stream_writer_admitted(self, admit):
            gates.append(admit())
            return 7

    legacy_calls = []

    class Legacy:
        def _claim_stream_writer(self):
            legacy_calls.append(1)
            return 3

    assert claim_stream_writer(Declared(), lambda: True) == 7 and gates == [True]
    assert claim_stream_writer(Legacy(), lambda: True) == 3 and legacy_calls == [1]
    assert claim_stream_writer(Legacy(), lambda: False) == REFUSED_WRITER_TOKEN and legacy_calls == [1]
    agent = _real_agent()
    assert claim_stream_writer(agent, lambda: False) == REFUSED_WRITER_TOKEN
    assert claim_stream_writer(agent, lambda: True) > 0

    from agent.stream_delivery import StreamDeliveryMixin

    class InheritedWrapper(StreamDeliveryMixin):  # overrides only the legacy claimer: it still runs, once
        def _claim_stream_writer(self):
            legacy_calls.append(2)
            return 77

    class ExplicitWrapper(InheritedWrapper):  # an explicit admitted override wins over the legacy one
        def _claim_stream_writer_admitted(self, admit):
            return 9 if admit() else REFUSED_WRITER_TOKEN

    assert claim_stream_writer(InheritedWrapper(), lambda: False) == REFUSED_WRITER_TOKEN and legacy_calls == [1]
    assert claim_stream_writer(InheritedWrapper(), lambda: True) == 77 and legacy_calls == [1, 2]
    assert claim_stream_writer(ExplicitWrapper(), lambda: True) == 9 and legacy_calls == [1, 2]


def test_model_switch_capture_gates_legacy_and_declared_contracts():
    import contextlib
    from types import SimpleNamespace
    from agent.rate_limit_credits import capture_model_switch_admitted

    def admission(ok):
        return contextlib.nullcontext(ok)

    seen = []
    legacy = SimpleNamespace(_capture_nous_model_switch=lambda r: seen.append(r))
    capture_model_switch_admitted(legacy, "refused", admission(False))
    capture_model_switch_admitted(legacy, "admitted", admission(True))
    declared = SimpleNamespace(_capture_nous_model_switch_admitted=lambda r, a: seen.append(("declared", r)),
                               _capture_nous_model_switch=lambda r: seen.append(("plain", r)))
    capture_model_switch_admitted(declared, "x", admission(True))
    assert seen == ["admitted", ("declared", "x")]

    from agent.rate_limit_credits import RateLimitCreditsMixin

    class InheritedWrapper(RateLimitCreditsMixin):  # overrides only the legacy capture: gated, then run once
        def _capture_nous_model_switch(self, response):
            seen.append(("legacy", response))

    capture_model_switch_admitted(InheritedWrapper(), "refused", admission(False))
    capture_model_switch_admitted(InheritedWrapper(), "allowed", admission(True))
    assert seen == ["admitted", ("declared", "x"), ("legacy", "allowed")]
