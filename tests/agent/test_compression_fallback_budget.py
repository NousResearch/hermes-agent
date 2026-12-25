"""Tests for #62452 — compression fallback timeout independence + escalating
timeout cooldown.

Two failure amplifiers when the auxiliary compression route times out:

1. Fallback candidates inherited the primary's exact ``effective_timeout``.
   A fallback tuned differently (or simply slower-but-healthy) died on the
   same clock the primary just burned, guaranteeing chain exhaustion.
   Fix: ``auxiliary.<task>.fallback_chain`` entries may declare their own
   ``timeout``; ``_call_fallback_candidate_sync/async`` resolve it via
   ``_fallback_entry_timeout``.

2. A session whose transcript structurally cannot be summarised within the
   deadline re-attempted every 60s, re-burning the full timeout on every
   subsequent turn. Fix: consecutive timeout-class failures escalate the
   cooldown 60s → 300s → 900s; any successful summary resets the streak.
"""

from types import SimpleNamespace

import pytest

from agent import context_compressor
from agent.auxiliary_client import _call_fallback_candidate_sync
from agent.context_compressor import ContextCompressor
from tests.fakes.fake_llm_provider import MODEL_ID, Error


# ---------------------------------------------------------------------------
# _fallback_entry_timeout — label parsing + config resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("primary", "entry"), [(30.0, 240), (60.0, 60)])
def test_fallback_candidate_call_uses_entry_timeout(hermes_home, primary, entry):
    """The wire call for a configured-chain candidate carries the entry's own
    timeout, not the task-level one the primary just burned."""
    seen = {}

    class _FakeCompletions:
        def create(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
            )

    fb_client = SimpleNamespace(
        base_url="https://example.invalid/v1",
        chat=SimpleNamespace(completions=_FakeCompletions()),
    )
    # An explicit entry equal to the primary is still explicit, not an implicit remote floor.
    chain = [{"provider": "custom", "timeout": entry}]
    hermes_home.write_config({"auxiliary": {"compression": {"fallback_chain": chain}}})
    resp = _call_fallback_candidate_sync(
        fb_client, "deepseek-v4-flash", "fallback_chain[0](custom)",
        task="compression", messages=[{"role": "user", "content": "hi"}],
        temperature=None, max_tokens=None, tools=None,
        effective_timeout=primary,
        effective_extra_body={}, reasoning_config=None,
    )
    assert resp is not None
    assert seen.get("timeout") == entry


# ---------------------------------------------------------------------------
# Escalating timeout cooldown — 60s → 300s → 900s, reset on success
# ---------------------------------------------------------------------------


def _make_compressor(fake_llm):
    return ContextCompressor(
        model=MODEL_ID,
        config_context_length=100_000,
        provider="custom",
        base_url=fake_llm.base_url,
        api_key="sk-fake-test",
        quiet_mode=True,
    )


def _msgs():
    return [
        {"role": "user", "content": "u1 " + "x" * 200},
        {"role": "assistant", "content": "a1 " + "y" * 200},
        {"role": "user", "content": "u2 " + "z" * 200},
    ]


def test_timeout_streak_resets_on_success(fake_llm, fake_clock):
    fake_clock.install(context_compressor)
    c = _make_compressor(fake_llm)
    fake_llm.set_aux_responder(lambda _req: Error(504, "Request timed out."))

    fake_clock.set_monotonic(1000.0)
    assert c._generate_summary(_msgs()) is None
    fake_clock.set_monotonic(2000.0)
    assert c._generate_summary(_msgs()) is None
    assert c._consecutive_timeout_failures == 2

    # A successful summary clears the cooldown AND the streak.
    c._clear_compression_failure_cooldown()
    assert c._consecutive_timeout_failures == 0

    # The next timeout starts back at the 60s rung.
    fake_clock.set_monotonic(5000.0)
    assert c._generate_summary(_msgs()) is None
    assert c._summary_failure_cooldown_until == 5000.0 + 60


def test_non_timeout_transient_errors_keep_flat_cooldown(fake_llm, fake_clock):
    """Non-timeout transient errors keep the flat 60s cooldown —
    escalation is scoped to timeout-class failures only."""
    fake_clock.install(context_compressor)
    c = _make_compressor(fake_llm)
    fake_llm.set_aux_responder(lambda _req: Error(500, "internal server error"))

    fake_clock.set_monotonic(1000.0)
    assert c._generate_summary(_msgs()) is None
    assert c._summary_failure_cooldown_until == 1000.0 + 60

    # And it does not advance the timeout streak.
    assert getattr(c, "_consecutive_timeout_failures", 0) == 0
