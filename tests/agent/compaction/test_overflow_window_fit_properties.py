"""After a provider overflow, a rebuilt request that fits the model window is sent without a second forced summary.

The provider's rejection is a measurement: it says how far Hermes's estimate fell short (the undercount) and, when the
rejected prompt was at least the known window, it vouches for that window. The pre-API gate then sends a rebuilt
request that is over the compaction threshold but, with the undercount and the output cap added, inside the window.
A rejection that disproves the window (a prompt smaller than it, or a smaller stated limit Hermes did not adopt)
proves nothing about the resend, so the forced pass still runs.

The end-to-end case is a real ``AIAgent`` with real SQLite against a loopback provider. The gate cases run the real
gate and recovery record on a real agent; only ``_compress_context`` is replaced, to see which pass was asked for.
"""

from __future__ import annotations

import json
from dataclasses import field, fields, make_dataclass
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, event, example, given, settings
from hypothesis import strategies as st

from agent.compaction.turn_state import CompactionTurnState
from tests.agent.compaction.test_overflow_prune_first_properties import Provider, _agent, _store

_WINDOW, _THRESHOLD = 64_000, 32_000
_GATE_SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_QUOTES = {
    "anthropic": "prompt is too long: {n} tokens > {m} maximum",
    "llama": "request ({n} tokens) exceeds the available context size ({m} tokens), try increasing it",
    "openai": "This model's maximum context length is {m} tokens. However, your messages resulted in {n} tokens.",
}


# -- end to end ----------------------------------------------------------------------------------------------


def test_a_compacted_request_inside_the_window_is_sent_after_one_summary(tmp_path: Path) -> None:
    """One large message keeps the compacted request over the threshold: no summary can shrink it further."""
    history = [("user" if i % 2 == 0 else "assistant", f"record {i} " + "x" * 6_000) for i in range(20)]
    provider = Provider(floor=6_000, quote_scale=1.0)
    db, rows = _store(tmp_path, "fit", history)
    agent = _agent(provider, db, "fit", max_iterations=3)
    agent.context_compressor.threshold_tokens = _THRESHOLD
    # The turn-start pass would compact before the provider is ever asked; the overflow is what is under test.
    agent.context_compressor.should_defer_preflight_to_real_usage = lambda _tokens: True
    try:
        result = agent.run_conversation("Q " + "z" * 160_000, conversation_history=rows)
        assert result.get("completed"), (result.get("final_response"), provider.events)
        assert provider.events[:3] == ["overflow", "summary", "reply"], provider.events
        sent = provider.floor + len(json.dumps(provider.bodies[1])) // 4
        assert _THRESHOLD < sent <= _WINDOW
    finally:
        agent.close()
        db.close()
        provider.close()


# -- the gate, on a real agent -------------------------------------------------------------------------------


@pytest.fixture
def gate_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from run_agent import AIAgent

    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    agent = AIAgent(api_key="test-key-1234567890", base_url="https://models.example.test/v1", model="test-model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])
    agent.save_trajectories = False
    agent.context_compressor.update_model(agent.model, 200_000, base_url=agent.base_url, provider=agent.provider)
    agent.passes = []

    def compact(messages: Any, system: Any, **kwargs: Any) -> tuple[Any, Any]:
        agent.passes.append("forced" if kwargs.get("bypass_cooldown") else "elective")
        return messages, system

    agent._compress_context = compact
    return agent


def _rows() -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"row {i} " + "x " * 40} for i in range(12)]


def _reject(agent: Any, message: str, *, pad: int = 0, missed: int = 0) -> tuple[int, int]:
    """Record a provider rejection of ``_rows()`` (plus ~``pad`` tokens) the way recovery does. ``message`` may quote
    ``{n}``, Hermes's estimate plus ``missed``. Returns ``(estimate, quoted)``."""
    from agent.compaction.turn.overflow_holds import note_overflow_undercount
    from agent.turn_overflow import _overflow_undercount, _Recovery

    rows = [*_rows(), {"role": "user", "content": "z" * pad * 4}]
    recovery = _Recovery(agent=agent, api_messages=rows, system_message="sys", active_system_prompt="sys",
                         effective_task_id="t", api_call_count=1, max_compression_attempts=3, messages=rows,
                         conversation_history=[], approx_tokens=1_000, compression_attempts=0)
    estimated = recovery.request_tokens()
    quoted = estimated + missed
    note_overflow_undercount(agent, _overflow_undercount(recovery, message.replace("{n}", str(quoted))))
    return estimated, quoted


def _gate(agent: Any, tokens: int) -> Any:
    from agent.compaction.turn.pre_api import run_preflight_gate
    from agent.compaction.turn.preflight_flow import TurnCompactionGuard

    agent.passes.clear()
    rows = _rows()
    return run_preflight_gate(
        agent, request_pressure_tokens=tokens, _moa_prepared_request=None, pending_moa_prepared_request=None,
        messages=rows, system_message="sys", user_message="ask", active_system_prompt="sys",
        conversation_history=list(rows), api_call_count=1, compression_attempts=0, max_compression_attempts=3,
        effective_task_id="t", final_response=None, failed=False, _turn_exit_reason=None,
        _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=True, _last_preflight_pressure=None,
        turn_compaction_guard=TurnCompactionGuard(),
    )


def _state(agent: Any) -> CompactionTurnState:
    from agent.compaction.turn.admission import compaction_turn_state

    return compaction_turn_state(agent)


def test_the_forced_pass_runs_exactly_when_the_corrected_request_does_not_fit(gate_agent: Any) -> None:
    from agent.compaction.modes.prepared import note_output_reserve

    agent = gate_agent
    window = agent.context_compressor.context_length
    threshold = agent.context_compressor.threshold_tokens

    @_GATE_SETTINGS
    @given(pad=st.integers(window - 25_000, window + 25_000), missed=st.integers(-20_000, 40_000),
           kind=st.sampled_from(sorted(_QUOTES)), tokens=st.integers(threshold - 5_000, window + 5_000),
           cap=st.one_of(st.none(), st.integers(0, 20_000)), configured=st.booleans())
    @example(pad=window, missed=5_000, kind="llama", tokens=window - 13_000, cap=8_000, configured=True)
    @example(pad=window - 20_000, missed=0, kind="anthropic", tokens=threshold, cap=0, configured=False)
    def check(pad: int, missed: int, kind: str, tokens: int, cap: int | None, configured: bool) -> None:
        agent._noted_output_reserve = None
        # A configured cap is already inside the noted reserve: it must not be reserved twice.
        agent.max_tokens = cap if configured and cap else None
        estimated, quoted = _reject(agent, _QUOTES[kind].replace("{m}", str(window)), pad=pad, missed=missed)
        if cap is not None:
            note_output_reserve(agent, cap)
        undercount = _state(agent).overflow_undercount
        assert undercount == (max(0, quoted - estimated) if quoted >= window else None)
        fits = undercount is not None and cap is not None and tokens + undercount + cap <= window
        event("over the threshold, fits" if fits and tokens >= threshold else "other")
        _gate(agent, tokens)
        assert ("forced" in agent.passes) is (tokens >= threshold and not fits), (agent.passes, undercount)

    check()
    agent.max_tokens = None


@pytest.mark.parametrize(("over", "forced"), [(0, False), (1, True)])
def test_the_fit_is_exact_at_the_window(gate_agent: Any, over: int, forced: bool) -> None:
    """The reserve equals ``max_tokens`` here; counting it twice would force the pass on the fitting request."""
    from agent.compaction.modes.prepared import note_output_reserve
    from agent.compaction.turn.overflow_holds import note_overflow_undercount

    agent, undercount, cap = gate_agent, 7_000, 8_000
    agent.max_tokens = cap
    note_output_reserve(agent, cap)
    window = agent.context_compressor.context_length
    note_overflow_undercount(agent, undercount)
    verdict = _gate(agent, window - undercount - cap + over)
    assert ("forced" in agent.passes) is forced
    if not forced:
        assert verdict._provider_overflow_recovery_pending is False


@pytest.mark.parametrize("message", [
    "prompt is too long: 150000 tokens > 200000 maximum",  # refused a prompt the known window should hold
    "request (250000 tokens) exceeds the available context size (32768 tokens)",  # a limit too small to adopt
    "context length exceeded",  # no size quoted, and the estimate is far below the window
])
def test_a_rejection_that_disproves_the_window_keeps_the_forced_pass(gate_agent: Any, message: str) -> None:
    from agent.compaction.modes.prepared import note_output_reserve

    agent = gate_agent
    note_output_reserve(agent, 0)
    _reject(agent, message)
    assert _state(agent).overflow_undercount is None
    _gate(agent, agent.context_compressor.threshold_tokens)
    assert agent.passes == ["forced"]


def test_an_undercount_from_another_session_or_before_a_tier_refusal_is_not_used(gate_agent: Any) -> None:
    from agent.compaction.modes.prepared import note_output_reserve
    from agent.compaction.turn.overflow_holds import note_overflow_undercount
    from agent.turn_overflow import _cap_long_context_tier

    agent = gate_agent
    tokens = agent.context_compressor.threshold_tokens
    note_output_reserve(agent, 0)
    note_overflow_undercount(agent, 0)
    _gate(agent, tokens)
    assert "forced" not in agent.passes
    first, agent.session_id = agent.session_id, "another-session"
    _gate(agent, tokens)
    assert agent.passes == ["forced"]
    agent.session_id = first
    _cap_long_context_tier(agent, "Extra usage is required for long context requests.", tokens)
    _gate(agent, tokens)
    assert agent.passes == ["forced"]


def test_a_skip_during_a_summary_cooldown_is_remembered_as_a_resend(gate_agent: Any) -> None:
    """The request goes out on a local estimate while the summariser cools down: a second rejection must defer
    instead of buying a summary through the cooldown."""
    from agent.compaction.modes.prepared import note_output_reserve
    from agent.compaction.turn.overflow_holds import cooldown_resend_deferral, note_overflow_undercount

    agent = gate_agent
    cc = agent.context_compressor
    note_output_reserve(agent, 0)
    note_overflow_undercount(agent, 0)
    _gate(agent, cc.threshold_tokens)
    assert _state(agent).overflow_cooldown_resend is None  # no cooldown: nothing to remember
    cc._record_compression_failure_cooldown(600.0, "summary model unavailable")
    verdict = _gate(agent, cc.threshold_tokens)
    assert verdict.action == "fallthrough" and verdict.result is None and agent.passes == []
    record = _state(agent).overflow_cooldown_resend
    assert record is not None and record.window == cc.context_length
    deferred = cooldown_resend_deferral(agent, _rows(), [], 2)
    assert deferred is not None and deferred.get("compression_deferred") is True


def test_an_older_turn_state_class_keeps_the_forced_pass(gate_agent: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A process that outlived ``hermes update`` holds the slotted class without the field; recovery still works."""
    from agent.compaction import turn_state
    from agent.compaction.modes.prepared import note_output_reserve

    added = {"overflow_undercount", "overflow_undercount_session"}
    methods = {name: value for name, value in vars(CompactionTurnState).items()
               if callable(value) and not name.startswith("__") and "undercount" not in name}
    Older = make_dataclass("CompactionTurnState", [(f.name, f.type, field(default=f.default))
                                                   for f in fields(CompactionTurnState) if f.name not in added],
                           namespace=methods, slots=True)
    monkeypatch.setattr(turn_state, "CompactionTurnState", Older)
    agent = gate_agent
    agent.compaction_state = None
    note_output_reserve(agent, 0)
    _reject(agent, "prompt is too long: 250000 tokens > 200000 maximum")
    _gate(agent, agent.context_compressor.threshold_tokens)
    assert agent.passes == ["forced"]


# -- the record and the parser -------------------------------------------------------------------------------


_STAMPS = st.tuples(st.sampled_from(["a", "b", None]), st.integers(0, 2))


@given(stamp=_STAMPS, read=_STAMPS, undercount=st.one_of(st.none(), st.integers(0, 10**6)))
def test_an_undercount_is_read_only_under_its_own_stamp_until_replaced(stamp: Any, read: Any, undercount: Any) -> None:
    state = CompactionTurnState()
    assert state.undercount(stamp) is None
    state.record_overflow_undercount(stamp, undercount)
    state.note_overflow_progress()  # the recovery pass itself commits before the rebuilt request is judged
    assert state.undercount(read) == (undercount if read == stamp else None)
    state.reset()
    assert state.undercount(stamp) is None


@given(prompt=st.integers(1, 9_999_999), window=st.integers(1, 9_999_999), commas=st.booleans())
def test_llama_cpp_quotes_the_prompt_not_the_context_size(prompt: int, window: int, commas: bool) -> None:
    from agent.turn_overflow import _quoted_prompt_tokens

    n = f"{prompt:,}" if commas else str(prompt)
    assert _quoted_prompt_tokens(_QUOTES["llama"].format(n=n, m=window)) == prompt
    assert _quoted_prompt_tokens(f"the request exceeds the available context size ({window} tokens)") == 0
