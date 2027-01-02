"""Phase 2 foundation contracts: engine roles on the real compressor, ``apply_config`` and the shared values.

* The built-in ``ContextCompressor`` satisfies ``CooldownEngine``, ``PreparedEngine`` and ``EngineSizing``,
  and the cooldown role's calls behave as the role says (record, read, clear).
* ``ContextCompressor.apply_config`` is the constructor's own normalisation: applying a config to a default
  compressor equals constructing with it; applying twice equals applying once; applying nothing restores
  a fresh compressor's knobs; the results stay in bounds; the cached trigger re-derives; route, window
  and session state are left alone.
* ``CompactionConfig`` accepts exactly the values the config parser produces and refuses the rest, and
  is frozen.
* ``CompactionTurnState`` keeps the overflow bookkeeping rules ``preflight_flow`` has today: a streak and a
  resend record belong to their session stamp, progress ends both, a resend is consumed by its read, and
  the attempt counter never goes negative.

Real objects only (a real compressor with a pinned window, so no metadata lookup runs); no mocks.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import pytest
from types import MappingProxyType

from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction import protocols
from agent.compaction.config import MAX_COMPRESSION_ATTEMPTS_CAP, CompactionConfig
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.turn import preflight_flow
from agent.compaction.turn_state import CompactionTurnState, CooldownResend

_EXAMPLES = settings(max_examples=60, deadline=None)

# Windows on both sides of the 512K small-context floor.
_WINDOWS = st.sampled_from([64_000, 128_000, 200_000, 400_000, 600_000, 1_000_000])
_MODELS = st.sampled_from(["gpt-5.5", "claude-sonnet-4", "local/qwen", "gemini-2.5-pro"])


def _compressor(model: str = "gpt-5.5", **kwargs: Any) -> ContextCompressor:
    return ContextCompressor(model=model, quiet_mode=True, provider="openrouter", **kwargs)


# Keyword names shared by ``__init__`` and ``apply_config``.
_CONFIGS = st.fixed_dictionaries({}, optional={
    "threshold_percent": st.floats(0.05, 0.95),
    "model_thresholds": st.dictionaries(st.sampled_from(["gpt", "claude", "qwen", "sonnet"]),
                                        st.floats(0.05, 0.95), max_size=3),
    "threshold_tokens_cap": st.one_of(st.none(), st.integers(-10, 2_000_000), st.just("bogus")),
    "summary_target_ratio": st.floats(-1.0, 2.0),
    "protect_last_n": st.integers(0, 200),
    "min_tail_user_messages": st.integers(1, 10),
    "proactive_prune_tokens": st.integers(0, 500_000),
    "proactive_prune_min_result_chars": st.integers(-100, 50_000),
    "proactive_prune_min_reclaim_tokens": st.integers(-100, 50_000),
    "tail_mode": st.sampled_from(["lean", "legacy", "LEAN", "", "bogus"]),
})


def _knobs(c: ContextCompressor) -> dict[str, Any]:
    """Everything ``apply_config`` owns, as plain values."""
    return {
        "tail_mode": c.tail_mode, "model_thresholds": dict(c.model_thresholds),
        "config_threshold_percent": c._config_threshold_percent, "base_threshold_percent": c._base_threshold_percent,
        "configured_threshold_percent": c._configured_threshold_percent, "threshold_percent": c.threshold_percent,
        "threshold_tokens_cap": c.threshold_tokens_cap, "protect_last_n": c.protect_last_n,
        "min_tail_user_messages": c.min_tail_user_messages, "proactive_prune_tokens": c.proactive_prune_tokens,
        "proactive_prune_min_result_chars": c.proactive_prune_min_result_chars,
        "proactive_prune_min_reclaim_tokens": c.proactive_prune_min_reclaim_tokens,
        "summary_target_ratio": c.summary_target_ratio,
    }


def _derived(c: ContextCompressor, window: int) -> tuple[int, int, float]:
    """The trigger, tail and percent the compressor derives once ``window`` is its resolved window."""
    c.context_length = window
    return c.threshold_tokens, c.tail_token_budget, c.threshold_percent


# --- engine roles on the real compressor ---------------------------------------------------------------------


@_EXAMPLES
@given(model=_MODELS, window=_WINDOWS, config=_CONFIGS)
def test_the_real_compressor_satisfies_the_engine_roles(model, window, config) -> None:
    c = _compressor(model, config_context_length=window, **config)
    for role in (protocols.CooldownEngine, protocols.PreparedEngine, protocols.EngineSizing):
        assert isinstance(c, role), role.__name__
    # Every role member the agent-side code reads is a real attribute of the instance, not a class default
    # the instance never set (an EngineSizing read must not be the protocol's annotation).
    assert c._resolved_context_length is None and c._threshold_tokens is None
    assert isinstance(c.summary_target_ratio, float) and isinstance(c.tail_mode, str)


def test_the_real_compressor_conforms_to_engine_sizing_statically() -> None:
    # The annotated assignment is what ``ty`` checks: a signature drift between ``EngineSizing`` and
    # ``ContextCompressor`` (e.g. ``apply_config(model_thresholds=...)``) fails the type gate, not just here.
    compressor = _compressor(config_context_length=200_000)
    sizing: protocols.EngineSizing = compressor
    sizing.apply_config(model_thresholds=MappingProxyType({"gpt-5.5": 0.7}))
    assert compressor.model_thresholds == {"gpt-5.5": 0.7} and type(compressor.model_thresholds) is dict


def test_turn_state_payload_fields_default_to_none_not_false() -> None:
    # They carry a reason string, a ``(session_id, pending)`` record and a ``(clock, route)`` pair; a
    # ``False`` default would read as a payload to an ``is not None`` check.
    state = CompactionTurnState()
    for name in ("compression_blocked_transient", "deferred_prepared_pass", "route_offload_checked"):
        assert getattr(state, name) is None, name
    state.compression_blocked_transient = "unread_rows"
    state.deferred_prepared_pass = ("s1", object())
    state.route_offload_checked = (object(), ("openrouter", "https://x", "gpt-5.5"))
    state.reset()
    for name in ("compression_blocked_transient", "deferred_prepared_pass", "route_offload_checked"):
        assert getattr(state, name) is None, name


def test_a_plain_object_satisfies_no_engine_role() -> None:
    for role in (protocols.CooldownEngine, protocols.PreparedEngine, protocols.EngineSizing,
                 protocols.AttemptOwner, protocols.SessionContextHost):
        assert not isinstance(object(), role)


@_EXAMPLES
@given(seconds=st.floats(1.0, 3600.0), error=st.one_of(st.none(), st.text(max_size=12)))
def test_the_cooldown_role_records_reads_and_clears_on_the_real_compressor(seconds, error) -> None:
    c = _compressor(config_context_length=200_000)
    assert isinstance(c, protocols.CooldownEngine)
    assert c.get_active_compression_failure_cooldown() is None
    c._record_compression_failure_cooldown(seconds, error)
    active = c.get_active_compression_failure_cooldown()
    assert active is not None and 0 < active["remaining_seconds"] <= seconds and active["error"] == error
    c._clear_compression_failure_cooldown()
    assert c.get_active_compression_failure_cooldown() is None
    assert c._consecutive_timeout_failures == 0


# --- apply_config ----------------------------------------------------------------------------------------------


@_EXAMPLES
@given(model=_MODELS, window=_WINDOWS, config=_CONFIGS)
def test_apply_config_on_a_default_compressor_equals_constructing_with_the_config(model, window, config) -> None:
    built = _compressor(model, **config)
    applied = _compressor(model)
    applied.apply_config(**config)
    assert _knobs(applied) == _knobs(built)
    assert _derived(applied, window) == _derived(built, window)


@_EXAMPLES
@given(model=_MODELS, window=_WINDOWS, config=_CONFIGS, resolved_first=st.booleans())
def test_apply_config_is_idempotent(model, window, config, resolved_first) -> None:
    once, twice = _compressor(model), _compressor(model)
    if resolved_first:
        once.context_length = twice.context_length = window
    once.apply_config(**config)
    twice.apply_config(**config)
    twice.apply_config(**config)
    assert _knobs(twice) == _knobs(once)
    assert _derived(twice, window) == _derived(once, window)


@_EXAMPLES
@given(model=_MODELS, window=_WINDOWS, config=_CONFIGS)
def test_apply_config_with_no_keywords_restores_a_fresh_compressors_knobs(model, window, config) -> None:
    c = _compressor(model, **config)
    c.apply_config()
    fresh = _compressor(model)
    assert _knobs(c) == _knobs(fresh)
    assert _derived(c, window) == _derived(fresh, window)


@_EXAMPLES
@given(model=_MODELS, window=_WINDOWS, config=_CONFIGS)
def test_apply_config_keeps_every_knob_in_bounds(model, window, config) -> None:
    c = _compressor(model)
    c.context_length = window
    c.apply_config(**config)
    assert c.tail_mode in ("lean", "legacy")
    assert 0.10 <= c.summary_target_ratio <= 0.80
    assert c.proactive_prune_min_result_chars >= 200
    assert c.proactive_prune_min_reclaim_tokens >= 0
    assert c.threshold_tokens_cap is None or c.threshold_tokens_cap > 0
    # The window was resolved before the edit, so the default 0.50 raises to 0.75 under 512K;
    # explicit non-default values are respected.
    if window < 512_000 and abs(c._base_threshold_percent - 0.50) < 1e-9:
        assert c.threshold_percent == 0.75
    else:
        assert c.threshold_percent == c._base_threshold_percent
    threshold = c.threshold_tokens
    assert 0 < threshold <= window
    if c.threshold_tokens_cap is not None:
        assert threshold <= c.threshold_tokens_cap


@_EXAMPLES
@given(window=_WINDOWS, before=_CONFIGS, after=_CONFIGS)
def test_apply_config_rederives_the_cached_trigger(window, before, after) -> None:
    edited = _compressor(**before)
    edited.context_length = window
    _ = edited.threshold_tokens, edited.tail_token_budget  # cache both under the old config
    edited.apply_config(**after)
    reference = _compressor(**after)
    reference.context_length = window
    assert (edited.threshold_tokens, edited.tail_token_budget) == (reference.threshold_tokens,
                                                                  reference.tail_token_budget)


@_EXAMPLES
@given(config=_CONFIGS, resolved=st.booleans(), window=_WINDOWS)
def test_apply_config_leaves_route_window_and_session_state_alone(config, resolved, window) -> None:
    c = _compressor(base_url="https://example.invalid/v1", api_mode="chat_completions", max_tokens=4096)
    if resolved:
        c.context_length = window
    c.compression_count = 7
    c.last_prompt_tokens = 1234
    route = (c.model, c.provider, c.base_url, c.api_mode, c.max_tokens, c.protect_first_n)
    c.apply_config(**config)
    assert (c.model, c.provider, c.base_url, c.api_mode, c.max_tokens, c.protect_first_n) == route
    assert c._resolved_context_length == (window if resolved else None)  # never resolves the window itself
    assert (c.compression_count, c.last_prompt_tokens) == (7, 1234)


# --- CompactionConfig -------------------------------------------------------------------------------------------

_VALID_CONFIG = st.fixed_dictionaries({}, optional={
    "compression_enabled": st.booleans(),
    "compression_in_place": st.booleans(),
    "compression_checkpoint_required": st.booleans(),
    "max_compression_attempts": st.integers(1, MAX_COMPRESSION_ATTEMPTS_CAP),
    "compression_idle_compact_after_seconds": st.integers(0, 10**6),
    "codex_responses_native_compaction": st.sampled_from([True, False, "auto"]),
    "codex_responses_compact_threshold": st.one_of(st.none(), st.integers(1, 10**7)),
    "codex_app_server_auto_compaction": st.sampled_from(["native", "hermes", "off"]),
    "compression_lock_refresh_interval": st.one_of(st.none(), st.floats(0.001, 1e6)),
    "compression_activity_heartbeat_interval": st.floats(0.001, 1e6),
    "aux_compression_context_length_config": st.one_of(st.none(), st.integers(1, 10**7)),
    "config_context_length": st.one_of(st.none(), st.integers(1, 10**7)),
    "persist_disabled": st.booleans(),
    "memory_enabled": st.booleans(),
    "user_profile_enabled": st.booleans(),
    "delegate_depth": st.integers(0, 8),
})

_INVALID_FIELD = st.sampled_from([
    ("max_compression_attempts", 0), ("max_compression_attempts", MAX_COMPRESSION_ATTEMPTS_CAP + 1),
    ("max_compression_attempts", True), ("max_compression_attempts", 3.0),
    ("compression_idle_compact_after_seconds", -1), ("compression_enabled", 1), ("compression_enabled", "yes"),
    ("codex_responses_native_compaction", "on"), ("codex_responses_compact_threshold", 0),
    ("codex_responses_compact_threshold", True), ("codex_app_server_auto_compaction", "NATIVE"),
    ("compression_lock_refresh_interval", 0.0), ("compression_lock_refresh_interval", math.inf),
    ("compression_activity_heartbeat_interval", math.nan), ("compression_activity_heartbeat_interval", -5),
    ("aux_compression_context_length_config", -1), ("config_context_length", 0), ("delegate_depth", -1),
    ("persist_disabled", None), ("memory_enabled", 0), ("user_profile_enabled", "false"),
])


@_EXAMPLES
@given(fields=_VALID_CONFIG)
def test_compaction_config_accepts_every_parsed_value(fields) -> None:
    cfg = CompactionConfig(**fields)
    assert dataclasses.asdict(cfg) == {**dataclasses.asdict(CompactionConfig()), **fields}
    assert cfg.idle_compaction_enabled == (cfg.compression_idle_compact_after_seconds > 0)
    assert cfg.is_delegate == (cfg.delegate_depth > 0)
    assert cfg.replace() == cfg


@_EXAMPLES
@given(fields=_VALID_CONFIG, bad=_INVALID_FIELD)
def test_compaction_config_refuses_an_out_of_range_value_at_construction_and_replace(fields, bad) -> None:
    name, value = bad
    with pytest.raises(ValueError, match=name):
        CompactionConfig(**{**fields, name: value})
    with pytest.raises(ValueError, match=name):
        CompactionConfig(**fields).replace(**{name: value})


@given(fields=_VALID_CONFIG)
def test_compaction_config_is_frozen(fields) -> None:
    cfg = CompactionConfig(**fields)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.compression_enabled = not cfg.compression_enabled  # ty: ignore[invalid-assignment]
    assert hash(cfg) == hash(CompactionConfig(**fields))


@_EXAMPLES
@given(fields=_VALID_CONFIG, attempts=st.integers(-5, 20))
def test_admits_attempt_is_the_enabled_flag_and_the_attempt_budget(fields, attempts) -> None:
    cfg = CompactionConfig(**fields)
    assert cfg.admits_attempt(attempts) == (cfg.compression_enabled
                                             and max(0, attempts) < cfg.max_compression_attempts)
    assert not cfg.admits_attempt(cfg.max_compression_attempts)


def test_compaction_config_defaults_match_the_compression_config_parser() -> None:
    from agent.agent_init import _parse_compression_config

    class _Agent:
        api_mode = "chat_completions"
        model = "gpt-5.5"
        provider = "openrouter"

    cs = _parse_compression_config(_Agent(), {})
    d = CompactionConfig()
    assert (d.compression_enabled, d.compression_in_place, d.compression_checkpoint_required,
            d.max_compression_attempts, d.compression_idle_compact_after_seconds,
            d.codex_responses_native_compaction, d.codex_responses_compact_threshold,
            d.codex_app_server_auto_compaction) == (
        cs.enabled, cs.in_place, cs.checkpoint_required, cs.max_attempts, cs.idle_compact_after_seconds,
        cs.codex_responses_native, cs.codex_responses_compact_threshold, cs.codex_app_server_auto)


# --- CompactionTurnState ------------------------------------------------------------------------------------------

_STAMPS = st.tuples(st.sampled_from(["s1", "s2"]), st.integers(0, 2))
_OPS = st.lists(st.one_of(
    st.tuples(st.just("defer"), _STAMPS, st.booleans()),
    st.tuples(st.just("progress")),
    st.tuples(st.just("read"), _STAMPS),
), max_size=30)


class _Agent:
    """A host with the session identity ``preflight_flow`` stamps turn bookkeeping with."""

    def __init__(self) -> None:
        self.session_id: Any = None
        self._session_reset_epoch = 0


@_EXAMPLES
@given(ops=_OPS)
def test_the_deferral_streak_reads_as_preflight_flow_reads_it(ops) -> None:
    """``preflight_flow`` keeps the streak on the agent's own ``CompactionTurnState`` (no loose attributes):
    its reads and its progress reset agree with an independent value driven through the same operations."""
    from agent.compaction.turn.admission import compaction_turn_state

    state, agent = CompactionTurnState(), _Agent()
    for op in ops:
        if op[0] == "defer":
            _, stamp, storage_block = op
            agent.session_id, agent._session_reset_epoch = stamp
            state.note_overflow_deferral(stamp, storage_block=storage_block)
            compaction_turn_state(agent).note_overflow_deferral(stamp, storage_block=storage_block)
        elif op[0] == "progress":
            state.note_overflow_progress()
            preflight_flow.note_overflow_progress(agent)
            owned = compaction_turn_state(agent)
            assert owned.overflow_deferral_streak == state.overflow_deferral_streak == 0
            assert owned.overflow_cooldown_resend is state.overflow_cooldown_resend is None
        else:
            _, stamp = op
            agent.session_id, agent._session_reset_epoch = stamp
            assert state.deferral_streak(stamp) == preflight_flow._overflow_deferral_streak(agent)
    assert not any(name.startswith("_overflow_") for name in vars(agent))


@_EXAMPLES
@given(ops=st.lists(st.tuples(_STAMPS, st.booleans()), min_size=1, max_size=20), other=_STAMPS)
def test_a_streak_belongs_to_the_stamp_it_was_counted_under(ops, other) -> None:
    state = CompactionTurnState()
    for stamp, storage_block in ops:
        before = state.deferral_streak(stamp)
        streak = state.note_overflow_deferral(stamp, storage_block=storage_block)
        assert streak == (before + 1 if storage_block else 0)
    last = ops[-1][0]
    assert state.deferral_streak(other) == (state.deferral_streak(last) if other == last else 0)


@_EXAMPLES
@given(stamp=_STAMPS, read_stamp=_STAMPS, window=st.integers(0, 10**6), until=st.floats(0, 1e6),
       now=st.floats(0, 1e6))
def test_a_cooldown_resend_is_consumed_by_the_read_that_judges_it(stamp, read_stamp, window, until, now) -> None:
    state = CompactionTurnState()
    state.record_cooldown_resend(stamp, window, until)
    taken = state.take_cooldown_resend(read_stamp, now)
    assert (taken is not None) == (read_stamp == stamp and now < until)
    assert taken is None or (taken.window, taken.cooldown_until) == (window, until)
    assert state.overflow_cooldown_resend is None
    assert state.take_cooldown_resend(read_stamp, now) is None


@_EXAMPLES
@given(ops=st.lists(st.sampled_from(["count", "refund"]), max_size=40), cap=st.integers(1, 10))
def test_the_attempt_counter_never_goes_negative(ops, cap) -> None:
    state, expected = CompactionTurnState(), 0
    for op in ops:
        expected = expected + 1 if op == "count" else max(0, expected - 1)
        assert (state.count_attempt() if op == "count" else state.refund_attempt()) == expected
        assert state.compression_attempts >= 0
        assert state.attempts_remaining(cap) == max(0, cap - expected)


@given(ops=_OPS, attempts=st.integers(0, 5))
def test_reset_returns_a_fresh_state(ops, attempts) -> None:
    state = CompactionTurnState()
    for _ in range(attempts):
        state.count_attempt()
    for op in ops:
        if op[0] == "defer":
            state.note_overflow_deferral(op[1], storage_block=op[2])
    state.record_cooldown_resend(("s1", 0), 1, 1.0)
    state.compression_skipped_due_to_lock = state.request_pressure_anchored = True
    state.reset()
    assert state == CompactionTurnState()


def test_a_cooldown_resend_refuses_a_negative_window() -> None:
    with pytest.raises(ValueError):
        CooldownResend(("s", 0), -1, 0.0)
