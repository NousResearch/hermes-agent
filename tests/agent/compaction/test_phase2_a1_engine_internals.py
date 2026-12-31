"""Phase 2 lane A1: the compressor's own fields, attempt ownership and durable verbs are typed, not probed.

Zero mocks. Every engine here is a real ``ContextCompressor`` (or a bare ``__new__`` double of one, the shape the
removed probes guarded against); stores are a real storage handle or plain classes whose methods are declared on
the class, the only shape a store capability is judged by.
"""

from __future__ import annotations

import time
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from agent.compaction.attempt import (
    _AttemptSlots,
    _attempt_slots,
    _claim_compressor_attempt,
    _clear_compression_cancelled_check_if_owner,
    _compressor_attempt_is_current,
    _install_compression_cancelled_check,
    _mark_compressor_working_attempt,
    _restore_compressor_attempt_state,
    _snapshot_compressor_attempt_state,
    _working_attempt_is_current,
)
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.protocols import AttemptOwner
from agent.compaction.summary import _TERMINAL_SUMMARY_FAILURES, _TIMEOUT_COOLDOWN_LADDER, _timeout_cooldown_rung
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


def _compressor() -> ContextCompressor:
    cc = ContextCompressor(model="test/model", quiet_mode=True, protect_first_n=2, protect_last_n=2)
    cc.context_length = 100_000
    return cc


class _PluginEngine:
    """A third-party engine: declares none of the built-in compressor's attempt fields."""

    def __init__(self) -> None:
        self.compression_count = 0


# --- declared defaults ---------------------------------------------------------------------------------------


def test_bare_double_reads_construction_defaults_and_is_an_attempt_owner():
    bare = ContextCompressor.__new__(ContextCompressor)
    built = _compressor()
    for name in ("tail_mode", "min_tail_user_messages", "_session_id", "_session_db", "_persistence",
                 "_compression_attempt_generation", "_compression_cancelled_check", "_summary_model_fallen_back",
                 "_structural_no_op_len", "_aux_context_ceiling"):
        assert getattr(bare, name) == getattr(built, name), name
    assert isinstance(bare, AttemptOwner) and isinstance(built, AttemptOwner)
    assert bare._compression_cancelled() is False
    assert bare._terminal_summary_failure_flags() == (False,) * len(_TERMINAL_SUMMARY_FAILURES)
    # A double has no route to resolve a window from: it reads 0 until it is given one.
    assert bare._known_context_length() == 0 and built._known_context_length() == 100_000
    bare.context_length = 5_000
    assert bare._known_context_length() == 5_000


# --- terminal summary failures -------------------------------------------------------------------------------


@SETTINGS
@given(raised=st.sets(st.integers(0, len(_TERMINAL_SUMMARY_FAILURES) - 1)))
def test_terminal_failure_flags_follow_the_table_and_the_first_raised_row_wins(raised: set[int]):
    cc = _compressor()
    for index in raised:
        setattr(cc, _TERMINAL_SUMMARY_FAILURES[index][0], True)
    flags = cc._terminal_summary_failure_flags()
    assert flags == tuple(i in raised for i in range(len(_TERMINAL_SUMMARY_FAILURES)))

    telemetry: dict[str, Any] = {}
    aborted = cc._abort_on_summary_failure(telemetry, 3, None)
    assert aborted is bool(raised)
    if raised:
        assert telemetry["failure_class"] == _TERMINAL_SUMMARY_FAILURES[min(raised)][1]

    cc._clear_terminal_summary_failures()
    assert cc._terminal_summary_failure_flags() == (False,) * len(_TERMINAL_SUMMARY_FAILURES)


# --- timeout ladder ------------------------------------------------------------------------------------------


@SETTINGS
@given(steps=st.integers(1, 12))
def test_timeout_strikes_count_on_the_engine_and_climb_a_capped_ladder(steps: int):
    cc = _compressor()
    for _ in range(steps):
        cc.record_timeout_failure("boom")
    assert cc._consecutive_timeout_failures == steps
    rungs = [_timeout_cooldown_rung(n) for n in range(1, steps + 1)]
    assert rungs == sorted(rungs) and rungs[-1] == _TIMEOUT_COOLDOWN_LADDER[min(steps, len(_TIMEOUT_COOLDOWN_LADDER)) - 1]
    assert cc._last_summary_error is not None and cc._last_summary_error.startswith("backoff:timeout:strategy=lean:")


# --- attempt ownership ---------------------------------------------------------------------------------------


@SETTINGS
@given(claims=st.integers(1, 6), plugin=st.booleans())
def test_claims_are_monotonic_and_a_stale_restore_is_refused_on_every_engine(claims: int, plugin: bool):
    engine: Any = _PluginEngine() if plugin else _compressor()
    before = dict(vars(engine))
    snapshot = _snapshot_compressor_attempt_state(engine)
    generations = [_claim_compressor_attempt(engine) for _ in range(claims)]
    assert generations == list(range(1, claims + 1))
    assert _compressor_attempt_is_current(engine, generations[-1])

    engine.compression_count = 99  # the newest attempt's committed work
    if claims > 1:
        _restore_compressor_attempt_state(engine, snapshot, durable_cooldown_authoritative=False,
                                          attempt_generation=generations[0])
        assert engine.compression_count == 99, "a stale attempt must not roll back the newer one"
    _restore_compressor_attempt_state(engine, snapshot, durable_cooldown_authoritative=False,
                                      attempt_generation=generations[-1])
    assert engine.compression_count == before["compression_count"]
    if plugin:
        # Ownership lives beside a plugin engine: none of the built-in compressor's private fields land on it.
        assert set(vars(engine)) == set(before)
        assert isinstance(_attempt_slots(engine), _AttemptSlots)
    else:
        assert _attempt_slots(engine) is engine


@pytest.mark.parametrize("plugin", [False, True])
def test_cancel_check_and_working_marker_belong_to_the_attempt_that_set_them(plugin: bool):
    engine: Any = _PluginEngine() if plugin else _compressor()
    primary = _claim_compressor_attempt(engine)
    _install_compression_cancelled_check(engine, lambda: "primary", primary)
    fallback = _claim_compressor_attempt(engine)
    fallback_check = lambda: "fallback"
    _install_compression_cancelled_check(engine, fallback_check, fallback)
    _mark_compressor_working_attempt(engine, fallback)

    slots = _attempt_slots(engine)
    assert slots is not None
    assert _clear_compression_cancelled_check_if_owner(engine, primary) is False
    assert slots._compression_cancelled_check is fallback_check
    assert not _working_attempt_is_current(engine, primary) and _working_attempt_is_current(engine, fallback)
    assert _clear_compression_cancelled_check_if_owner(engine, fallback) is True
    assert slots._compression_cancelled_check is None


def test_an_engine_that_can_hold_no_ownership_runs_unguarded():
    class _Slotted:
        __slots__ = ("compression_count",)

    engine = _Slotted()
    assert _attempt_slots(engine) is None
    assert _claim_compressor_attempt(engine) == 0
    assert _compressor_attempt_is_current(engine, 0) and _clear_compression_cancelled_check_if_owner(engine, 5)


# --- durable verbs -------------------------------------------------------------------------------------------


class _LegacyStore:
    """A legacy session store: the methods are declared on its class, as the shipped stores declare them."""

    def __init__(self, stored: Any) -> None:
        self.stored = stored
        self.reads: list[str] = []
        self.writes: list[tuple[str, Any]] = []

    def get_compression_ineffective_count(self, session_id: str) -> Any:
        self.reads.append(session_id)
        return self.stored

    def set_compression_ineffective_count(self, session_id: str, count: int) -> None:
        self.writes.append((session_id, count))


class _AttributeOnlyStore:
    """Carries a callable as an instance attribute only: not a store capability, so never called."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.get_compression_ineffective_count = lambda session_id: self.calls.append(session_id) or 7


@SETTINGS
@given(stored=st.one_of(st.integers(-5, 50), st.floats(-5, 50, allow_nan=False), st.just("not-a-number"),
                        st.none(), st.lists(st.integers(), max_size=2)))
def test_legacy_store_value_restores_the_field_with_the_reads_own_coercion(stored: Any):
    cc = _compressor()
    store = _LegacyStore(stored)
    cc.bind_session_state(store, "s1")
    assert store.reads, "a class-declared legacy verb is read"
    if isinstance(stored, (int, float, str)) and not isinstance(stored, bool):
        try:
            expected = max(0, int(stored))
        except ValueError:
            expected = None
    else:
        expected = 0  # read happened, value unusable: the default
    if expected is None:
        # ``int("not-a-number")`` fails inside the best-effort read: no value, the field keeps its bound value.
        assert cc._ineffective_compression_count == 0
    else:
        assert cc._ineffective_compression_count == expected
    # Restoring a field that holds something else: a failed read keeps it, an unusable row resets it to the default.
    restored = cc._durable_value_or(17, "get_compression_ineffective_count", "ineffective count", int, 0)
    assert restored == (17 if expected is None else expected)
    cc._record_ineffective_compression_verdict(cc._ineffective_compression_count + 1)
    assert store.writes[-1] == ("s1", cc._ineffective_compression_count)


def test_instance_attribute_is_not_a_store_capability():
    cc = _compressor()
    store = _AttributeOnlyStore()
    cc.bind_session_state(store, "s1")
    assert store.calls == [] and cc._ineffective_compression_count == 0


@pytest.fixture
def handle(tmp_path):
    return storage_handle(tmp_path)  # closed by the imported autouse ``close_storage_handles``


@SETTINGS
@given(streak=st.integers(0, 9), strikes=st.integers(0, 9))
def test_durable_counters_round_trip_through_a_real_store(handle, streak: int, strikes: int):
    sid = f"s-{streak}-{strikes}-{time.monotonic_ns()}"
    seed_session(handle, sid, "cli")
    writer = _compressor()
    writer.bind_session_state(handle, sid, persistence=handle)
    for _ in range(streak):
        writer.record_completed_compaction(used_fallback=True)
    writer._record_ineffective_compression_verdict(strikes)

    rebuilt = _compressor()
    rebuilt.bind_session_state(handle, sid, persistence=handle)
    assert rebuilt._fallback_compression_streak == streak
    assert rebuilt._ineffective_compression_count == strikes
    assert handle.lineage.compression_fallback_streak(sid) == streak
