"""Phase 2 PR-A2: durable ``compression_count`` (#146153) and the declared agent defaults compaction reads.

Every test runs the real ``ContextCompressor`` against a real SQLite store in a temp profile; no test doubles.
A "restart" closes the store handle and builds a brand-new compressor on a freshly opened handle, which is what a
CLI ``--resume``, a gateway agent rebuild and a backend restart all do.
"""

from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings, strategies as st

from agent.compaction import conversation_compression, host_defaults
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.host_defaults import CompactionHostDefaults
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_seed import seed_session

_SETTINGS = settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


@contextlib.contextmanager
def _store(home: Path):
    handle = open_persistence(profile_scope(home=home))
    try:
        yield handle
    finally:
        handle.close()


def _compressor(store, session_id: str) -> ContextCompressor:
    cc = ContextCompressor(model="test/model", config_context_length=200_000, quiet_mode=True)
    cc.bind_session_state(store, session_id, persistence=store)
    return cc


def _commit(cc: ContextCompressor) -> None:
    """One committed in-place compaction, as the compaction facade records it after the session commit."""
    cc.compression_count += 1
    conversation_compression._persist_compression_count(cc)


# --- resume / restart ------------------------------------------------------------------------------------------


@_SETTINGS
@given(rounds=st.lists(st.integers(min_value=0, max_value=4), min_size=1, max_size=5))
def test_count_survives_every_restart_and_never_drops(rounds):
    """Commits split across any number of process lifetimes add up; a restart never lowers the count."""
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        with _store(home) as store:
            seed_session(store, "s1", "cli")
        committed = 0
        for commits in rounds:
            with _store(home) as store:
                cc = _compressor(store, "s1")
                assert cc.compression_count == committed
                for _ in range(commits):
                    _commit(cc)
                committed += commits
                assert cc.compression_count == committed
        with _store(home) as store:
            assert store.lineage.compression_count("s1") == committed
            assert _compressor(store, "s1").compression_count == committed


@_SETTINGS
@given(first=st.integers(min_value=0, max_value=6), second=st.integers(min_value=0, max_value=6))
def test_sessions_keep_their_own_counts(first, second):
    """Binding another session takes that row's count: nothing leaks from the session bound before."""
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        with _store(home) as store:
            seed_session(store, "a", "cli")
            seed_session(store, "b", "cli")
            cc = _compressor(store, "a")
            for _ in range(first):
                _commit(cc)
            cc.bind_session_state(store, "b", persistence=store)
            assert cc.compression_count == 0
            for _ in range(second):
                _commit(cc)
            cc.bind_session_state(store, "a", persistence=store)
            assert cc.compression_count == first
        with _store(home) as store:
            assert store.lineage.compression_count("a") == first
            assert store.lineage.compression_count("b") == second


@_SETTINGS
@given(before=st.integers(min_value=0, max_value=6), after=st.integers(min_value=0, max_value=6))
def test_rotation_child_continues_the_parent_count(before, after):
    """A rotating compaction moves the transcript to a child id; the child carries the count across a restart."""
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        with _store(home) as store:
            seed_session(store, "parent", "cli")
            seed_session(store, "child", "cli", parent_session_id="parent")
            cc = _compressor(store, "parent")
            for _ in range(before):
                _commit(cc)
            cc.compression_count += 1  # the rotating compaction itself
            cc.on_session_start("child", boundary_reason="compression", old_session_id="parent",
                                session_db=store, persistence=store)
            assert cc.compression_count == before + 1
            for _ in range(after):
                _commit(cc)
        with _store(home) as store:
            assert _compressor(store, "child").compression_count == before + 1 + after
            assert store.lineage.compression_count("parent") == before


def test_same_session_rebind_keeps_a_higher_memory_count_and_heals_the_row(tmp_path):
    """A count only this process saw (its row write was lost) is not lowered by a rebind; the rebind stores it."""
    with _store(tmp_path) as store:
        seed_session(store, "s1", "cli")
        cc = _compressor(store, "s1")
        cc.compression_count = 5
        cc.bind_session_state(store, "s1", persistence=store)
        assert cc.compression_count == 5
        assert store.lineage.compression_count("s1") == 5


def test_reset_then_resume_reads_the_resumed_row(tmp_path):
    """``/new`` zeroes the engine; ``/resume`` of an older session then shows that session's own count."""
    with _store(tmp_path) as store:
        seed_session(store, "old", "cli")
        seed_session(store, "new", "cli")
        cc = _compressor(store, "old")
        for _ in range(3):
            _commit(cc)
        cc.on_session_reset()
        cc.bind_session_state(store, "new", persistence=store)
        assert cc.compression_count == 0
        cc.on_session_reset()
        cc.bind_session_state(store, "old", persistence=store)
        assert cc.compression_count == 3


def test_unbound_compressor_keeps_its_memory_count():
    """No store bound: the count stays in memory, as before the column existed."""
    cc = ContextCompressor(model="test/model", config_context_length=200_000, quiet_mode=True)
    for _ in range(2):
        _commit(cc)
    cc.bind_session_state(None, "")
    assert cc.compression_count == 2


@_SETTINGS
@given(value=st.integers(min_value=-50, max_value=10_000))
def test_store_round_trips_and_clamps(value):
    with tempfile.TemporaryDirectory() as tmp, _store(Path(tmp)) as store:
        seed_session(store, "s1", "cli")
        store.lineage.set_compression_count("s1", value)
        assert store.lineage.compression_count("s1") == max(0, value)
        assert store.lineage.compression_count("missing") == 0


# --- declared agent defaults --------------------------------------------------------------------------------------


def test_agent_declares_the_compaction_defaults():
    """The real agent inherits the declared defaults; an instance write shadows the class value."""
    assert issubclass(AIAgent, CompactionHostDefaults)
    host = CompactionHostDefaults()
    assert host._compression_skipped_due_to_lock is False
    assert host._pending_context_engine_compression_notification is None
    host._compression_skipped_due_to_lock = True
    assert CompactionHostDefaults()._compression_skipped_due_to_lock is False


# --- hosts that are not an AIAgent ----------------------------------------------------------------------------


class _BareHost:
    """An agent-shaped owner with none of the optional slots (the gateway's one-compaction owner, a surface
    that delegates the whole attempt)."""


def test_optional_slot_readers_answer_defaults_for_a_bare_host():
    host = _BareHost()
    assert host_defaults.pending_engine_notice(host) is None
    assert host_defaults.engine_session_db(host) is None
    assert host_defaults.compression_report(host) is None
    assert host_defaults.compression_timeout_mirror(host) is False
    assert host_defaults.tool_schemas(host) is None
    assert host_defaults.context_engine_of(host) is None
    # Nothing staged: settling or closing is a no-op, not an AttributeError.
    assert conversation_compression.finalize_context_engine_compression_notification(host, committed=True) is False
    conversation_compression.close_context_engine_session_db(host)


@_SETTINGS
@given(timed_out=st.sampled_from([True, False, None]), report=st.one_of(st.none(), st.dictionaries(st.text(), st.integers())))
def test_optional_slot_readers_read_a_host_that_has_the_slots(timed_out, report):
    host = _BareHost()
    host._last_compression_timed_out = timed_out
    host.compression_summary = report
    host.tools = [{"type": "function"}]
    assert host_defaults.compression_timeout_mirror(host) is (timed_out is True)
    assert host_defaults.compression_report(host) == report
    assert host_defaults.tool_schemas(host) == [{"type": "function"}]
