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


# --- the production entry points ------------------------------------------------------------------------------


class _ScriptedSummaryCompressor(ContextCompressor):
    """The shipped compressor with its one summary-model call answered locally (no network); ``during`` runs
    inside that call, where a concurrent writer can act on the store mid-attempt."""

    during = None

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        if self.during is not None:
            self.during()
        return "## Goal\nContinue the current task.\n## Progress\nCondensed earlier turns."


def _chat() -> list[dict]:
    rows = []
    for i in range(14):
        rows += [{"role": "user", "content": f"question {i} " + "x" * 400},
                 {"role": "assistant", "content": f"answer {i} " + "y" * 400}]
    return rows


def _agent(store, cc=None):
    agent = AIAgent(model="test/model", api_key="sk-local", base_url="http://127.0.0.1:9/v1", provider="custom",
                    session_id="s1", session_db=store, persistence=store, quiet_mode=True, skip_memory=True,
                    skip_context_files=True, skip_background_review=True)
    if cc is not None:
        cc.bind_session_state(store, "s1", persistence=store)
        agent.context_compressor = cc
    return agent


def _scripted() -> _ScriptedSummaryCompressor:
    return _ScriptedSummaryCompressor(model="test/model", config_context_length=200_000, quiet_mode=True,
                                      protect_first_n=1, protect_last_n=2)


def test_a_committed_compaction_survives_an_agent_restart(tmp_path, monkeypatch):
    """``AIAgent._compress_context`` commits in place; a new agent on a reopened store continues the count."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tests.fixtures.storage_seed import seed_messages

    with _store(tmp_path) as store:
        seed_session(store, "s1", "cli")
        seed_messages(store, "s1", *_chat())
        cc = _scripted()
        compressed, _ = _agent(store, cc)._compress_context(_chat(), "sys", approx_tokens=150_000)
        assert len(compressed) < len(_chat())
        assert cc.compression_count == store.lineage.compression_count("s1") == 1
    with _store(tmp_path) as store:
        assert _agent(store).context_compressor.compression_count == 1


def test_a_commit_a_concurrent_writer_defeats_stores_nothing(tmp_path, monkeypatch):
    """Another holder takes the compaction lease mid-summary: the in-place commit fails, and neither the row nor
    the compressor counts the compaction, so the next commit cannot store it either."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tests.fixtures.storage_seed import seed_messages

    with _store(tmp_path) as store:
        seed_session(store, "s1", "cli")
        seed_messages(store, "s1", *_chat())
        cc = _scripted()

        def take_the_lease():
            holder = store.coordination.get_compression_lock_holder(session_id="s1")
            store.coordination.release_compression_lock(session_id="s1", holder=holder)
            assert store.coordination.try_acquire_compression_lock(session_id="s1", holder="intruder")

        cc.during = take_the_lease
        compressed, _ = _agent(store, cc)._compress_context(_chat(), "sys", approx_tokens=150_000)
        assert len(compressed) == len(_chat())
        assert cc.compression_count == store.lineage.compression_count("s1") == 0


def test_a_refused_attempt_is_not_stored_by_the_next_commit(tmp_path):
    """``compress()`` counts an attempt the caller may still refuse; the next commit stores row + 1, not memory."""
    with _store(tmp_path) as store:
        seed_session(store, "s1", "cli")
        cc = _compressor(store, "s1")
        cc.compression_count += 1  # summarized, then refused (it would have grown the chat): never committed
        _commit(cc)
        assert cc.compression_count == store.lineage.compression_count("s1") == 1


def test_a_codex_app_server_compaction_survives_a_restart(tmp_path):
    """The app-server owns the compacted thread, so no transcript commit runs: its boundary stores the count."""
    from types import SimpleNamespace

    from agent.codex_runtime import _record_codex_app_server_compaction

    with _store(tmp_path) as store:
        seed_session(store, "s1", "cli")
        cc = _compressor(store, "s1")
        host = SimpleNamespace(session_id="s1", context_compressor=cc, _emit_status=lambda *_: None)
        turn = SimpleNamespace(thread_id="t", turn_id="u", compacted=True)
        assert _record_codex_app_server_compaction(host, turn) is True
    with _store(tmp_path) as store:
        assert _compressor(store, "s1").compression_count == 1


@_SETTINGS
@given(count=st.integers(min_value=0, max_value=500))
def test_an_exported_session_imports_with_its_count(count):
    with tempfile.TemporaryDirectory() as tmp:
        with _store(Path(tmp) / "a") as source:
            seed_session(source, "s1", "cli")
            source.lineage.set_compression_count("s1", count)
            export = source.maintenance.export_session("s1")
            payload = {**export.session.as_dict(), "messages": [m.as_wire_row() for m in export.messages]}
        with _store(Path(tmp) / "b") as target:
            assert target.maintenance.import_sessions([payload]).ok
            assert target.lineage.compression_count("s1") == count


@_SETTINGS
@given(live=st.integers(min_value=0, max_value=50), stored=st.integers(min_value=0, max_value=50))
def test_a_gateway_compress_keeps_the_row_at_the_live_count(live, stored):
    """The gateway's own compress commits through the owner with an unbound compressor: noting it stores the live
    count, never lowering the row, so the agent built after a restart restores it."""
    from types import SimpleNamespace

    from gateway.session_usage import note_compression

    with tempfile.TemporaryDirectory() as tmp, _store(Path(tmp)) as store:
        seed_session(store, "s1", "cli")
        store.lineage.set_compression_count("s1", stored)
        session = SimpleNamespace(compression_count=live)
        note_compression(SimpleNamespace(persistence=store), SimpleNamespace(session_id="s1"), session,
                         SimpleNamespace(context_compressor=None))
        assert session.compression_count == live + 1
        assert store.lineage.compression_count("s1") == max(stored, live + 1)
        assert _compressor(store, "s1").compression_count == max(stored, live + 1)


# --- rolling update: a prepared summary from a pass that predates SummaryCallState -------------------------------


def _summary_with(call_state):
    from agent.compaction.modes.prepared import PreparedSummary

    return PreparedSummary("s1", 1, 3, (), "[handoff] summary", "summary body", call_state=call_state)


def test_a_pre_update_pass_dict_still_splices_through_the_new_adopt():
    """A ``PreparedCompaction`` class kept from before an in-place update runs its own pass, which records the call
    state as a dictionary keyed by compressor attribute (``{name: getattr(worker, name, None) ...}``). The new
    ``adopt()`` reads it as the record instead of raising, and a missing key keeps the compressor's value."""
    from agent.compaction.modes.prepared import adopt

    cc = ContextCompressor(model="test/model", config_context_length=200_000, quiet_mode=True)
    resolved_before = cc._last_aux_resolved_model
    adopt(cc, _summary_with({"summary_model": "main/fallback", "_last_aux_model_failure_error": "429",
                             "_last_aux_model_failure_model": "aux/model"}))
    assert (cc.summary_model, cc._last_aux_model_failure_error, cc._last_aux_model_failure_model) == (
        "main/fallback", "429", "aux/model")
    assert cc._last_aux_resolved_model == resolved_before
    assert cc._previous_summary == "summary body"


def test_a_new_record_reads_as_the_dict_a_pre_update_adopt_iterates():
    """The other direction: a pre-update ``adopt()`` sets each ``(attribute, value)`` of ``call_state.items()``."""
    from agent.compaction.modes.summary_call_state import SummaryCallState

    worker = ContextCompressor(model="test/model", config_context_length=200_000, quiet_mode=True)
    worker.summary_model, worker._last_aux_model_failure_error = "main/fallback", "overloaded"
    live = ContextCompressor(model="test/model", config_context_length=200_000, quiet_mode=True)
    for name, value in SummaryCallState.of(worker).items():  # the pre-update adopt() loop, verbatim
        setattr(live, name, value)
    assert SummaryCallState.of(live) == SummaryCallState.of(worker)


# --- a count write that fails, then succeeds -----------------------------------------------------------------------


def test_a_failed_count_write_is_stored_by_the_next_one(tmp_path):
    """Two Codex app-server compactions on a managed worker: the owner did not take the count verb for the first
    (refused before it left the process), then advertised it. The second write stores both committed compactions."""
    from types import SimpleNamespace

    from agent.codex_runtime import _record_codex_app_server_compaction
    from agent.runtime_session_store import RuntimeSessionStore

    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "s", "cli")
        scope = dict(epoch=db.runtime.begin_epoch(instance_id="owner"), execution_id="worker", session_id="s",
                     generation=0)
        db.worker_executions.register(**scope, kind="compute", adoption_secret="private")

        def owner(_method, *, _attachment=None, **params):
            return db.worker_executions.persist_operation(**params)

        store = RuntimeSessionStore(owner, scope, tmp_path / "outbox", {"turn_clock": True})
        try:
            cc = ContextCompressor(model="test/model", config_context_length=200_000, quiet_mode=True)
            cc.bind_session_state(store, "s")
            host = SimpleNamespace(session_id="s", context_compressor=cc, _emit_status=lambda *_: None)
            turn = SimpleNamespace(thread_id="t", turn_id="u", compacted=True)
            assert _record_codex_app_server_compaction(host, turn)
            assert (cc.compression_count, db.lineage.compression_count("s")) == (1, 0)
            store.adopt({"owner_epoch": scope["epoch"], "turn_clock": True, "compression_count": True})
            assert _record_codex_app_server_compaction(host, turn)
            assert cc.compression_count == db.lineage.compression_count("s") == 2
            assert store.finish() == {"status": "terminal"}
        finally:
            store._outbox_owner.close()


def test_a_refused_attempt_still_never_reaches_the_row_after_a_failed_write(tmp_path):
    """Only committed compactions wait for a later write: an attempt ``compress()`` counted and the caller refused
    is not stored by the write that recovers the unsaved one."""
    with _store(tmp_path) as store:
        seed_session(store, "s1", "cli")
        cc = _compressor(store, "s1")
        cc._unsaved_committed_compactions = 1  # one committed compaction whose write failed
        cc.compression_count += 2  # that compaction, plus one attempt that was refused
        _commit(cc)  # the next committed compaction
        assert cc.compression_count == store.lineage.compression_count("s1") == 2
        assert cc._unsaved_committed_compactions == 0


def test_a_rebind_that_stores_an_unsaved_commit_is_not_counted_again(tmp_path):
    """A count write fails; the boundary's rebind of the same session then stores memory's higher count. The next
    committed compaction must store 2, not add the already-stored commit a second time."""
    from types import SimpleNamespace

    from agent.codex_runtime import _record_codex_app_server_compaction
    from agent.runtime_session_store import RuntimeSessionStore

    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "s", "cli")
        scope = dict(epoch=db.runtime.begin_epoch(instance_id="owner"), execution_id="worker", session_id="s",
                     generation=0)
        db.worker_executions.register(**scope, kind="compute", adoption_secret="private")

        def owner(_method, *, _attachment=None, **params):
            return db.worker_executions.persist_operation(**params)

        store = RuntimeSessionStore(owner, scope, tmp_path / "outbox", {"turn_clock": True})
        try:
            cc = ContextCompressor(model="test/model", config_context_length=200_000, quiet_mode=True)
            cc.bind_session_state(store, "s")
            host = SimpleNamespace(session_id="s", context_compressor=cc, _emit_status=lambda *_: None)
            turn = SimpleNamespace(thread_id="t", turn_id="u", compacted=True)
            assert _record_codex_app_server_compaction(host, turn)  # its count write is refused
            store.adopt({"owner_epoch": scope["epoch"], "turn_clock": True, "compression_count": True})
            cc.on_session_start("s", session_db=store)  # the boundary's rebind stores memory's 1
            assert db.lineage.compression_count("s") == 1
            assert _record_codex_app_server_compaction(host, turn)
            assert cc.compression_count == db.lineage.compression_count("s") == 2
        finally:
            store._outbox_owner.close()


@_SETTINGS
@given(stored=st.integers(min_value=0, max_value=50))
def test_a_canonical_compress_after_a_restart_counts_from_the_stored_row(stored):
    """A restart leaves the live count cold (0): the canonical receipt's commit counts from the row it names."""
    from types import SimpleNamespace

    from gateway.session_usage import note_compression

    with tempfile.TemporaryDirectory() as tmp, _store(Path(tmp)) as store:
        seed_session(store, "s1", "cli")
        seed_session(store, "current", "cli")
        store.lineage.set_compression_count("current", stored)
        session = SimpleNamespace(compression_count=0)
        note_compression(SimpleNamespace(persistence=store), SimpleNamespace(session_id="s1"), session,
                         SimpleNamespace(context_compressor=None), committed_target="current")
        assert session.compression_count == store.lineage.compression_count("current") == stored + 1
        assert store.lineage.compression_count("s1") == 0
