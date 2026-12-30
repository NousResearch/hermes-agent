"""D6D section c1: compression lineage guard, holder compression replay, compact-row columns, trajectory async client.

Properties (each over Hypothesis-generated inputs, every reachable cell pinned by ``parametrize`` / ``@example``):

1. Lineage guard (model oracle on a real store): for a compression-ended parent (chat or worker source) with 0..3
   children of generated kinds (plain continuation; ``_branched_from`` / ``_delegate_from`` / ``_reset_from`` naming
   the parent or a FOREIGN row; ``source='tool'``; a markerless subagent child; a continuation ended by
   ``startup_orphan_reap``) and a lease state (none / live / expired / expired-then-refreshed by its holder):
   ``find_live_compression_child`` is the unique live continuation or None (fails closed on 0 or >1);
   ``get_compression_lineage`` joins the parent to one continuation from both ends and leaves every other child alone;
   ``reopen_orphaned_compression_session`` (direct or via ``worker_reopen``) reopens iff no published continuation and
   no live lease, reclaiming an expired lease so its old holder can no longer refresh it.
2. Publication: on an owned live lease the parent ends ``compression`` and the complete child (system prompt +
   handoff) is the live continuation; a foreign / expired / missing lease raises ``lease lost``; a handoff row the
   real insert rejects (``role=None`` -> NOT NULL) rolls the whole publication back. Appends land in order under a
   live lease whether or not they name the lease holder.
3. Holder replay: a write refused n times by ``SessionCompressionInProgressError`` or ``CompressionInProgress`` is
   replayed and its row lands once; any other error is not replayed; a lease held past the compression budget raises
   the same error after more than one attempt, well inside the ordinary write patience.
4. Compact columns: Hypothesis probe column names planted in the ambient home's and both profile homes'
   ``cache/schema_columns.json`` (with the real SCHEMA_SQL hash) never reach ``portability._session_compact_col_names``;
   the ambient cache bytes stay unchanged.
5. Trajectory async: ``_get_async_client`` builds a new real ``AsyncOpenAI`` per call, so back-to-back
   ``asyncio.run`` summaries both reach the wire; a Kimi model omits ``temperature`` on the wire, others send the
   configured one; ``process_entry_async`` returns any non-dict JSON value (and a dict without ``conversations``)
   unchanged.

Stand-ins (all named): real SQLite stores via ``persistence.sqlite.SQLiteBackend`` per example in a
``TemporaryDirectory`` (the lineage functions take the ``StoreHolder`` that ``open_persistence`` handles do not
expose); test-provided write callables are inputs; ``holder._COMPRESSION_BUSY_WAIT_S = 0.2`` on ONE real holder
instance (budget); ``portability._session_compact_col_names = None`` cold-start cache reset in try/finally; the
loopback ``FakeLLMServer`` serving a real ``AsyncOpenAI`` (its API-key env var set by a module-scoped
``MonkeyPatch.context().setenv``, environment only); ``_C1Compressor``, a ``TrajectoryCompressor`` subclass
overriding only ``_init_tokenizer`` because ``transformers`` is not installed in the project env (token counts use
the class's own len//4 fallback). Not covered here: the tokenizer remote-code warning ordering needs ``transformers``
(legacy ``test_tokenizer_remote_code_is_announced_before_it_runs`` stays).
Pinned witness (unasserted): a markerless subagent-created child of a CHAT parent is ignored by reopen but returned
by ``find_live_compression_child`` and joined by ``get_compression_lineage`` (``get_compression_chain`` excludes it).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import sqlite3
import tempfile
import time
from pathlib import Path

import pytest
from hypothesis import Phase, example, given, settings
from hypothesis import strategies as st

from hermes_constants import get_hermes_home
from persistence.conversation.sessions import NewSession
from persistence.core.errors import CompressionInProgress
from persistence.sqlite import SQLiteBackend
from persistence.sqlite._schema_ddl import SCHEMA_SQL
from persistence.sqlite._state.errors import SessionCompressionInProgressError
from persistence.sqlite.conversation._store import portability
from persistence.sqlite.conversation._store.compression import (
    find_live_compression_child, get_compression_lineage, publish_compression_child,
    reopen_orphaned_compression_session,
)
from persistence.sqlite.conversation._store.messages import append_message, get_messages
from persistence.sqlite.conversation._store.sessions import create_session, end_session, get_session
from persistence.sqlite.workers._compression import worker_reopen
from persistence_assembly import profile_scope
from tests.fakes.fake_llm_provider import FakeLLMServer

_C1_SLOW = settings(max_examples=4, deadline=None, phases=(Phase.explicit, Phase.reuse, Phase.generate))


@contextlib.contextmanager
def _c1_stores(*names: str):
    """Real stores, one per profile home ``names`` inside a fresh TemporaryDirectory: ``{name: (store, holder, home)}``."""
    with tempfile.TemporaryDirectory(prefix="d6d-c1-") as tmp:
        homes = {n: Path(tmp) / n for n in names}
        scopes = {}
        for n, home in homes.items():
            home.mkdir()
            scopes[n] = profile_scope(home=home)
        backend = SQLiteBackend({scopes[n].hermes_home_key: homes[n] / "state.db" for n in names})
        try:
            out = {}
            for n in names:
                store = backend.open(scopes[n])
                out[n] = (store, store.holder(), homes[n])
            yield out
        finally:
            backend.close()


# ── 1. lineage guard ────────────────────────────────────────────────────────────────────────────────────────────

_KINDS = ("plain", "branch_P", "delegate_P", "reset_P", "branch_X", "delegate_X", "tool", "sub", "ended")
_MARKER = {"branch": "_branched_from", "delegate": "_delegate_from", "reset": "_reset_from"}
_LEASES = ("none", "live", "expired", "refreshed")
_LINEAGE = st.tuples(st.sampled_from(["telegram", "webui", "subagent"]), st.sampled_from(_LEASES),
                     st.lists(st.sampled_from(_KINDS), max_size=3), st.booleans())
# Every (parent source x lease) cell plus each legacy child mix, in one pinned example.
_ALL_CELLS = [
    ("telegram", "none", ["plain", "plain"], False), ("subagent", "none", [], True),
    ("webui", "none", ["plain", "branch_P", "delegate_P", "tool"], False), ("subagent", "live", ["delegate_X"], True),
    ("telegram", "expired", ["branch_X", "reset_P"], False), ("subagent", "expired", ["reset_P", "tool"], True),
    ("telegram", "refreshed", ["ended", "reset_P"], False), ("subagent", "refreshed", [], False),
    ("telegram", "live", [], True), ("telegram", "expired", ["sub"], True), ("subagent", "none", ["sub"], False),
    ("webui", "none", ["ended"], True), ("telegram", "none", ["branch_P", "delegate_P", "reset_P"], True),
    ("webui", "expired", [], False), ("subagent", "expired", ["branch_P"], False), ("telegram", "none", ["tool"], False),
    ("webui", "live", ["reset_P"], False), ("telegram", "refreshed", ["tool"], True),
]


def _c1_child(db, store, parent: str, cid: str, kind: str, parent_source: str) -> None:
    if kind == "sub":
        store.sessions.create(NewSession(session_id=cid, source="subagent", parent_session_id=parent))
        return
    family, _, target = kind.partition("_")
    model_config = {_MARKER[family]: parent if target == "P" else "some-original-parent"} if family in _MARKER else None
    create_session(db, cid, source="tool" if kind == "tool" else parent_source, parent_session_id=parent,
                   model_config=model_config)
    if kind == "ended":
        end_session(db, cid, "startup_orphan_reap")


def _c1_lease(store, parent: str, state: str) -> None:
    lease = store.coordination
    if state == "live":
        assert lease.try_acquire_compression_lock(session_id=parent, holder="compressor", ttl_seconds=60)
    elif state in ("expired", "refreshed"):
        assert lease.try_acquire_compression_lock(session_id=parent, holder="old-compressor", ttl_seconds=-30)
        assert lease.get_compression_lock_holder(session_id=parent) is None
        if state == "refreshed":
            assert lease.refresh_compression_lock(session_id=parent, holder="old-compressor") is True


@_C1_SLOW
@given(lineages=st.lists(_LINEAGE, min_size=1, max_size=4))
@example(lineages=_ALL_CELLS)
def test_lineage_guard_matches_the_continuation_model(lineages):
    with _c1_stores("p") as stores:
        store, db, _ = stores["p"]
        for n, (parent_source, lease_state, kinds, via_worker) in enumerate(lineages):
            parent = f"parent-{n}"
            create_session(db, parent, source=parent_source)
            append_message(db, parent, "user", "before split")
            end_session(db, parent, "compression")
            children = [(f"{parent}-child-{i}", kind) for i, kind in enumerate(kinds)]
            for cid, kind in children:
                _c1_child(db, store, parent, cid, kind, parent_source)
            _c1_lease(store, parent, lease_state)

            # Oracle, from the documented rules: markers disqualify only when they name the parent; tool rows are
            # never continuations; a chat's continuation is never a markerless row its subagent created.
            chat_sub = [cid for cid, kind in children if kind == "sub" and parent_source != "subagent"]
            rows = [cid for cid, kind in children if kind in ("plain", "branch_X", "delegate_X", "ended", "sub")]
            published = [cid for cid in rows if cid not in chat_sub]
            live = [cid for cid, kind in children if cid in rows and kind != "ended"]

            if not chat_sub:  # see the pinned witness in the module docstring
                found = find_live_compression_child(db, parent)
                assert (found and found["id"]) == (live[0] if len(live) == 1 else None)
                lineage = get_compression_lineage(db, parent)
                assert lineage == [parent] if not rows else (len(lineage) == 2 and lineage[1] in rows)
                for cid, _kind in children:
                    assert get_compression_lineage(db, cid) == ([parent, cid] if lineage[1:] == [cid] else [cid])

            if via_worker:
                reopened = db._execute_write(lambda conn: worker_reopen(db, conn, parent, {}))["value"]
            else:
                reopened = reopen_orphaned_compression_session(db, parent)
            assert reopened is (not published and lease_state in ("none", "expired"))
            row = get_session(db, parent)
            if reopened:
                assert row["ended_at"] is None and row["end_reason"] is None
                append_message(db, parent, "user", "recovered turn")
                assert [m["content"] for m in get_messages(db, parent)] == ["before split", "recovered turn"]
                if lease_state == "expired":
                    assert store.coordination.refresh_compression_lock(session_id=parent, holder="old-compressor") is False
                    assert store.coordination.get_compression_lock_holder(session_id=parent) is None
            else:
                assert row["end_reason"] == "compression" and row["ended_at"] is not None


# ── 2. publication ──────────────────────────────────────────────────────────────────────────────────────────────

_TEXT = st.text(alphabet="abcdefghij ", min_size=1, max_size=12)
_PUBLISH = st.tuples(st.sampled_from(["owned", "foreign", "expired", "none"]), st.lists(_TEXT, min_size=1, max_size=3),
                     st.none() | st.integers(0, 3), st.lists(st.tuples(st.booleans(), _TEXT), max_size=3), _TEXT)


@_C1_SLOW
@given(publications=st.lists(_PUBLISH, min_size=1, max_size=4))
@example(publications=[
    ("owned", ["summary"], None, [(False, "late concurrent turn"), (True, "winner flush")], "compressed system"),
    ("owned", ["a", "b"], 1, [(True, "flush")], "s"), ("foreign", ["stale summary"], None, [(False, "new turn")], "s"),
    ("expired", ["x"], None, [], "s"), ("none", ["x"], 0, [], "s")])
def test_publication_is_all_or_nothing_under_the_lease(publications):
    with _c1_stores("p") as stores:
        store, db, _ = stores["p"]
        for n, (lease, handoff, poison, appends, system_prompt) in enumerate(publications):
            parent, child_id = f"parent-{n}", f"child-{n}"
            create_session(db, parent, source="webui")
            append_message(db, parent, "user", "original")
            ttl = {"owned": 60, "foreign": 60, "expired": -30}.get(lease)
            if ttl is not None:
                assert store.coordination.try_acquire_compression_lock(
                    session_id=parent, holder="other" if lease == "foreign" else "winner", ttl_seconds=ttl)
            for owner, text in appends:  # a live lease never fences ordinary appends, owner flush or not
                append_message(db, parent, "user", text, compression_lock_holder="winner" if owner else None)
            before = ["original", *(text for _, text in appends)]
            assert [m["content"] for m in get_messages(db, parent)] == before

            messages = [{"role": "user", "content": f"summary {t}"} for t in handoff]
            poisoned = poison is not None and poison < len(messages)
            if poisoned:  # a handoff row the real insert rejects (NOT NULL), mid-transaction
                messages[poison]["role"] = None
            expect = ((RuntimeError, "lease lost") if lease != "owned"
                      else (sqlite3.IntegrityError, "NOT NULL") if poisoned else None)
            kwargs = dict(parent_session_id=parent, child_session_id=child_id, source="webui",
                          system_prompt=system_prompt, messages=messages, compression_lock_holder="winner")
            if expect is None:
                publish_compression_child(db, **kwargs)
                assert get_session(db, parent)["end_reason"] == "compression"
                child = find_live_compression_child(db, parent)
                assert child is not None and child["id"] == child_id and child["system_prompt"] == system_prompt
                assert [m["content"] for m in get_messages(db, child_id)] == [f"summary {t}" for t in handoff]
            else:
                with pytest.raises(expect[0], match=expect[1]):
                    publish_compression_child(db, **kwargs)
                assert get_session(db, parent)["ended_at"] is None and get_session(db, child_id) is None
            assert [m["content"] for m in get_messages(db, parent)] == before


# ── 3. holder replay ────────────────────────────────────────────────────────────────────────────────────────────

_BUSY = {
    "legacy": lambda: SessionCompressionInProgressError("compression in progress"),
    "contract": lambda: CompressionInProgress("s-1"),
    "other": lambda: ValueError("not a lease collision"),
}


def _c1_rows(db, kind: str) -> list[str]:
    return [r[0] for r in db._read_all("SELECT key FROM state_meta WHERE key LIKE ?", (f"c1-{kind}-%",))]


@settings(max_examples=4, deadline=None, phases=(Phase.explicit, Phase.reuse, Phase.generate))
@given(failures=st.fixed_dictionaries({kind: st.integers(0, 3) for kind in _BUSY}))
@example(failures={"legacy": 2, "contract": 2, "other": 1})
@example(failures={"legacy": 0, "contract": 3, "other": 0})
def test_a_lease_refused_write_is_replayed_and_lands_once(failures):
    with _c1_stores("p") as stores:
        _, db, _ = stores["p"]
        for kind, n in failures.items():
            attempts = []

            def write(conn, kind=kind, n=n, attempts=attempts):  # inserts, then refuses: a replay rolls it back
                attempts.append(1)
                conn.execute("INSERT INTO state_meta (key, value) VALUES (?, 'x')", (f"c1-{kind}-{len(attempts)}",))
                if len(attempts) <= n:
                    raise _BUSY[kind]()
                return len(attempts)

            if kind == "other" and n:
                with pytest.raises(ValueError):
                    db._execute_write(write)
                assert len(attempts) == 1 and _c1_rows(db, kind) == []
            else:
                assert db._execute_write(write) == n + 1
                assert _c1_rows(db, kind) == [f"c1-{kind}-{n + 1}"]


@pytest.mark.parametrize("kind", ["legacy", "contract"])
def test_a_lease_held_past_the_compression_budget_raises(kind):
    with _c1_stores("p") as stores:
        _, db, _ = stores["p"]
        db._COMPRESSION_BUSY_WAIT_S = 0.2  # budget on this one real instance
        attempts = []

        def write(conn):
            attempts.append(1)
            raise _BUSY[kind]()

        started = time.monotonic()
        with pytest.raises(type(_BUSY[kind]())):
            db._execute_write(write)
        assert len(attempts) > 1 and time.monotonic() - started < 3.0


# ── 4. compact columns ──────────────────────────────────────────────────────────────────────────────────────────

def _c1_plant(folder: Path, probe: str) -> Path:
    cache = folder / "cache" / "schema_columns.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"schema_hash": hashlib.sha256(SCHEMA_SQL.encode("utf-8")).hexdigest(),
                                 "tables": {"sessions": {"id": "TEXT", probe: "TEXT"}}}), encoding="utf-8")
    return cache


def _c1_schema_session_columns() -> set[str]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(SCHEMA_SQL)
        return {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
    finally:
        conn.close()


_C1_SCHEMA_COLS = _c1_schema_session_columns()
_PROBE = st.from_regex(r"\A[a-z][a-z0-9_]{3,14}\Z").filter(lambda n: n not in _C1_SCHEMA_COLS)


@settings(max_examples=5, deadline=None, phases=(Phase.explicit, Phase.reuse, Phase.generate))
@given(probes=st.lists(_PROBE, min_size=3, max_size=3, unique=True))
@example(probes=["ambient_probe", "profile_a_probe", "profile_b_probe"])
def test_compact_rows_take_no_column_from_any_folders_cache(probes):
    ambient = get_hermes_home() / "cache" / "schema_columns.json"
    prior = ambient.read_bytes() if ambient.exists() else None
    saved = portability._session_compact_col_names
    portability._session_compact_col_names = None  # cold-start reset of the module cache
    try:
        ambient_bytes = _c1_plant(get_hermes_home(), probes[0]).read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            for name, probe in zip(("a", "b"), probes[1:]):
                _c1_plant(Path(tmp) / name, probe)
            # the profile caches live in the homes _c1_stores creates: plant before opening by reusing the dirs
            with _c1_stores_in(Path(tmp), "a", "b") as stores:
                for name, (store, _db, _home) in stores.items():
                    store.sessions.create(NewSession(f"{name}-1", "cli"))
                    entry = store.sessions.summary(f"{name}-1", compact_rows=True)
                    assert entry is not None and entry.session.session_id == f"{name}-1"
        names = portability._session_compact_col_names
        assert names is not None and "started_at" in names
        assert set(names) <= _C1_SCHEMA_COLS and not set(probes) & set(names)
        assert ambient.read_bytes() == ambient_bytes
    finally:
        portability._session_compact_col_names = saved
        if prior is None:
            ambient.unlink(missing_ok=True)
        else:
            ambient.write_bytes(prior)


@contextlib.contextmanager
def _c1_stores_in(root: Path, *names: str):
    """``_c1_stores`` over existing (pre-planted) profile homes under ``root``."""
    scopes = {n: profile_scope(home=root / n) for n in names}
    backend = SQLiteBackend({scopes[n].hermes_home_key: root / n / "state.db" for n in names})
    try:
        yield {n: (store := backend.open(scopes[n]), store.holder(), root / n) for n in names}
    finally:
        backend.close()


# ── 5. trajectory async ─────────────────────────────────────────────────────────────────────────────────────────

_C1_KEY_ENV = "D6D_C1_TRAJECTORY_KEY"


@pytest.fixture(scope="module")
def c1_llm():
    with pytest.MonkeyPatch.context() as mp, FakeLLMServer() as srv:
        mp.setenv(_C1_KEY_ENV, "sk-fake-c1")
        yield srv


def _c1_compressor(srv: FakeLLMServer, **overrides):
    from trajectory_compressor import CompressionConfig, TrajectoryCompressor

    class _C1Compressor(TrajectoryCompressor):
        def _init_tokenizer(self):  # transformers is not installed in the project env
            self.tokenizer = None

    return _C1Compressor(CompressionConfig(base_url=srv.base_url, api_key_env=_C1_KEY_ENV, max_retries=1,
                                           summary_target_tokens=50, **overrides))


@settings(max_examples=6, deadline=None, phases=(Phase.explicit, Phase.reuse, Phase.generate))
@given(model=st.sampled_from(["kimi-for-coding", "kimi-k2", "kimi", "fake-model", "llama-3-70b"]),
       temperature=st.floats(0.0, 1.5, allow_nan=False).map(lambda t: round(t, 3)))
@example(model="kimi-for-coding", temperature=0.3)
@example(model="fake-model", temperature=0.3)
def test_async_summaries_bind_a_fresh_client_and_honour_the_temperature_contract(c1_llm, model, temperature):
    from openai import AsyncOpenAI
    from trajectory_compressor import TrajectoryMetrics

    comp = _c1_compressor(c1_llm, summarization_model=model, temperature=temperature)
    first, second = comp._get_async_client(), comp._get_async_client()
    assert isinstance(first, AsyncOpenAI) and isinstance(second, AsyncOpenAI) and first is not second
    seen = len(c1_llm.aux_requests())
    for _ in range(2):  # each asyncio.run closes its loop: a client cached across runs would fail the second
        summary = asyncio.run(comp._generate_summary_async("tool output", TrajectoryMetrics()))
        assert summary.startswith("[CONTEXT SUMMARY]: Fake summary")
    bodies = c1_llm.aux_requests()[seen:]
    assert len(bodies) == 2 and all(b["model"] == model for b in bodies)
    for body in bodies:
        if model.startswith("kimi"):
            assert "temperature" not in body
        else:
            assert body["temperature"] == temperature


_JSON_LEAF = st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=8)
_NON_DICT = st.recursive(_JSON_LEAF, lambda inner: st.lists(inner, max_size=3), max_leaves=6)


@settings(max_examples=15, deadline=None)
@given(entry=_NON_DICT | st.dictionaries(st.text(max_size=6).filter(lambda k: k != "conversations"), _JSON_LEAF,
                                         max_size=3))
@example(entry=42)
def test_process_entry_async_passes_unknown_shapes_through(c1_llm, entry):
    comp = _c1_compressor(c1_llm)
    out, metrics = asyncio.run(comp.process_entry_async(entry))
    assert out is entry and not metrics.was_compressed
