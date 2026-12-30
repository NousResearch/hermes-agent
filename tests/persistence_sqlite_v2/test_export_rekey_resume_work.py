"""Export, profile rekey, lineage stamping, resume descent.

Each FIXED line's test pins the work the call no longer does (statements by registered name, snapshots, rows carried
into Python, write transactions) and fails on the base tree (``3f0a7265d0c3``); each parity test holds the answer the
call gave before on the data shapes the change could reach.
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind, SessionRecord
from persistence.conversation.usage import TokenCounts, UsageDelta
from persistence.housekeeping.maintenance import SessionExportRow
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.conversation import _lineage_graph, lineage
from persistence.sqlite_v2.housekeeping import profile_identity
from persistence.sqlite_v2.projections import rollup
from tests.persistence_sqlite_v2.test_stmt_budgets import measuring, store  # noqa: F401 -- the store fixture


def _names(window: Any) -> list[str]:
    by_sql = {st.sql: st.name for st in sql_registry.all_statements()}
    return [by_sql.get(sql, "<unregistered>") for sql, _many in window.statements]


class _Transactions:
    """``holder.read`` and ``holder.write`` recording each snapshot read and each write transaction a block opens."""

    def __init__(self, holder: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self.snapshots = 0
        self.writes = 0
        read, write = holder.read, holder.write

        def read_spy(*args: Any, **kwargs: Any) -> Any:
            self.snapshots += bool(kwargs.get("snapshot", args[0] if args else False))
            return read(*args, **kwargs)

        def write_spy(*args: Any, **kwargs: Any) -> Any:
            self.writes += 1
            return write(*args, **kwargs)
        monkeypatch.setattr(holder, "read", read_spy)
        monkeypatch.setattr(holder, "write", write_spy)


def _write(store: Any, sql: str, params: tuple = ()) -> None:
    store.holder().write(lambda conn: conn.execute(sql, params))


def _raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    with store.holder().read() as conn:
        return [tuple(r) for r in conn.execute(sql, params).fetchall()]


def _create(store: Any, sid: str, source: str = "cli", **fields: Any) -> SessionId:
    return store.sessions.create(NewSession(SessionId(sid), source, **fields))


def _messages(store: Any, sid: str, n: int) -> None:
    if n:
        store.messages.append_batch(SessionId(sid), [NewMessage("user" if k % 2 == 0 else "assistant", f"m{k}")
                                                    for k in range(n)])


def _delta(k: int) -> UsageDelta:
    return UsageDelta(tokens=TokenCounts(input_tokens=100 + k, output_tokens=10), api_call_count=1,
                      estimated_cost_usd=0.01, source="cli")


# ------------------------------------------------------------------ L26 HK-F7 (O10): export_session


def test_export_of_a_session_the_buffer_owes_opens_one_snapshot_and_reads_the_row_once(
        store: Any, monkeypatch: pytest.MonkeyPatch):
    """When the usage buffer owes the session, the export drains it first and then reads the row in one snapshot
    (pre-fix: a snapshot and a row read, the drain, then a second snapshot and row read). The drained usage is in the
    exported row."""
    sid = _create(store, "owed")
    _messages(store, "owed", 3)
    store.usage.queue_usage(sid, _delta(1))
    spy = _Transactions(store.holder(), monkeypatch)
    with measuring(store) as window:
        exported = store.maintenance.export_session(sid)
    names = _names(window)
    assert exported is not None and exported.session.input_tokens == 101 and exported.session.api_call_count == 1
    assert names.count("p1.get.core") == 1, names
    assert names.count("portability.export.pin") == 1, names
    assert spy.snapshots == 1
    assert store.maintenance.export_session(sid).session.input_tokens == 101


def test_the_export_builds_the_row_cells_once_without_the_session_row_dict(store: Any,
                                                                                 monkeypatch: pytest.MonkeyPatch):
    """The export row is built from one ``_row_cells`` dict; ``as_session_row`` (its merged dict, then a second
    comprehension, pre-fix) is not called."""
    sid = _create(store, "once")
    calls: dict[str, int] = {"_row_cells": 0, "as_session_row": 0}
    for name in calls:
        real = getattr(SessionRecord, name)

        def counted(self: Any, *args: Any, _real: Any = real, _name: str = name, **kwargs: Any) -> Any:
            calls[_name] += 1
            return _real(self, *args, **kwargs)
        monkeypatch.setattr(SessionRecord, name, counted)
    assert store.maintenance.export_session(sid) is not None
    assert calls == {"_row_cells": 1, "as_session_row": 0}


def test_usage_queued_after_the_check_and_before_the_snapshot_is_still_exported(store: Any,
                                                                                    monkeypatch: pytest.MonkeyPatch):
    """Usage queued on the exporting holder after the pre-snapshot check, then a later commit by another
    connection (a title), both before the snapshot opens: the snapshot holds the title, so it must hold the usage too
    (the buffer is checked again inside the snapshot, drained, and the snapshot read again)."""
    sid = _create(store, "race")
    holder = store.holder()
    read = holder.read

    def producer() -> None:
        store.usage.queue_usage(sid, _delta(1))
        other = StoreHolder(holder.db_path)
        try:
            assert type(store.sessions)(SimpleNamespace(holder=lambda: other)).set_title(sid, "after usage")
        finally:
            other.close()
    with ThreadPoolExecutor(1) as pool:
        def gate(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("snapshot"):
                monkeypatch.setattr(holder, "read", read)
                pool.submit(producer).result(timeout=10)
            return read(*args, **kwargs)
        monkeypatch.setattr(holder, "read", gate)
        exported = store.maintenance.export_session(sid)
    assert (exported.session.title, exported.session.input_tokens) == ("after usage", 101)


@pytest.mark.parametrize("kind", [SessionLineageKind.NONE, SessionLineageKind.BRANCH, SessionLineageKind.RESET])
def test_the_export_row_is_the_session_row(store: Any, kind: SessionLineageKind):
    """The export row is ``sessions.get``'s row, column for column, with the markers lifted out of the config, on a
    plain, a branched and a reset child (the export no longer goes through ``as_session_row``'s dict)."""
    _create(store, "p", model_config={"k": 1})
    _messages(store, "p", 2)
    _create(store, "c", "telegram", parent_session_id=SessionId("p"), lineage_kind=kind, model_config={"x": [1, 2]},
            session_key="agent:main:telegram:1", origin={"platform": "telegram"})
    _messages(store, "c", 4)
    store.usage.queue_usage(SessionId("c"), _delta(3))
    store.usage.flush_usage()
    exported = store.maintenance.export_session(SessionId("c"), include_inactive=True)
    expected = store.sessions.get(SessionId("c")).as_session_row()
    row = exported.session
    columns = [name for name in SessionExportRow.__dataclass_fields__
               if name not in ("last_active", "reset_from", "branched_from")]
    assert {name: getattr(row, name) for name in columns} == {name: expected[name] for name in columns}
    assert row.reset_from == expected.get("_reset_from") and row.branched_from == expected.get("_branched_from")
    assert (row.branched_from is not None) == (kind is SessionLineageKind.BRANCH)
    assert (row.reset_from is not None) == (kind is SessionLineageKind.RESET)
    assert len(exported.messages) == 4


# ------------------------------------------------------------------ L20 HK-F10: the absent-profile probe


def _receipt(store: Any, kind: str, key: str, body: str) -> None:
    _write(store, "INSERT INTO receipts(key, kind, result_json, created_at) VALUES (?, ?, ?, 0)", (key, kind, body))


def test_an_absent_profile_carries_no_receipt_member_into_python(store: Any, monkeypatch: pytest.MonkeyPatch):
    """A rekey of a profile no receipt names tests no receipt in Python (pre-fix: every bind and create receipt's
    ``route`` and ``entry`` were carried out of SQLite and handed to ``_move``), and opens no write."""
    for n in range(20):
        _receipt(store, "bind", f"bind:b{n}", json.dumps({"route": f"agent:other:telegram:{n}", "policy": "x" * 50}))
        _receipt(store, "create", f"create:c{n}", json.dumps({"entry": {"session_key": f"agent:other:cli:{n}",
                                                                        "origin": {"profile": "other"}}}))
    moved: list[Any] = []
    real = profile_identity._move
    monkeypatch.setattr(profile_identity, "_move", lambda *a: moved.append(a) or real(*a))
    spy = _Transactions(store.holder(), monkeypatch)
    counts = store.profile_identity.rekey_profile("ghost", "beta").as_dict()
    assert set(counts.values()) == {0}
    assert moved == []
    assert spy.writes == 0


def test_a_repeated_rekey_carries_no_already_moved_receipt_into_python(store: Any,
                                                                           monkeypatch: pytest.MonkeyPatch):
    """Receipts minted by the old profile keep naming it in ``profile_id`` (``_move`` never reads it).
    After a rekey moved every route and entry, a repeat finds nothing to move and tests no receipt in Python."""
    for n in range(20):
        _receipt(store, "bind", f"bind:{n}", json.dumps({"profile_id": "alpha", "route": f"agent:alpha:cli:{n}"}))
        _receipt(store, "create", f"create:{n}", json.dumps({"profile_id": "alpha",
                                                            "entry": {"session_key": f"agent:alpha:cli:{n}"}}))
    counts = store.profile_identity.rekey_profile("alpha", "beta").as_dict()
    assert counts["api_binding_receipts"] == counts["local_policy_receipts"] == 20
    moved: list[Any] = []
    real = profile_identity._move
    monkeypatch.setattr(profile_identity, "_move", lambda *a: moved.append(a) or real(*a))
    spy = _Transactions(store.holder(), monkeypatch)
    assert set(store.profile_identity.rekey_profile("alpha", "beta").as_dict().values()) == {0}
    assert moved == [] and spy.writes == 0


@pytest.mark.parametrize("kind, body, moves", [
    ("bind", json.dumps({"route": "agent:alpha:telegram:1"}), True),
    ("create", json.dumps({"entry": {"session_key": "agent:alpha:cli:7"}}), True),
    ("create", json.dumps({"entry": {"origin": {"profile": "alpha"}}}), True),
    # The last of a repeated key is what json.loads reads: moved when the last names the profile, not when the first.
    ("bind", '{"route": "elsewhere", "route": "agent:alpha:telegram:1"}', True),
    ("bind", '{"route": "agent:alpha:telegram:1", "route": "elsewhere"}', False),
    ("create", '{"entry": {"origin": {"profile": "alpha"}}, "entry": {"origin": {"profile": "zed"}}}', False),
    # Escapes: the profile and the namespace spelt by JSON escapes, and a lone surrogate after the namespace.
    ("create", json.dumps({"entry": {"origin": {"profile": "alpha"}}}).replace("alpha", "\\u0061lpha"), True),
    ("bind", '{"route": "\\u0061gent:alpha:x"}', True),
    # Strings that name the profile where _move never looks: no move, so no write.
    ("bind", json.dumps({"policy": "agent:alpha:telegram:1", "profile": "alpha"}), False),
    ("create", json.dumps({"entry": {"origin": {"profile": ["alpha"]}}}), False),
    ("bind", json.dumps({"route": "agent:alphabet:telegram:1"}), False),
    ("bind", json.dumps({"profile_id": "alpha", "entry": {"origin": {"profile": "zed"}, "note": "agent:alpha:x"}}), False),
    ("create", json.dumps({"entry": [{"session_key": "agent:alpha:cli:1"}]}), False),
    ("create", json.dumps({"entry": {"origin": [{"profile": "alpha"}]}}), False),
    ("create", '{"\\u0065ntry": {"\\u006frigin": {"pr\\u006ffile": "alpha"}}}', True),
    ("bind", json.dumps(["agent:alpha:telegram:1"]), False),
])
def test_the_probe_and_the_rewrite_agree_on_every_receipt_shape(store: Any, monkeypatch: pytest.MonkeyPatch,
                                                                    kind: str, body: str, moves: bool):
    """A receipt the rekey's rewrite moves is found by the probe (the write is taken and the receipt counted); one it
    does not move leaves the store unwritten."""
    _receipt(store, kind, f"{kind}:x", body)
    spy = _Transactions(store.holder(), monkeypatch)
    counts = store.profile_identity.rekey_profile("alpha", "beta").as_dict()
    field = "api_binding_receipts" if kind == "bind" else "local_policy_receipts"
    assert counts[field] == int(moves)
    assert spy.writes == int(moves)


def test_the_probe_finds_a_namespace_followed_by_a_lone_surrogate(store: Any):
    """A route whose tail after the namespace is a lone surrogate escape (``json.loads`` keeps it, SQLite decodes it
    to other bytes) is still found by the probe: the namespace bytes before it match. Only the probe is checked: the
    rewrite of such a receipt raises at base and at head alike (binding the moved text), outside this line."""
    _receipt(store, "bind", "bind:x", '{"route": "agent:alpha:\\ud800tail"}')
    _receipt(store, "bind", "bind:y", '{"route": "agent:other:\\ud800tail"}')
    with store.holder().read() as conn:
        assert profile_identity._receipts_present(conn, "alpha", "beta")
        assert not profile_identity._receipts_present(conn, "zed", "beta")


# ------------------------------------------------------------------ L11 V2C-L3: stamp_legacy_compression_chains


def _unset(store: Any, sid: str) -> None:
    _write(store, "UPDATE session_origins SET created_source = NULL WHERE session_id = ?", (sid,))


def test_edges_that_cannot_stamp_take_no_writer_and_no_second_pass(store: Any, monkeypatch: pytest.MonkeyPatch):
    """A legacy edge whose parent continues into another child (here an open, unstamped one) stamps nothing;
    the sweep finds that on its snapshot and returns (pre-fix: the writer lock and a second pass over every links row,
    stamping 0, on every call)."""
    _create(store, "lp", "local")
    _create(store, "la", "telegram", parent_session_id=SessionId("lp"))
    _create(store, "lb", "local", parent_session_id=SessionId("lp"))
    _write(store, "UPDATE sessions SET ended_at = 1, end_reason = 'cli_close' WHERE id = 'la'")
    _write(store, "UPDATE sessions SET ended_at = 2, end_reason = 'compression' WHERE id = 'lp'")
    _unset(store, "lp")
    _unset(store, "lb")
    spy = _Transactions(store.holder(), monkeypatch)
    with measuring(store) as window:
        assert store.lineage.stamp_legacy_compression_chains() == 0
    assert spy.writes == 0 and _names(window).count("lineage.legacy_edges") == 1
    assert _raw(store, "SELECT created_source FROM session_origins WHERE session_id = 'lp'") == [(None,)]
    # Once the stamped child is the parent's preferred continuation, the same edge stamps, in the write.
    _write(store, "UPDATE sessions SET ended_at = 3, end_reason = 'cli_close' WHERE id = 'lb'")
    _write(store, "UPDATE sessions SET ended_at = NULL, end_reason = NULL WHERE id = 'la'")
    assert store.lineage.stamp_legacy_compression_chains() == 1
    assert spy.writes == 3
    assert _raw(store, "SELECT created_source FROM session_origins WHERE session_id = 'lp'") == [("telegram",)]
    assert store.lineage.stamp_legacy_compression_chains() == 0
    assert spy.writes == 3


def test_a_chain_of_unset_ancestors_still_stamps_whole(store: Any):
    """The dry check does not change what the write stamps: a chain of two unset compression ancestors stamps both."""
    _create(store, "g", "local")
    _create(store, "p", "local", parent_session_id=SessionId("g"))
    _create(store, "c", "discord", parent_session_id=SessionId("p"))
    for sid, at in (("g", 1), ("p", 2)):
        _write(store, "UPDATE sessions SET ended_at = ?, end_reason = 'compression' WHERE id = ?", (at, sid))
        _unset(store, sid)
    assert store.lineage.stamp_legacy_compression_chains() == 2
    assert _raw(store, "SELECT session_id, created_source FROM session_origins WHERE session_id IN ('g', 'p') "
                       "ORDER BY session_id") == [("g", "discord"), ("p", "discord")]


def test_the_dry_run_ranks_continuations_as_the_write_does(store: Any):
    """A stored message time past the trust window (a migrated legacy value) is dropped by the rollup's
    recency and kept out of the writer's log maximum, so the reader's and the writer's node forms rank children
    differently. The dry run reads the writer's forms, so it stamps what the write stamps (here: ``a`` is preferred
    by its in-window message, its surface reaches the parent)."""
    p = _create(store, "p", "local")
    a = _create(store, "a", "telegram", parent_session_id=p)
    b = _create(store, "b", "local", parent_session_id=p)
    store.messages.append_batch(a, [NewMessage("user", "x", timestamp=1790000000.0)])
    store.messages.append_batch(b, [NewMessage("user", "y", timestamp=1780000000.0)])
    _write(store, "INSERT INTO messages(session_id, seq, kind, role, created_at) VALUES ('a', 2, 'message', 'user', "
                  "9000000000)")
    _write(store, "UPDATE sessions SET created_at = 1700000000")
    _write(store, "UPDATE sessions SET end_reason = 'compression', ended_at = 1700000001 WHERE id = 'p'")
    _unset(store, "p")
    _unset(store, "b")
    rollup.fold_now(store.holder())
    assert store.lineage.stamp_legacy_compression_chains() == 1
    assert _raw(store, "SELECT created_source FROM session_origins WHERE session_id = 'p'") == [("telegram",)]


# ------------------------------------------------------------------ O20: the resume descent's narrow graph read


def test_the_resume_descent_reads_the_narrow_component(store: Any):
    """The descent reads its component through ``sessions.component_nodes.descent`` (no view, runtime, rollup
    or message-time read per node), not the full node statement."""
    _create(store, "r0")
    _messages(store, "r0", 2)
    with measuring(store) as window:
        assert store.lineage.resolve_resume_target(SessionId("r0")) == "r0"
    names = _names(window)
    assert "sessions.component_nodes.descent" in names and "sessions.component_nodes" not in names, names
    text = sql_registry.get("sessions.component_nodes.descent").sql
    for table in ("session_views", "session_runtime", "session_rollup"):
        assert table not in text


def _full(conn: Any, sid: str, *, min_messages: int) -> Any:
    return _lineage_graph.component_graph(conn, [sid], min_messages=min_messages)


def _resolve_both(store: Any, monkeypatch: pytest.MonkeyPatch, sids: list[str]) -> tuple[list[str], list[str]]:
    narrow = [str(store.lineage.resolve_resume_target(SessionId(s))) for s in sids]
    with monkeypatch.context() as m:
        m.setattr(lineage, "descent_graph", _full)
        full = [str(store.lineage.resolve_resume_target(SessionId(s))) for s in sids]
    return narrow, full


_MARKER = {SessionLineageKind.BRANCH: "_branched_from", SessionLineageKind.DELEGATE: "_delegate_from",
           SessionLineageKind.RESET: "_reset_from"}


def test_the_descent_answers_alike_on_every_lineage_shape(store: Any, monkeypatch: pytest.MonkeyPatch):
    """The narrow read gives the same resume target as the full component read on hand-built shapes: a compression
    chain with an empty tip, forks (branch, delegate, reset markers), a tool child, a legacy reset child on the same
    routing key, siblings ordered by start, a continuation inheriting a fork marker, and a link cycle."""
    t = 1_790_000_000.0

    def node(sid: str, parent: str = "", *, n: int = 1, end: str = "", at: float = 0.0, source: str = "cli",
             kind: SessionLineageKind = SessionLineageKind.NONE, key: str = "", config: Any = None) -> None:
        _create(store, sid, source, parent_session_id=SessionId(parent) if parent else None, lineage_kind=kind,
                session_key=key or None, model_config=config)
        _messages(store, sid, n)
        _write(store, "UPDATE sessions SET created_at = ? WHERE id = ?", (t + at, sid))
        if end:
            _write(store, "UPDATE sessions SET ended_at = ?, end_reason = ? WHERE id = ?", (t + at + 0.5, end, sid))

    # A chain a -> b -> c whose tip is empty: the deepest session with a message wins.
    node("a", end="compression", at=1)
    node("b", "a", end="compression", at=2)
    node("c", "b", n=0, at=3)
    # Forks under a compressed parent: none is descended into; the plain continuation is.
    node("f", end="compression", at=10)
    node("f-branch", "f", at=11, kind=SessionLineageKind.BRANCH)
    node("f-deleg", "f", at=12, kind=SessionLineageKind.DELEGATE)
    node("f-reset", "f", at=13, kind=SessionLineageKind.RESET)
    node("f-tool", "f", at=14, source="tool")
    node("f-cont", "f", at=10.5)
    # A continuation carrying a marker it inherited (naming the grandparent): not descended into either.
    node("g", end="compression", at=20)
    node("g2", "g", end="compression", at=21)
    node("g3", "g2", at=22, config={"_branched_from": "g"})
    # A legacy reset child of a reset-ended parent on the same routing key; and one on another key.
    node("r", end="session_reset", at=30, key="agent:main:telegram:9")
    node("r-same", "r", at=31, key="agent:main:telegram:9")
    node("s", end="session_reset", at=32, key="agent:main:telegram:8")
    node("s-other", "s", at=33, key="agent:main:telegram:7")
    # Siblings by start: the newest-started continuation is descended into first.
    node("o", end="compression", at=40)
    node("o-old", "o", at=41)
    node("o-new", "o", at=42)
    node("o-new2", "o-new", n=0, at=43)
    # A cycle of continuation links, every member ended by compression.
    for i, sid in enumerate(("y1", "y2", "y3")):
        node(sid, end="compression", at=50 + i)
    for child, parent in (("y2", "y1"), ("y3", "y2"), ("y1", "y3")):
        _write(store, "INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES (?, 'continuation', ?, 0)",
               (child, parent))
    sids = [s for (s,) in _raw(store, "SELECT id FROM sessions ORDER BY id")]
    narrow, full = _resolve_both(store, monkeypatch, sids)
    assert narrow == full
    answers = dict(zip(sids, narrow))
    assert answers["a"] == answers["c"] == "c"
    assert answers["f"] == "f-cont" and answers["f-branch"] == "f-branch"
    assert answers["g"] == "g2" and answers["r"] == "r" and answers["s"] == "s-other"
    assert answers["o"] == "o-new"


@pytest.mark.parametrize("seed", range(6))
def test_the_descent_answers_alike_on_random_forests(store: Any, monkeypatch: pytest.MonkeyPatch, seed: int):
    """Random forests of 40 sessions (random parents, link kinds by marker, sources, end reasons, routing keys,
    message counts, starts with ties): the narrow and the full read resolve every session alike."""
    rng = random.Random(seed)
    t = 1_790_000_000.0
    sids: list[str] = []
    for i in range(40):
        sid = f"n{i:02d}"
        parent = rng.choice(sids) if sids and rng.random() < 0.8 else ""
        kind = rng.choice([SessionLineageKind.NONE] * 5 + list(_MARKER)) if parent else SessionLineageKind.NONE
        _create(store, sid, rng.choice(["cli", "cli", "telegram", "tool"]),
                parent_session_id=SessionId(parent) if parent else None, lineage_kind=kind,
                session_key=rng.choice([None, "agent:main:telegram:1", "agent:main:telegram:2"]))
        _messages(store, sid, rng.choice([0, 0, 1, 3]))
        _write(store, "UPDATE sessions SET created_at = ? WHERE id = ?", (t + rng.choice([0, 1, 2, 3, 4]), sid))
        reason = rng.choice(["compression", "compression", "compression", "session_reset", "cli_close", None])
        if reason:
            _write(store, "UPDATE sessions SET ended_at = ?, end_reason = ? WHERE id = ?", (t + 5, reason, sid))
        sids.append(sid)
    narrow, full = _resolve_both(store, monkeypatch, sids)
    assert narrow == full
    assert sum(answer != sid for answer, sid in zip(narrow, sids)) >= 3     # the forest has descents to resolve
