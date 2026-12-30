"""The housekeeping and projections family: the statements declared in
``housekeeping/_portability.py``, ``delete_engine.py``, ``maintenance.py``, ``projections_maint.py`` and
``projections/rollup.py``, ``search_docs.py`` name neither ``session_aliases`` nor a segment column, and on a store
without alias rows or segments they decide exactly what they decided before.

The delete-engine cases build one session tree (a root with a conversation, a delegate chain under it, a branch child,
a compression chain, an empty row and a session already retired by an earlier delete) and pin, per engine mode, the
whole outcome: the result, the sessions left, the retirement fences and the links. They pass unchanged on the code
before the rewrite (the victim sets are those it chose).
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any

import pytest

from persistence.conversation.sessions import SessionLineageKind
from persistence.housekeeping.maintenance import STALE_OPEN_EMPTY_MIN_AGE
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2.housekeeping import _portability, delete_engine, maintenance, projections_maint
from persistence.sqlite_v2.projections import rollup, search_docs
from tests.persistence_sqlite_v2.test_delete_v2 import (
    age, child, create, end, exists, lease, pin, raw, run_engine, sid, turn, write,
)
from tests.persistence_sqlite_v2.test_stmt_budgets import seed_conversation, store

# The family's 25 statements at the P1 base (``SC9-STATEMENTS.tsv`` of run r6f497e), by declaring file: rewritten
# (still registered) and deleted (their only purpose was alias data; ``portability.exists`` without its alias arm is the
# text of ``portability.session_exists``, which its callers now run). ``maintenance.lease_facts`` is assembled from
# ``delete_engine.leased``.
_FAMILY: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "delete_engine": (("delete.resolve", "delete.guards", "delete.stale.select", "delete.ids", "delete.detach",
                       "delete.if_empty.facts", "maintenance.lease_facts"), ()),
    "maintenance": (("maintenance.reclaim_leases", "maintenance.usage_totals", "maintenance.export_count",
                     "maintenance.selection_nodes", "maintenance.idle_archive_rows"), ("maintenance.segments",)),
    "projections_maint": (("maintenance.projection_digest.sessions",), ("maintenance.projection_digest.segments",)),
    "_portability": (("portability.title_taken", "portability.link"), ("portability.exists",)),
    "rollup": (("p3.totals", "rollup.fold.row", "rollup.reconcile.row", "p3.usage.full", "p3.cache_tokens.full",
                "rollup.fold.default_count"), ()),
    "search_docs": (("search.docs.read",), ()),
}
# The inventory's own test (``p1-aliases/scripts/sc9_statements.py``): the table, a segment column or the prefix index
# keyed by segment.
_ALIAS = re.compile(r"session_aliases")
_SEGMENT = re.compile(r"\b(segment|from_segment|origin_segment)\b|messages_prefix_segment")


@pytest.mark.parametrize("family", sorted(_FAMILY))
def test_the_family_names_no_alias_and_no_segment_column(family: str):
    registered = {s.name: s.sql for s in sql_registry.all_statements()}
    rewritten, deleted = _FAMILY[family]
    assert [n for n in rewritten if n not in registered] == []
    assert [n for n in rewritten if _ALIAS.search(registered[n]) or _SEGMENT.search(registered[n])] == []
    assert [n for n in deleted if n in registered] == []


# ------------------------------------------------------------------ the delete engine: one tree, every mode


def _tree(store: Any) -> None:
    """r (a conversation) -> r-d -> r-d-d (delegates) and r-b (a branch); c1 -> c2 (a compression chain); e (ended,
    empty); o (open, empty); gone (deleted before the case: a retired session)."""
    seed_conversation(store, "r", exchanges=1)
    child(store, "r", "r-d", SessionLineageKind.DELEGATE)
    child(store, "r-d", "r-d-d", SessionLineageKind.DELEGATE)
    child(store, "r", "r-b", SessionLineageKind.BRANCH)
    create(store, "c1")
    end(store, "c1", reason="compression")
    child(store, "c1", "c2", SessionLineageKind.NONE)
    create(store, "e")
    end(store, "e")
    create(store, "o")
    create(store, "gone")
    assert store.sessions.delete(sid("gone"), media_root="") == ("gone",)


def _state(store: Any) -> tuple[list, list, list]:
    """The sessions left, the retirement fences (session, expiring) and the links (session, kind, parent)."""
    return (raw(store, "SELECT id FROM sessions ORDER BY id"),
            raw(store, "SELECT session_id, expiring FROM receipts WHERE kind = 'retired_session' ORDER BY session_id"),
            raw(store, "SELECT session_id, kind, from_session_id FROM links ORDER BY session_id"))


def _outcome(result: delete_engine.DeleteTxnResult) -> tuple:
    return result.mode, result.deleted, result.guarded, result.pinned, result.refusal


_ALL = [("c1",), ("c2",), ("e",), ("o",), ("r",), ("r-b",), ("r-d",), ("r-d-d",)]
_LINKS = [("c2", "continuation", "c1"), ("r-b", "branch", "r"), ("r-d", "delegation", "r"),
          ("r-d-d", "delegation", "r-d")]


def test_the_closure_takes_the_delegates_detaches_the_branch_and_skips_a_retired_id(store: Any):
    _tree(store)
    result = run_engine(store, ["r", "gone", "missing"])
    assert _outcome(result) == ("closure", ("r", "r-d", "r-d-d"), (), (), None)
    assert len(result.docids) == 4                                     # r's conversation: two exchanges' entries
    assert _state(store) == ([("c1",), ("c2",), ("e",), ("o",), ("r-b",)],
                             [("gone", 0), ("r", 0), ("r-d", 0), ("r-d-d", 0)],
                             [("c2", "continuation", "c1"), ("r-b", "branch", None)])


def test_a_lease_on_a_delegate_refuses_or_skips_the_root(store: Any):
    _tree(store)
    lease(store, "r-d-d", expires=time.time() + 60)
    assert _outcome(run_engine(store, ["r", "e"], refuse_guarded=True)) == ("closure", (), ("r",), (), "guarded")
    assert _outcome(run_engine(store, ["r", "e"], skip_guarded=True)) == ("closure", ("e",), ("r",), (), None)
    assert _state(store) == ([r for r in _ALL if r != ("e",)], [("e", 0), ("gone", 0)], _LINKS)


def test_live_work_on_a_delegate_refuses_and_a_pin_refuses_under_keep_pinned(store: Any):
    _tree(store)
    turn(store, "r-d", "queued")
    assert _outcome(run_engine(store, ["r"])) == ("closure", (), (), (), "session_busy")
    assert _outcome(run_engine(store, ["r"], skip_guarded=True)) == ("closure", (), ("r",), (), None)
    pin(store, "c1")
    assert _outcome(run_engine(store, ["c1"], keep_pinned=True)) == ("closure", (), (), ("c1",), "session_pinned")
    assert _state(store) == (_ALL, [("gone", 0)], _LINKS)


def test_the_chain_variant_and_never_active_take_the_compression_chain(store: Any):
    _tree(store)
    result = run_engine(store, ["c2", "gone"], include_compression_chain=True)
    assert _outcome(result) == ("closure", ("c2", "c1"), (), (), None)
    assert _outcome(run_engine(store, ["r-d"], mode="never_active")) == ("never_active", ("r-d", "r-d-d"), (), (), None)
    assert _state(store) == ([("e",), ("o",), ("r",), ("r-b",)],
                             [("c1", 0), ("c2", 0), ("gone", 0), ("r-d", 1), ("r-d-d", 1)],
                             [("r-b", "branch", "r")])


def test_if_empty_takes_only_the_untitled_empty_childless_row(store: Any):
    _tree(store)
    for target in ("r", "r-d", "c1", "gone"):
        assert _outcome(run_engine(store, [target], mode="if_empty")) == ("if_empty", (), (), (), None)
    lease(store, "o", expires=time.time() + 60)
    assert _outcome(run_engine(store, ["o"], mode="if_empty")) == ("if_empty", (), ("o",), (), None)
    assert _outcome(run_engine(store, ["r-d-d"], mode="if_empty")) == ("if_empty", ("r-d-d",), (), (), None)
    assert _state(store) == ([r for r in _ALL if r != ("r-d-d",)], [("gone", 0), ("r-d-d", 1)],
                             [l for l in _LINKS if l[0] != "r-d-d"])


def test_the_empty_and_stale_open_sweeps(store: Any):
    _tree(store)
    old = time.time() - STALE_OPEN_EMPTY_MIN_AGE.total_seconds() - 60
    for name in ("cron-old", "cron-leased"):
        create(store, name, "cron")
        age(store, name, old)
    lease(store, "cron-leased", expires=time.time() + 60)
    assert _outcome(run_engine(store, [], mode="empty")) == ("empty", ("c1", "e"), (), (), None)
    assert _outcome(run_engine(store, [], mode="stale_open")) == ("stale_open", ("cron-old",), (), (), None)
    assert _state(store) == ([("c2",), ("cron-leased",), ("o",), ("r",), ("r-b",), ("r-d",), ("r-d-d",)],
                             [("c1", 1), ("cron-old", 1), ("e", 1), ("gone", 0)],
                             [("c2", "continuation", None), ("r-b", "branch", "r"), ("r-d", "delegation", "r"),
                              ("r-d-d", "delegation", "r-d")])
    assert exists(store, "cron-leased")


# ------------------------------------------------------------------ the session-list digest keeps its bytes

# The digest keeps the bytes the code before the alias removal computed on a store without alias data: the sessions
# pass keeps a NULL cell where ``links.from_segment`` was read, and the (always empty) folded-segment pass keeps its
# separator. The case that ran the removed statements against today's code was retired with the table and column (the
# SC9 close); this one pins the construction the digest keeps, from the registered statements.
def test_the_digest_keeps_the_bytes_of_the_code_before_the_removal(store: Any):
    sessions = sql_registry.get("maintenance.projection_digest.sessions").sql
    assert "k.kind, k.from_session_id, NULL, h.state" in sessions
    _tree(store)
    rollup.fold_now(store.holder())
    pin(store, "c1")
    write(store, "UPDATE sessions SET title = 'T' WHERE id = 'r'")
    digest = hashlib.blake2b(digest_size=16)
    with store.holder().read(snapshot=True) as conn:
        for statement in (sessions, None, sql_registry.get("maintenance.projection_digest.marks").sql):
            for row in conn.execute(statement) if statement else ():
                digest.update(repr(tuple(row)).encode("utf-8", "backslashreplace"))
                digest.update(b"\0")
            digest.update(b"\1")
    assert store.maintenance.session_projection_digest()[1] == digest.digest()


# ------------------------------------------------------------------ the session import refuses alias and segment data


@pytest.mark.parametrize("payload, field", [
    ({"id": "s", "segment": "s-seg"}, "session.segment"),
    ({"id": "s", "segment": []}, "session.segment"),
    ({"id": "s", "from_segment": {}, "parent_session_id": "p"}, "session.from_segment"),
    ({"id": "s", "origin_segment": ""}, "session.origin_segment"),
    ({"id": "s", "session_aliases": [{"alias": "s-old", "kind": "moved"}]}, "session.session_aliases"),
    ({"id": "s", "messages": [{"role": "user", "content": "hi"}, {"role": "user", "content": "x", "segment": "s-seg"}]},
     "session.messages[1].segment"),
    ({"id": "s", "messages": [{"role": "user", "content": "hi", "origin_segment": []}]},
     "session.messages[0].origin_segment"),
])
def test_the_import_refuses_an_export_carrying_alias_or_segment_data(store: Any, payload: dict, field: str):
    result = store.maintenance.import_sessions([{"id": "fine", "messages": []}, payload])
    assert not result.ok and result.imported == 0
    assert [(e["index"], e["session_id"]) for e in result.errors] == [(1, "s")]
    assert result.errors[0]["error"].startswith(f"{field} carries folded-segment or session-alias data")
    assert "remove the field and import again" in result.errors[0]["error"]
    assert not exists(store, "fine") and not exists(store, "s")                 # nothing written on a refusal


# An export as the code before the change wrote it (``SessionExport``'s dict: the row's columns, then ``messages`` as
# wire rows), trimmed to the fields an import reads; plus the two alias keys carrying nothing.
_PRE_CHANGE_EXPORT = {
    "id": "old-export", "source": "telegram", "user_id": "u1", "model": "m-1", "title": "An old export",
    "started_at": 1700000000.0, "ended_at": 1700000900.0, "end_reason": "cli_close", "input_tokens": 12,
    "output_tokens": 34, "pinned": 1, "segment": None, "session_aliases": [],
    "messages": [
        {"role": "user", "content": "first body", "timestamp": 1700000001.0},
        {"role": "assistant", "content": "second body", "timestamp": 1700000002.0},
        {"role": "user", "content": "third body", "timestamp": 1700000003.0},
    ],
}


def test_an_export_written_before_the_change_imports_as_before(store: Any):
    result = store.maintenance.import_sessions([_PRE_CHANGE_EXPORT])
    assert result.ok and result.imported_ids == ("old-export",)
    row = store.sessions.get(sid("old-export"))
    assert (row.source, row.title, row.started_at, row.ended_at, row.end_reason) == (
        "telegram", "An old export", 1700000000.0, 1700000900.0, "cli_close")
    assert [(m.role, m.content, m.timestamp) for m in store.messages.read_transcript(sid("old-export"))] == [
        ("user", "first body", 1700000001.0), ("assistant", "second body", 1700000002.0),
        ("user", "third body", 1700000003.0)]
    exported = store.maintenance.export_session(sid("old-export"))
    assert exported is not None and exported.session.pinned == 1
    assert (exported.session.input_tokens, exported.session.output_tokens) == (12, 34)


# ------------------------------------------------------------------ the rollup sums a session's usage in id order


def test_the_full_usage_sums_run_in_id_order(store: Any):
    """The baseline first, then the calls after it, as before the rewrite: an order that never overflows where the
    ledger's running sum does not (a baseline of -1 under two calls summing past the integer range)."""
    create(store, "u")
    write(store, "INSERT INTO usage(session_id, entry, at, cache_read_tokens) VALUES "
                 "('u', 'absolute', 1, -1), ('u', 'call', 2, 9223372036854775807), ('u', 'call', 3, 1)")
    with store.holder().read() as conn:
        (cache,) = conn.execute(sql_registry.get("p3.cache_tokens.full").sql, ("u",)).fetchone()
        full = conn.execute(sql_registry.get("p3.usage.full").sql, ("u",)).fetchone()
    assert cache == 9223372036854775807
    assert full[3] == 9223372036854775807                                     # the cache_read_tokens sum
