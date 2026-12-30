"""Prune and maintenance stop doing engine work in Python.

One case per ledger line pins the work removed (a statement, a catalog read, a Python decode or filter call), each red
at 3f0a7265d0c3 and green after; the parity cases hold every changed verb to the full session graph's selection (the
code before the change, which still runs where a filter cannot be carried) on stores holding the shapes each change
meets: compression chains with recent and old continuations, fork-marked and tool children, pins, stored instants
outside the trust window, non-ASCII and empty text cells, equal starts.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from pathlib import Path
from typing import Any

import pytest

from persistence.authority.vocabulary import RETRY_HORIZON_S, STEERING
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.housekeeping.maintenance import PruneCriteria
from persistence.sqlite_v2.conversation import _session_graph
from persistence.sqlite_v2.conversation._session_graph import Graph
from persistence.sqlite_v2.housekeeping import maintenance
from tests.persistence_sqlite_v2.test_delete_v2 import (
    DAY, _activity, _seed_selection_store, age, child, create, end, pin, raw, retired, sid, turn, write,
)
from tests.persistence_sqlite_v2.test_maintenance_reads_without_graph import _CATALOGS, _names, _seed_sg, _sg_criteria
from tests.persistence_sqlite_v2.test_search_housekeeping_work import _Writes
from tests.persistence_sqlite_v2.test_stmt_budgets import measuring, store  # noqa: F401  (the store fixture)


def _graph_builds(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Every whole-catalog ``Graph(conn)`` built (lazy and closed graphs are not)."""
    built: list[bool] = []
    real = Graph.__init__

    def recording(self: Graph, conn: Any, **kwargs: Any) -> None:
        built.append(_session_graph._on_writer(conn))
        real(self, conn, **kwargs)
    monkeypatch.setattr(Graph, "__init__", recording)
    return built


def _reference(monkeypatch: pytest.MonkeyPatch, fn: Any) -> Any:
    """``fn()`` with every selection forced onto the full session graph (the code before the change)."""
    with monkeypatch.context() as m:
        m.setattr(maintenance, "_narrow", lambda d, c: (c, False, None))
        m.setattr(maintenance, "_graph_free", lambda c, narrow: False)       # a workspace filter too (review F6)
        return fn()


def _raised(fn: Any) -> Any:
    try:
        return fn()
    except Exception as exc:                # the class and text are what is compared
        return type(exc).__name__, str(exc)


def _seed_lineages(store: Any) -> float:
    """``_seed_sg`` plus whole-lineage shapes: an old compression root whose continuation is recent (the root stays),
    a fully old chain (both go), a chain of three, a fork-marked child and a tool child under old compression roots
    (no continuation: the root goes), an archived continuation, workspaces for the prefix filters."""
    now = _seed_sg(store)
    older = now - 200 * DAY

    def old(name: str, *, reason: str = "cli_close") -> None:
        end(store, name, at=older, started=older, reason=reason)
    for root, kid, recent in (("lin-a", "lin-a-cont", True), ("lin-b", "lin-b-cont", False)):
        create(store, root)
        old(root, reason="compression")
        child(store, root, kid, SessionLineageKind.NONE)
        if recent:
            end(store, kid, at=now - DAY, started=now - DAY)
        else:
            old(kid)
    create(store, "lin-c")
    old("lin-c", reason="compression")
    child(store, "lin-c", "lin-c2", SessionLineageKind.NONE)
    old("lin-c2", reason="compression")
    child(store, "lin-c2", "lin-c3", SessionLineageKind.NONE)
    end(store, "lin-c3", at=now - DAY, started=now - DAY)
    create(store, "fork-root")
    old("fork-root", reason="compression")
    child(store, "fork-root", "fork-kid", SessionLineageKind.BRANCH)
    end(store, "fork-kid", at=now - DAY, started=now - DAY)
    create(store, "tool-root")
    old("tool-root", reason="compression")
    store.sessions.create(NewSession(sid("tool-kid"), "tool", parent_session_id=sid("tool-root"),
                                     lineage_kind=SessionLineageKind.NONE))
    end(store, "tool-kid", at=now - DAY, started=now - DAY)
    create(store, "arch-root")
    old("arch-root", reason="compression")
    child(store, "arch-root", "arch-cont", SessionLineageKind.NONE)
    end(store, "arch-cont", at=now - DAY, started=now - DAY)
    pin(store, "arch-cont", archived="user")
    for k, (name, cwd) in enumerate((("ws-a", "/work/proj"), ("ws-b", "/work/proj/sub"), ("ws-c", "/WORK/Proj"),
                                     ("ws-d", "/work/project"), ("ws-e", "C:\\work\\proj\\x"))):
        create(store, name, cwd=cwd, model="gpt-x" if k % 2 else "Claude-Y")
        old(name)
    for name in ("tie-1", "tie-2", "tie-3"):                            # equal starts and no activity: sort ties
        create(store, name)
        end(store, name, at=older, started=older)
    return now


_LINEAGE_CRITERIA = [PruneCriteria(), PruneCriteria(include_pinned=True), PruneCriteria(archived=False),
                     PruneCriteria(lineage_tips_only=True), PruneCriteria(min_messages=1), PruneCriteria(user_id="u1"),
                     PruneCriteria(cwd_prefix="/work/proj"), PruneCriteria(cwd_prefix="/work/proj/"),
                     PruneCriteria(model_like="gpt"), PruneCriteria(branch_like="FEAT/WS"),
                     PruneCriteria(cwd_prefix="/work", end_reason="compression"), PruneCriteria(title_like="bot")]


# ------------------------------------------------------------------ L23 HK-F3: the prune listing


def test_the_whole_lineage_and_prefix_listings_read_no_catalog_and_match_the_graph(
        store: Any, monkeypatch: pytest.MonkeyPatch, caplog: Any):
    now = _seed_lineages(store)
    caplog.set_level(logging.WARNING)
    checked = 0
    for crit in _LINEAGE_CRITERIA:
        for days in (None, 30, 90):
            for whole in (True, False):
                for source in (None, "telegram"):
                    built = _graph_builds(monkeypatch)
                    with measuring(store) as window:
                        got = store.maintenance.list_prune_candidates(days, source, criteria=crit,
                                                                      whole_lineages=whole)
                    assert built == [] and not _CATALOGS & set(_names(window)), (crit, whole)
                    monkeypatch.undo()
                    want = _reference(monkeypatch, lambda: store.maintenance.list_prune_candidates(
                        days, source, criteria=crit, whole_lineages=whole))
                    assert got == want, (crit, days, whole, source)       # rows, order (ties included), values
                    checked += len(want)
    assert checked > 300
    whole = {c.session_id for c in store.maintenance.list_prune_candidates(90, whole_lineages=True)}
    assert {"lin-b", "lin-b-cont", "fork-root", "tool-root"} <= whole          # no continuation after them stays
    assert not {"lin-a", "lin-c", "lin-c2", "arch-root"} & whole                # a later continuation stays: kept
    assert now


def test_the_listing_decodes_no_model_config_outside_the_lineages(store: Any,
                                                                             monkeypatch: pytest.MonkeyPatch):
    """The whole-lineage rule reads the fork markers (each a model-config decode) of the rows below the matched
    compression roots only; the code before decoded every session's."""
    _seed_lineages(store)
    create(store, "plain-parent")                                        # ended, but not by compression
    end(store, "plain-parent", at=time.time() - 300 * DAY, started=time.time() - 300 * DAY)
    for k in range(30):                    # recent (unmatched) children: the old rule climbed and decoded from each one
        child(store, "plain-parent", f"plain-{k}", SessionLineageKind.NONE)
        end(store, f"plain-{k}", at=time.time() - DAY, started=time.time() - DAY)
    decoded: list[str] = []
    real = _session_graph.Node.is_fork_of_parent

    def counting(self: Any, **kwargs: Any) -> bool:
        decoded.append(self.id)
        return real(self, **kwargs)
    monkeypatch.setattr(_session_graph.Node, "is_fork_of_parent", counting)
    found = store.maintenance.list_prune_candidates(90, whole_lineages=True)
    assert "plain-parent" in {c.session_id for c in found}
    assert not {d for d in decoded if d.startswith("plain-")}, decoded
    assert 0 < len(set(decoded)) <= 12, decoded


# ------------------------------------------------------------------ L22 HK-F13: the prune


def test_a_prune_that_matches_nothing_opens_no_write_and_reads_no_catalog(
        store: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _seed_selection_store(store)
    built = _graph_builds(monkeypatch)
    writes = _Writes(store.holder(), monkeypatch)
    with measuring(store) as window:
        assert store.maintenance.prune_sessions(400, media_root=str(tmp_path)).deleted_ids == ()
    assert writes.files == [] and built == []                   # pre-fix: the catalog, then the writer for the reclaim
    assert "maintenance.reclaim_owed" in _names(window) and not _CATALOGS & set(_names(window))


def test_a_reclaim_owed_still_opens_the_write_with_nothing_selected(
        store: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    create(store, "gone")
    end(store, "gone", at=time.time() - 200 * DAY, started=time.time() - 200 * DAY)
    assert store.maintenance.prune_sessions(90, media_root=str(tmp_path)).deleted_ids == ("gone",)
    assert retired(store, "gone") == 1                                   # the sweep's expiring fence
    write(store, "UPDATE receipts SET created_at = ?1 WHERE key = 'retired_session:gone'",
          (time.time() - RETRY_HORIZON_S - 60,))
    writes = _Writes(store.holder(), monkeypatch)
    assert store.maintenance.prune_sessions(90, media_root=str(tmp_path)).deleted_ids == ()
    assert writes.files == ["state"] and retired(store, "gone") is None     # reclaimed, as before


def test_the_prune_deletes_what_the_graph_selected(store: Any, monkeypatch: pytest.MonkeyPatch,
                                                              tmp_path: Path):
    _seed_lineages(store)
    want = _reference(monkeypatch, lambda: store.maintenance.list_prune_candidates(90, whole_lineages=True))
    built = _graph_builds(monkeypatch)
    deleted = store.maintenance.prune_sessions(90, media_root=str(tmp_path)).deleted_ids
    assert built == []                                                   # pre-fix: [False], the whole catalog
    assert set(deleted) == {c.session_id for c in want} and deleted
    assert raw(store, "SELECT COUNT(*) FROM sessions WHERE id IN ('lin-a', 'lin-a-cont', 'lin-c')") == [(3,)]


def test_a_concurrent_pin_still_reselects_inside_the_write(store: Any, monkeypatch: pytest.MonkeyPatch,
                                                                      tmp_path: Path):
    from persistence.sqlite_v2.housekeeping import delete_engine
    for name in ("a", "b"):
        create(store, name)
        end(store, name, at=time.time() - 200 * DAY, started=time.time() - 200 * DAY)
    real = delete_engine.local_conversations
    pinned: list[bool] = []

    def pin_between(conn: Any) -> Any:
        if not pinned:
            pinned.append(True)
            pin(store, "b")
        return real(conn)
    monkeypatch.setattr(delete_engine, "local_conversations", pin_between)
    with measuring(store) as window:
        assert store.maintenance.prune_sessions(90, media_root=str(tmp_path)).deleted_ids == ("a",)
    assert _names(window).count("maintenance.selection_nodes.writer") == 2   # the snapshot, then inside the write


# ------------------------------------------------------------------ L24 HK-F4 and O07: the counts


def test_a_count_with_no_fact_filter_counts_in_sql(store: Any, monkeypatch: pytest.MonkeyPatch):
    now = _seed_sg(store)
    for k in range(40):
        create(store, f"plain-{k}")
        end(store, f"plain-{k}", at=now - 300 * DAY, started=now - 300 * DAY)
    slims: list[str] = []
    real = maintenance._Slim.__init__

    def counting(self: Any, *args: Any, **kwargs: Any) -> None:
        real(self, *args, **kwargs)
        slims.append(self.id)
    monkeypatch.setattr(maintenance._Slim, "__init__", counting)
    with measuring(store) as window:
        count = store.maintenance.count_prune_matches(90, criteria=PruneCriteria(archived=False))
    assert count > 40
    names = _names(window)
    assert names[0] == "maintenance.selection_count" and "maintenance.selection_nodes" not in names, names
    assert set(names[1:]) <= {"sessions.nodes", "sessions.children"}, names     # the pinned chains, read lazily
    assert not [s for s in slims if s.startswith("plain-")], slims       # pre-fix: one _Slim per kept row


def test_a_pinned_count_reads_the_pinned_rows_only(store: Any):
    _seed_selection_store(store)
    with measuring(store) as window:
        assert store.maintenance.count_prune_matches(None, criteria=PruneCriteria(archived=False),
                                                     pinned_only=True) >= 1
    assert _names(window)[0] == "maintenance.selection_nodes.pinned", _names(window)


def test_the_counts_match_the_graph_on_every_filter_shape(store: Any, caplog: Any):
    """Per criteria, cutoff, end mode and source: both counts equal the full graph's selection (and raise what it
    raises), with the warnings of the code before the change for every row it read."""
    now = _seed_sg(store)
    _seed_lineages_extra(store, now)
    caplog.set_level(logging.WARNING)
    crits = _sg_criteria(now) + [PruneCriteria(last_active_after=now - 90 * DAY), PruneCriteria(archived=True),
                                 PruneCriteria(last_active_after=float("nan")), PruneCriteria(last_active_after=1 << 60),
                                 PruneCriteria(cwd_prefix="/work"), PruneCriteria(min_messages=1)]
    compared = nonzero = 0
    for crit in crits:
        for before in (None, now - 30 * DAY, now + DAY):
            c = dataclasses.replace(crit, last_active_before=before)
            for source in (None, "telegram"):
                for how in ({}, {"pinned_only": True}, {"ended": False}):
                    def reference() -> Any:
                        with store.holder().read(snapshot=True) as conn:
                            return len(maintenance.select(Graph(conn), maintenance._Facts(conn), None, source, c,
                                                          **how))
                    want = _raised(reference)
                    if how.get("ended") is False:
                        got = _raised(lambda: store.maintenance.count_open_prune_matches(None, source, criteria=c))
                        if c.include_open:
                            want = 0
                    else:
                        got = _raised(lambda: store.maintenance.count_prune_matches(
                            None, source, criteria=c, pinned_only=bool(how.get("pinned_only"))))
                    assert got == want, (c, source, how)
                    compared += 1
                    nonzero += bool(isinstance(want, int) and want)
    assert compared > 1000 and nonzero > 200


def _seed_lineages_extra(store: Any, now: float) -> None:
    """Pinned compression chains whose rows are clean ASCII (the count must still keep them out) and a workspace."""
    older = now - 200 * DAY
    create(store, "pc-root")
    end(store, "pc-root", at=older, started=older, reason="compression")
    child(store, "pc-root", "pc-cont", SessionLineageKind.NONE)
    end(store, "pc-cont", at=older, started=older, reason="compression")
    child(store, "pc-cont", "pc-cont2", SessionLineageKind.NONE)
    end(store, "pc-cont2", at=older, started=older)
    pin(store, "pc-root")
    create(store, "ws", cwd="/work/x")
    end(store, "ws", at=older, started=older)


# ------------------------------------------------------------------ L25 HK-F5: the idle archive


def test_the_idle_statement_carries_the_recency_compare(store: Any):
    now = _seed_selection_store(store)
    cutoff = now - 30 * DAY
    with store.holder().read(snapshot=True) as conn:
        rows = conn.execute(maintenance._IDLE_ROWS, (cutoff, "compression", maintenance.CANONICAL_BOT_CHAT_TITLE))
        ids = {r[0] for r in rows}
    assert "tail-new" not in ids                     # its rollup is old, its tail recent; pre-fix: returned, then
    assert {"tail-old", "bare"} <= ids               # dropped by a Python compare
    assert "tail-new" not in store.maintenance.list_idle_archive_candidates(30)


def test_the_idle_archive_keeps_its_warnings(store: Any, caplog: Any):
    now = _seed_sg(store)
    caplog.set_level(logging.WARNING)
    found = store.maintenance.list_idle_archive_candidates(30)
    warned = " ".join(r.getMessage() for r in caplog.records)
    for name in ("act-corrupt", "act-neg", "start-big"):
        assert f"on session {name}" in warned, name
    assert "act-old" in found and now


# ------------------------------------------------------------------ L34 S-f: the orphan sweep


def test_s_f_the_orphan_sweep_keeps_a_pinned_chain_without_the_catalog(store: Any):
    old = time.time() - 3600
    create(store, "idle", "tui")
    age(store, "idle", old)
    create(store, "root")
    end(store, "root", reason="compression")
    pin(store, "root")
    store.sessions.create(NewSession(sid("cont-open"), "tui", parent_session_id=sid("root"),
                                     lineage_kind=SessionLineageKind.NONE))
    age(store, "cont-open", old)
    with measuring(store) as window:
        swept = store.maintenance.sweep_orphaned_sessions(max_idle_seconds=60, respect_gateway_heartbeats=False,
                                                          exclude_pinned=True)
    assert set(swept) == {"idle"}                                               # the pinned chain's continuation stays
    assert not _CATALOGS & set(_names(window)), _names(window)                  # pre-fix: sessions.catalog.writer
    assert "maintenance.session_cells" in _names(window)


# ------------------------------------------------------------------ L35 S-g: select's filters


def test_s_g_select_does_not_reapply_the_filters_sql_applied(store: Any, monkeypatch: pytest.MonkeyPatch):
    now = _seed_sg(store)
    calls: dict[str, list[str]] = {}
    wrapped = []
    for name, when, fn in maintenance._CHEAP:
        def spy(n: Any, v: Any, _fn: Any = fn, _name: str = name) -> bool:
            calls.setdefault(_name, []).append(n.id)
            return _fn(n, v)
        wrapped.append((name, when, spy))
    monkeypatch.setattr(maintenance, "_CHEAP", tuple(wrapped))
    crit = PruneCriteria(user_id="u1", started_before=now, started_after=0.0, end_reason="cli_close", chat_id="c1")
    with store.holder().read(snapshot=True) as conn:
        resolved, _narrow, cutoff = maintenance._narrow(None, crit)
        selection = maintenance._selection(conn, cutoff, None, resolved, True)
        maintenance.select(selection, maintenance._Facts(conn), None, None, resolved)
        clean = {n.id for n in selection.values() if maintenance._clean(n) and not n["pinned"]}
    assert clean
    for name in ("user_id", "started_before", "started_after", "end_reason", "chat_id"):
        assert not clean & set(calls.get(name, [])), (name, calls.get(name))   # pre-fix: every row re-filtered


# ------------------------------------------------------------------ O08: the settled-result compaction


def _marks(store: Any, state: Any) -> None:
    write(store, "INSERT INTO state_meta(key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value = "
                 "excluded.value", (maintenance._MARKS_KEY, state if isinstance(state, str) else json.dumps(state)))


def test_a_compaction_with_nothing_fresh_or_due_loads_no_marks(store: Any, monkeypatch: pytest.MonkeyPatch):
    create(store, "s")
    now = time.time()
    tids = [turn(store, "s", "terminal", result="r" * 10, settled=now - 10) for _ in range(5)]
    _marks(store, {"through": now - 10, "edge": tids, "marks": {f"x{k}": now for k in range(500)}})
    loads: list[int] = []
    real = maintenance._load_marks
    monkeypatch.setattr(maintenance, "_load_marks", lambda conn: loads.append(1) or real(conn))
    writes = _Writes(store.holder(), monkeypatch)
    with measuring(store) as window:
        assert store.maintenance.compact_settled_results() == 0
    assert loads == [] and writes.files == []         # pre-fix: every mark validated and copied in Python each call
    assert _names(window) == ["state_meta.get", "maintenance.settled"]


@pytest.mark.parametrize("shape", ["unset", "fresh", "due", "edge-only", "not-json", "bool-mark", "num-edge",
                                   "no-edge", "steering", "list"])
def test_the_probe_says_work_whenever_the_plan_finds_it(store: Any, shape: str):
    create(store, "s")
    now = time.time()
    settled = now - 100
    tid = turn(store, "s", "terminal", result="body", settled=settled,
               outcome=STEERING if shape == "steering" else None)
    marks: dict[str, Any] = {tid: now}
    states: dict[str, Any] = {
        "unset": None, "fresh": {"through": settled, "edge": [], "marks": {}},
        "due": {"through": settled + 1, "edge": [], "marks": {tid: now - RETRY_HORIZON_S - 10}},
        "edge-only": {"through": settled, "edge": [tid], "marks": {}},
        "not-json": "{nope", "bool-mark": {"through": settled + 1, "edge": [], "marks": {tid: True}},
        "num-edge": {"through": settled, "edge": [5], "marks": {}},
        "no-edge": {"through": settled + 1, "marks": marks},
        "steering": {"through": 0, "edge": [], "marks": {}}, "list": [1, 2]}
    if states[shape] is not None:
        _marks(store, states[shape])
    with store.holder().read() as conn:
        probe = maintenance._compaction_owed(conn, time.time())
        state = maintenance._load_marks(conn)
        seen = set(state["marks"]) | set(state["edge"])
        fresh = [t for t, _s in conn.execute(maintenance._SETTLED, (state["through"], STEERING)) if t not in seen]
        due = [t for t, at in state["marks"].items() if at <= time.time() - RETRY_HORIZON_S]
    assert probe or not (fresh or due), (shape, fresh, due)                     # never "nothing" when there is work
    assert probe == bool(fresh or due) or shape in ("not-json", "bool-mark", "num-edge", "list", "unset"), shape


# ------------------------------------------------------------------ review R1: the reproduced cases


def test_a_prune_still_fails_on_an_undecodable_cell_of_a_row_it_would_delete(store: Any, tmp_path: Path):
    create(store, "s", model="m")
    end(store, "s", at=time.time() - 200 * DAY, started=time.time() - 200 * DAY)
    write(store, "UPDATE prefixes SET model = CAST(x'ff' AS TEXT)")
    got = _raised(lambda: store.maintenance.prune_sessions(None, media_root=str(tmp_path)))
    assert got[0] != "PruneResult" and "decode" in str(got).lower(), got
    assert raw(store, "SELECT id FROM sessions") == [("s",)]


def test_the_orphan_sweep_reads_a_pinned_chain_in_a_fixed_number_of_statements(store: Any):
    def chain(n: int) -> int:
        create(store, f"idle{n}", "tui")
        age(store, f"idle{n}", time.time() - 3600)
        prev = f"root{n}"
        create(store, prev)
        end(store, prev, reason="compression")
        pin(store, prev)
        for k in range(n):
            child(store, prev, f"c{n}-{k}", SessionLineageKind.NONE)
            end(store, f"c{n}-{k}", reason="compression")
            prev = f"c{n}-{k}"
        with measuring(store) as window:
            swept = store.maintenance.sweep_orphaned_sessions(max_idle_seconds=60, respect_gateway_heartbeats=False,
                                                              exclude_pinned=True)
        assert f"idle{n}" in swept
        return len(_names(window))
    assert chain(2) == chain(20)                                      # head before the fix: one children read per row


def test_a_nan_mark_reads_as_possible_work(store: Any):
    create(store, "s")
    tid = turn(store, "s", "terminal", result="body", settled=100.0)
    _marks(store, '{"through": 200, "edge": [], "marks": {"a": NaN, "%s": 1}}' % tid)
    with store.holder().read() as conn:
        assert maintenance._compaction_owed(conn, time.time())


def test_a_count_still_fails_on_an_invalid_byte_after_a_nul(store: Any):
    create(store, "s")
    end(store, "s", at=time.time() - 200 * DAY, started=time.time() - 200 * DAY)
    write(store, "UPDATE sessions SET title = CAST(x'6100ff' AS TEXT)")
    got = _raised(lambda: store.maintenance.count_prune_matches(None))
    assert isinstance(got, tuple) and "decode" in got[1].lower(), got


def test_a_source_that_cannot_bind_matches_nothing(store: Any, tmp_path: Path):
    create(store, "s")
    end(store, "s", at=time.time() - 200 * DAY, started=time.time() - 200 * DAY)
    assert store.maintenance.prune_sessions(None, "\udcff", media_root=str(tmp_path)).count == 0
    assert store.maintenance.count_prune_matches(None, "\udcff") == 0
    assert store.maintenance.list_prune_candidates(None, "\udcff", whole_lineages=True) == ()
