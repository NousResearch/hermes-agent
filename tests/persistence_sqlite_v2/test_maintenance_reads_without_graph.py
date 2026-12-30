"""The whole-store graph builds and per-row Python filtering left in
``housekeeping/maintenance.py``.

S-f. The retained-tree reads test every session's workspace through ``maintenance.session_cells`` (the catalog's own
cells, without its message tail, rollup and count probe) instead of the full catalog; the orphan sweep reads the pinned rows (``maintenance.pinned_rows``) and builds the
whole graph only when a pinned row ends by compression. Each case pins the verb's result against the full-graph
selection the code before the change ran, on a seeded store, and the warnings the old code emitted.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import time
from pathlib import Path
from typing import Any

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import CANONICAL_BOT_CHAT_TITLE, NewSession, SessionLineageKind
from persistence.housekeeping.maintenance import ORPHAN_REAP_END_REASON, PruneCriteria, TreeServeFacts
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2._backend import translated
from persistence.sqlite_v2.conversation._session_graph import Graph
from persistence.sqlite_v2.housekeeping import maintenance
from tests.persistence_sqlite_v2.test_delete_v2 import (
    DAY, _activity, _seed_selection_store, age, create, end, pin, raw, sid, write,
)
from tests.persistence_sqlite_v2.test_stmt_budgets import _traced_connections, measuring, store

_CATALOGS = {"sessions.catalog", "sessions.catalog.writer"}


def _names(window: Any) -> list[str]:
    by_sql = {st.sql: st.name for st in sql_registry.all_statements()}
    return [by_sql.get(sql, "<unregistered>") for sql, _many in window.statements]


# ------------------------------------------------------------------ S-f: the retained-tree reads


def _graph_tree(store: Any, tree: str) -> tuple[list[str], dict[str, Any], dict[str, Any]]:
    """The rows the code before the change matched: every catalog node whose cwd is the tree or under it."""
    inside = maintenance._inside_tree(tree)
    with store.holder().read(snapshot=True) as conn:
        found = [n for n in Graph(conn).values() if inside(n["cwd"])]
    return sorted(n.id for n in found), {n.id: n.ended_at for n in found}, {n.id: n["chat_id"] for n in found}


def _seed_trees(store: Any, tmp_path: Path) -> Path:
    tree = tmp_path / "tree"
    (tree / "sub").mkdir(parents=True)
    (tmp_path / "tree2").mkdir()
    cases = {
        "at-root": str(tree), "trailing": str(tree) + "/", "below": str(tree / "sub"), "deep": str(tree / "sub" / "x"),
        "backslash": str(tree).replace("/", "\\") + "\\sub", "sibling": str(tmp_path / "tree2"),
        "parent": str(tmp_path), "empty": "", "none": None, "dotted": str(tree) + "/../tree2",
        "unicode": str(tree / "s\u00e9ance"),
    }
    for k, (name, cwd) in enumerate(cases.items()):
        fields = {"chat_id": f"chat-{k}"} if k % 2 else {}
        if cwd is not None:
            fields["cwd"] = cwd
        create(store, name, **fields)
    create(store, "nocwd-chat", chat_id="chat-x")
    return tree


def test_the_tree_reads_read_no_catalog_and_match_the_full_graph(store: Any, tmp_path: Path):
    tree = _seed_trees(store, tmp_path)
    for path in (str(tree), str(tree) + "/", str(tree / "sub"), str(tmp_path / "tree2"), str(tmp_path / "absent")):
        _ids, ended, chats = _graph_tree(store, path)
        with measuring(store) as window:
            served = store.maintenance.tree_served_sessions(path)
            live = store.maintenance.retained_tree_is_live(path)
        assert not _CATALOGS & set(_names(window)), _names(window)
        assert "maintenance.session_cells" in _names(window)
        want_served = any(e is None for e in ended.values())
        assert served.served is want_served, path
        if not want_served:
            assert served.chat_ids == frozenset(c for c in chats.values() if c)
        assert live is False                                                    # no messages, no live turn yet
    matched = ["at-root", "backslash", "below", "deep", "dotted", "trailing", "unicode"]
    assert _graph_tree(store, str(tree))[0] == matched
    for name in matched:
        end(store, name)
    chats = _graph_tree(store, str(tree))[2]
    assert store.maintenance.tree_served_sessions(str(tree)) == TreeServeFacts(
        served=False, chat_ids=frozenset(chats[n] for n in matched if chats[n]))
    store.messages.append_batch(sid("deep"), [NewMessage("user", "hi")])
    assert store.maintenance.retained_tree_is_live(str(tree)) is True
    assert store.maintenance.retained_tree_is_live(str(tree), pending_only=True) is False
    assert store.maintenance.retained_tree_is_live(str(tmp_path / "tree2")) is False


# ------------------------------------------------------------------ S-f: the orphan sweep's pins


def _orphans(store: Any, *names: str) -> None:
    old = time.time() - 3600
    for name in names:
        create(store, name, "tui")
        age(store, name, old)


def test_the_orphan_sweep_reads_the_pins_without_the_graph_when_no_pin_ends_by_compression(store: Any):
    _orphans(store, "idle", "pinned-open", "other")
    pin(store, "pinned-open")
    create(store, "pinned-ended")
    end(store, "pinned-ended")
    pin(store, "pinned-ended")
    with measuring(store) as window:
        swept = store.maintenance.sweep_orphaned_sessions(max_idle_seconds=60, respect_gateway_heartbeats=False,
                                                          exclude_pinned=True)
    assert set(swept) == {"idle", "other"}
    assert not _CATALOGS & set(_names(window)), _names(window)
    assert "maintenance.pinned_rows" in _names(window)


def test_the_orphan_sweep_keeps_a_compression_pin_chain_through_the_whole_graph_and_its_warnings(
        store: Any, caplog: Any):
    _orphans(store, "idle")
    create(store, "root")
    end(store, "root", reason="compression")
    pin(store, "root")
    store.sessions.create(NewSession(sid("cont-open"), "tui", parent_session_id=sid("root"),
                                     lineage_kind=SessionLineageKind.NONE))
    age(store, "cont-open", time.time() - 3600)
    create(store, "corrupt-start")
    age(store, "corrupt-start", 5_000_000_000.0)                            # outside the trust window
    with store.holder().read(snapshot=True) as conn:
        assert maintenance.pinned_kept(Graph(conn)) == {"root", "cont-open"}
    caplog.set_level(logging.WARNING)
    caplog.clear()
    with measuring(store) as window:
        swept = store.maintenance.sweep_orphaned_sessions(max_idle_seconds=60, respect_gateway_heartbeats=False,
                                                          exclude_pinned=True)
    assert set(swept) == {"idle"}                                               # the pinned chain's continuation stays
    # Since L34 (spec 036 pp-h) the sweep reads the pinned rows, the narrow cells pass and the pinned chains, never
    # the whole catalog; so the unrelated corrupt row is no longer decoded inside the sweep and no longer warns.
    assert not _CATALOGS & set(_names(window)), _names(window)
    assert {"maintenance.pinned_rows", "maintenance.session_cells", "maintenance.lineage_down"} <= set(_names(window))
    assert not any("corrupt-start" in r.getMessage() for r in caplog.records)
    assert raw(store, "SELECT end_reason FROM sessions WHERE id = 'cont-open'") == [(None,)]


def _malformed(store: Any, session_id: str) -> None:
    """A title that is not valid UTF-8 (a STRICT TEXT cell holds it; Python cannot decode it)."""
    store.holder().write(lambda conn: conn.execute("UPDATE sessions SET title = CAST(x'FF' AS TEXT) WHERE id = ?",
                                                   (session_id,)))


def _raised(fn: Any) -> tuple[str, str]:
    try:
        fn()
    except Exception as exc:                # the class and text are what is compared
        return type(exc).__name__, str(exc)
    return "none", ""


def test_a_cell_python_cannot_decode_fails_the_tree_reads_and_the_sweep_as_the_catalog_did(store: Any, tmp_path: Path):
    tree = _seed_trees(store, tmp_path)
    _orphans(store, "idle")
    pin(store, "at-root")
    _malformed(store, "sibling")                                                # outside the tree, ended or not

    def catalog() -> None:
        with translated(), store.holder().read(snapshot=True) as conn:
            Graph(conn)
    want = _raised(catalog)
    assert want[0] != "none" and "decode" in want[1].lower()
    assert _raised(lambda: store.maintenance.tree_served_sessions(str(tree))) == want
    assert _raised(lambda: store.maintenance.retained_tree_is_live(str(tree))) == want
    got = _raised(lambda: store.maintenance.sweep_orphaned_sessions(max_idle_seconds=60, exclude_pinned=True,
                                                                     respect_gateway_heartbeats=False))
    assert got == want
    assert raw(store, "SELECT ended_at FROM sessions WHERE id = 'idle'") == [(None,)]   # nothing written


# ------------------------------------------------------------------ S-g: the narrow selection's filters in SQL


def _seed_sg(store: Any) -> float:
    """``_seed_selection_store`` plus the input classes the moved filters meet: a start outside the trust window on
    either side and at infinity, an activity stamp outside it, NULL, empty and non-ASCII text cells, equal starts."""
    now = _seed_selection_store(store)
    old = now - 60 * DAY
    for name, fields in (("u-empty", {"user_id": "", "chat_id": ""}), ("u-accent", {"user_id": "\u00dc", "chat_id": "\u00e9"}),
                         ("u-case", {"user_id": "U1", "chat_id": "C1"}), ("tie-a", {}), ("tie-b", {}),
                         ("start-neg", {}), ("start-big", {}), ("start-inf", {}), ("act-neg", {"user_id": "u1"}),
                         ("title-empty", {}), ("title-accent", {})):
        create(store, name, "telegram", **fields)
        end(store, name, at=old, started=old, reason="r\u00e9set" if name == "u-accent" else "cli_close")
    for name, start in (("start-neg", -5.0), ("start-big", 5_000_000_000.0), ("start-inf", float("inf"))):
        age(store, name, start)
    _activity(store, "act-neg", -1.0)
    write(store, "UPDATE sessions SET title = '' WHERE id = 'title-empty'")
    write(store, "UPDATE sessions SET title = ?1 WHERE id = 'title-accent'", (CANONICAL_BOT_CHAT_TITLE.upper() + "\u00e9",))
    return now


def _sg_criteria(now: float) -> list[PruneCriteria]:
    old = now - 60 * DAY
    bounds: list[Any] = [old, old + 1, now - 30 * DAY, int(now), True, 0, -1, float("nan"), float("inf"), 1 << 70]
    out = [PruneCriteria(), PruneCriteria(include_pinned=True), PruneCriteria(lineage_tips_only=True),
           PruneCriteria(lineage_tips_only=True, include_pinned=True)]
    out += [PruneCriteria(started_before=b) for b in bounds] + [PruneCriteria(started_after=b) for b in bounds]
    for value in ("u1", "U1", "", "\u00dc", "c1", "C1", "\u00e9", "\ud800", "nobody"):
        out += [PruneCriteria(user_id=value), PruneCriteria(chat_id=value)]
    for value in ("cli_close", "compression", ORPHAN_REAP_END_REASON, "r\u00e9set", "R\u00c9SET", ""):
        out.append(PruneCriteria(end_reason=value))
    out += [PruneCriteria(started_before=now, started_after=old, user_id="u1", lineage_tips_only=True),
            PruneCriteria(end_reason="cli_close", chat_id="c1", started_after=-10.0, archived=False)]
    return out


# ``maintenance.selection_nodes`` at 1e8ef38d (the text before the change), rebuilt from the parts it shares with the
# head's text and pinned by its sha256 there: the reference arm of the parity cases.
_BASE_SELECTION_SHA256 = "5c7bed3d160016b33cb818ee3305e16e1b0afb59de11d88193f8d2a891c7c313"


def _base_selection(conn: Any, cutoff: Any, ended: Any, source: Any, archived: Any) -> Any:
    m = maintenance
    sql = f"""WITH {m._ROWS}
    SELECT g.id, g.id, NULL, 1, g.started, g.title, g.ended_at, g.end_reason, NULL, NULL,
        o.source, o.user_id, o.chat_id, v.pinned, v.archived, v.hidden, r.activity_at, {m._TAIL},
        {m._trusted("ru.last_msg_at")}
    {m._JOINS}
    LEFT JOIN session_origins o ON o.session_id = g.id
    WHERE (?1 IS NULL OR v.pinned = 1 OR {m._UNRECENT})
      AND (?2 IS NULL OR v.pinned = 1 OR (g.ended_at IS NOT NULL) = ?2)
      AND (?3 IS NULL OR v.pinned = 1 OR IFNULL(o.source, '') = ?3)
      AND (?4 IS NULL OR v.pinned = 1 OR (v.archived IS NOT NULL) = ?4)"""
    assert hashlib.sha256(sql.encode()).hexdigest() == _BASE_SELECTION_SHA256
    flag = (lambda v: None if v is None else int(v))
    selection = m._Selection.__new__(m._Selection)
    selection.by_id = {row[0]: m._Slim(dict(zip(m._SELECTION_COLUMNS[:-1], row)))
                       for row in conn.execute(sql, (cutoff, flag(ended), source or None, flag(archived)))}
    selection._lineage = Graph.lazy(conn)
    return selection


def _arms(conn: Any, cutoff: Any, source: Any, resolved: PruneCriteria, how: dict) -> tuple[Any, Any]:
    ended = how.get("ended", True)
    base = _base_selection(conn, cutoff, None if resolved.include_open else ended, source,
                           resolved.archived if isinstance(resolved.archived, bool) else None)
    return base, maintenance._selection(conn, cutoff, source, resolved, ended, bool(how.get("pinned_only")))


def test_the_narrow_selection_reads_only_pinned_rows_for_a_pinned_count(store: Any):
    """With ``pinned_only`` the statement returns the pinned rows only (the count reads no unpinned row)."""
    _seed_selection_store(store)
    with store.holder().read(snapshot=True) as conn:
        pinned = maintenance._selection(conn, None, None, PruneCriteria(), True, pinned_only=True)
        everything = maintenance._selection(conn, None, None, PruneCriteria(), True)
    assert sorted(pinned.by_id) == ["pin-recent", "pin-root"]
    assert len(everything.by_id) > len(pinned.by_id)


def test_the_moved_filters_drop_only_rows_select_rejects_without_a_warning(store: Any, caplog: Any):
    """Per criteria, pin mode, end mode, cutoff and source: ``select`` over the statement with the filters bound returns
    exactly the rows, in the same order (ties included, after the recency sort) and with exactly the warnings, that
    ``select`` returns over the statement with every moved filter off (the text before the change, whose added terms
    are then all true)."""
    now = _seed_sg(store)
    caplog.set_level(logging.WARNING)
    compared = matched = dropped = 0
    for crit in _sg_criteria(now):
        for before in (None, now - 30 * DAY, now + DAY):
            for how in ({}, {"pinned_only": True}, {"ended": False}, {"ended": None}):
                for source in (None, "telegram"):
                    resolved, narrow, cutoff = maintenance._narrow(None, dataclasses.replace(crit, last_active_before=before))
                    assert narrow
                    outs = []
                    for moved in (False, True):
                        caplog.clear()
                        with store.holder().read(snapshot=True) as conn:
                            selection = _arms(conn, cutoff, source, resolved, how)[moved]
                            try:
                                found = maintenance.select(selection, maintenance._Facts(conn), None, source, resolved,
                                                           **how)
                                result: Any = [n.id for n in maintenance._recency_order(found)]
                            except TypeError as exc:                    # a bound select cannot compare: same either way
                                result = ("TypeError", str(exc))
                        outs.append((result, [(r.levelno, r.getMessage()) for r in caplog.records], len(selection.by_id)))
                    assert outs[0][:2] == outs[1][:2], (crit, before, how, source)
                    compared += 1
                    matched += len(outs[0][0]) if isinstance(outs[0][0], list) else 0
                    dropped += outs[0][2] - outs[1][2]
    assert compared > 500 and matched > 500 and dropped > 500           # the matrix drops rows and matches rows


def test_a_dirty_row_still_warns_under_a_moved_filter(store: Any, caplog: Any):
    """A row holding a stored instant outside the trust window reaches ``select`` under every moved filter, so its
    warning fires as before, though the filter then rejects it."""
    now = _seed_sg(store)
    caplog.set_level(logging.WARNING)
    for crit in (PruneCriteria(started_before=1.0), PruneCriteria(user_id="nobody"), PruneCriteria(chat_id="nobody"),
                 PruneCriteria(end_reason="nobody"), PruneCriteria(started_after=now * 2)):
        caplog.clear()
        assert store.maintenance.count_prune_matches(None, None, criteria=dataclasses.replace(
            crit, last_active_before=now + DAY)) == 0
        warned = " ".join(r.getMessage() for r in caplog.records)
        for name in ("act-corrupt", "act-neg", "start-neg", "start-big", "start-inf"):
            assert f"on session {name}" in warned, (crit, name)


def test_each_moved_filter_drops_clean_rows_select_rejects(store: Any):
    """Per moved filter alone: the statement drops rows (before ``select``) that the text before the change returned,
    none of them a row ``select`` keeps from that text, and under the start, end-reason, user and chat filters none
    holding a stored instant ``select`` warns about (the pin and lineage-tip filters run before any decode)."""
    now = _seed_sg(store)
    old = now - 60 * DAY
    dirty = {"act-corrupt", "act-neg", "start-neg", "start-big", "start-inf"}
    for crit, how in ((PruneCriteria(), {"pinned_only": True}), (PruneCriteria(lineage_tips_only=True), {}),
                      (PruneCriteria(started_before=old), {}), (PruneCriteria(started_after=old + 1), {}),
                      (PruneCriteria(end_reason="cli_close"), {}), (PruneCriteria(user_id="u1"), {}),
                      (PruneCriteria(chat_id="c1"), {})):
        with store.holder().read(snapshot=True) as conn:
            base, moved = _arms(conn, None, None, crit, how)
            kept = {n.id for n in maintenance.select(base, maintenance._Facts(conn), None, None, crit, **how)}
        dropped = set(base.by_id) - set(moved.by_id)
        assert dropped and not dropped & kept, (crit, how, dropped)
        if not how and not crit.lineage_tips_only:                          # the ?8 to ?12 terms keep a dirty row
            assert not dropped & dirty, (crit, dropped)
        assert set(moved.by_id) <= set(base.by_id)


def test_a_filter_that_raises_still_raises_whatever_a_moved_filter_drops(store: Any):
    """A start bound ``select`` cannot compare raised on the first row it reached; a moved user filter that would drop
    every row stays off, so it still does."""
    _seed_sg(store)
    for crit in (PruneCriteria(started_before="bad", user_id="nobody"),
                 PruneCriteria(last_active_after="bad", chat_id="nobody", lineage_tips_only=True)):
        with store.holder().read(snapshot=True) as conn:
            want = _raised(lambda: maintenance.select(_arms(conn, None, None, crit, {})[0], maintenance._Facts(conn),
                                                      None, None, crit))
        assert want[0] == "TypeError"
        assert _raised(lambda: store.maintenance.count_prune_matches(None, criteria=crit)) == want


def test_a_cell_python_cannot_decode_fails_the_selection_as_before(store: Any):
    """A row the moved start filter rejects is still read, so its undecodable title fails the count as it did."""
    _seed_sg(store)
    _malformed(store, "bare")
    crit = PruneCriteria(started_before=1.0)

    def base() -> None:
        with translated(), store.holder().read(snapshot=True) as conn:
            _arms(conn, None, None, crit, {})[0]
    want = _raised(base)
    assert want[0] != "none" and "decode" in want[1].lower()
    assert _raised(lambda: store.maintenance.count_prune_matches(None, criteria=crit)) == want
