"""Frozen contract for ``hermes_cli.kanban_db_query`` (SPEC.md §2, scenarios G03-G56).

Covers the worker board guard (D-18), board resolution, search, graph, node
fields, the 40 000-character cap and the read-only guarantee. Every scenario of
SPEC.md §6.1 that names this file has its test below.

Fixtures build boards through the repository API (``create_board``,
``create_task``, ``link_tasks``) on an isolated ``HERMES_HOME`` /
``HERMES_KANBAN_HOME``; hostile rows (orphan link, shared id across boards,
60 000-character assignee, a non-SQLite ``kanban.db``) are inserted by SQL in
the fixture only. Timestamps and ids are pinned by SQL so every assertion is
independent of the clock and of the random task-id generator.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import shutil
import sqlite3
from pathlib import Path

import pytest

FIELDS_ORDER = [
    "title", "status", "assignee", "priority", "tenant", "block_kind",
    "parents", "children", "unsatisfied_parents", "last_failure_error",
    "result_preview", "comment_count", "updated_at", "body_preview",
]
DEFAULT_FIELDS = [
    "title", "status", "assignee", "priority", "block_kind",
    "parents", "children", "unsatisfied_parents",
]
FIELDS_MSG = "fields must be a non-empty list of: " + ", ".join(FIELDS_ORDER)
BOARDS_MSG = "boards must be a slug, 'current', 'all', or a non-empty list of slugs"
SEARCH_KEYS = {"ok", "pattern", "nodes", "edges", "counts", "boards",
               "truncated", "next_offset", "errors"}
GRAPH_KEYS = SEARCH_KEYS | {"seed", "board"}


# ---------------------------------------------------------------------------
# Fixture and helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def kb_env(tmp_path, monkeypatch):
    """Isolated kanban home with no worker scope vars (G03/G52-G56 set them)."""
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_DB",
                "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(var, raising=False)
    from hermes_cli import kanban_db as kb
    kb._INITIALIZED_PATHS.clear()
    yield home
    kb._INITIALIZED_PATHS.clear()


def _board(slug, *, db=True):
    """Create a board through the repo API; ``db=False`` leaves board.json only."""
    from hermes_cli import kanban_db as kb
    if db:
        return kb.create_board(slug)
    return kb.write_board_metadata(slug)


def _connect(slug):
    from hermes_cli import kanban_db_connect as kbc
    return kbc.connect_closing(board=slug)


def _task(conn, tid, *, title="task", status=None, priority=0, created_at=1000,
          parents=(), assignee=None, tenant=None, body=None):
    """Create a task via the API, then pin id/created_at/status for determinism."""
    from hermes_cli import kanban_db as kb
    real = kb.create_task(conn, title=title, priority=priority, parents=tuple(parents),
                          assignee=assignee, tenant=tenant, body=body)
    conn.execute("UPDATE tasks SET id = ?, created_at = ? WHERE id = ?", (tid, created_at, real))
    conn.execute("UPDATE task_links SET parent_id = ? WHERE parent_id = ?", (tid, real))
    conn.execute("UPDATE task_links SET child_id = ? WHERE child_id = ?", (tid, real))
    if status is not None:
        conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, tid))
    return tid


def _link(conn, parent_id, child_id):
    from hermes_cli import kanban_db as kb
    kb.link_tasks(conn, parent_id, child_id)


def _set_status(conn, tid, status):
    conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, tid))


def _chain(conn, ids):
    """Create ``ids`` in order and link every node as parent of the next one."""
    for index, tid in enumerate(ids):
        _task(conn, tid, status="ready", title=f"node {index}")
    for parent, child in itertools.pairwise(ids):
        _link(conn, parent, child)


def _compact(resp):
    return json.dumps(resp, ensure_ascii=False, separators=(",", ":"))


def _only_board(slug, ids):
    """One board holding the created ids (in order, priority by position)."""
    _board(slug)
    with _connect(slug) as conn:
        for index, tid in enumerate(ids):
            _task(conn, tid, status="ready", title=f"task {tid}", priority=len(ids) - index)


def _db_counts(db_path):
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        version = conn.execute("PRAGMA schema_version").fetchone()[0]
        counts = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("tasks", "task_links", "task_comments", "task_events", "task_runs")
        }
    finally:
        conn.close()
    return version, counts


# ---------------------------------------------------------------------------
# G06-G13: parameter validation
# ---------------------------------------------------------------------------

def test_fields_unknown_or_empty(kb_env):
    """G06: unknown field refused. G07: the message lists the 14 allowed names in order."""
    from hermes_cli import kanban_db_query as kq
    assert list(kq.KANBAN_QUERY_FIELDS) == FIELDS_ORDER, (
        f"KANBAN_QUERY_FIELDS must be the 14 fields of SPEC §2.7 in order, got {kq.KANBAN_QUERY_FIELDS}")
    for fields in (["title", "bidon"], [], "title"):
        resp = kq.query_kanban({"fields": fields})
        assert resp == {"ok": False, "error": FIELDS_MSG, "errors": []}, (fields, resp)
    message = kq.query_kanban({"fields": []})["error"]
    positions = [message.index(name) for name in FIELDS_ORDER]
    assert positions == sorted(positions), (
        f"fields message must list the 14 names in KANBAN_QUERY_FIELDS order: {message}")


def test_limit_offset_bounds(kb_env):
    """G08: limit 1..100 and offset 0..10000, integer coercion only (no bool)."""
    from hermes_cli import kanban_db_query as kq
    assert kq.KANBAN_QUERY_DEFAULT_LIMIT == 25, kq.KANBAN_QUERY_DEFAULT_LIMIT
    assert kq.KANBAN_QUERY_MAX_LIMIT == 100, kq.KANBAN_QUERY_MAX_LIMIT
    assert kq.KANBAN_QUERY_MAX_OFFSET == 10_000, kq.KANBAN_QUERY_MAX_OFFSET
    limit_msg = "limit must be an integer between 1 and 100"
    offset_msg = "offset must be an integer between 0 and 10000"
    cases = [
        ({"limit": 0}, limit_msg),
        ({"limit": 101}, limit_msg),
        ({"limit": True}, limit_msg),
        ({"limit": "x"}, limit_msg),
        ({"offset": -1}, offset_msg),
        ({"offset": 10001}, offset_msg),
        ({"offset": "abc"}, offset_msg),
    ]
    for args, message in cases:
        resp = kq.query_kanban(args)
        assert resp == {"ok": False, "error": message, "errors": []}, (args, resp)
    assert kq._check_paging({"offset": 10000}, {}) is None
    assert kq._check_paging({"offset": 501}, {}) is None


def test_depth_direction_validation(kb_env):
    """G09: depth outside 0..3 and an unknown direction are refused."""
    from hermes_cli import kanban_db_query as kq
    assert kq.KANBAN_QUERY_DEFAULT_DEPTH == 1, kq.KANBAN_QUERY_DEFAULT_DEPTH
    assert kq.KANBAN_QUERY_MAX_DEPTH == 3, kq.KANBAN_QUERY_MAX_DEPTH
    for depth in (4, -1, True, "x"):
        resp = kq.query_kanban({"seed": "t_0123abcd", "depth": depth})
        assert resp == {"ok": False, "error": "depth must be an integer between 0 and 3",
                        "errors": []}, (depth, resp)
    resp = kq.query_kanban({"seed": "t_0123abcd", "direction": "up"})
    assert resp == {"ok": False, "error": "direction must be one of: parents, children, both",
                    "errors": []}, resp


def test_seed_format_validation(kb_env):
    """G10: a seed outside ^t_[0-9a-f]{8}$ is refused."""
    from hermes_cli import kanban_db_query as kq
    for seed in ("1234", "t_0123abc", "t_0123abcde", "", "t_ZZZZZZZZ"):
        resp = kq.query_kanban({"seed": seed})
        assert resp == {"ok": False, "error": "seed must be a task id like t_0123abcd",
                        "errors": []}, (seed, resp)


def test_status_validation(kb_env):
    """G11: an invalid status names the sorted valid statuses; an empty list is refused."""
    from hermes_cli import kanban_constants as kc
    from hermes_cli import kanban_db_query as kq
    expected = "status must be one of: " + ", ".join(sorted(kc.VALID_STATUSES))
    for status in (["ready", "inconnu"], "readyy"):
        resp = kq.query_kanban({"status": status})
        assert resp == {"ok": False, "error": expected, "errors": []}, (status, resp)
    resp = kq.query_kanban({"status": []})
    assert resp == {"ok": False, "error": "status must not be empty", "errors": []}, resp


def test_boards_empty_validation(kb_env):
    """G12: empty/mistyped boards is a global failure with the dedicated message."""
    from hermes_cli import kanban_db_query as kq
    for boards in ([], "", "   ", 123):
        resp = kq.query_kanban({"boards": boards})
        assert resp == {"ok": False, "error": BOARDS_MSG, "errors": []}, (boards, resp)
    resp = kq.query_kanban({"boards": ["alpha", 123]})
    assert resp == {"ok": False, "error": "boards entries must be strings", "errors": []}, resp


def test_bool_coercion(kb_env):
    """G13: text booleans accepted, garbage refused; include_edges governs edges."""
    from hermes_cli import kanban_db_query as kq
    with _connect("default") as conn:
        _task(conn, "t_00000001", status="ready", assignee="focus", title="parent")
        _task(conn, "t_00000002", status="ready", assignee="focus", title="child")
        _link(conn, "t_00000001", "t_00000002")
    edge = {"board": "default", "parent": "t_00000001", "child": "t_00000002"}
    base = kq.query_kanban({"assignee": "focus"})
    assert base["ok"] is True and base["edges"] == [edge], base
    for value in ("false", 0):
        resp = kq.query_kanban({"assignee": "focus", "include_edges": value})
        assert resp["ok"] is True and resp["edges"] == [], (value, resp)
    resp = kq.query_kanban({"assignee": "focus", "include_edges": "  YES "})
    assert resp["ok"] is True and resp["edges"] == [edge], resp
    bad = kq.query_kanban({"assignee": "focus", "include_edges": "peut-être"})
    assert bad == {"ok": False, "error": "include_edges must be a boolean", "errors": []}, bad
    bad = kq.query_kanban({"has_unsatisfied_parents": "maybe"})
    assert bad == {"ok": False, "error": "has_unsatisfied_parents must be a boolean",
                   "errors": []}, bad
    bad = kq.query_kanban({"include_archived": "nope"})
    assert bad == {"ok": False, "error": "include_archived must be a boolean", "errors": []}, bad


# ---------------------------------------------------------------------------
# G03, G52-G56: worker board guard (D-18)
# ---------------------------------------------------------------------------

def test_worker_default_scope_is_pinned_board(kb_env, monkeypatch):
    """G03: a worker's default scope is its pinned board only."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_0000000a"])
    _only_board("beta", ["t_000000b0"])
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_0000abcd")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "beta")
    resp = kq.query_kanban()
    assert resp["ok"] is True, resp
    assert [n["id"] for n in resp["nodes"]] == ["t_000000b0"], resp["nodes"]
    assert {n["board"] for n in resp["nodes"]} == {"beta"}, resp["nodes"]
    assert list(resp["boards"]) == ["beta"], resp["boards"]


def test_worker_cannot_query_other_board_without_reading_it(kb_env, monkeypatch):
    """G52: another board is refused before any resolution, so its corrupt DB is never read."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq
    _only_board("beta", ["t_000000b0"])
    _board("alpha")
    kb.kanban_db_path("alpha").write_bytes(b"not a sqlite database\x00\x01\x02")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_0000abcd")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "beta")
    resp = kq.query_kanban({"boards": "alpha"})
    assert resp == {"ok": False,
                    "error": "boards is restricted to the worker's pinned board (beta)",
                    "errors": []}, resp
    assert "board read failed" not in json.dumps(resp), resp


def test_worker_scope_refuses_all_and_mixed_lists(kb_env, monkeypatch):
    """G53: all and mixed lists are refused; current and the pinned slug succeed."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_0000000a"])
    _only_board("beta", ["t_000000b0"])
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_0000abcd")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "beta")
    refused = {"ok": False,
               "error": "boards is restricted to the worker's pinned board (beta)",
               "errors": []}
    for boards in ("all", ["beta", "alpha"]):
        resp = kq.query_kanban({"boards": boards})
        assert resp == refused, (boards, resp)
    for boards in ("current", "beta"):
        resp = kq.query_kanban({"boards": boards})
        assert resp["ok"] is True, (boards, resp)
        assert list(resp["boards"]) == ["beta"], (boards, resp["boards"])
        assert [n["id"] for n in resp["nodes"]] == ["t_000000b0"], (boards, resp["nodes"])


def test_worker_scope_applies_to_graph_mode(kb_env, monkeypatch):
    """G54: the guard fires in graph mode too; the pinned board's seed still resolves."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_000000a1"])
    _only_board("beta", ["t_000000b1"])
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_0000abcd")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "beta")
    refused = kq.query_kanban({"boards": "alpha", "seed": "t_000000a1"})
    assert refused == {"ok": False,
                       "error": "boards is restricted to the worker's pinned board (beta)",
                       "errors": []}, refused
    resp = kq.query_kanban({"seed": "t_000000b1"})
    assert resp["ok"] is True, resp
    assert resp["seed"] == "t_000000b1" and resp["board"] == "beta", resp
    assert [n["id"] for n in resp["nodes"]] == ["t_000000b1"], resp["nodes"]
    assert {n["board"] for n in resp["nodes"]} == {"beta"}, resp["nodes"]


def test_invalid_worker_board_pin_fails_closed(kb_env, monkeypatch):
    """G55: an invalid HERMES_KANBAN_BOARD fails closed, never falling back to default."""
    from hermes_cli import kanban_db_query as kq
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_0000abcd")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "!!")
    resp = kq.query_kanban()
    assert resp == {"ok": False, "error": "worker board pin is invalid: !!", "errors": []}, resp


def test_validation_precedes_worker_scope_guard(kb_env, monkeypatch):
    """G56: parameter validation runs before the worker scope guard."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_000000a1"])
    _only_board("beta", ["t_000000b1"])
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_0000abcd")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "beta")
    resp = kq.query_kanban({"boards": "alpha", "limit": 0})
    assert resp == {"ok": False, "error": "limit must be an integer between 1 and 100",
                    "errors": []}, resp


# ---------------------------------------------------------------------------
# G14-G19: board resolution
# ---------------------------------------------------------------------------

def test_default_scope_is_current_board(kb_env, monkeypatch):
    """G14: without boards the current board (HERMES_KANBAN_BOARD here) is queried."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_0000000a"])
    _only_board("beta", ["t_000000b0"])
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "beta")
    resp = kq.query_kanban()
    assert resp["ok"] is True, resp
    assert [n["id"] for n in resp["nodes"]] == ["t_000000b0"], resp["nodes"]
    assert {n["board"] for n in resp["nodes"]} == {"beta"}, resp["nodes"]
    assert list(resp["boards"]) == ["beta"], resp["boards"]


def test_all_boards_requires_db_and_skips_archived(kb_env):
    """G15: all keeps active boards that hold a kanban.db — no boardless, no archived."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_0000000a"])
    _only_board("beta", ["t_000000b0"])
    with _connect("default") as conn:
        _task(conn, "t_000000d0", status="ready", title="home")
    _board("gamma", db=False)
    _board("old")
    kb.write_board_metadata("old", archived=True)
    resp = kq.query_kanban({"boards": "all"})
    assert resp["ok"] is True, resp
    assert list(resp["boards"]) == ["alpha", "beta", "default"], resp["boards"]
    assert {n["board"] for n in resp["nodes"]} == {"alpha", "beta", "default"}, resp["nodes"]


def test_unknown_slug_isolated_error(kb_env):
    """G16: an unknown slug is an isolated error; the other boards still answer."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_0000000a"])
    resp = kq.query_kanban({"boards": ["alpha", "nope"]})
    assert resp["ok"] is True, resp
    assert [n["id"] for n in resp["nodes"]] == ["t_0000000a"], resp["nodes"]
    assert list(resp["boards"]) == ["alpha"], resp["boards"]
    assert resp["errors"] == [{"board": "nope", "error": "board not found"}], resp["errors"]


def test_invalid_slug_isolated_error_and_no_side_effect(kb_env):
    """G17: an invalid slug is isolated and creates nothing under boards/."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_0000000a"])
    root = kb.boards_root()
    # D-06: a mode=ro open of a WAL database creates the empty -wal/-shm sidecars
    # (G50 documents them); nothing else may appear under boards/.
    before = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                    if not p.name.endswith(("-wal", "-shm")))
    resp = kq.query_kanban({"boards": ["../etc", "alpha"]})
    assert resp["ok"] is True, resp
    assert resp["errors"] == [{"board": "../etc", "error": "invalid board slug"}], resp["errors"]
    assert [n["board"] for n in resp["nodes"]] == ["alpha"], resp["nodes"]
    after = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                   if not p.name.endswith(("-wal", "-shm")))
    assert after == before, (before, after)


def test_archived_board_reported_archived(kb_env):
    """G18: an explicitly requested archived board is reported archived."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq
    _board("old")
    kb.write_board_metadata("old", archived=True)
    resp = kq.query_kanban({"boards": "old"})
    assert resp == {"ok": False, "error": "no readable boards",
                    "errors": [{"board": "old", "error": "board is archived"}]}, resp


def test_no_readable_boards_global_error(kb_env):
    """G19: no readable board is a global failure with exactly ok/error/errors."""
    from hermes_cli import kanban_db_query as kq
    resp = kq.query_kanban({"boards": "nope"})
    assert set(resp) == {"ok", "error", "errors"}, resp
    assert resp["ok"] is False and resp["error"] == "no readable boards", resp
    assert resp["errors"] == [{"board": "nope", "error": "board not found"}], resp


# ---------------------------------------------------------------------------
# G20-G29: search
# ---------------------------------------------------------------------------

def test_search_filters_combine(kb_env):
    """G20: status list, assignee and tenant combine across two boards."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", assignee="factory", tenant="t-one", title="a1")
        _task(conn, "t_00000002", status="todo", assignee="factory", tenant="t-one", title="a2")
        _task(conn, "t_00000003", status="ready", assignee="factory", tenant="t-two", title="a3")
        _task(conn, "t_00000004", status="done", assignee="factory", tenant="t-one", title="a4")
    _board("beta")
    with _connect("beta") as conn:
        _task(conn, "t_00000005", status="ready", assignee="factory", tenant="t-one", title="b1")
        _task(conn, "t_00000006", status="todo", assignee="reviewer", tenant="t-one", title="b2")
    resp = kq.query_kanban({"boards": "all", "status": ["ready", "todo"],
                            "assignee": "factory", "tenant": "t-one",
                            "fields": [*DEFAULT_FIELDS, "tenant"]})
    assert resp["ok"] is True, resp
    assert {n["id"] for n in resp["nodes"]} == {"t_00000001", "t_00000002", "t_00000005"}, resp["nodes"]
    assert resp["counts"]["total"] == 3, resp["counts"]
    for node in resp["nodes"]:
        assert node["assignee"] == "factory" and node["tenant"] == "t-one", node


def test_search_case_insensitive_ascii(kb_env):
    """G21: search matches title or body, case-insensitively for ASCII."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", title="CVE-2026-1")
        _task(conn, "t_00000002", status="ready", title="Other", body="see cve report")
        _task(conn, "t_00000003", status="ready", title="nothing here", body="nothing")
    resp = kq.query_kanban({"boards": "alpha", "search": "cVe"})
    assert resp["ok"] is True, resp
    assert {n["id"] for n in resp["nodes"]} == {"t_00000001", "t_00000002"}, resp["nodes"]
    assert resp["counts"]["total"] == 2, resp["counts"]


def test_search_escapes_like_wildcards(kb_env):
    """G22: %, _ and backslash are matched literally in search."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    titles = {
        "t_00000001": "50% fait",
        "t_00000002": "50X fait",
        "t_00000003": "a_b",
        "t_00000004": "aXb",
        "t_00000005": "back\\slash",
    }
    with _connect("alpha") as conn:
        for tid, title in titles.items():
            _task(conn, tid, status="ready", title=title)
    cases = [("50%", {"t_00000001"}), ("a_b", {"t_00000003"}), ("back\\", {"t_00000005"})]
    for needle, expected in cases:
        resp = kq.query_kanban({"boards": "alpha", "search": needle})
        assert resp["ok"] is True, (needle, resp)
        assert {n["id"] for n in resp["nodes"]} == expected, (needle, resp["nodes"])


def test_include_archived_and_explicit_archived_status(kb_env):
    """G23: archived is excluded by default, included by include_archived or an explicit status."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="archived", title="old")
        _task(conn, "t_00000002", status="ready", title="live")
    off = kq.query_kanban({"boards": "alpha", "include_archived": False})
    assert {n["id"] for n in off["nodes"]} == {"t_00000002"}, off["nodes"]
    on = kq.query_kanban({"boards": "alpha", "include_archived": True})
    assert {n["id"] for n in on["nodes"]} == {"t_00000001", "t_00000002"}, on["nodes"]
    explicit = kq.query_kanban({"boards": "alpha", "status": ["archived"]})
    assert {n["id"] for n in explicit["nodes"]} == {"t_00000001"}, explicit["nodes"]


def _build_unsatisfied(conn):
    statuses = ("running", "todo", "blocked", "review", "done", "archived")
    parents, children = [], []
    for index, status in enumerate(statuses, start=1):
        pid = f"t_{index:08x}"
        cid = f"t_{index + 0x10:08x}"
        _task(conn, pid, status="ready", title=f"parent {status}")
        _task(conn, cid, status="ready", title=f"child of {status}")
        _link(conn, pid, cid)
        _set_status(conn, pid, status)
        _set_status(conn, cid, "ready" if status in ("done", "archived") else "todo")
        parents.append(pid)
        children.append(cid)
    standalone = _task(conn, "t_000000aa", status="ready", title="standalone")
    orphan = _task(conn, "t_000000ab", status="ready", title="orphan link")
    conn.execute("INSERT INTO task_links (parent_id, child_id) VALUES (?, ?)", ("t_deadbeef", orphan))
    return parents, children, standalone, orphan


def test_has_unsatisfied_parents_true(kb_env):
    """G24: true keeps only tasks with at least one parent neither done nor archived."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _parents, children, _standalone, _orphan = _build_unsatisfied(conn)
    resp = kq.query_kanban({"boards": "alpha", "has_unsatisfied_parents": True})
    assert resp["ok"] is True, resp
    assert {n["id"] for n in resp["nodes"]} == set(children[:4]), resp["nodes"]
    assert resp["counts"]["total"] == 4, resp["counts"]


def test_has_unsatisfied_parents_false(kb_env):
    """G25: false keeps tasks whose parents are done/archived, absent or orphan-linked."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        parents, children, standalone, orphan = _build_unsatisfied(conn)
    resp = kq.query_kanban({"boards": "alpha", "has_unsatisfied_parents": False,
                            "include_archived": True})
    assert resp["ok"] is True, resp
    expected = set(parents) | {children[4], children[5], standalone, orphan}
    assert {n["id"] for n in resp["nodes"]} == expected, resp["nodes"]
    assert resp["counts"]["total"] == len(expected) == 10, resp["counts"]


def test_search_order_deterministic(kb_env):
    """G26: search order is (-priority, ts, slug, id) with ts the documented COALESCE."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", priority=0, created_at=200)
        _task(conn, "t_00000003", status="ready", priority=0, created_at=100)
        _task(conn, "t_00000004", status="ready", priority=5, created_at=500)
        _task(conn, "t_00000006", status="ready", priority=5, created_at=500)
        _task(conn, "t_00000008", status="ready", priority=5, created_at=999)
        conn.execute("UPDATE tasks SET started_at = 700, completed_at = 450 WHERE id = ?",
                     ("t_00000008",))
        _task(conn, "t_00000009", status="ready", priority=5, created_at=999)
        conn.execute("UPDATE tasks SET started_at = 300 WHERE id = ?", ("t_00000009",))
        _task(conn, "t_0000000a", status="ready", priority=0, created_at=200)
        conn.execute("UPDATE tasks SET priority = NULL WHERE id = ?", ("t_0000000a",))
    _board("beta")
    with _connect("beta") as conn:
        _task(conn, "t_00000002", status="ready", priority=0, created_at=200)
        _task(conn, "t_00000005", status="ready", priority=5, created_at=500)
        _task(conn, "t_00000007", status="ready", priority=5, created_at=50)
        conn.execute("UPDATE tasks SET last_heartbeat_at = 600 WHERE id = ?", ("t_00000007",))
    resp = kq.query_kanban({"boards": "all", "limit": 100})
    assert resp["ok"] is True, resp
    assert [n["id"] for n in resp["nodes"]] == [
        "t_00000009", "t_00000008", "t_00000004", "t_00000006", "t_00000005",
        "t_00000007", "t_00000003", "t_00000001", "t_0000000a", "t_00000002",
    ], resp["nodes"]


def test_pagination_total_truncated_next_offset(kb_env):
    """G27: limit=2 over 5 matches walks total/truncated/next_offset correctly."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_00000001", "t_00000002", "t_00000003", "t_00000004", "t_00000005"])
    pages = [
        (0, ["t_00000001", "t_00000002"], {"total": 5, "returned": 2, "truncated": True}, True, 2),
        (2, ["t_00000003", "t_00000004"], {"total": 5, "returned": 2, "truncated": True}, True, 4),
        (4, ["t_00000005"], {"total": 5, "returned": 1, "truncated": False}, False, None),
    ]
    for offset, ids, counts, truncated, next_offset in pages:
        resp = kq.query_kanban({"boards": "alpha", "limit": 2, "offset": offset})
        assert resp["ok"] is True, (offset, resp)
        assert [n["id"] for n in resp["nodes"]] == ids, (offset, resp["nodes"])
        assert resp["counts"] == counts, (offset, resp["counts"])
        assert resp["truncated"] is truncated, (offset, resp["truncated"])
        assert resp["next_offset"] == next_offset, (offset, resp["next_offset"])
        assert resp["boards"] == {"alpha": 5}, (offset, resp["boards"])


def test_pagination_walks_past_legacy_500_offset(kb_env):
    """G27b: the documented next_offset loop crosses 500 without a validation error."""
    from hermes_cli import kanban_db_query as kq
    ids = [f"t_{index:08x}" for index in range(1, 506)]
    _only_board("alpha", ids)
    offset = 0
    seen = 0
    pages = 0
    while True:
        resp = kq.query_kanban({"boards": "alpha", "limit": 100, "offset": offset})
        assert resp["ok"] is True, (offset, resp)
        seen += len(resp["nodes"])
        pages += 1
        if not resp["truncated"]:
            assert resp["next_offset"] is None, (offset, resp["next_offset"])
            break
        offset = resp["next_offset"]
        assert offset is not None and offset > 0, (offset, resp)
    assert seen == 505, seen
    assert pages == 6, pages


def test_include_edges_only_among_page_nodes(kb_env):
    """G28: edges connect returned page nodes only, and include_edges=false drops them."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", priority=3, title="a")
        _task(conn, "t_00000002", status="ready", priority=2, title="b")
        _task(conn, "t_00000003", status="ready", priority=1, title="c")
        _link(conn, "t_00000001", "t_00000002")
        _link(conn, "t_00000002", "t_00000003")
    edge = {"board": "alpha", "parent": "t_00000001", "child": "t_00000002"}
    resp = kq.query_kanban({"boards": "alpha", "limit": 2})
    assert resp["ok"] is True, resp
    assert [n["id"] for n in resp["nodes"]] == ["t_00000001", "t_00000002"], resp["nodes"]
    assert resp["edges"] == [edge], resp["edges"]
    assert list(resp["edges"][0]) == ["board", "parent", "child"], resp["edges"][0]
    off = kq.query_kanban({"boards": "alpha", "limit": 2, "include_edges": False})
    assert [n["id"] for n in off["nodes"]] == ["t_00000001", "t_00000002"], off["nodes"]
    assert off["edges"] == [], off["edges"]


def test_identity_is_board_and_id(kb_env):
    """G29: the same task id on two boards is two nodes and two edges, each carrying its board."""
    from hermes_cli import kanban_db_query as kq
    for slug in ("alpha", "beta"):
        _board(slug)
        with _connect(slug) as conn:
            _task(conn, "t_cafe0001", status="ready", title=f"parent {slug}")
            _task(conn, "t_cafe0002", status="ready", title=f"child {slug}")
            _link(conn, "t_cafe0001", "t_cafe0002")
    resp = kq.query_kanban({"boards": "all"})
    assert resp["ok"] is True, resp
    pairs = [(n["id"], n["board"]) for n in resp["nodes"]]
    assert pairs == [
        ("t_cafe0001", "alpha"), ("t_cafe0002", "alpha"),
        ("t_cafe0001", "beta"), ("t_cafe0002", "beta"),
    ], pairs
    assert resp["edges"] == [
        {"board": "alpha", "parent": "t_cafe0001", "child": "t_cafe0002"},
        {"board": "beta", "parent": "t_cafe0001", "child": "t_cafe0002"},
    ], resp["edges"]
    assert resp["boards"] == {"alpha": 2, "beta": 2}, resp["boards"]


# ---------------------------------------------------------------------------
# G30-G40: graph mode
# ---------------------------------------------------------------------------

def test_graph_seed_first_then_neighbours(kb_env):
    """G30: seed first, then sorted neighbours; edges limited to the traversed level."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _chain(conn, ["t_00000001", "t_00000002", "t_00000003", "t_00000004", "t_00000005"])
    resp = kq.query_kanban({"boards": "alpha", "seed": "t_00000003",
                            "depth": 1, "direction": "both"})
    assert resp["ok"] is True, resp
    assert [n["id"] for n in resp["nodes"]] == ["t_00000003", "t_00000002", "t_00000004"], resp["nodes"]
    assert resp["edges"] == [
        {"board": "alpha", "parent": "t_00000002", "child": "t_00000003"},
        {"board": "alpha", "parent": "t_00000003", "child": "t_00000004"},
    ], resp["edges"]
    assert resp["seed"] == "t_00000003" and resp["board"] == "alpha", resp
    assert resp["counts"] == {"total": 3, "returned": 3, "truncated": False}, resp["counts"]
    assert resp["boards"] == {"alpha": 3}, resp["boards"]
    assert resp["truncated"] is False and resp["next_offset"] is None, resp
    assert set(resp) == GRAPH_KEYS, sorted(resp)


def test_graph_depth_zero(kb_env):
    """G31: depth 0 returns the seed alone, with no edge."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _chain(conn, ["t_00000001", "t_00000002", "t_00000003", "t_00000004", "t_00000005"])
    resp = kq.query_kanban({"boards": "alpha", "seed": "t_00000003", "depth": 0})
    assert resp["ok"] is True, resp
    assert [n["id"] for n in resp["nodes"]] == ["t_00000003"], resp["nodes"]
    assert resp["edges"] == [], resp["edges"]
    assert resp["counts"] == {"total": 1, "returned": 1, "truncated": False}, resp["counts"]


def test_graph_depth_capped_at_three(kb_env):
    """G32: a chain of 9 with the seed at the centre visits 3 ancestors and 3 descendants."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _chain(conn, [f"t_{index:08x}" for index in range(1, 10)])
    resp = kq.query_kanban({"boards": "alpha", "seed": "t_00000005",
                            "depth": 3, "direction": "both"})
    assert resp["ok"] is True, resp
    assert [n["id"] for n in resp["nodes"]] == [
        "t_00000005", "t_00000002", "t_00000003", "t_00000004",
        "t_00000006", "t_00000007", "t_00000008",
    ], resp["nodes"]
    assert resp["counts"]["total"] == 7, resp["counts"]
    assert "t_00000001" not in {n["id"] for n in resp["nodes"]}, "4th ancestor must stay out"
    assert "t_00000009" not in {n["id"] for n in resp["nodes"]}, "4th descendant must stay out"


def test_graph_direction(kb_env):
    """G33: direction restricts the traversal to parents or to children."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _chain(conn, ["t_00000001", "t_00000002", "t_00000003", "t_00000004", "t_00000005"])
    up = kq.query_kanban({"boards": "alpha", "seed": "t_00000003",
                          "depth": 2, "direction": "parents"})
    assert up["ok"] is True, up
    assert [n["id"] for n in up["nodes"]] == ["t_00000003", "t_00000001", "t_00000002"], up["nodes"]
    down = kq.query_kanban({"boards": "alpha", "seed": "t_00000003",
                            "depth": 2, "direction": "children"})
    assert down["ok"] is True, down
    assert [n["id"] for n in down["nodes"]] == ["t_00000003", "t_00000004", "t_00000005"], down["nodes"]


def test_graph_seed_not_found(kb_env):
    """G34: a seed absent from the selected boards is a global failure naming them in order."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_0000000a"])
    _only_board("beta", ["t_000000b0"])
    resp = kq.query_kanban({"boards": ["alpha", "beta"], "seed": "t_0000dead"})
    assert resp == {"ok": False, "error": "seed t_0000dead not found in: alpha, beta",
                    "errors": []}, resp
    assert set(resp) == {"ok", "error", "errors"}, resp


def test_graph_seed_ambiguous_and_disambiguation(kb_env):
    """G35: a seed on two boards fails on all, and succeeds once boards selects one."""
    from hermes_cli import kanban_db_query as kq
    for slug in ("alpha", "beta"):
        _board(slug)
        with _connect(slug) as conn:
            _task(conn, "t_cafe0001", status="ready", title=f"seed {slug}")
            _task(conn, "t_cafe0002", status="ready", title=f"child {slug}")
            _link(conn, "t_cafe0001", "t_cafe0002")
    ambiguous = kq.query_kanban({"boards": "all", "seed": "t_cafe0001"})
    assert ambiguous == {"ok": False,
                         "error": "seed t_cafe0001 exists on multiple boards: alpha, beta; "
                                  "pass boards to select one",
                         "errors": []}, ambiguous
    chosen = kq.query_kanban({"boards": "beta", "seed": "t_cafe0001"})
    assert chosen["ok"] is True, chosen
    assert chosen["board"] == "beta" and chosen["seed"] == "t_cafe0001", chosen
    assert [n["id"] for n in chosen["nodes"]] == ["t_cafe0001", "t_cafe0002"], chosen["nodes"]
    assert {n["board"] for n in chosen["nodes"]} == {"beta"}, chosen["nodes"]


def test_graph_stays_in_seed_board(kb_env):
    """G36: a link pointing at another board's task id never crosses boards."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_00000001"])
    _only_board("beta", ["t_00000199"])
    with _connect("alpha") as conn:
        conn.execute("INSERT INTO task_links (parent_id, child_id) VALUES (?, ?)",
                     ("t_00000001", "t_00000199"))
    resp = kq.query_kanban({"boards": "alpha", "seed": "t_00000001", "depth": 2})
    assert resp["ok"] is True, resp
    assert [n["id"] for n in resp["nodes"]] == ["t_00000001"], resp["nodes"]
    assert {n["board"] for n in resp["nodes"]} == {"alpha"}, resp["nodes"]
    assert resp["edges"] == [], resp["edges"]
    assert resp["counts"]["total"] == 1, resp["counts"]


def test_graph_ignores_search_filters(kb_env):
    """G37: search-mode filters are accepted and ignored in graph mode."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", assignee="factory", title="seed")
        _task(conn, "t_00000002", status="archived", assignee="reviewer", title="archived neighbour")
        _link(conn, "t_00000001", "t_00000002")
    base = kq.query_kanban({"boards": "alpha", "seed": "t_00000001"})
    filtered = kq.query_kanban({
        "boards": "alpha", "seed": "t_00000001",
        "status": ["ready"], "assignee": "nobody", "tenant": "nowhere",
        "search": "zzz-no-match", "include_archived": False,
        "has_unsatisfied_parents": True,
    })
    assert base["ok"] is True and filtered["ok"] is True, (base, filtered)
    assert filtered["nodes"] == base["nodes"], (base["nodes"], filtered["nodes"])
    assert filtered["edges"] == base["edges"], (base["edges"], filtered["edges"])
    assert "t_00000002" in {n["id"] for n in filtered["nodes"]}, filtered["nodes"]


def test_graph_pagination(kb_env):
    """G38: graph pagination follows [seed] + sorted ids with coherent truncated/next_offset."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", title="seed")
        for tid in ("t_00000002", "t_00000003", "t_00000004", "t_00000005"):
            _task(conn, tid, status="ready", title=f"neighbour {tid}")
        _link(conn, "t_00000002", "t_00000001")
        _link(conn, "t_00000003", "t_00000001")
        _link(conn, "t_00000001", "t_00000004")
        _link(conn, "t_00000001", "t_00000005")
    first = kq.query_kanban({"boards": "alpha", "seed": "t_00000001", "limit": 2, "offset": 0})
    assert [n["id"] for n in first["nodes"]] == ["t_00000001", "t_00000002"], first["nodes"]
    assert first["counts"] == {"total": 5, "returned": 2, "truncated": True}, first["counts"]
    assert first["truncated"] is True and first["next_offset"] == 2, first
    assert first["edges"] == [
        {"board": "alpha", "parent": "t_00000002", "child": "t_00000001"},
    ], first["edges"]
    second = kq.query_kanban({"boards": "alpha", "seed": "t_00000001", "limit": 2, "offset": 2})
    assert [n["id"] for n in second["nodes"]] == ["t_00000003", "t_00000004"], second["nodes"]
    assert second["counts"] == {"total": 5, "returned": 2, "truncated": True}, second["counts"]
    assert second["next_offset"] == 4, second
    third = kq.query_kanban({"boards": "alpha", "seed": "t_00000001", "limit": 2, "offset": 4})
    assert [n["id"] for n in third["nodes"]] == ["t_00000005"], third["nodes"]
    assert third["counts"] == {"total": 5, "returned": 1, "truncated": False}, third["counts"]
    assert third["truncated"] is False and third["next_offset"] is None, third


def test_graph_edges_page_only_but_neighbour_lists_complete(kb_env):
    """G39: with limit=1 edges are empty while the node still lists its direct neighbours."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _chain(conn, ["t_00000001", "t_00000002", "t_00000003", "t_00000004", "t_00000005"])
    resp = kq.query_kanban({"boards": "alpha", "seed": "t_00000003",
                            "limit": 1, "include_edges": True})
    assert resp["ok"] is True, resp
    assert [n["id"] for n in resp["nodes"]] == ["t_00000003"], resp["nodes"]
    assert resp["edges"] == [], resp["edges"]
    node = resp["nodes"][0]
    assert node["parents"] == ["t_00000002"], node
    assert node["children"] == ["t_00000004"], node
    assert resp["counts"] == {"total": 3, "returned": 1, "truncated": True}, resp["counts"]
    assert resp["next_offset"] == 1, resp


def test_graph_fails_on_unreadable_board(kb_env):
    """G40: one unreadable selected board fails the whole graph query."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_00000001"])
    _board("broken")
    kb.kanban_db_path("broken").write_bytes(b"not a sqlite database\x00\x01\x02")
    resp = kq.query_kanban({"boards": "all", "seed": "t_00000001"})
    assert resp == {"ok": False,
                    "error": "graph query requires every selected board readable",
                    "errors": [{"board": "broken", "error": "board read failed"}]}, resp
    assert set(resp) == {"ok", "error", "errors"}, resp


# ---------------------------------------------------------------------------
# G41-G46: node fields
# ---------------------------------------------------------------------------

def test_default_fields_order(kb_env):
    """G41: default node key order and the success envelope of §2.9."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", assignee="factory", priority=2, title="parent")
        _task(conn, "t_00000002", status="ready", assignee="factory", priority=1, title="child")
        _link(conn, "t_00000001", "t_00000002")
    assert list(kq.KANBAN_QUERY_DEFAULT_FIELDS) == DEFAULT_FIELDS, kq.KANBAN_QUERY_DEFAULT_FIELDS
    resp = kq.query_kanban({"boards": "alpha"})
    assert resp["ok"] is True, resp
    assert resp["pattern"] == "search", resp["pattern"]
    assert set(resp) == SEARCH_KEYS, sorted(resp)
    expected_keys = ["id", "board"] + DEFAULT_FIELDS
    assert resp["nodes"], "fixture must return nodes"
    for node in resp["nodes"]:
        assert list(node) == expected_keys, (list(node), expected_keys)


def test_fields_canonical_order(kb_env):
    """G42: explicit fields follow KANBAN_QUERY_FIELDS order, never the caller's order."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", title="one", body="body")
    resp = kq.query_kanban({"boards": "alpha",
                            "fields": ["updated_at", "title", "comment_count",
                                       "unsatisfied_parents", "body_preview"]})
    assert resp["ok"] is True, resp
    assert list(resp["nodes"][0]) == [
        "id", "board", "title", "unsatisfied_parents", "comment_count",
        "updated_at", "body_preview",
    ], list(resp["nodes"][0])


def test_truncation_and_whitespace(kb_env):
    """G43: title/body/result/last_failure_error normalized and truncated at 160/220/180/180."""
    from hermes_cli import kanban_db_query as kq
    assert kq.KANBAN_QUERY_TITLE_CHARS == 160, kq.KANBAN_QUERY_TITLE_CHARS
    assert kq.KANBAN_QUERY_PREVIEW_CHARS == 180, kq.KANBAN_QUERY_PREVIEW_CHARS
    assert kq.KANBAN_QUERY_BODY_PREVIEW_CHARS == 220, kq.KANBAN_QUERY_BODY_PREVIEW_CHARS
    raws = {
        "t_00000001": ("  Alpha   Beta\n\tGamma  " + "x" * 200, "Body\t\n  Text " + "y" * 220,
                       "Result   text " + "z" * 200, "Failure\t here " + "w" * 200),
        "t_00000002": ("  Short \t title  ", None, None, None),
        "t_00000003": ("a" * 160, None, None, None),
        "t_00000004": ("b" * 161, None, None, None),
    }
    _board("alpha")
    with _connect("alpha") as conn:
        for tid, (title, body, result, failure) in raws.items():
            _task(conn, tid, status="ready", title="placeholder")
            conn.execute(
                "UPDATE tasks SET title = ?, body = ?, result = ?, last_failure_error = ? WHERE id = ?",
                (title, body, result, failure, tid),
            )
    resp = kq.query_kanban({"boards": "alpha",
                            "fields": ["title", "body_preview", "result_preview",
                                       "last_failure_error"]})
    nodes = {n["id"]: n for n in resp["nodes"]}
    long_node = nodes["t_00000001"]
    assert long_node["title"] == ("Alpha Beta Gamma " + "x" * 200)[:159].rstrip() + "…", long_node["title"]
    assert len(long_node["title"]) == 160, len(long_node["title"])
    assert long_node["body_preview"] == ("Body Text " + "y" * 220)[:219].rstrip() + "…", long_node["body_preview"]
    assert len(long_node["body_preview"]) == 220, len(long_node["body_preview"])
    assert long_node["result_preview"] == ("Result text " + "z" * 200)[:179].rstrip() + "…", long_node["result_preview"]
    assert len(long_node["result_preview"]) == 180, len(long_node["result_preview"])
    assert long_node["last_failure_error"] == ("Failure here " + "w" * 200)[:179].rstrip() + "…", long_node["last_failure_error"]
    assert len(long_node["last_failure_error"]) == 180, len(long_node["last_failure_error"])
    assert nodes["t_00000002"]["title"] == "Short title", nodes["t_00000002"]["title"]
    assert nodes["t_00000003"]["title"] == "a" * 160, "160 chars is not truncated"
    assert nodes["t_00000004"]["title"] == "b" * 159 + "…", nodes["t_00000004"]["title"]


def test_neighbour_lists_sorted_and_capped(kb_env):
    """G44: parents, children and unsatisfied_parents are sorted and capped at 12."""
    from hermes_cli import kanban_db_query as kq
    assert kq.KANBAN_QUERY_NEIGHBOURS_MAX == 12, kq.KANBAN_QUERY_NEIGHBOURS_MAX
    parent_ids = [f"t_{index:08x}" for index in range(1, 16)]
    child_ids = [f"t_{index:08x}" for index in range(0x101, 0x110)]
    _board("alpha")
    with _connect("alpha") as conn:
        for tid in parent_ids:
            _task(conn, tid, status="ready", title=f"parent {tid}")
        _task(conn, "t_000000aa", status="ready", assignee="focus", title="hub")
        for tid in child_ids:
            _task(conn, tid, status="ready", title=f"child {tid}")
        for tid in parent_ids:
            _link(conn, tid, "t_000000aa")
        for tid in child_ids:
            _link(conn, "t_000000aa", tid)
    resp = kq.query_kanban({"boards": "alpha", "assignee": "focus",
                            "fields": ["parents", "children", "unsatisfied_parents"]})
    assert resp["ok"] is True, resp
    node = resp["nodes"][0]
    assert node["parents"] == parent_ids[:12], node["parents"]
    assert node["children"] == child_ids[:12], node["children"]
    assert node["unsatisfied_parents"] == [{"id": pid, "status": "ready"} for pid in parent_ids[:12]], \
        node["unsatisfied_parents"]


def test_unsatisfied_parents_excludes_done_and_archived(kb_env):
    """G45: unsatisfied_parents omits done and archived parents, siblings of {id,status}."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", title="ready parent")
        _task(conn, "t_00000002", status="done", title="done parent")
        _task(conn, "t_00000003", status="archived", title="archived parent")
        _task(conn, "t_00000004", status="todo", assignee="focus", title="child")
        for pid in ("t_00000001", "t_00000002", "t_00000003"):
            _link(conn, pid, "t_00000004")
    resp = kq.query_kanban({"boards": "alpha", "assignee": "focus",
                            "fields": ["unsatisfied_parents"]})
    assert resp["ok"] is True, resp
    node = resp["nodes"][0]
    assert node["unsatisfied_parents"] == [{"id": "t_00000001", "status": "ready"}], \
        node["unsatisfied_parents"]
    assert list(node["unsatisfied_parents"][0]) == ["id", "status"], node["unsatisfied_parents"][0]


def test_updated_at_and_comment_count(kb_env):
    """G46: updated_at is the documented COALESCE and comment_count counts task_comments."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", title="commented", created_at=1000)
        conn.execute("UPDATE tasks SET last_heartbeat_at = 1234567890 WHERE id = ?",
                     ("t_00000001",))
        for body in ("first", "second"):
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, ?, ?, ?)",
                ("t_00000001", "tester", body, 10),
            )
    resp = kq.query_kanban({"boards": "alpha", "fields": ["updated_at", "comment_count"]})
    assert resp["ok"] is True, resp
    node = resp["nodes"][0]
    assert node["updated_at"] == 1234567890, node
    assert node["comment_count"] == 2, node


# ---------------------------------------------------------------------------
# G47-G49: 40 000-character cap
# ---------------------------------------------------------------------------

CAP_IDS = [f"t_{index:08x}" for index in range(100)]
CAP_ASSIGNEE = "a" * 500


def _build_cap_board(conn):
    """100 nodes (~1 000 serialized chars each) with two intra-page links."""
    for tid in CAP_IDS:
        _task(conn, tid, status="ready", title=f"task {tid}", assignee=CAP_ASSIGNEE)
    _link(conn, "t_00000000", "t_00000001")
    _link(conn, "t_00000032", "t_00000033")
    _set_status(conn, "t_00000000", "ready")
    _set_status(conn, "t_00000001", "ready")


CAP_FIELDS = ["title", "assignee", "body_preview"]


def test_response_cap_trims_tail(kb_env):
    """G47: the serialized response never exceeds 40 000 chars; the tail is trimmed."""
    from hermes_cli import kanban_db_query as kq
    assert kq.KANBAN_QUERY_MAX_CHARS == 40_000, kq.KANBAN_QUERY_MAX_CHARS
    _board("alpha")
    with _connect("alpha") as conn:
        _build_cap_board(conn)
    resp = kq.query_kanban({"boards": "alpha", "limit": 100, "fields": CAP_FIELDS})
    assert resp["ok"] is True, resp
    compact = _compact(resp)
    assert len(compact) <= 40_000, f"serialized response is {len(compact)} chars"
    returned = resp["counts"]["returned"]
    assert returned == len(resp["nodes"]), (returned, len(resp["nodes"]))
    assert 0 < returned < 100, f"expected a trimmed page, returned={returned}"
    assert resp["counts"]["total"] == 100, resp["counts"]
    assert resp["truncated"] is True and resp["counts"]["truncated"] is True, resp
    assert resp["next_offset"] == returned, (resp["next_offset"], returned)
    assert [n["id"] for n in resp["nodes"]] == CAP_IDS[:returned], resp["nodes"]
    page_ids = {n["id"] for n in resp["nodes"]}
    for edge in resp["edges"]:
        assert edge["parent"] in page_ids and edge["child"] in page_ids, edge


def test_cap_pagination_has_no_gap_or_duplicate(kb_env):
    """G48: chaining next_offset covers every match once, edges stay inside each page."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _build_cap_board(conn)
    offset = 0
    seen = []
    pages = []
    while offset is not None:
        resp = kq.query_kanban({"boards": "alpha", "limit": 100, "offset": offset,
                                "fields": CAP_FIELDS})
        assert resp["ok"] is True, (offset, resp)
        assert len(_compact(resp)) <= 40_000, offset
        page_ids = [n["id"] for n in resp["nodes"]]
        assert resp["counts"]["returned"] == len(page_ids), (offset, resp["counts"])
        for edge in resp["edges"]:
            assert edge["parent"] in page_ids and edge["child"] in page_ids, (offset, edge)
        pages.append((offset, page_ids, resp))
        seen.extend(page_ids)
        assert resp["next_offset"] == (offset + len(page_ids) if resp["truncated"] else None), \
            (offset, resp["next_offset"], resp["truncated"])
        offset = resp["next_offset"]
    assert len(seen) == len(set(seen)) == 100, (len(seen), len(set(seen)))
    assert sorted(seen) == sorted(CAP_IDS), seen
    first_offset, first_ids, first_resp = pages[0]
    assert first_offset == 0 and {"t_00000000", "t_00000001"} <= set(first_ids), first_ids
    assert {"board": "alpha", "parent": "t_00000000", "child": "t_00000001"} in first_resp["edges"], \
        first_resp["edges"]


def test_oversized_single_node_fails_closed(kb_env):
    """G49: one node alone above 40 000 chars is a global failure (D-12)."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", title="huge assignee")
        conn.execute("UPDATE tasks SET assignee = ? WHERE id = ?", ("a" * 60000, "t_00000001"))
    resp = kq.query_kanban({"boards": "alpha", "fields": ["assignee"]})
    assert resp == {"ok": False, "error": "response exceeds 40000 characters", "errors": []}, resp
    assert set(resp) == {"ok", "error", "errors"}, resp


# ---------------------------------------------------------------------------
# G50-G51: read-only
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("graph", [False, True], ids=["search", "graph"])
def test_query_keeps_one_board_snapshot_during_unlink(kb_env, monkeypatch, graph):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq

    parent, child = "t_00000001", "t_00000002"
    _board("alpha")
    filters = {"seed": parent, "direction": "children"} if graph else {"has_unsatisfied_parents": True}
    args = {"boards": "alpha", **filters}
    with _connect("alpha") as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        _chain(writer, [parent, child])
        read_nodes = kq._board_nodes

        def unlink_before_details(*args, **kwargs):
            assert kb.unlink_tasks(writer, parent, child)
            return read_nodes(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(kq, "_board_nodes", unlink_before_details)
            during = kq.query_kanban(args)

    # The link selected the child. Its removal belongs to the next query.
    assert during["ok"], during
    assert [node["parents"] for node in during["nodes"] if node["id"] == child] == [[parent]]
    after = kq.query_kanban(args)
    assert after["ok"], after
    assert child not in {node["id"] for node in after["nodes"]}


def test_search_count_and_ids_share_snapshot_during_unlink(kb_env, monkeypatch):
    """A COUNT/ID race must not yield total=1, returned=0, truncated=true."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq

    parent, child = "t_00000001", "t_00000002"
    _board("alpha")
    real_connect = kq._connect_ro
    state = {"unlinked": False}

    class TriggerConnection:
        """Run a writer commit between the COUNT and ID SELECTs of _search."""

        def __init__(self, conn, writer):
            self._conn = conn
            self._writer = writer
            self._executes = 0

        def execute(self, sql, *args, **kwargs):
            self._executes += 1
            if self._executes == 2:
                assert not state["unlinked"]
                assert kb.unlink_tasks(self._writer, parent, child)
                state["unlinked"] = True
            return self._conn.execute(sql, *args, **kwargs)

        def close(self):
            self._conn.close()

    with _connect("alpha") as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        _chain(writer, [parent, child])

        def connect_with_concurrent_unlink(path):
            return TriggerConnection(real_connect(path), writer)

        with monkeypatch.context() as patch:
            patch.setattr(kq, "_connect_ro", connect_with_concurrent_unlink)
            during = kq.query_kanban({"boards": "alpha", "has_unsatisfied_parents": True})
        assert state["unlinked"]

    assert during["ok"], during
    assert during["counts"] == {"total": 1, "returned": 1, "truncated": False}, during
    assert during["truncated"] is False
    assert during["next_offset"] is None
    assert [(node["id"], node["parents"]) for node in during["nodes"]] == [(child, [parent])], during
    after = kq.query_kanban({"boards": "alpha", "has_unsatisfied_parents": True})
    assert after["ok"], after
    assert after["nodes"] == []
    assert after["counts"]["total"] == 0


def test_query_is_strictly_read_only(kb_env):
    """G50: search then graph leave files, schema, table counts and the todo row untouched."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", title="parent")
        _task(conn, "t_00000002", status="todo", title="child")
        _link(conn, "t_00000001", "t_00000002")
        _set_status(conn, "t_00000002", "todo")
        _set_status(conn, "t_00000001", "done")
    db_path = kb.kanban_db_path("alpha")
    root = kb.kanban_home()

    def snapshot():
        files = {}
        for path in (db_path, Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm")):
            if path.exists():
                files[path.name] = (path.stat().st_size,
                                    hashlib.sha256(path.read_bytes()).hexdigest(),
                                    path.stat().st_mtime_ns)
        listing = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                         if not p.name.endswith(("-wal", "-shm")))
        return files, listing, _db_counts(db_path)

    before = snapshot()
    search = kq.query_kanban({"boards": "alpha"})
    graph = kq.query_kanban({"boards": "alpha", "seed": "t_00000002", "depth": 1})
    assert search["ok"] is True and graph["ok"] is True, (search, graph)
    after = snapshot()
    assert after[0]["kanban.db"] == before[0]["kanban.db"], (
        f"kanban.db bytes/mtime changed: {before[0]['kanban.db']} -> {after[0]['kanban.db']}")
    # D-06 forbids immutable=1, so the first mode=ro open of a WAL database creates the
    # empty -wal/-shm sidecars (R-04). They are not data: an empty -wal proves no frame
    # was appended, and any sidecar present before the query must be byte-identical.
    for name, value in before[0].items():
        if name != "kanban.db":
            assert after[0].get(name) == value, (name, value, after[0].get(name))
    wal = after[0].get("kanban.db-wal")
    assert wal is None or wal[0] == 0, f"a write would append frames to the -wal: {wal}"
    assert after[1] == before[1], ("board files changed", before[1], after[1])
    assert after[2] == before[2], ("schema_version/table counts changed", before[2], after[2])
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        status = conn.execute("SELECT status FROM tasks WHERE id = ?", ("t_00000002",)).fetchone()[0]
    finally:
        conn.close()
    assert status == "todo", f"query must not recompute_ready: task is now {status!r}"


def test_connect_ro_query_only_and_write_refused(kb_env):
    """G51: _connect_ro pins PRAGMA query_only=1 and refuses an INSERT."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_00000001"])
    conn = kq._connect_ro(kb.kanban_db_path("alpha"))
    try:
        query_only = conn.execute("PRAGMA query_only").fetchone()[0]
        assert query_only == 1, f"PRAGMA query_only must be 1, got {query_only!r}"
        with pytest.raises(sqlite3.Error):
            conn.execute(
                "INSERT INTO tasks (id, title, status, created_at) VALUES (?, ?, ?, ?)",
                ("t_0000ffff", "refused", "ready", 1),
            )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Review regressions: text timestamps, partial schemas, inherited board pins
# ---------------------------------------------------------------------------

def test_iso_timestamp_on_one_board_is_coerced_and_isolated(kb_env):
    """B1: a text timestamp on one board does not break multi-board search."""
    from datetime import datetime

    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_000000a1"])
    _only_board("beta", ["t_000000b1"])
    with _connect("beta") as conn:
        conn.execute("UPDATE tasks SET created_at = ? WHERE id = ?",
                     ("2026-05-10T15:00:00Z", "t_000000b1"))
    resp = kq.query_kanban({"boards": "all", "fields": ["updated_at"]})
    assert resp["ok"] is True, resp
    assert {n["id"] for n in resp["nodes"]} == {"t_000000a1", "t_000000b1"}, resp["nodes"]
    assert list(resp["boards"]) == ["alpha", "beta"], resp["boards"]
    assert resp["counts"]["total"] == 2, resp["counts"]
    beta = kq.query_kanban({"boards": "beta", "fields": ["updated_at"]})
    assert beta["ok"] is True, beta
    node = beta["nodes"][0]
    expected = int(datetime.fromisoformat("2026-05-10T15:00:00+00:00").timestamp())
    assert node["updated_at"] == expected, node


def test_malformed_priority_is_tolerated(kb_env):
    """B1: a non-integer priority is coerced instead of failing the board."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_000000a1"])
    _only_board("beta", ["t_000000b1"])
    with _connect("beta") as conn:
        conn.execute("UPDATE tasks SET priority = ? WHERE id = ?", ("high", "t_000000b1"))
    resp = kq.query_kanban({"boards": "all", "fields": ["priority"]})
    assert resp["ok"] is True, resp
    by_id = {node["id"]: node for node in resp["nodes"]}
    assert by_id["t_000000b1"]["priority"] == 0, by_id
    assert by_id["t_000000a1"]["priority"] == 1, by_id


def test_partial_schema_detail_failure_is_isolated_per_board(kb_env):
    """N1: a missing task_comments table drops only that board from the page."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_000000a1"])
    _only_board("gamma", ["t_000000c1"])
    with _connect("gamma") as conn:
        conn.execute("DROP TABLE task_comments")
    resp = kq.query_kanban({"boards": ["alpha", "gamma"], "fields": ["comment_count"]})
    assert resp["ok"] is True, resp
    assert [node["id"] for node in resp["nodes"]] == ["t_000000a1"], resp["nodes"]
    assert resp["boards"] == {"alpha": 1}, resp["boards"]
    assert resp["counts"]["total"] == 1, resp["counts"]
    assert resp["errors"] == [{"board": "gamma", "error": "board read failed"}], resp["errors"]
    title = kq.query_kanban({"boards": ["alpha", "gamma"], "fields": ["title"]})
    assert title["ok"] is True, title
    assert {node["id"] for node in title["nodes"]} == {"t_000000a1", "t_000000c1"}, title["nodes"]
    alone = kq.query_kanban({"boards": "gamma", "fields": ["comment_count"]})
    assert alone == {"ok": False, "error": "no readable boards",
                     "errors": [{"board": "gamma", "error": "board read failed"}]}, alone


def test_missing_links_table_detail_failure_is_isolated_per_board(kb_env):
    """N1: an edge-read failure drops only that board from the page."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_000000a1"])
    _only_board("gamma", ["t_000000c1"])
    with _connect("gamma") as conn:
        conn.execute("DROP TABLE task_links")
    with_edges = kq.query_kanban({"boards": ["alpha", "gamma"], "fields": ["title"]})
    assert with_edges["ok"] is True, with_edges
    assert [node["id"] for node in with_edges["nodes"]] == ["t_000000a1"], with_edges["nodes"]
    assert with_edges["boards"] == {"alpha": 1}, with_edges["boards"]
    assert with_edges["errors"] == [{"board": "gamma", "error": "board read failed"}], \
        with_edges["errors"]
    no_edges = kq.query_kanban(
        {"boards": ["alpha", "gamma"], "fields": ["title"], "include_edges": False})
    assert no_edges["ok"] is True, no_edges
    assert {node["id"] for node in no_edges["nodes"]} == {"t_000000a1", "t_000000c1"}, \
        no_edges["nodes"]


def test_graph_details_failure_names_the_board(kb_env):
    """N1: a graph detail read failure is reported as a board error."""
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_000000a1"])
    with _connect("alpha") as conn:
        conn.execute("DROP TABLE task_comments")
    resp = kq.query_kanban({"boards": "alpha", "seed": "t_000000a1",
                            "fields": ["comment_count"]})
    assert resp == {"ok": False,
                    "error": "graph query requires every selected board readable",
                    "errors": [{"board": "alpha", "error": "board read failed"}]}, resp


@pytest.mark.parametrize("board_env", [True, False], ids=["board-env", "db-path-only"])
def test_inherited_db_pin_in_delegated_descendant_keeps_board_attribution(
        kb_env, monkeypatch, board_env):
    """N2: an inherited HERMES_KANBAN_DB pin is scoped, not mislabeled."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_000000a1"])
    _only_board("beta", ["t_000000b1"])
    beta_db = kb.kanban_db_path("beta")
    monkeypatch.setenv("HERMES_DELEGATED_CHILD_CONTEXT", "1")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(beta_db))
    if board_env:
        monkeypatch.setenv("HERMES_KANBAN_BOARD", "beta")
    refused = {"ok": False,
               "error": "boards is restricted to the worker's pinned board (beta)",
               "errors": []}
    assert kq.query_kanban({"boards": "alpha"}) == refused
    assert kq.query_kanban({"boards": ["alpha", "beta"]}) == refused
    assert kq.query_kanban({"boards": "alpha", "seed": "t_000000a1"}) == refused
    assert kq.query_kanban({"boards": ["alpha", "beta"], "seed": "t_000000b1"}) == refused
    default = kq.query_kanban()
    assert default["ok"] is True, default
    assert [node["id"] for node in default["nodes"]] == ["t_000000b1"], default["nodes"]
    assert {node["board"] for node in default["nodes"]} == {"beta"}, default["nodes"]
    assert list(default["boards"]) == ["beta"], default["boards"]
    graph = kq.query_kanban({"seed": "t_000000b1"})
    assert graph["ok"] is True, graph
    assert graph["board"] == "beta", graph["board"]
    assert [node["id"] for node in graph["nodes"]] == ["t_000000b1"], graph["nodes"]


def test_worker_custom_db_pin_is_trusted_for_pinned_board(kb_env, monkeypatch, tmp_path):
    """R1 (K5): a dispatcher worker with a user HERMES_KANBAN_DB pin keeps kanban_query."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_000000a1"])
    with _connect("default") as conn:
        _task(conn, "t_000000d1", status="ready", title="home task")
    custom = tmp_path / "custom" / "kanban.db"
    custom.parent.mkdir()
    shutil.copy(kb.kanban_db_path("default"), custom)
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_000000d1")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(custom))
    resp = kq.query_kanban({"fields": ["title"]})
    assert resp["ok"] is True, resp
    assert [node["id"] for node in resp["nodes"]] == ["t_000000d1"], resp["nodes"]
    assert {node["board"] for node in resp["nodes"]} == {"default"}, resp["nodes"]
    assert list(resp["boards"]) == ["default"], resp["boards"]
    refused = kq.query_kanban({"boards": "alpha"})
    assert refused == {"ok": False,
                       "error": "boards is restricted to the worker's pinned board (default)",
                       "errors": []}, refused


def test_delegated_descendant_db_pin_mismatch_is_refused(kb_env, monkeypatch):
    """N2/R1 (K3b): a descendant board pin inconsistent with the DB pin stays refused."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_000000a1"])
    _only_board("beta", ["t_000000b1"])
    beta_db = kb.kanban_db_path("beta")
    monkeypatch.setenv("HERMES_DELEGATED_CHILD_CONTEXT", "1")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(beta_db))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "alpha")
    resp = kq.query_kanban({"boards": "alpha"})
    assert resp == {"ok": False, "error": "no readable boards",
                    "errors": [{"board": "alpha", "error": "board database path mismatch"}]}, resp


def test_worker_db_pin_to_another_board_is_refused(kb_env, monkeypatch):
    """R1: a worker pin naming another board's database is still refused."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq
    _only_board("alpha", ["t_000000a1"])
    _only_board("beta", ["t_000000b1"])
    beta_db = kb.kanban_db_path("beta")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_0000abcd")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "alpha")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(beta_db))
    resp = kq.query_kanban({"boards": "alpha"})
    assert resp == {"ok": False, "error": "no readable boards",
                    "errors": [{"board": "alpha", "error": "board database path mismatch"}]}, resp


def test_plain_default_board_resolves_without_mismatch(kb_env):
    """R1 (K6): a plain session reading the legacy default board has no mismatch."""
    from hermes_cli import kanban_db_query as kq
    with _connect("default") as conn:
        _task(conn, "t_000000d1", status="ready", title="home task")
    resp = kq.query_kanban({"boards": "default", "fields": ["title"]})
    assert resp["ok"] is True, resp
    assert [node["id"] for node in resp["nodes"]] == ["t_000000d1"], resp["nodes"]
    assert resp["errors"] == [], resp["errors"]


def test_unparseable_timestamp_yields_null_updated_at(kb_env):
    """R2: a non-ISO text stamp yields a null updated_at, not a coerced integer."""
    from hermes_cli import kanban_db_query as kq
    _only_board("beta", ["t_000000b1"])
    with _connect("beta") as conn:
        conn.execute("UPDATE tasks SET created_at = 'yesterday' WHERE id = 't_000000b1'")
    resp = kq.query_kanban({"boards": "beta", "fields": ["updated_at"]})
    assert resp["ok"] is True, resp
    assert resp["nodes"][0]["updated_at"] is None, resp["nodes"][0]
