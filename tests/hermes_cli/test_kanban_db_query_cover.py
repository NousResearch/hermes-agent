"""Out-of-contract coverage added by T2 for SPEC.md §2.3-§2.5 rules left untested by G01-G56.

Frozen tests (test_kanban_db_query.py, tests/tools/test_kanban_query.py) are untouched;
these pin spec-stated behaviors no G-scenario names: text-filter type validation and
blank filters, a board whose database is missing, an unreadable board in search mode,
accepted integer coercion, NULL priority, and a bare status string.
"""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def kb_env(tmp_path, monkeypatch):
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
    from hermes_cli import kanban_db as kb
    return kb.create_board(slug) if db else kb.write_board_metadata(slug)


def _connect(slug):
    from hermes_cli import kanban_db_connect as kbc
    return kbc.connect_closing(board=slug)


def _task(conn, tid, *, title="task", status="ready", priority=0, assignee=None):
    from hermes_cli import kanban_db as kb
    real = kb.create_task(conn, title=title, priority=priority, assignee=assignee)
    conn.execute("UPDATE tasks SET id = ?, status = ? WHERE id = ?", (tid, status, real))
    return tid


def test_text_filter_type_errors_and_blank_filters(kb_env):
    """SPEC §2.3: assignee/tenant/search must be strings; blank assignee/search are absent."""
    from hermes_cli import kanban_db_query as kq
    for name in ("assignee", "tenant", "search"):
        resp = kq.query_kanban({name: 123})
        assert resp == {"ok": False, "error": f"{name} must be a string", "errors": []}, (name, resp)
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", assignee="factory", title="kept")
    blank = kq.query_kanban({"boards": "alpha", "assignee": "   ", "search": ""})
    assert blank["ok"] is True, blank
    assert [n["id"] for n in blank["nodes"]] == ["t_00000001"], blank["nodes"]


def test_board_without_database_is_isolated_error(kb_env):
    """SPEC §2.4: a board with board.json but no kanban.db reports board database not found."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_0000000a")
    _board("gamma", db=False)
    resp = kq.query_kanban({"boards": ["alpha", "gamma"]})
    assert resp["ok"] is True, resp
    assert [n["id"] for n in resp["nodes"]] == ["t_0000000a"], resp["nodes"]
    assert resp["errors"] == [{"board": "gamma", "error": "board database not found"}], resp["errors"]
    alone = kq.query_kanban({"boards": "gamma"})
    assert alone == {"ok": False, "error": "no readable boards",
                     "errors": [{"board": "gamma", "error": "board database not found"}]}, alone


def test_search_isolates_unreadable_board(kb_env):
    """SPEC §2.5: an unreadable board is an isolated error in search; others still answer."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_0000000a")
    _board("broken")
    kb.kanban_db_path("broken").write_bytes(b"not a sqlite database\x00\x01\x02")
    resp = kq.query_kanban({"boards": ["alpha", "broken"]})
    assert resp["ok"] is True, resp
    assert [n["id"] for n in resp["nodes"]] == ["t_0000000a"], resp["nodes"]
    assert resp["boards"] == {"alpha": 1}, resp["boards"]
    assert resp["errors"] == [{"board": "broken", "error": "board read failed"}], resp["errors"]
    alone = kq.query_kanban({"boards": "broken"})
    assert alone["ok"] is False and alone["error"] == "no readable boards", alone
    assert alone["errors"] == [{"board": "broken", "error": "board read failed"}], alone


def test_integer_coercion_accepts_digit_strings_and_integral_floats(kb_env):
    """SPEC §2.3: depth/limit/offset accept digit strings and integral floats."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        for index, tid in enumerate(("t_00000001", "t_00000002", "t_00000003"), start=1):
            _task(conn, tid, priority=4 - index)
        conn.execute("INSERT INTO task_links (parent_id, child_id) VALUES (?, ?)",
                     ("t_00000001", "t_00000002"))
        conn.execute("INSERT INTO task_links (parent_id, child_id) VALUES (?, ?)",
                     ("t_00000002", "t_00000003"))
    page = kq.query_kanban({"boards": "alpha", "limit": "2", "offset": "1"})
    assert page["ok"] is True, page
    assert [n["id"] for n in page["nodes"]] == ["t_00000002", "t_00000003"], page["nodes"]
    assert page["counts"] == {"total": 3, "returned": 2, "truncated": False}, page["counts"]
    graph = kq.query_kanban({"boards": "alpha", "seed": "t_00000002", "depth": 2.0, "limit": 2.0})
    assert graph["ok"] is True, graph
    assert [n["id"] for n in graph["nodes"]] == ["t_00000002", "t_00000001"], graph["nodes"]
    assert graph["counts"]["total"] == 3, graph["counts"]


def test_null_priority_renders_as_zero(kb_env):
    """SPEC §2.7: a NULL priority is rendered as 0."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001")
        conn.execute("UPDATE tasks SET priority = NULL WHERE id = ?", ("t_00000001",))
    resp = kq.query_kanban({"boards": "alpha", "fields": ["priority"]})
    assert resp["ok"] is True, resp
    assert resp["nodes"][0]["priority"] == 0, resp["nodes"][0]


def test_single_status_string_is_accepted(kb_env):
    """SPEC §2.3: status accepts a bare string as well as a list."""
    from hermes_cli import kanban_db_query as kq
    _board("alpha")
    with _connect("alpha") as conn:
        _task(conn, "t_00000001", status="ready", title="r")
        _task(conn, "t_00000002", status="todo", title="t")
    single = kq.query_kanban({"boards": "alpha", "status": "ready"})
    assert single["ok"] is True, single
    assert [n["id"] for n in single["nodes"]] == ["t_00000001"], single["nodes"]
    assert single["counts"]["total"] == 1, single["counts"]
