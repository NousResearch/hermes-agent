"""Tests for hermes_cli.kanban_diagnostics — rule-engine that produces
structured distress signals (diagnostics) for kanban tasks.

These tests exercise each rule in isolation using minimal in-memory
task/event/run fixtures (no DB) plus a few integration-style cases
that round-trip through the real kanban_db to make sure the rule
engine works on sqlite3.Row objects as well as dataclasses.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_diagnostics as kd


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _task(**overrides):
    base = {
        "id": "t_demo00",
        "title": "demo task",
        "assignee": "demo",
        "status": "ready",
        "consecutive_failures": 0,
        "last_failure_error": None,
    }
    base.update(overrides)
    return base


def _event(kind, ts=None, **payload):
    return {
        "kind": kind,
        "created_at": int(ts if ts is not None else time.time()),
        "payload": payload or None,
    }


def _run(outcome="completed", run_id=1, error=None):
    return {
        "id": run_id,
        "outcome": outcome,
        "error": error,
    }


# ---------------------------------------------------------------------------
# Each rule — positive + negative + clearing
# ---------------------------------------------------------------------------
















def test_running_with_open_parents_fires_only_while_running():
    """A running card whose parent is not terminal is flagged; the same graph
    on a ready/todo card (the gate is holding it) and a done parent are not."""
    graph = {"parents": [{"id": "t_parent", "title": "p", "status": "todo"}], "children": []}
    diags = kd.compute_task_diagnostics(_task(status="running", started_at=100), [], [], graph=graph)
    assert [d.kind for d in diags] == ["running_with_open_parents"]
    assert diags[0].data["open_parents"] == [{"id": "t_parent", "status": "todo"}]
    assert "hermes kanban unlink t_parent t_demo00" in diags[0].actions[0].payload["command"]
    assert kd.compute_task_diagnostics(_task(status="todo"), [], [], graph=graph) == []
    done_graph = {"parents": [{"id": "t_parent", "title": "p", "status": "done"}], "children": []}
    assert kd.compute_task_diagnostics(_task(status="running"), [], [], graph=done_graph) == []


def test_stuck_in_blocked_fires_past_threshold():
    now = int(time.time())
    task = _task(status="blocked")
    events = [
        _event("blocked", ts=now - 3600 * 48, reason="needs approval"),
    ]
    diags = kd.compute_task_diagnostics(
        task, events, [], now=now,
    )
    assert len(diags) == 1
    d = diags[0]
    assert d.kind == "stuck_in_blocked"
    assert d.severity == "warning"
    assert d.data["age_hours"] >= 48








# ---------------------------------------------------------------------------
# Severity sorting
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Integration — runs through real kanban_db so sqlite.Row fields work
# ---------------------------------------------------------------------------


def test_engine_works_on_sqlite_row_objects(kanban_home):
    """Regression: the rule functions must handle sqlite3.Row (which
    supports mapping access but not attribute access and isn't a dict)
    as well as dataclass Task / plain dict. The API layer passes Row
    objects directly.
    """
    conn = kbc.connect()
    try:
        parent = kb.create_task(conn, title="p", assignee="w")
        real = kb.create_task(conn, title="r", assignee="x", created_by="w")
        with pytest.raises(kb.HallucinatedCardsError):
            kb.complete_task(
                conn, parent,
                summary="with phantom", created_cards=[real, "t_deadbeef1"],
            )
        # Pull Row objects the way the API helper does.
        row = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (parent,),
        ).fetchone()
        events = list(conn.execute(
            "SELECT * FROM task_events WHERE task_id = ? ORDER BY id",
            (parent,),
        ).fetchall())
        runs = list(conn.execute(
            "SELECT * FROM task_runs WHERE task_id = ? ORDER BY id",
            (parent,),
        ).fetchall())
        diags = kd.compute_task_diagnostics(row, events, runs)
        assert len(diags) == 1
        assert diags[0].kind == "hallucinated_cards"
        assert "t_deadbeef1" in diags[0].data["phantom_ids"]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Error-tolerance: a broken rule shouldn't 500 the whole compute call
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# stranded_in_ready
#
# Surfaces ready tasks that nobody has claimed within the threshold.
# Identity-agnostic by design: catches typo'd assignees, deleted profiles,
# down external worker pools, and misconfigured dispatchers in one rule.
# ---------------------------------------------------------------------------


def test_stranded_in_ready_fires_when_age_exceeds_threshold():
    """Default threshold = 30 min. A ready task promoted 45 min ago
    with no claim should fire as a warning."""
    now = 100_000
    task = _task(status="ready", assignee="demo", claim_lock=None)
    # 45 min = 2700s, threshold = 1800s.
    events = [_event("created", ts=now - 45 * 60)]
    diags = kd.compute_task_diagnostics(task, events, [], now=now)
    stranded = [d for d in diags if d.kind == "stranded_in_ready"]
    assert len(stranded) == 1
    assert stranded[0].severity == "warning"
    assert stranded[0].data["age_seconds"] == 45 * 60
    assert stranded[0].data["assignee"] == "demo"




# ---------------------------------------------------------------------------
# triage_aux_unavailable rule — auto-decompose aware
# ---------------------------------------------------------------------------


def _triage_task():
    return _task(id="t_triage1", status="triage")








def test_severity_at_or_above_uses_threshold_semantics():
    assert kd.severity_at_or_above("warning", "warning") is True
    assert kd.severity_at_or_above("error", "warning") is True
    assert kd.severity_at_or_above("critical", "warning") is True
    assert kd.severity_at_or_above("critical", "error") is True
    assert kd.severity_at_or_above("warning", "error") is False
    assert kd.severity_at_or_above("error", "critical") is False
    assert kd.severity_at_or_above("mystery", "warning") is False
    assert kd.severity_at_or_above("warning", None) is True


# ---------------------------------------------------------------------------
# Board-level doctor (O5) — one read-only health pass over the whole board.
#
# Zero DB writes (proven via conn.total_changes), clean fixture = green,
# dirty fixture = explicit errors that name their subject.
# ---------------------------------------------------------------------------

import argparse
import json as _json


def _raw_task(conn, task_id, status, *, assignee=None, block_kind=None,
              claim_expires=None, last_heartbeat_at=None, started_at=None,
              max_runtime_seconds=None, current_run_id=None, body=None,
              workspace_kind=None, workspace_path=None):
    """Insert a task row directly, bypassing create_task's state machine —
    the doctor must read the board as it IS, including invalid shapes."""
    conn.execute(
        "INSERT INTO tasks (id, title, assignee, status, created_at, block_kind,"
        " claim_expires, last_heartbeat_at, started_at, max_runtime_seconds,"
        " current_run_id, body, workspace_kind, workspace_path)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (task_id, f"task {task_id}", assignee, status, int(time.time()), block_kind,
         claim_expires, last_heartbeat_at, started_at, max_runtime_seconds,
         current_run_id, body, workspace_kind or "scratch", workspace_path))


def _raw_run(conn, task_id, started_at, *, ended_at=None, outcome=None):
    cur = conn.execute(
        "INSERT INTO task_runs (task_id, status, started_at, ended_at, outcome)"
        " VALUES (?, 'running', ?, ?, ?)",
        (task_id, started_at, ended_at, outcome))
    return cur.lastrowid


def _raw_event(conn, task_id, kind, payload=None, run_id=None):
    conn.execute(
        "INSERT INTO task_events (task_id, run_id, kind, payload, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (task_id, run_id, kind,
         _json.dumps(payload) if payload is not None else None, int(time.time())))


def _check(report, check_id):
    return next(c for c in report["checks"] if c["check"] == check_id)


def test_doctor_clean_board_is_green(kanban_home):
    conn = kbc.connect()
    try:
        _raw_task(conn, "t_clean01", "ready")
        conn.commit()
        report = kd.run_board_doctor(conn, now=1_000_000)
        assert report["ok"] is True
        assert report["counts"]["total"] == 0
        assert all(c["ok"] for c in report["checks"])
        assert {c["check"] for c in report["checks"]} == {
            "core_imports", "profile_caps", "repo_writers", "stale_claims",
            "untyped_blocks", "missing_ro_action", "unknown_assignees",
            "missing_checkpoints", "self_reviews"}
        assert "board OK" in kd.format_doctor_report(report)
    finally:
        conn.close()


def test_doctor_dirty_board_names_subjects(kanban_home, tmp_path):
    now = int(time.time())
    conn = kbc.connect()
    try:
        # 1. blocked without block_kind (untyped_blocks).
        _raw_task(conn, "t_drtblk1", "blocked")
        # 2. needs_input block whose event lacks the ro_action payload.
        _raw_task(conn, "t_drtr0a1", "blocked", block_kind="needs_input")
        _raw_event(conn, "t_drtr0a1", "blocked", {"reason": "need a decision"})
        # 3. needs_input WITH a complete payload — must NOT fire.
        _raw_task(conn, "t_drtr0k1", "blocked", block_kind="needs_input")
        _raw_event(conn, "t_drtr0k1", "blocked", {
            "ro_action": "answer_block_question", "summary_simple": "s",
            "options": ["a", "b"], "recommendation": "a",
            "consequence_if_delayed": "d"})
        # 4. ready task assigned to a profile that is not on disk.
        _raw_task(conn, "t_drtras1", "ready", assignee="zz_no_such_profile")
        # 5. running task with an expired claim.
        _raw_task(conn, "t_drtlaim1", "running", claim_expires=now - 1200)
        # 6. running capped task at 90% with no current-attempt checkpoint.
        run_id = _raw_run(conn, "t_drtchk1", now - 900)
        _raw_task(conn, "t_drtchk1", "running", started_at=now - 900,
                  max_runtime_seconds=1000, current_run_id=run_id)
        conn.commit()

        report = kd.run_board_doctor(conn, now=now)
    finally:
        conn.close()

    assert report["ok"] is False
    by_check = {c["check"]: c for c in report["checks"]}
    assert [f["subject"] for f in by_check["untyped_blocks"]["findings"]] == ["t_drtblk1"]
    assert [f["subject"] for f in by_check["missing_ro_action"]["findings"]] == ["t_drtr0a1"]
    assert [f["subject"] for f in by_check["unknown_assignees"]["findings"]] == ["t_drtras1"]
    assert [f["subject"] for f in by_check["stale_claims"]["findings"]] == ["t_drtlaim1"]
    assert [f["subject"] for f in by_check["missing_checkpoints"]["findings"]] == ["t_drtchk1"]
    # The complete-payload control task never appears anywhere.
    named = [f["subject"] for c in report["checks"] for f in c["findings"]]
    assert "t_drtr0k1" not in named
    # Dirty fixture = explicit, greppable errors in the human rendering.
    human = kd.format_doctor_report(report)
    assert "board UNHEALTHY" in human
    for subject in ("t_drtblk1", "t_drtr0a1", "t_drtras1", "t_drtlaim1", "t_drtchk1"):
        assert subject in human
    assert "zz_no_such_profile" in human
    assert report["counts"]["total"] == 5


def test_doctor_self_review_flagged(kanban_home):
    conn = kbc.connect()
    try:
        _raw_task(conn, "t_drtself1", "review", assignee="devz")
        _raw_event(conn, "t_drtself1", "review_requested",
                   {"implementer": "devz", "reviewer": "devz"})
        _raw_task(conn, "t_drtself2", "review", assignee="devz")
        _raw_event(conn, "t_drtself2", "review_requested",
                   {"implementer": "devz", "reviewer": "x-studio"})
        conn.commit()
        report = kd.run_board_doctor(conn, now=int(time.time()))
    finally:
        conn.close()
    self_findings = _check(report, "self_reviews")["findings"]
    assert [f["subject"] for f in self_findings] == ["t_drtself1"]
    assert self_findings[0]["data"] == {"reviewer": "devz", "implementer": "devz"}


def test_doctor_repo_writers_same_repo(kanban_home, tmp_path, monkeypatch):
    repo = tmp_path / "shared_repo"
    # Minimal git repo on disk (HEAD + object/ref dirs is enough for
    # `git rev-parse --show-toplevel`); built from files because the test
    # harness fences subprocess spawms (no git binary in-suite). The git
    # probe itself is stubbed: `repo_root_for` is covered by the isolation
    # suites, this test pins the doctor's grouping of running writers.
    monkeypatch.setattr("hermes_cli.kanban_card_isolation.repo_root_for",
                        lambda path: repo)
    (repo / ".git" / "objects").mkdir(parents=True)
    (repo / ".git" / "refs").mkdir()
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n",
                                        encoding="utf-8")
    body = "Preflight: code\nTest command: python -m pytest -q"
    conn = kbc.connect()
    try:
        _raw_task(conn, "t_drtwrtr1", "running", body=body, workspace_kind="dir",
                  workspace_path=str(repo))
        _raw_task(conn, "t_drtwrtr2", "running", body=body, workspace_kind="dir",
                  workspace_path=str(repo))
        # A non-code card on the same repo is a reader, never a writer.
        _raw_task(conn, "t_drtread1", "running", body="Preflight: readonly",
                  workspace_kind="dir", workspace_path=str(repo))
        conn.commit()
        report = kd.run_board_doctor(conn, now=int(time.time()))
    finally:
        conn.close()
    writers = _check(report, "repo_writers")["findings"]
    assert len(writers) == 1
    assert set(writers[0]["data"]["task_ids"]) == {"t_drtwrtr1", "t_drtwrtr2"}


def test_doctor_writes_nothing(kanban_home):
    """The doctor is strictly read-only: zero INSERT/UPDATE/DELETE through
    its connection, even on a maximally dirty board."""
    now = int(time.time())
    conn = kbc.connect()
    try:
        _raw_task(conn, "t_drtrw01", "blocked")
        _raw_task(conn, "t_drtrw02", "running", claim_expires=now - 60,
                  started_at=now - 100, max_runtime_seconds=100)
        run_id = _raw_run(conn, "t_drtrw03", now - 900)
        _raw_task(conn, "t_drtrw03", "running", started_at=now - 900,
                  max_runtime_seconds=1000, current_run_id=run_id)
        conn.commit()
        before = conn.total_changes
        report = kd.run_board_doctor(conn, now=now)
        assert conn.total_changes == before
        assert report["ok"] is False
    finally:
        conn.close()


def test_doctor_cli_human_json_and_exit_codes(kanban_home, capsys):
    """`hermes kanban doctor` end to end: parses, dispatches, renders human
    and --json, and exits 0 on a clean board / 1 with findings."""
    from hermes_cli import kanban as kmod
    import contextlib
    import io

    conn = kbc.connect()
    try:
        _raw_task(conn, "t_drtcli01", "blocked")
        conn.commit()
    finally:
        conn.close()

    from hermes_cli.kanban_parser import build_parser
    parser = build_parser(argparse.ArgumentParser(add_help=False).add_subparsers(
        dest="_top"))

    def _run_cli(*tokens):
        args = parser.parse_args(list(tokens))
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            code = kmod.kanban_command(args)
        return code, buf_out.getvalue()

    # Dirty board: human output names the untyped block, exit code 1.
    code, out = _run_cli("doctor")
    assert code == 1
    assert "t_drtcli01" in out
    assert "board UNHEALTHY" in out

    # --json: machine-readable report, same exit contract.
    code, out = _run_cli("doctor", "--json")
    assert code == 1
    payload = _json.loads(out)
    assert payload["ok"] is False
    assert payload["counts"]["total"] >= 1
    assert {c["check"] for c in payload["checks"]} >= {"untyped_blocks"}

    # Clean board: green and exit 0.
    conn = kbc.connect()
    try:
        conn.execute("DELETE FROM tasks WHERE id = 't_drtcli01'")
        conn.execute("DELETE FROM task_events WHERE task_id = 't_drtcli01'")
        conn.commit()
    finally:
        conn.close()
    code, out = _run_cli("doctor")
    assert code == 0
    assert "board OK" in out
    code, out = _run_cli("doctor", "--json")
    assert code == 0
    assert _json.loads(out)["ok"] is True
