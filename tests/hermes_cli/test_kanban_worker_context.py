"""Worker-context rendering and truncation hints in ``kanban_db_context``.

When ``build_worker_context`` caps a long task body, comment, prior-attempt
field, parent handoff, or list tail, the marker must tell the worker how to
retrieve the full uncapped text via ``kanban_show(task_id=...)``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_WORKTREE = Path(__file__).resolve().parents[2]
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_context as kctx


@pytest.fixture
def fresh_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in (
        "HERMES_KANBAN_DB",
        "HERMES_KANBAN_WORKSPACES_ROOT",
        "HERMES_KANBAN_HOME",
        "HERMES_KANBAN_BOARD",
    ):
        monkeypatch.delenv(var, raising=False)
    try:
        import hermes_constants

        hermes_constants._cached_default_hermes_root = None  # type: ignore[attr-defined]
    except Exception:
        pass
    kb._INITIALIZED_PATHS.clear()
    return home


def test_long_body_truncation_points_to_kanban_show(fresh_home):
    conn = kbc.connect()
    try:
        long_body = "B" * (kctx._CTX_MAX_BODY_BYTES + 250)
        tid = kb.create_task(conn, title="long card", body=long_body)
        ctx = kb.build_worker_context(conn, tid)

        expected_hint = (
            f"… [truncated, 250 chars omitted — "
            f"call kanban_show(task_id={tid!r}) for the full body]"
        )
        assert expected_hint in ctx

        short_tid = kb.create_task(conn, title="short card", body="short body")
        short_ctx = kb.build_worker_context(conn, short_tid)
        assert "short body" in short_ctx
        assert "truncated" not in short_ctx
    finally:
        conn.close()


def test_comment_truncation_and_tail_omission_point_to_kanban_show(fresh_home, monkeypatch):
    monkeypatch.setattr(kctx, "_CTX_MAX_COMMENTS", 2)
    monkeypatch.setattr(kctx, "_CTX_MAX_COMMENT_BYTES", 40)
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="chatty card")
        kb.add_comment(conn, tid, author="alice", body="oldest")
        kb.add_comment(conn, tid, author="bob", body="middle")
        kb.add_comment(conn, tid, author="carol", body="C" * 75)

        ctx = kb.build_worker_context(conn, tid)
        assert (
            f"_(1 earlier comment omitted; showing most recent 2 — "
            f"call kanban_show(task_id={tid!r}) for all comments)_"
        ) in ctx
        assert (
            f"… [truncated, 35 chars omitted — "
            f"call kanban_show(task_id={tid!r}) for the full comment]"
        ) in ctx
    finally:
        conn.close()


def test_prior_attempt_truncation_and_tail_omission_point_to_kanban_show(
    fresh_home, monkeypatch
):
    monkeypatch.setattr(kctx, "_CTX_MAX_PRIOR_ATTEMPTS", 1)
    monkeypatch.setattr(kctx, "_CTX_MAX_FIELD_BYTES", 30)
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="retried card")
        kb._synthesize_ended_run(conn, tid, outcome="failed", summary="first attempt")
        kb._synthesize_ended_run(
            conn,
            tid,
            outcome="failed",
            summary="S" * 50,
            error="E" * 45,
            metadata={"payload": "M" * 60},
        )
        conn.commit()

        ctx = kb.build_worker_context(conn, tid)
        assert (
            f"_(1 earlier attempt omitted; showing most recent 1 — "
            f"call kanban_show(task_id={tid!r}) for all attempts)_"
        ) in ctx
        assert (
            f"… [truncated, 20 chars omitted — "
            f"call kanban_show(task_id={tid!r}) for the full summary]"
        ) in ctx
        assert (
            f"… [truncated, 15 chars omitted — "
            f"call kanban_show(task_id={tid!r}) for the full error]"
        ) in ctx
        assert f"call kanban_show(task_id={tid!r}) for the full metadata]" in ctx
    finally:
        conn.close()


def test_parent_result_truncation_points_to_parent_task_id(fresh_home, monkeypatch):
    monkeypatch.setattr(kctx, "_CTX_MAX_FIELD_BYTES", 30)
    conn = kbc.connect()
    try:
        pid_with_run = kb.create_task(conn, title="parent run")
        kb.complete_task(
            conn,
            pid_with_run,
            result="short",
            metadata={"artifact": "A" * 60},
        )
        # Ensure the completed run summary itself exceeds the cap.
        conn.execute(
            "UPDATE task_runs SET summary = ? WHERE task_id = ?",
            ("P" * 55, pid_with_run),
        )

        pid_fallback = kb.create_task(conn, title="parent legacy result")
        conn.execute(
            "UPDATE tasks SET status = 'done', result = ? WHERE id = ?",
            ("R" * 48, pid_fallback),
        )

        cid = kb.create_task(conn, title="child task")
        kb.link_tasks(conn, pid_with_run, cid)
        kb.link_tasks(conn, pid_fallback, cid)
        conn.commit()

        ctx = kb.build_worker_context(conn, cid)
        assert (
            f"… [truncated, 25 chars omitted — "
            f"call kanban_show(task_id={pid_with_run!r}) for the full summary]"
        ) in ctx
        assert f"call kanban_show(task_id={pid_with_run!r}) for the full metadata]" in ctx
        assert (
            f"… [truncated, 18 chars omitted — "
            f"call kanban_show(task_id={pid_fallback!r}) for the full result]"
        ) in ctx
        # Child id must not be substituted for parent handoff hints.
        assert f"call kanban_show(task_id={cid!r})" not in ctx
    finally:
        conn.close()


def test_body_cap_respects_config_override_and_falls_back_on_invalid(
    fresh_home, monkeypatch
):
    import hermes_cli.config as cfg_mod

    conn = kbc.connect()
    try:
        body_16k = "X" * 16384
        tid = kb.create_task(conn, title="configurable cap", body=body_16k)

        monkeypatch.setattr(
            cfg_mod,
            "load_config_readonly",
            lambda: {"kanban": {"worker_context": {"max_body_bytes": 20000}}},
        )
        ctx_expanded = kb.build_worker_context(conn, tid)
        assert body_16k in ctx_expanded
        assert "truncated" not in ctx_expanded

        monkeypatch.setattr(
            cfg_mod,
            "load_config_readonly",
            lambda: {"kanban": {"worker_context": {"max_body_bytes": 100}}},
        )
        ctx_tight = kb.build_worker_context(conn, tid)
        assert (
            f"… [truncated, 16284 chars omitted — "
            f"call kanban_show(task_id={tid!r}) for the full body]"
        ) in ctx_tight

        for bad_value in (None, 0, -10, True, False, "not-an-int"):
            monkeypatch.setattr(
                cfg_mod,
                "load_config_readonly",
                lambda v=bad_value: {"kanban": {"worker_context": {"max_body_bytes": v}}},
            )
            assert kctx._resolve_body_cap() == kctx._CTX_MAX_BODY_BYTES
    finally:
        conn.close()


def test_ctx_cap_without_task_id_remains_backward_compatible():
    assert kctx._ctx_cap("abcdefghij12345", limit=10) == (
        "abcdefghij… [truncated, 5 chars omitted]"
    )
