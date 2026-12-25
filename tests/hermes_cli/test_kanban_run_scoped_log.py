"""A worker's per-task log is append-only across attempts; only the CURRENT run's slice may
decide or explain that run.

Old trailers and old text used to be read with a bare ``tail`` of the shared file, so a fresh
attempt that produced nothing inherited an earlier refusal, exit code or explanation. Each spawn
now writes a run-start marker (task + run + claim digest) after the log is opened and before the
child starts; diagnostics read only that run's slice, and an attempt with no marker is UNKNOWN.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_worker_log as kwl
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER

OLD_REFUSAL = "OLD ATTEMPT: the provider refused this request and I cannot comply"


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    return home


def _log_append(tid: str, text: str) -> None:
    log = kb.worker_log_path(tid)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as f:
        f.write(text.encode("utf-8"))


def _old_attempt(tid: str, rc: int = kb.KANBAN_CONTENT_POLICY_EXIT_CODE, text: str = OLD_REFUSAL) -> None:
    """An earlier attempt already in the shared log: its own marker, words and exit trailer."""
    _log_append(tid, "\n" + kwl.run_start_marker(tid, 999_001, "earlier-claim") + "\n")
    _log_append(tid, f"{text}\n{KANBAN_WORKER_EXIT_TRAILER}{rc}\n")


def _fresh_attempt(conn, tid: str, pid: int, *, mark: bool = True, output: str = "", rc: int | None = None):
    """Claim ``tid`` for a worker that has since died. ``mark`` runs the real open + marker the
    spawn performs; ``output``/``rc`` are what that worker itself wrote, if anything."""
    host = kb._claimer_id().split(":", 1)[0]
    task = kb.claim_task(conn, tid, claimer=f"{host}:w{pid}")
    conn.execute("UPDATE tasks SET worker_pid=?, worker_started_at=NULL, started_at=? WHERE id=?",
                 (pid, int(time.time()) - 120, tid))
    conn.commit()
    if mark:
        log_f = kwl.open_task_worker_log(task, None)
        assert kwl.mark_run_start(log_f, tid, task.current_run_id, task.claim_lock)
        log_f.close()
    if output:
        _log_append(tid, output + "\n")
    if rc is not None:
        _log_append(tid, f"{KANBAN_WORKER_EXIT_TRAILER}{rc}\n")
    return task


def _last_run(conn, tid):
    return conn.execute("SELECT outcome, error, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
                        (tid,)).fetchone()


# --- the scoped reader ------------------------------------------------------------------------


def test_reader_returns_only_this_runs_slice_and_tails_after_scoping(kanban_home):
    tid = "t_scope"
    _log_append(tid, "X" * 20_000)  # long earlier output that must not push out or stand in
    _old_attempt(tid)
    _log_append(tid, "\n" + kwl.run_start_marker(tid, 7, "claim-7") + "\n" + "current words\n")
    got = kwl.read_run_log(tid, 7, "claim-7", tail_bytes=4000)
    assert got == "current words\n"
    assert OLD_REFUSAL not in got and KANBAN_WORKER_EXIT_TRAILER not in got


def test_reader_slice_ends_at_the_next_runs_marker(kanban_home):
    tid = "t_next"
    _log_append(tid, "\n" + kwl.run_start_marker(tid, 7, "c7") + "\nmine\n")
    _log_append(tid, "\n" + kwl.run_start_marker(tid, 8, "c8") + "\nsomeone later\n")
    assert kwl.read_run_log(tid, 7, "c7") == "mine\n"


@pytest.mark.parametrize("run_id, claim", [(8, "c7"), (7, "other-claim"), (None, "c7"), (7, None), (7, "")])
def test_reader_without_an_exact_boundary_is_unknown_not_history(kanban_home, run_id, claim):
    tid = "t_unknown"
    _log_append(tid, "\n" + kwl.run_start_marker(tid, 7, "c7") + "\nwords\n" + f"{KANBAN_WORKER_EXIT_TRAILER}75\n")
    assert kwl.read_run_log(tid, run_id, claim) is None


def test_reader_missing_file_is_unknown(kanban_home):
    assert kwl.read_run_log("t_nolog", 1, "c") is None


# --- the dispatcher consumes only the current attempt -------------------------------------------


def test_stale_refusal_does_not_attribute_a_fresh_attempt_that_left_nothing(kanban_home):
    """Old refusal trailer + old text in the shared log; the fresh attempt produced no trailer and
    no output (killed/OOM). It is a plain crash: not content_policy, no old words, counted once."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _old_attempt(tid)
        _fresh_attempt(conn, tid, 74001)
        kbd.detect_crashed_workers(conn)
        task, run = kb.get_task(conn, tid), _last_run(conn, tid)
        assert task.status == "ready"
        assert task.consecutive_failures == 1
        assert "content-policy" not in (run["error"] or "") and OLD_REFUSAL not in (run["error"] or "")
        assert kb._json_dict(run["metadata"]).get("content_policy") is None
        assert OLD_REFUSAL not in (task.last_failure_error or "")


def test_attempt_with_no_marker_is_unknown_even_with_an_old_trailer(kanban_home):
    """A legacy log / custom spawner left no boundary: the old 75 must not turn a crash into a
    rate-limit requeue."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _old_attempt(tid, rc=kb.KANBAN_RATE_LIMIT_EXIT_CODE, text="old quota wall")
        _fresh_attempt(conn, tid, 74002, mark=False)
        kbd.detect_crashed_workers(conn)
        assert _last_run(conn, tid)["outcome"] == "crashed"
        assert kb.get_task(conn, tid).consecutive_failures == 1


def test_current_trailer_wins_and_old_one_is_ignored(kanban_home):
    """Old 75 earlier in the file, current 79 after this run's marker: the current attempt is
    the refusal, blocked uncounted."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _old_attempt(tid, rc=kb.KANBAN_RATE_LIMIT_EXIT_CODE, text="old quota wall")
        _fresh_attempt(conn, tid, 74003, output="the provider refused this", rc=kb.KANBAN_CONTENT_POLICY_EXIT_CODE)
        kbd.detect_crashed_workers(conn)
        task = kb.get_task(conn, tid)
        assert task.status == "blocked"
        assert task.consecutive_failures == 0
        assert "old quota wall" not in (task.last_failure_error or "")


def test_current_output_is_attached_and_old_output_is_not(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _old_attempt(tid, rc=1, text="OLD EXPLANATION about a different problem")
        _fresh_attempt(conn, tid, 74004, output="CURRENT EXPLANATION the worker gave up on step three")
        kbd.detect_crashed_workers(conn)
        err = _last_run(conn, tid)["error"] or ""
        assert "CURRENT EXPLANATION" in err
        assert "OLD EXPLANATION" not in err


def test_trailer_exit_still_books_rate_limit_for_the_current_attempt(kanban_home):
    """The durable-trailer path is intact for a run that has a boundary."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _fresh_attempt(conn, tid, 74005, output="quota wall", rc=kb.KANBAN_RATE_LIMIT_EXIT_CODE)
        kbd.detect_crashed_workers(conn)
        assert _last_run(conn, tid)["outcome"] == "rate_limited"
        assert kb.get_task(conn, tid).consecutive_failures == 0


# --- the real spawn writes the boundary --------------------------------------------------------


def test_default_spawn_writes_the_run_marker_before_the_child_starts(kanban_home, tmp_path, monkeypatch):
    profile = kanban_home / "profiles" / "elias"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("{}\n")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    seen = {}

    def fake_popen(cmd, **kwargs):
        # What the child inherits: the log as it stands the instant before the child can write.
        seen["log_at_start"] = kb.worker_log_path(seen["tid"]).read_text(encoding="utf-8")
        kwargs["stdout"].close()
        return SimpleNamespace(pid=4246)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="elias", workspace_kind="dir", workspace_path=str(workspace))
        seen["tid"] = tid
        _old_attempt(tid)
        task = kb.claim_task(conn, tid)
        assert task is not None
        assert kbd._default_spawn(task, str(workspace)) == 4246
    marker = kwl.run_start_marker(tid, task.current_run_id, task.claim_lock)
    assert seen["log_at_start"].endswith(marker + "\n")
    assert kwl.read_run_log(tid, task.current_run_id, task.claim_lock) == ""
