"""``_watch_submitter`` must die when the submitter's evidence is CLEARED, not only when it
is seen dead (t_1f90d09f F1).

``reap_terminal_workers`` kills the dispatcher's submitter and then NULLs
``task_runs.worker_pid`` — the watcher's original ``row[0]`` truthiness test reads NULL as
"pid not yet recorded" (the boot case it must tolerate), so a reaped run's bound interpreter
lived on as a zombie (78 minutes of paid inference on the proven card). The watcher now
remembers the first non-null pid it saw; evidence cleared after having been seen, with that
pid dead, is death. A live remembered pid beside a NULLed column must NOT kill the watcher
(the reclaim path NULLs the column while the worker may still be alive; liveness is the
authority).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from tests.waiting import wait_until

_CHILD = """
import sys, time
from pathlib import Path
from gateway.session_kanban import _watch_submitter
_watch_submitter(Path(sys.argv[1]), int(sys.argv[2]))
time.sleep(30)
sys.exit(42)
"""


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _sleeper():
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(0.2)
    return proc


def _running_card_with_recorded_submitter(conn, submitter_pid):
    tid = kb.create_task(conn, title="watched", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, submitter_pid)
    return tid, run_id


def _spawn_watcher(db_path, run_id):
    env = dict(os.environ, HERMES_DISABLE_LAZY_INSTALLS="1")
    return subprocess.Popen([sys.executable, "-c", _CHILD, str(db_path), str(run_id)], env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def test_reaped_submitter_terminates_the_bound_interpreter(conn):
    """Submitter killed + evidence NULLed (the reap): the watcher exits non-zero, not lives on."""
    submitter = _sleeper()
    _tid, run_id = _running_card_with_recorded_submitter(conn, submitter.pid)
    child = _spawn_watcher(kb.kanban_db_path(board="default"), run_id)
    # Let the watcher observe the recorded pid at least once (1 s poll).
    time.sleep(1.5)
    # Simulate the reaper: kill the submitter, then NULL the evidence (the race the old code lost).
    submitter.terminate()
    submitter.wait(timeout=5)
    conn.execute("UPDATE task_runs SET worker_pid = NULL, worker_started_at = NULL WHERE id=?",
                 (run_id,))
    conn.commit()
    try:
        rc = wait_until(lambda: child.poll(), timeout=15,
                        what="watcher exits after the submitter's evidence is cleared")
    finally:
        child.kill()
    assert rc == 1, f"hard-exit like the dead-pid path (rc={rc})"


def test_live_submitter_with_cleared_evidence_is_not_killed(conn):
    """A NULLed column beside a still-living remembered pid is reclaim noise, not death:
    liveness remains the sole authority (never false-kill a working attempt)."""
    submitter = _sleeper()
    _tid, run_id = _running_card_with_recorded_submitter(conn, submitter.pid)
    child = _spawn_watcher(kb.kanban_db_path(board="default"), run_id)
    time.sleep(1.5)
    conn.execute("UPDATE task_runs SET worker_pid = NULL, worker_started_at = NULL WHERE id=?",
                 (run_id,))
    conn.commit()
    time.sleep(4)  # several watcher polls with NULL column + live remembered pid
    assert child.poll() is None, "must keep watching while the remembered submitter is alive"
    child.kill()
    submitter.kill()
    submitter.wait(timeout=5)


def test_boot_case_null_before_first_record_is_tolerated(conn):
    """The case the original comment guards: pid not yet recorded at bind — the watcher must
    poll quietly, never exit (seen stays None)."""
    tid = kb.create_task(conn, title="unrecorded", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)  # worker_pid still NULL
    child = _spawn_watcher(kb.kanban_db_path(board="default"), run_id)
    time.sleep(4)
    assert child.poll() is None
    child.kill()
