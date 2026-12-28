"""A scheduled run's ledger writes wait out another writer's lock instead of failing.

The gateway records each attempt in ``cron/executions.db`` before dispatch and closes it after
the run. Another process (a restart-safe worker, a second profile's ticker) holding that file's
write lock past SQLite's 5 s default used to fail those writes: the due occurrence was not run
that tick, and a run that had succeeded was booked ``failed: database is locked``.
"""
import shlex
import sqlite3
import threading
from datetime import timedelta

import pytest

import cron.executions as E
import cron.jobs as J
import cron.scheduler as S
from cron import scheduler_authority

# Past open_db's 5 s default busy timeout even after the run's own wrap-up, inside the ledger's 30 s.
_HOLD_SECONDS = 12.0


@pytest.mark.usefixtures("cleanup_cron_pools")
@pytest.mark.parametrize("phase", ["dispatch", "finish"])
def test_scheduled_run_waits_out_a_held_ledger_lock(phase, tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "scripts").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name, value in (("HERMES_DIR", home), ("CRON_DIR", home / "cron"),
                        ("JOBS_FILE", home / "cron" / "jobs.json"),
                        ("OUTPUT_DIR", home / "cron" / "output")):
        monkeypatch.setattr(J, name, value)
    monkeypatch.setattr(S, "_hermes_home", home)
    monkeypatch.setattr(S, "_sweep_mcp_orphans", lambda: None)
    monkeypatch.setattr(scheduler_authority, "reconcile_pending", lambda *, allow_connect=True: None)
    monkeypatch.setattr(E, "EXECUTIONS_FILE", home / "cron" / "executions.db")
    S._running_job_ids.clear()
    E.list_executions()  # the ledger exists, as on any gateway that has run a job

    started, go = home / "started", home / "go"
    script = home / "scripts" / "job.sh"
    # "finish": the script cannot exit until the lock is held, so the closing receipt meets it.
    body = f"while [ ! -f {shlex.quote(str(go))} ]; do sleep 0.05; done\n" if phase == "finish" else ""
    script.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(started))}\n{body}echo ran\n",
                      encoding="utf-8")
    script.chmod(0o755)
    job = J.create_job(prompt=None, schedule="every 1h", name="probe", script="job.sh",
                       no_agent=True, deliver="local")
    stored = J.load_jobs()
    stored[0]["next_run_at"] = (J._hermes_now() - timedelta(minutes=1)).replace(microsecond=0).isoformat()
    J.save_jobs(stored)

    holder = sqlite3.connect(home / "cron" / "executions.db", timeout=0, check_same_thread=False)
    held, release = threading.Event(), threading.Event()

    def hold():
        if phase == "finish":
            while not started.exists():
                if release.wait(0.05):
                    return  # the run ended without starting the script: ``held`` stays unset
        holder.execute("BEGIN IMMEDIATE")
        go.touch()
        held.set()
        release.wait(_HOLD_SECONDS)  # health: allow HX013 -- a lock held past the busy default IS the case
        holder.rollback()

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    if phase == "dispatch":
        assert held.wait(10)
    try:
        ran = S.tick(verbose=False)
    finally:
        release.set()
        thread.join(10)
        holder.close()

    rows = [(r["status"], r["error"]) for r in E.list_executions(job_id=job["id"])]
    assert held.is_set()
    assert (ran, rows) == (1, [("completed", None)])
    assert J.get_job(job["id"])["last_status"] == "ok"
