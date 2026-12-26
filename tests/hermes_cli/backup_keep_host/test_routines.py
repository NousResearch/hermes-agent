import json
import os
from pathlib import Path

import pytest

from .helpers import _backup, _import, _write


def _jobs(home: Path) -> dict[str, dict]:
    from cron import jobs as cron_jobs
    with cron_jobs.use_cron_store(home):
        return {job["name"]: job for job in cron_jobs.list_jobs(include_disabled=True)}


@pytest.mark.parametrize("transfer", [True, False])
def test_a_transfer_brings_the_routines_paused_and_a_plain_keep_host_import_does_not(
        homes, monkeypatch, capsys, transfer):
    """``--routines-paused``: every job the backup brings, in the root and in a profile, arrives
    paused the way ``hermes cron pause`` pauses it, so it runs on one machine only; a profile only
    the cloud agent has keeps its jobs running, and the sender keeps its own as they were."""
    from cron import jobs as cron_jobs
    from hermes_cli.web_routers.actions import _import_report
    from hermes_cli.web_server_gateway import _ACTION_LOG_STARTS
    src, dst, tmp = homes
    (src / "cron/jobs.json").unlink()
    _write(src, "profiles/writer/config.yaml", "display:\n  skin: ares\n")
    _write(dst, "profiles/cloud/config.yaml", "display:\n  skin: mono\n")
    for home, name in ((src, "Weekly report"), (src / "profiles/writer", "Writer digest"),
                       (dst / "profiles/cloud", "Cloud check")):
        with cron_jobs.use_cron_store(home):
            cron_jobs.create_job("Summarize the notes.", "every 1d", name=name)
    with cron_jobs.use_cron_store(src):
        cron_jobs.pause_job(cron_jobs.create_job("Collect links.", "every 2h", name="Research notes")["id"])
    sender = (src / "cron/jobs.json").read_bytes()
    capsys.readouterr()

    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True,
            messaging_off=transfer, routines_paused=transfer)

    root, writer = _jobs(dst), _jobs(dst / "profiles/writer")
    assert set(root) == {"Weekly report", "Research notes"} and set(writer) == {"Writer digest"}
    assert root["Weekly report"]["state"] == ("paused" if transfer else "scheduled")
    assert writer["Writer digest"]["state"] == ("paused" if transfer else "scheduled")
    assert root["Research notes"]["state"] == "paused"
    assert all(job["last_run_at"] is None for job in [*root.values(), *writer.values()])
    assert _jobs(dst / "profiles/cloud")["Cloud check"]["state"] == "scheduled"
    assert (src / "cron/jobs.json").read_bytes() == sender
    log = tmp / "import.log"
    log.write_text(capsys.readouterr().out)
    monkeypatch.setitem(_ACTION_LOG_STARTS, "import", (4242, 0))
    assert _import_report(log, 4242).get("routines_paused") == (2 if transfer else None)


@pytest.mark.parametrize("live_mode", [0o640, None])
def test_the_paused_routine_list_gets_the_owner_and_mode_a_plain_restore_gives_it(homes, monkeypatch, live_mode):
    """Pausing rewrites the job list in a staging store, but the published file still takes the
    live file's owner and mode (or the new-file mode, and no chown, when there was none)."""
    import shutil
    import stat

    from cron import jobs as cron_jobs
    src, dst, tmp = homes
    (src / "cron/jobs.json").unlink()
    with cron_jobs.use_cron_store(src):
        cron_jobs.create_job("Summarize the notes.", "every 1d", name="Weekly report")
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    if live_mode is not None:
        _write(dst, "cron/jobs.json", json.dumps({"jobs": []}))
        os.chmod(dst / "cron/jobs.json", live_mode)
        # On macOS the fixture can inherit its directory's group instead of the process GID.
        original = (dst / "cron/jobs.json").stat()
    plain = tmp / "plain"
    shutil.copytree(dst, plain)
    chowns = []
    real_chown = os.chown

    def chown(path, uid, gid, *args, **kwargs):
        chowns.append((Path(path), uid, gid))
        return real_chown(path, uid, gid, *args, **kwargs)

    monkeypatch.setattr(os, "chown", chown)
    _import(monkeypatch, plain, archive, keep_host=True)
    _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True, routines_paused=True)

    def mode(home: Path) -> int:
        return stat.S_IMODE((home / "cron/jobs.json").stat().st_mode)

    def owner_calls(home: Path) -> list:
        target = (home / "cron/jobs.json").resolve()
        return [(uid, gid) for path, uid, gid in chowns if path.resolve() == target]

    assert _jobs(dst)["Weekly report"]["state"] == "paused"
    assert mode(dst) == mode(plain) == (live_mode or mode(plain))
    expected = [(original.st_uid, original.st_gid)] if live_mode is not None else []
    assert owner_calls(dst) == owner_calls(plain) == expected


def _due_watch(monkeypatch, home: Path, witness: Path) -> None:
    """A script-only job, already due, that appends to ``witness`` each time it runs."""
    from datetime import UTC, datetime, timedelta

    from cron import jobs as cron_jobs
    _write(home, "scripts/probe.sh", f"printf 'fired\\n' >> '{witness}'\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    with cron_jobs.use_cron_store(home):
        cron_jobs.create_job("Watch.", "every 1h", name="Watch", no_agent=True, script="probe.sh")
        rows = cron_jobs.load_jobs()
        for row in rows:
            row["next_run_at"] = (datetime.now(UTC) - timedelta(seconds=4)).isoformat()
        cron_jobs.save_jobs(rows)


def _tick(monkeypatch, home: Path) -> None:
    """The tick a system crontab runs (``hermes cron tick``): no gateway."""
    from cron.scheduler import tick
    monkeypatch.setenv("HERMES_HOME", str(home))
    tick(verbose=False, headless=True)


def _fired(witness: Path) -> int:
    return len(witness.read_text().splitlines()) if witness.exists() else 0


@pytest.mark.parametrize("transfer", [True, False])
def test_a_tick_at_any_point_of_a_transfer_never_runs_a_copied_routine(homes, monkeypatch, transfer):
    """A tick from outside the gateway between any two restored files, and at the end, finds no
    runnable copy (control: without the transfer's options the same ticks run it)."""
    from hermes_cli.backup_keep_host.policy import KeepHostImport
    src, dst, tmp = homes
    (src / "cron/jobs.json").unlink()
    witness = tmp / "fired.txt"
    _due_watch(monkeypatch, src, witness)
    # The receiver already has the script, so a tick can fire the copy whichever of the job list
    # and the script the restore writes first (the backup's member order follows the filesystem).
    _write(dst, "scripts/probe.sh", (src / "scripts/probe.sh").read_text())
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    publish, finish = KeepHostImport.publish, KeepHostImport.finish

    def ticking(original):
        def run(self, *args):
            _tick(monkeypatch, dst)
            return original(self, *args)
        return run

    monkeypatch.setattr(KeepHostImport, "publish", ticking(publish))
    monkeypatch.setattr(KeepHostImport, "finish", ticking(finish))
    _import(monkeypatch, dst, archive, keep_host=True, messaging_off=transfer, routines_paused=transfer)
    _tick(monkeypatch, dst)

    assert _fired(witness) == (0 if transfer else 1)


def test_a_job_an_older_writer_saved_without_an_id_arrives_paused(homes, monkeypatch):
    """Older writers saved ``job_id`` instead of ``id`` (the due scan repairs it); the transfer
    repairs it the same way before pausing, instead of failing the restore."""
    from datetime import UTC, datetime, timedelta
    src, dst, tmp = homes
    (src / "cron/jobs.json").write_text(json.dumps({"jobs": [{
        "job_id": "legacy01", "name": "Legacy", "prompt": "Collect links.",
        "schedule": {"kind": "interval", "minutes": 60, "display": "every 60m"}, "enabled": True,
        "state": "scheduled", "next_run_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat()}]}))

    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True,
            messaging_off=True, routines_paused=True)

    legacy = _jobs(dst)["Legacy"]
    assert legacy["id"] == "legacy01" and legacy["state"] == "paused"


def test_a_recurring_job_left_in_state_error_arrives_paused(homes, monkeypatch):
    """``mark_job_run`` leaves a recurring job whose next run it could not compute enabled in
    ``state: error``, and the due scan still fires it once it heals: it is a copy that could run."""
    from cron import jobs as cron_jobs
    src, dst, tmp = homes
    (src / "cron/jobs.json").unlink()
    with cron_jobs.use_cron_store(src):
        job = cron_jobs.create_job("Summarize the notes.", "every 1d", name="Stuck")
        rows = cron_jobs.load_jobs()
        next(r for r in rows if r["id"] == job["id"]).update(state="error", next_run_at=None)
        cron_jobs.save_jobs(rows)

    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True,
            messaging_off=True, routines_paused=True)

    assert not cron_jobs.is_job_runnable(_jobs(dst)["Stuck"])


def test_moving_a_transferred_routine_over_runs_each_occurrence_once(homes, monkeypatch):
    """Pause there, resume here: the receiver's copy starts at its next future run, so the occurrence
    the sender already ran is not run again. A job the user had paused keeps its own resume."""
    from datetime import UTC, datetime

    from cron import jobs as cron_jobs
    src, dst, tmp = homes
    (src / "cron/jobs.json").unlink()
    witness = tmp / "fired.txt"
    _due_watch(monkeypatch, src, witness)
    with cron_jobs.use_cron_store(src):
        held = cron_jobs.create_job("Collect links.", "every 2h", name="Held")
        cron_jobs.pause_job(held["id"], reason="user reason")
        rows = cron_jobs.load_jobs()
        next(r for r in rows if r["id"] == held["id"])["next_run_at"] = "2026-01-05T09:00:00+00:00"
        cron_jobs.save_jobs(rows)
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True,
            messaging_off=True, routines_paused=True)

    _tick(monkeypatch, src)
    with cron_jobs.use_cron_store(src):
        cron_jobs.pause_job("Watch")
    with cron_jobs.use_cron_store(dst):
        resumed = cron_jobs.resume_job("Watch")
        assert cron_jobs.get_job(held["id"])["paused_reason"] == "user reason"
        held_slot = cron_jobs.get_job(held["id"])["next_run_at"]
        assert cron_jobs.resume_job(held["id"])["next_run_at"] == held_slot
    _tick(monkeypatch, dst)

    assert _fired(witness) == 1
    assert datetime.fromisoformat(resumed["next_run_at"]) > datetime.now(UTC)


def test_paused_backup_is_self_contained_and_preserves_run_counts(homes, monkeypatch):
    import zipfile
    from argparse import Namespace

    from cron import jobs as cron_jobs
    from hermes_cli.backup import run_backup

    src, _, tmp = homes
    (src / "cron/jobs.json").unlink()
    monkeypatch.setenv("HERMES_HOME", str(src))
    with cron_jobs.use_cron_store(src):
        cron_jobs.create_job("Count.", "every 1h", name="Count", repeat=4)
        rows = cron_jobs.load_jobs()
        rows[0]["repeat"]["completed"] = 2
        cron_jobs.save_jobs(rows)
    archive = tmp / "paused.zip"
    run_backup(Namespace(output=str(archive), routines_paused=True))
    with zipfile.ZipFile(archive) as zf:
        assert zf.namelist().count("cron/jobs.json") == 1
        assert "cron/runtime.db" not in zf.namelist()
        job, = json.loads(zf.read("cron/jobs.json"))["jobs"]
        assert not cron_jobs.is_job_runnable(job)
        assert job["repeat"]["completed"] == 2
    assert cron_jobs.is_job_runnable(_jobs(src)["Count"])
