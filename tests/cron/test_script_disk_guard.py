"""Cron script capacity failures preserve the previous run and its output."""

import errno
import os
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from cron import executions, jobs, scheduler, store_health
from hermes_constants import SCRATCH_DIR_MARKER_ENV, SCRATCH_TMP_ENV_VARS
from utils import files


@pytest.fixture
def script_job(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    scripts = home / "scripts"
    scripts.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    volume = home / "cache" / "scratch"
    volume.mkdir(parents=True)
    (volume / "previous-scratch").write_text("another run")
    for key in (*SCRATCH_TMP_ENV_VARS, SCRATCH_DIR_MARKER_ENV):
        monkeypatch.setenv(key, str(volume))
    workdir = tmp_path / "custom-cwd"
    workdir.mkdir()

    with jobs.use_cron_store(home):
        job = jobs.create_job(prompt="", schedule="every 1h", deliver="local",
                              no_agent=True, script="report.py", workdir=str(workdir))
        now = datetime(2026, 1, 1, tzinfo=UTC)
        monkeypatch.setattr(jobs, "_hermes_now", lambda: now)
        monkeypatch.setattr(jobs, "_cron_output_keep", lambda: 1)
        artifact = jobs.save_job_output(job["id"], "confirmed report")
        previous = executions.create_execution(job["id"], source="test")["id"]
        executions.mark_execution_running(previous)
        executions.finish_execution(previous, success=True)
        fire = executions.create_execution(job["id"], source="test")["id"]
        yield job, fire, previous, artifact, scripts / "report.py", volume, workdir


def assert_storage_failure(case, detail):
    _, fire, _, _, _, _, _ = case
    result = executions.get_execution(fire)
    assert result["status"] == "failed"
    assert "Storage exhausted" in result["error"]
    assert detail in result["error"]
    assert_confirmed_data(case)


def assert_confirmed_data(case):
    job, _, previous, artifact, _, volume, _ = case
    assert jobs.get_job(job["id"])["last_status"] == "error"
    assert executions.get_execution(previous)["status"] == "completed"
    with closing(sqlite3.connect(artifact.parent.parent.parent / "executions.db")) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert artifact.read_text() == "confirmed report"
    assert list(artifact.parent.iterdir()) == [artifact]
    assert list(volume.iterdir()) == [volume / "previous-scratch"]
    assert (volume / "previous-scratch").read_text() == "another run"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("target", "bytes_free", "inodes", "detail"), [
    ("work", 0, 10, "bytes"),
    ("output", 4096, 0, "inodes"),
])
def test_preflight_checks_the_volume_it_writes(
    script_job, monkeypatch, target, bytes_free, inodes, detail,
):
    job, fire, _, artifact, script, volume, workdir = script_job
    script.write_text("from pathlib import Path\nPath('ran').touch()\n")
    full_path = volume if target == "work" else artifact.parent
    sampled = []
    real_statvfs = os.statvfs

    def statvfs(path):
        path = Path(path)
        sampled.append(path)
        if path == full_path:
            return SimpleNamespace(f_bfree=bytes_free, f_bavail=bytes_free, f_frsize=1,
                                   f_files=100, f_ffree=inodes, f_favail=inodes)
        return real_statvfs(path)

    monkeypatch.setattr(os, "statvfs", statvfs)
    scheduler._run_one_job_body(dict(job, execution_id=fire))
    assert_storage_failure(script_job, detail)
    assert full_path in sampled
    assert workdir not in sampled
    assert not (workdir / "ran").exists()


@pytest.mark.platforms("any")
def test_preflight_uses_disk_usage_without_statvfs(tmp_path, monkeypatch):
    sampled = []

    def disk_usage(path):
        sampled.append(path)
        return SimpleNamespace(free=1)

    monkeypatch.delattr(os, "statvfs", raising=False)
    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    store_health.check_write_capacity(tmp_path, "output", required_bytes=1)
    with pytest.raises(store_health.CronStorageExhausted, match="not enough writable bytes"):
        store_health.check_write_capacity(tmp_path, "output", required_bytes=2)
    assert sampled == [tmp_path.resolve()] * 2


@pytest.mark.platforms("any")
@pytest.mark.parametrize("recovers", [True, False], ids=["retry-succeeds", "retries-exhausted"])
def test_atomic_output_retries_windows_sharing_violation(tmp_path, monkeypatch, recovers):
    target = tmp_path / "report.md"
    target.write_text("confirmed report")
    real_replace = os.replace
    attempts = 0

    def replace(src, dst):
        nonlocal attempts
        attempts += 1
        if recovers and attempts == 2:
            return real_replace(src, dst)
        error = PermissionError(errno.EACCES, "sharing violation")
        error.winerror = 32
        raise error

    def unexpected_fallback(*args):
        pytest.fail("guarded output must never use a non-atomic fallback")

    monkeypatch.setattr(files, "_IS_WINDOWS", True)
    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(files, "_copy_fallback", unexpected_fallback)
    monkeypatch.setattr(files, "_rewrite_in_place", unexpected_fallback)
    if recovers:
        files.atomic_write_text(target, "new report", tmp_prefix=".output_", require_atomic=True)
        assert attempts == 2
        assert target.read_text() == "new report"
    else:
        with pytest.raises(PermissionError) as failure:
            files.atomic_write_text(target, "new report", tmp_prefix=".output_", require_atomic=True)
        assert failure.value.winerror == 32
        assert attempts == 1 + files._REPLACE_RETRY_ATTEMPTS
        assert target.read_text() == "confirmed report"
    assert not list(tmp_path.glob(".output_*.tmp"))


@pytest.mark.platforms("any")
@pytest.mark.parametrize("stage", ["script", "truncated-stderr", "publish", "busy-rename"])
def test_runtime_write_failure(script_job, monkeypatch, stage):
    job, fire, _, artifact, script, _, workdir = script_job
    source = (
        "import errno, os, tempfile\n"
        "from pathlib import Path\n"
        "Path('ran').touch()\n"
        "Path(tempfile.gettempdir(), 'unfinished').write_text('partial')\n"
    )
    if stage == "script":
        source += "raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))\n"
    elif stage == "truncated-stderr":
        source += (
            "import sys\n"
            "sys.stderr.write('before\\n' * 50000)\n"
            "sys.stderr.write(f'{OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))}\\n')\n"
            "sys.stderr.write('after\\n' * 50000)\n"
            "sys.exit(1)\n"
        )
    else:
        real_replace = os.replace
        code = errno.EBUSY if stage == "busy-rename" else errno.ENOSPC

        def replace(src, dst):
            if Path(src).name.startswith(".output_") and Path(dst) == artifact:
                assert Path(src).stat().st_size > 0
                raise OSError(code, os.strerror(code))
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", replace)
    script.write_text(source)
    scheduler._run_one_job_body(dict(job, execution_id=fire))
    assert (workdir / "ran").exists()
    if stage == "busy-rename":
        assert executions.get_execution(fire)["status"] == "failed"
        assert_confirmed_data(script_job)
    else:
        assert_storage_failure(script_job, "ENOSPC")


@pytest.mark.platforms("any")
def test_attached_script_storage_error_does_not_start_agent(script_job):
    from gateway import session_cron

    job, fire, _, _, script, _, _ = script_job
    script.write_text("import errno, os\nraise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))\n")
    token = session_cron.bind_execution(SimpleNamespace(persistence=None), "session", job["id"], fire)
    try:
        success, _, response, error = scheduler.run_job(
            dict(job, no_agent=False, prompt="Summarize the report"), execution_id=fire,
        )
    finally:
        session_cron._execution.reset(token)
    assert not success
    assert not response
    assert error.startswith("Storage exhausted:")


@pytest.mark.platforms("any")
def test_explicit_temp_directory_stays_in_use(script_job, monkeypatch, tmp_path):
    job, fire, _, _, script, volume, workdir = script_job
    custom = tmp_path / "custom-temp"
    custom.mkdir()
    for key in SCRATCH_TMP_ENV_VARS:
        monkeypatch.setenv(key, str(custom))
    script.write_text(
        "import tempfile\nfrom pathlib import Path\n"
        "Path('ran').touch()\nPath(tempfile.gettempdir(), 'kept').write_text('custom temp')\n"
    )
    scheduler._run_one_job_body(dict(job, execution_id=fire))
    assert executions.get_execution(fire)["status"] == "completed"
    assert (workdir / "ran").exists()
    assert (custom / "kept").read_text() == "custom temp"
    assert list(volume.iterdir()) == [volume / "previous-scratch"]
