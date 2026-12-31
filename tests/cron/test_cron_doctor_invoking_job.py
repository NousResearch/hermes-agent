"""`hermes cron doctor` run from a cron job must not report that job (#133135)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


@pytest.fixture
def cron_env(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    (hermes_home / "cron" / "output").mkdir(parents=True)
    (hermes_home / "scripts").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_CRON_JOB_ID", raising=False)
    monkeypatch.delenv("HERMES_CRON_JOB_STORE", raising=False)

    import cron.jobs as jobs_mod
    monkeypatch.setattr(jobs_mod, "HERMES_DIR", hermes_home)
    monkeypatch.setattr(jobs_mod, "CRON_DIR", hermes_home / "cron")
    monkeypatch.setattr(jobs_mod, "JOBS_FILE", hermes_home / "cron" / "jobs.json")
    monkeypatch.setattr(jobs_mod, "OUTPUT_DIR", hermes_home / "cron" / "output")
    return hermes_home


def _failed_job(name: str, error: str) -> dict:
    from cron import jobs

    job = jobs.create_job(prompt=name, schedule="every 1h", name=name)
    jobs.mark_job_run(job["id"], success=False, error=error)
    return job


def test_doctor_skips_the_job_that_invoked_it(cron_env, capsys, monkeypatch):
    from hermes_cli.cron import cron_doctor

    wrapper = _failed_job("doctor-wrapper", "Cron doctor found 1 issue(s) ... previous run")
    monkeypatch.setenv("HERMES_CRON_JOB_ID", wrapper["id"])
    monkeypatch.setenv("HERMES_CRON_JOB_STORE", str((cron_env / "cron").resolve()))

    assert cron_doctor() == 0
    output = capsys.readouterr().out
    assert "previous run" not in output
    assert "no issues" in output


def test_doctor_still_reports_other_failed_jobs_when_invoked_from_cron(cron_env, capsys, monkeypatch):
    from hermes_cli.cron import cron_doctor

    wrapper = _failed_job("doctor-wrapper", "wrapper-own-error")
    other = _failed_job("nightly-backup", "backup-broke")
    monkeypatch.setenv("HERMES_CRON_JOB_ID", wrapper["id"])
    monkeypatch.setenv("HERMES_CRON_JOB_STORE", str((cron_env / "cron").resolve()))

    assert cron_doctor() == 1
    output = capsys.readouterr().out
    assert "backup-broke" in output
    assert other["id"] in output
    assert "wrapper-own-error" not in output


def test_doctor_reports_every_job_outside_cron(cron_env, capsys):
    from hermes_cli.cron import cron_doctor

    _failed_job("doctor-wrapper", "wrapper-own-error")

    assert cron_doctor() == 1
    assert "wrapper-own-error" in capsys.readouterr().out


def test_scheduled_script_sees_its_own_job_and_store(cron_env, monkeypatch):
    from cron.scheduler_script import _run_job_script, _run_job_script_with_claim_heartbeat

    (cron_env / "scripts" / "probe.py").write_text(
        "import os\n"
        'print(os.environ.get("HERMES_CRON_JOB_ID"), os.environ.get("HERMES_CRON_JOB_STORE"))\n'
    )
    # A scheduler started by another job's script inherits that job's pair.
    monkeypatch.setenv("HERMES_CRON_JOB_ID", "outer")
    monkeypatch.setenv("HERMES_CRON_JOB_STORE", "/outer/cron")
    job = {"id": "abc123", "schedule": {"kind": "interval", "minutes": 60}}

    assert _run_job_script_with_claim_heartbeat(job, "probe.py") == (
        True, f"abc123 {(cron_env / 'cron').resolve()}")
    assert _run_job_script("probe.py") == (True, "None None")


def test_doctor_reports_an_imported_profiles_job_with_the_same_id(tmp_path, monkeypatch):
    """Export and import keep job ids, so an id only names a job inside its own profile."""
    import json

    from cron.jobs import use_cron_store
    from cron.scheduler_script import _run_job_script_with_claim_heartbeat
    from hermes_cli import profiles

    root = tmp_path / ".hermes"
    owner = root / "profiles" / "owner"
    for home in (owner, root / "profiles" / "third"):
        (home / "cron" / "output").mkdir(parents=True)
        (home / "scripts").mkdir()
        (home / "config.yaml").write_text("{}\n")
    monkeypatch.setenv("HERMES_HOME", str(owner))
    monkeypatch.setattr(profiles, "_notify_multiplexer", lambda _name: None)

    from cron import jobs
    with use_cron_store(owner):
        job = jobs.create_job(prompt="wrapper", schedule="every 1h", name="wrapper")
    archive = profiles.export_profile("owner", str(tmp_path / "owner.tar.gz"))
    copy = profiles.import_profile(str(archive), "copy")
    with use_cron_store(owner):
        jobs.mark_job_run(job["id"], success=False, error="owner-error")
    with use_cron_store(copy):
        assert [item["id"] for item in jobs.load_jobs()] == [job["id"]]
        jobs.mark_job_run(job["id"], success=False, error="copy-error")
    with use_cron_store(root / "profiles" / "third"):
        _failed_job("third", "third-error")

    repo = Path(__file__).resolve().parents[2]
    (owner / "scripts" / "doctor.py").write_text(
        "import json, subprocess, sys\n"
        "runs = {name: subprocess.run([sys.executable, '-m', 'hermes_cli.main', '--profile', name, 'cron', 'doctor'],\n"
        f"    cwd={str(repo)!r}, capture_output=True, text=True, stdin=subprocess.DEVNULL)\n"
        "    for name in ('owner', 'copy', 'third')}\n"
        "print(json.dumps({name: [run.returncode, run.stdout + run.stderr] for name, run in runs.items()}))\n"
    )
    with use_cron_store(owner):
        success, output = _run_job_script_with_claim_heartbeat(job, "doctor.py")

    assert success, output
    runs = json.loads(output)
    assert {name: run[0] for name, run in runs.items()} == {"owner": 0, "copy": 1, "third": 1}, output
    assert "owner-error" not in runs["owner"][1]
    assert "copy-error" in runs["copy"][1]
    assert "third-error" in runs["third"][1]
