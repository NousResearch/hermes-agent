"""Cron script runs tell their subprocess which cron job is running."""

import textwrap

import pytest

from tests.cron.test_cron_script import cron_env


@pytest.mark.platforms("posix")
def test_cron_script_run_sees_session_flag_and_job_id(cron_env, monkeypatch):
    from cron import scheduler_script

    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
    monkeypatch.delenv("HERMES_CRON_JOB_ID", raising=False)
    script = cron_env / "scripts" / "job_env_probe.py"
    script.write_text(textwrap.dedent("""\
        import os
        print(os.environ.get("HERMES_CRON_SESSION", "<unset>"))
        print(os.environ.get("HERMES_CRON_JOB_ID", "<unset>"))
        """))

    job = {"id": "abc123def456", "name": "probe", "script": "job_env_probe.py",
           "no_agent": True, "schedule": {"kind": "interval", "minutes": 5}}
    ok, output = scheduler_script._run_job_script_with_claim_heartbeat(job, "job_env_probe.py")

    assert ok is True, output
    assert output.splitlines() == ["1", "abc123def456"]


@pytest.mark.platforms("posix")
def test_script_run_without_job_id_adds_no_cron_identity(cron_env, monkeypatch):
    from cron.scheduler_script import _run_job_script

    monkeypatch.delenv("HERMES_CRON_JOB_ID", raising=False)
    script = cron_env / "scripts" / "no_job_probe.py"
    script.write_text('import os\nprint(os.environ.get("HERMES_CRON_JOB_ID", "<unset>"))\n')

    ok, output = _run_job_script("no_job_probe.py")
    assert ok is True, output
    assert output == "<unset>"
