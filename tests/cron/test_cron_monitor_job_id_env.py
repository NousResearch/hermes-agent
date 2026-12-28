"""A monitor_script gate tells its subprocess which cron job is running, like a `script` job."""

import textwrap

import pytest

from tests.cron.test_monitor_kind import hermes_env


@pytest.mark.platforms("posix")
def test_monitor_script_sees_session_flag_and_job_id(hermes_env, monkeypatch):
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
    monkeypatch.delenv("HERMES_CRON_JOB_ID", raising=False)
    (hermes_env / "scripts" / "monitor_env_probe.py").write_text(textwrap.dedent("""\
        import os
        print(os.environ.get("HERMES_CRON_SESSION", "<unset>"))
        print(os.environ.get("HERMES_CRON_JOB_ID", "<unset>"))
        """))

    from cron.monitor import _run_monitor_source
    ok, output = _run_monitor_source({"id": "abc123def456", "monitor_script": "monitor_env_probe.py"})

    assert ok is True, output
    assert output.splitlines() == ["1", "abc123def456"]
