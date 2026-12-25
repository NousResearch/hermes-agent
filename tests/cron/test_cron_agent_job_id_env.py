"""A cron AI-agent run tells its terminal subprocesses which cron job is running.

``_CronRunScope`` binds ``HERMES_CRON_JOB_ID`` as a session ContextVar, so the real ``_inject_session_context_env``
path puts it on every command of that run; other sessions, later commands and the shared bash
snapshot never carry it.
"""

import re
import threading

import pytest

JOB_ID = "abc123def456"
PROBE = 'echo "[JOB=${HERMES_CRON_JOB_ID-<unset>}] [CRON=${HERMES_CRON_SESSION-<unset>}]"'


@pytest.fixture
def local_env(tmp_path, monkeypatch):
    from terminal_backends.local import LocalEnvironment

    monkeypatch.delenv("HERMES_CRON_JOB_ID", raising=False)
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
    env = LocalEnvironment(cwd=str(tmp_path), timeout=30)
    env.init_session()
    try:
        yield env
    finally:
        env.cleanup()


def in_thread(fn):
    """Run *fn* in a fresh thread (fresh context: every session var unbound), like a gateway turn."""
    from gateway.session_context import _UNSET, _VAR_MAP

    out = {}

    def worker():
        for var in _VAR_MAP.values():
            var.set(_UNSET)
        out["result"] = fn()

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    return out["result"]


def run(env):
    return env.execute(PROBE)["output"]


def cron_run_then_later_command(env):
    from cron.scheduler import _CronRunScope

    scope = _CronRunScope({}, JOB_ID, "run-1")
    scope.enter()
    try:
        during = run(env)
    finally:
        scope.exit()
    return during, run(env)


def non_cron_session(env):
    from gateway.session_context import set_session_vars

    set_session_vars(session_key="k-desktop", session_id="SID-DESKTOP", source="desktop")
    return run(env)


@pytest.mark.platforms("posix")
def test_cron_agent_terminal_sees_job_id_and_later_commands_do_not(local_env):
    during, after = in_thread(lambda: cron_run_then_later_command(local_env))
    # (a) the cron run's terminal subprocess
    assert f"[JOB={JOB_ID}] [CRON=1]" in during, during
    # (c) same thread and environment after the scope exits: nothing inherited
    assert "[JOB=<unset>] [CRON=<unset>]" in after, after
    # (d) a later non-cron session sourcing the snapshot re-dumped inside the cron run
    later = in_thread(lambda: non_cron_session(local_env))
    assert "[JOB=<unset>]" in later, later
    with open(local_env._snapshot_path) as f:
        assert "HERMES_CRON_JOB_ID" not in f.read()


@pytest.mark.platforms("posix")
def test_non_cron_session_does_not_see_job_id(local_env, monkeypatch):
    # (b) even a stale process-level value is stripped once session context is engaged
    monkeypatch.setenv("HERMES_CRON_JOB_ID", "stale-job")
    out = in_thread(lambda: non_cron_session(local_env))
    assert "[JOB=<unset>] [CRON=<unset>]" in out, out


@pytest.mark.platforms("posix")
def test_job_id_is_a_bridged_var_excluded_from_the_snapshot():
    # (d) the snapshot regex and the dump's explicit unset list both exclude it
    import subprocess

    from gateway.session_context import _VAR_MAP
    from terminal_backends.environment_session_env import (
        _SNAPSHOT_EXCLUDED_ENV_REGEX, _export_dump_excluding_session_vars)

    assert "HERMES_CRON_JOB_ID" in _VAR_MAP
    assert re.search(_SNAPSHOT_EXCLUDED_ENV_REGEX, f'declare -x HERMES_CRON_JOB_ID="{JOB_ID}"')
    dump = subprocess.run(
        ["bash", "-c", f'export HERMES_CRON_JOB_ID={JOB_ID} KEEP=1; {_export_dump_excluding_session_vars("/dev/stdout")}'],
        capture_output=True, text=True, check=True).stdout
    assert "HERMES_CRON_JOB_ID" not in dump and 'declare -x KEEP="1"' in dump
