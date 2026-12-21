"""``terminal.snapshot_env_exclude`` and ``terminal.resource_bash_env``.

One LocalEnvironment serves many processes' commands through one shell snapshot. A launcher that
gives each process its own values (a job id, a per-job token, its own BASH_ENV file) loses them to
whatever the first process's commands dumped into the snapshot: every later command sources the
snapshot after bash started with the right values. These two keys let an operator keep such names
out of the snapshot and make the per-process BASH_ENV file win.
"""

import subprocess
from typing import Any

import pytest

from terminal_backends.environment_session_env import (
    _export_dump_excluding_session_vars,
    _snapshot_exclude_tokens,
    _wrap_command_script,
)


def _config(monkeypatch, **terminal):
    from hermes_cli import config
    monkeypatch.setattr(config, "load_config", lambda *a, **k: {"terminal": terminal})


def test_exclude_tokens_accept_names_and_prefixes_and_drop_anything_else():
    entries: list[Any] = ["JOB_ID", "JOB_*", " TMPDIR ", "BAD NAME", "X;rm -rf /", "$(id)", "A*B", "*", "", 7, None]
    tokens = _snapshot_exclude_tokens(entries)
    assert tokens == ("${!JOB_*}", "JOB_ID", "TMPDIR")


def test_dump_drops_configured_names_and_prefixes_and_keeps_the_rest():
    exports = 'export JOB_ID=1 JOB_TOKEN=2 TMPDIR=/t KEEP=yes'
    dump = _export_dump_excluding_session_vars(
        "/dev/stdout", exclude_tokens=_snapshot_exclude_tokens(["JOB_*", "TMPDIR"]))
    out = subprocess.run(["bash", "-c", f"{exports}; {dump}"], capture_output=True, text=True, check=True).stdout
    assert "JOB_ID" not in out and "JOB_TOKEN" not in out and "TMPDIR" not in out
    assert 'declare -x KEEP="yes"' in out


def test_dump_ignores_a_token_that_is_not_a_name_or_prefix():
    dump = _export_dump_excluding_session_vars("/dev/stdout", exclude_tokens=["$(touch /tmp/x)", "a;b"])
    assert "touch" not in dump and "a;b" not in dump


def test_wrapper_resources_bash_env_only_when_asked():
    kw: dict[str, Any] = dict(quoted_cwd="/", quoted_snap="/s", snap_tmp_template="/s.tmp.XXXXXXXXXX",
              passthrough_names=(), snapshot_ready=True, cwd_marker="M")
    assert '"$BASH_ENV"' not in _wrap_command_script("true", **kw)
    script = _wrap_command_script("true", resource_bash_env=True, **kw)
    # after the snapshot is sourced, before the command runs
    assert script.index("source /s") < script.index('"$BASH_ENV"') < script.index("eval 'true'")


@pytest.fixture
def local_env(tmp_path):
    from terminal_backends.local import LocalEnvironment
    env = LocalEnvironment(cwd=str(tmp_path), timeout=30)
    env.init_session()
    yield env
    env.cleanup()


def _job(monkeypatch, env, tmp_path, job):
    """Run one command as a launcher would for *job*: its own env value and its own BASH_ENV file."""
    bash_env = tmp_path / f"job-{job}.sh"
    bash_env.write_text(f"export JOB_FILE_VALUE={job}\n")
    monkeypatch.setenv("JOB_ID", job)
    monkeypatch.setenv("BASH_ENV", str(bash_env))
    return env.execute('echo "[$JOB_ID][$JOB_FILE_VALUE]"')["output"]


@pytest.mark.platforms("posix")
def test_control_without_config_the_first_jobs_values_win(monkeypatch, tmp_path, local_env):
    _config(monkeypatch)
    assert "[A][A]" in _job(monkeypatch, local_env, tmp_path, "A")
    assert "[A][A]" in _job(monkeypatch, local_env, tmp_path, "B")


@pytest.mark.platforms("posix")
def test_excluded_names_and_resourced_bash_env_follow_each_job(monkeypatch, tmp_path, local_env):
    _config(monkeypatch, snapshot_env_exclude=["JOB_ID", "BASH_ENV"], resource_bash_env=True)
    assert "[A][A]" in _job(monkeypatch, local_env, tmp_path, "A")
    assert "[B][B]" in _job(monkeypatch, local_env, tmp_path, "B")
    with open(local_env._snapshot_path) as f:
        snap = f.read()
    assert "JOB_ID" not in snap and "BASH_ENV" not in snap


@pytest.mark.platforms("posix")
def test_exclude_alone_does_not_fix_values_set_by_the_bash_env_file(monkeypatch, tmp_path, local_env):
    _config(monkeypatch, snapshot_env_exclude=["JOB_ID", "BASH_ENV"])
    _job(monkeypatch, local_env, tmp_path, "A")
    assert "[B][A]" in _job(monkeypatch, local_env, tmp_path, "B")
