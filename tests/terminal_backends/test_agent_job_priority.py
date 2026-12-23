"""Commands an agent runs get less CPU than the Hermes process that must answer chats."""

import os
import re
import sys

import pytest

pytestmark = pytest.mark.platforms("posix")

SHOW = f"{sys.executable} -c 'import os; print(\"NICE=%d\" % os.nice(0))'"


def _foreground(command, tmp_path, monkeypatch):
    from terminal_backends.local import LocalEnvironment

    env = LocalEnvironment(cwd=str(tmp_path))
    try:
        result = env.execute(f"{command}; exit 7")
    finally:
        env.cleanup()
    assert result["returncode"] == 7
    return result["output"]


def _background(command, tmp_path, monkeypatch, use_pty=False):
    from terminal_backends.process_registry import process_registry

    session = process_registry.spawn_local(f"{command}; exit 7", cwd=str(tmp_path), use_pty=use_pty)
    result = process_registry.wait(session.id, timeout=60)
    assert (result["exit_code"], session.pty_fallback or "") == (7, "")
    return result["output"]


def _background_pty(command, tmp_path, monkeypatch):
    return _background(command, tmp_path, monkeypatch, use_pty=True)


def _cron_script(command, tmp_path, monkeypatch):
    from cron import scheduler_script

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "job.sh").write_text(command + "\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ok, output = scheduler_script._run_job_script("job.sh")
    assert ok, output
    return output


def _code_kernel(command, tmp_path, monkeypatch):
    import json

    from tools import code_kernel
    from tools.code_execution_tool import execute_code

    monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    try:
        result = json.loads(execute_code(f"import subprocess; print(subprocess.getoutput({command!r}))",
                                         task_id="agent-job-priority"))
    finally:
        code_kernel.shutdown_all_kernels()
    return result["output"]


@pytest.mark.parametrize("run", [_foreground, _background, _background_pty, _cron_script, _code_kernel])
def test_agent_command_runs_below_hermes(run, tmp_path, monkeypatch):
    own = os.nice(0)
    if own >= 19:
        pytest.skip("this test process already has the lowest priority")
    found = re.search(r"NICE=(\d+)", run(SHOW, tmp_path, monkeypatch))
    assert found and int(found[1]) == min(own + 10, 19)
    assert os.nice(0) == own


@pytest.mark.spawns_gateway_lookalike  # a stub named hermes that prints its priority and exits
def test_a_hermes_server_started_by_a_command_keeps_hermes_priority(tmp_path, monkeypatch):
    """It serves every chat after the command is gone, and could never raise its priority again."""
    hermes = tmp_path / "hermes"
    hermes.write_text(f"#!/bin/sh\n{SHOW}\n", encoding="utf-8")
    hermes.chmod(0o755)
    own = os.nice(0)
    for spawn in (_foreground, _background):
        for spelled in (f"{hermes}", f'"{hermes}"', f"'{hermes}'"):
            assert f"NICE={own}" in spawn(f"{spelled} gateway run --force", tmp_path, monkeypatch), spelled

    from hermes_cli._subprocess_compat import agent_job_prefix

    for command in ("hermes -p work gateway restart", "cd x && ~/.local/bin/hermes --profile=work update --yes",
                    "nohup hermes serve &", "python -m hermes_cli.main dashboard"):
        assert not agent_job_prefix(command), command
    for command in ("make -j64", "hermes chat -q hi", "cd ~/hermes-agent && pytest tests/gateway",
                    "rg update ~/.hermes/hermes-agent/gateway"):
        assert agent_job_prefix(command), command
