"""The local backend never takes the remote-read fallback in the lifecycle guard walk.

A large local script mentions many path-like fragments (help text, regexes, f-strings) that do not
exist. On the local backend the walk already read the only filesystem there is, so each missing
fragment must not be re-read with ``head -c`` and charged against the 64-read remote cap; doing so
refused real launchers that contain no lifecycle command at all.
"""

import json

import pytest

from tools.terminal_tool_guards import gateway_lifecycle_block


class _RecordingEnv:
    def __init__(self, cwd):
        self.cwd = cwd
        self.calls = []

    def execute(self, command):
        self.calls.append(command)
        return {"returncode": 1, "output": ""}


def _script_with_missing_path_mentions(tmp_path, extra=""):
    # 100 distinct helper paths the script runs, none of which exist on this host: well past the
    # 64 remote-read cap. (Real launchers hit the same cap through prose fragments that parse as paths.)
    lines = ["#!/bin/sh"] + [f"./helpers/step-{i} --check" for i in range(100)]
    lines.append(extra)
    script = tmp_path / "launcher"
    script.write_text("\n".join(lines) + "\n")
    script.chmod(0o755)
    return script


@pytest.fixture
def supervised(monkeypatch):
    from gateway import systemd_scope

    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)


def _block(tmp_path, command, env, env_type):
    return gateway_lifecycle_block(
        command=command, env=env, env_type=env_type, cwd=str(tmp_path), workdir=None,
        session_key="local-remote-reads-test",
    )


def test_local_backend_runs_large_script_without_remote_reads(tmp_path, supervised):
    script = _script_with_missing_path_mentions(tmp_path)
    env = _RecordingEnv(str(tmp_path))
    assert _block(tmp_path, f"{script} --help", env, "local") is None
    assert env.calls == []


def test_local_backend_still_blocks_lifecycle_command_in_large_script(tmp_path, supervised):
    script = _script_with_missing_path_mentions(tmp_path, extra="hermes gateway restart")
    env = _RecordingEnv(str(tmp_path))
    blocked = _block(tmp_path, str(script), env, "local")
    assert blocked is not None
    assert json.loads(blocked)["exit_code"] == 1
    assert env.calls == []


def test_remote_backend_keeps_the_remote_read_fallback(tmp_path, supervised):
    # A path that does not exist on this host is read through the backend instead.
    env = _RecordingEnv("/remote/work")
    _block(tmp_path, "/remote/work/bin/tool --help", env, "ssh")
    assert any("/remote/work/bin/tool" in call for call in env.calls)
