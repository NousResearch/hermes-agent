"""The lifecycle guard must not spend its remote-read budget on a local backend.

A local backend shares this process's filesystem, so the guard's own bounded reads
already cover every script the command can reach. Supplying the remote-read callback
there only buys a ``head -c`` shell per unreadable candidate: a helper whose source
names a report file spends 61 of the walk's 64 remote reads on prose tokenized out of
that report, and the ordinary local command fails closed with "the scan budget was
exhausted (remote reads at depth 2)".
"""

import json

from tools.terminal_tool_guards import gateway_lifecycle_block


class _RecordingEnv:
    """Backend stub: records the shell commands the guard would spawn."""

    def __init__(self, cwd):
        self.cwd = cwd
        self.commands = []

    def execute(self, command):
        self.commands.append(command)
        return {"returncode": 1, "output": ""}


def _report_naming_helper(tmp_path, *, lines=80):
    """A helper whose source names a report file, plus that report's prose.

    Each report line is a quoted bullet containing a slash, so the guard's shell
    tokenizer reads the whole line as one slash-bearing candidate path.
    """
    report = tmp_path / "report.json"
    report.write_text(json.dumps({
        "generated_utc": "2026-12-03T00:00:00Z",
        "sections": {"journeys": {"lines": [
            f"- **Check {i}:** named only: /apps/item-{i}/ -> admin"
            for i in range(lines)
        ]}},
    }, indent=2))
    helper = tmp_path / "helper"
    helper.write_text(f'#!/usr/bin/env python3\nREPORT = Path("{report}")\n')
    helper.chmod(0o755)
    return helper


def _run(command, tmp_path, env_type, monkeypatch):
    from tools import process_registry

    monkeypatch.setattr(process_registry, "_is_supervised_gateway_process", lambda: True)
    env = _RecordingEnv(str(tmp_path))
    blocked = gateway_lifecycle_block(
        command=str(command), env=env, env_type=env_type, cwd=str(tmp_path),
        workdir=None, session_key="local-backend-reads-test",
    )
    return blocked, env


def test_local_backend_never_spawns_a_remote_read(tmp_path, monkeypatch):
    """The local backend reads the same filesystem: no callback, no budget, no block."""
    helper = _report_naming_helper(tmp_path)

    blocked, env = _run(helper, tmp_path, "local", monkeypatch)

    assert blocked is None
    assert env.commands == []


def test_remote_backend_keeps_the_callback(tmp_path, monkeypatch):
    """A remote backend still reads through the environment, and still fails closed."""
    helper = _report_naming_helper(tmp_path)

    blocked, env = _run(helper, tmp_path, "docker", monkeypatch)

    # The fixture must exhaust the walk for this test to mean anything.
    assert env.commands, "remote backend should have been asked to read candidates"
    assert blocked is not None
    assert "scan budget was exhausted (remote reads" in json.loads(blocked)["error"]


def test_local_backend_still_blocks_a_referenced_lifecycle_command(tmp_path, monkeypatch):
    """Dropping the callback must not weaken the lifecycle check itself."""
    helper = tmp_path / "restart-helper"
    helper.write_text(
        "#!/bin/sh\n# restart the gateway\nsystemctl restart hermes-gateway\n"
    )
    helper.chmod(0o755)

    blocked, _ = _run(helper, tmp_path, "local", monkeypatch)

    assert blocked is not None
    assert "gateway" in json.loads(blocked)["error"].lower()
