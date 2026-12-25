"""A ``#`` inside a shell word is part of the word, so the commands after it are still scanned.

Only a ``#`` that starts a word begins a comment (``notes#1.txt``, ``${#items}`` and ``$#`` do
not), and the shell runs whatever follows on the same line.
"""
import json

import pytest

from cron.lifecycle_guard import GatewayLifecycleBlocked, check_gateway_lifecycle


class _FakeEnv:
    env: dict = {}

    def execute(self, command, **kwargs):  # pragma: no cover
        raise AssertionError("execute must not be reached")


def _terminal_inside_gateway(monkeypatch, command, cwd):
    import tools.terminal_tool as tt
    from gateway import systemd_scope

    monkeypatch.setattr(tt, "_active_environments", {"default": _FakeEnv()})
    monkeypatch.setattr(tt, "_last_activity", {"default": 0.0})
    monkeypatch.setattr(tt, "_task_env_overrides", {})
    monkeypatch.setattr(tt, "_get_env_config", lambda: {
        "env_type": "local", "cwd": str(cwd), "timeout": 60, "lifetime_seconds": 3600})
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    return json.loads(tt.terminal_tool(command=command))


@pytest.mark.parametrize("command", [
    # A data-sink command (its arguments are masked as data) followed by a real command.
    "grep -c restart notes#1.txt && hermes gateway stop",
    "grep restart log#2; systemctl --user restart hermes-gateway",
])
def test_terminal_blocks_lifecycle_command_after_word_internal_hash(monkeypatch, tmp_path, command):
    result = _terminal_inside_gateway(monkeypatch, command, tmp_path)

    assert result["exit_code"] == 1
    assert "Blocked" in result["error"]


@pytest.mark.parametrize("prefix", ["echo build#42", "echo ${#items}", "echo $#"])
def test_terminal_blocks_restart_script_after_word_internal_hash(monkeypatch, tmp_path, prefix):
    script = tmp_path / "restart.sh"
    script.write_text("#!/bin/sh\nhermes gateway restart\n", encoding="utf-8")

    result = _terminal_inside_gateway(monkeypatch, f"{prefix}; sh {script}", tmp_path)

    assert result["exit_code"] == 1
    assert "Blocked" in result["error"]


def test_cron_job_blocks_lifecycle_command_after_word_internal_hash():
    with pytest.raises(GatewayLifecycleBlocked):
        check_gateway_lifecycle("grep -c restart notes#1.txt && hermes gateway stop")


def test_word_internal_hash_alone_is_not_blocked(monkeypatch, tmp_path):
    import tools.terminal_tool as tt

    check_gateway_lifecycle("grep -c restart notes#1.txt")

    calls = []
    monkeypatch.setattr(_FakeEnv, "execute",
                        lambda self, cmd, **kwargs: calls.append(cmd) or {"output": "", "returncode": 0})
    monkeypatch.setattr(tt, "_check_all_guards", lambda cmd, env, **kwargs: {"approved": True})

    result = _terminal_inside_gateway(monkeypatch, "grep -c restart notes#1.txt", tmp_path)

    assert result["exit_code"] == 0
    assert calls == ["grep -c restart notes#1.txt"]
