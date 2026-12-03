"""Tests for the F2 dry-run guard (tools/dry_run.py + wiring).

F2 = opt-in dry-run for destructive commands/scripts: when
``dry_run_destructive: true`` (config) or ``HERMES_DRY_RUN_DESTRUCTIVE=1``
(env), destructive terminal commands and destructive execute_code scripts are
REPORTED but NOT EXECUTED. Escape hatches: ``HERMES_FORCE_RUN=1`` prefix on a
command, ``# hermes-force-run`` marker in a script. Default OFF.
"""

import pytest

from tools.dry_run import (
    code_is_forced, dry_run_message, is_destructive_code, is_destructive_command,
    load_dry_run_enabled, split_force_prefix)

ENV = "HERMES_DRY_RUN_DESTRUCTIVE"


# ── module: config loading ───────────────────────────────────────────────

def test_default_is_off(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert load_dry_run_enabled(None) is False
    assert load_dry_run_enabled({}) is False
    assert load_dry_run_enabled({"dry_run_destructive": False}) is False


def test_config_enables(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert load_dry_run_enabled({"dry_run_destructive": True}) is True
    assert load_dry_run_enabled({"dry_run_destructive": "true"}) is True
    assert load_dry_run_enabled({"dry_run_destructive": "off"}) is False


def test_env_wins_over_config(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert load_dry_run_enabled({"dry_run_destructive": False}) is True
    monkeypatch.setenv(ENV, "0")
    assert load_dry_run_enabled({"dry_run_destructive": True}) is False


def test_invalid_env_falls_back_to_config(monkeypatch):
    monkeypatch.setenv(ENV, "banana")
    assert load_dry_run_enabled({"dry_run_destructive": True}) is True
    assert load_dry_run_enabled({}) is False


# ── module: force prefix / detection ─────────────────────────────────────

def test_split_force_prefix_strips_only_when_forced():
    assert split_force_prefix("HERMES_FORCE_RUN=1 rm -rf /tmp/a") == ("rm -rf /tmp/a", True)
    assert split_force_prefix("HERMES_FORCE_RUN=true rm x") == ("rm x", True)
    assert split_force_prefix("HERMES_FORCE_RUN=1 FOO=2 ls") == ("ls", True)
    body, forced = split_force_prefix("FOO=1 rm -rf x")
    assert forced is False and body == "FOO=1 rm -rf x"
    body, forced = split_force_prefix("HERMES_FORCE_RUN=0 rm x")
    assert forced is False and body == "HERMES_FORCE_RUN=0 rm x"
    assert split_force_prefix("rm -rf x") == ("rm -rf x", False)


def test_destructive_detection():
    assert is_destructive_command("rm -rf /tmp/x") is True
    assert is_destructive_command("del /q file.txt") is True
    assert is_destructive_command("format C: /q") is True
    assert is_destructive_command("ls -la ~") is False
    assert is_destructive_code("import shutil\nshutil.rmtree('/tmp/x')") is True
    assert is_destructive_code("open('out.txt', 'w').write('x')") is True
    assert is_destructive_code("print(1 + 1)") is False
    assert code_is_forced("# hermes-force-run\nprint(1)") is True
    assert code_is_forced("# HERMES-FORCE-RUN\nprint(1)") is True
    assert code_is_forced("print(1)") is False


def test_message_mentions_escape_hatches():
    msg = dry_run_message("command", "rm -rf /tmp/x")
    assert "DRY-RUN" in msg and "NOT executed" in msg
    assert "HERMES_FORCE_RUN=1" in msg and "dry_run_destructive" in msg


# ── wiring: terminal (approval floor) ────────────────────────────────────

def _approval_config(monkeypatch, config):
    from approval import gate as approval
    monkeypatch.setattr(approval, "_protected_paths_config", lambda: dict(config))


def test_terminal_dry_run_reports_instead_of_running(monkeypatch):
    from approval.gate import check_all_command_guards

    monkeypatch.delenv(ENV, raising=False)
    _approval_config(monkeypatch, {"dry_run_destructive": True})
    result = check_all_command_guards("rm -rf /tmp/hermes_dryrun_probe", "local")
    assert result["approved"] is False
    assert "DRY-RUN" in result["message"] and "NOT executed" in result["message"]


def test_terminal_dry_run_env_enable(monkeypatch):
    from approval import gate as approval

    monkeypatch.setenv(ENV, "1")
    _approval_config(monkeypatch, {})
    assert approval._dry_run_command_block("rm -rf /tmp/x") is not None


def test_terminal_dry_run_off_by_default(monkeypatch):
    from approval.gate import check_all_command_guards

    monkeypatch.delenv(ENV, raising=False)
    _approval_config(monkeypatch, {})
    result = check_all_command_guards("rm -rf /tmp/hermes_dryrun_probe2", "local")
    assert result["approved"] is True  # dry-run off: normal approval path (auto-approved here)


def test_terminal_dry_run_force_prefix_bypasses(monkeypatch):
    from approval import gate as approval

    monkeypatch.delenv(ENV, raising=False)
    _approval_config(monkeypatch, {"dry_run_destructive": True})
    assert approval._dry_run_command_block("HERMES_FORCE_RUN=1 rm -rf /tmp/x") is None
    assert approval._dry_run_command_block("ls ~") is None


def test_terminal_dry_run_never_consults_approval_callback(monkeypatch):
    from approval.gate import check_all_command_guards

    monkeypatch.delenv(ENV, raising=False)
    _approval_config(monkeypatch, {"dry_run_destructive": True})
    calls = []

    def _callback(*args, **kwargs):
        calls.append(args)
        return "approve"

    result = check_all_command_guards(
        "rm -rf /tmp/hermes_dryrun_probe3", "local", approval_callback=_callback)
    assert result["approved"] is False and "DRY-RUN" in result["message"]
    assert calls == []


# ── wiring: execute_code ─────────────────────────────────────────────────

def _execute_code_config(monkeypatch, config):
    from tools import code_execution_tool
    monkeypatch.setattr(code_execution_tool, "_protected_paths_config", lambda: dict(config))


def test_execute_code_dry_run_blocks_without_running(monkeypatch, tmp_path):
    from tools.code_execution_tool import execute_code

    monkeypatch.delenv(ENV, raising=False)
    _execute_code_config(monkeypatch, {"dry_run_destructive": True})
    marker = tmp_path / "ran.txt"
    code = f"open({str(marker)!r}, 'w').write('executed')\n"
    result = execute_code(code=code)
    assert "DRY-RUN" in result and "NOT executed" in result
    assert not marker.exists()


def test_execute_code_dry_run_helper_levels(monkeypatch):
    from tools.code_execution_tool import _dry_run_code_error

    monkeypatch.delenv(ENV, raising=False)
    _execute_code_config(monkeypatch, {"dry_run_destructive": True})
    assert _dry_run_code_error("import shutil\nshutil.rmtree('/tmp/x')") is not None
    assert _dry_run_code_error("# hermes-force-run\nimport shutil\nshutil.rmtree('/tmp/x')") is None
    assert _dry_run_code_error("print(1)") is None
    _execute_code_config(monkeypatch, {"dry_run_destructive": False})
    assert _dry_run_code_error("import shutil\nshutil.rmtree('/tmp/x')") is None
