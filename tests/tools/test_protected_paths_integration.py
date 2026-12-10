"""Integration tests for the F1 protected_paths guard (phase 2 wiring).

The guard module itself is unit-tested in ``test_protected_paths.py``. These
tests exercise the three ENTRY POINTS it is wired into:

  1. terminal      -> tools/approval.py          (deny-level, before any ask/LLM judge)
  2. file tools    -> tools/file_tools.py        (write / patch / delete precheck)
  3. execute_code  -> tools/code_execution_tool.py (before the script runs)

The config seam each module exposes (``_protected_paths_config``) is what the
operator-facing ``protected_paths`` / ``protected_paths_enabled`` config keys
feed, so the tests drive it the same way the real config does.
"""

import json
import os
import re

import pytest

from tools import protected_paths

# A distinctive directory name: the config pattern below matches it as a
# substring, so the test does not depend on how the host spells temp dirs.
_ZONE = "hermes_f1_protected_zone"


def _zone_pattern() -> str:
    return _ZONE


@pytest.fixture
def isolated_runtime(monkeypatch, tmp_path):
    """Point PM's store at a temp dir so a real local write never touches the
    installed Hermes home (the repo's home_io_guard refuses that). The payload
    manifest is stubbed out so the store lookup never reads the parent
    directory of this tree either."""
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(runtime))
    import pm.environments as pm_env
    monkeypatch.setattr(pm_env, "_payload_manifest", lambda root: None)
    return runtime


# ── 1) terminal: approval guard ──────────────────────────────────────────

def _approval_config(monkeypatch, config):
    from approval import gate as approval
    monkeypatch.setattr(approval, "_protected_paths_config", lambda: dict(config))


def test_terminal_guard_blocks_destructive_command_on_protected_path(monkeypatch):
    from approval.gate import check_all_command_guards

    _approval_config(monkeypatch, {})
    result = check_all_command_guards(r"rm -rf C:\Windows\System32", "local")
    assert result["approved"] is False
    assert "protected" in result["message"].lower()
    assert "System32" in result["message"]


def test_terminal_guard_allows_harmless_command(monkeypatch):
    from approval.gate import check_all_command_guards

    _approval_config(monkeypatch, {})
    result = check_all_command_guards("ls ~", "local")
    assert result["approved"] is True


def test_terminal_guard_respects_disabled_flag(monkeypatch):
    from approval.gate import check_all_command_guards

    _approval_config(monkeypatch, {"protected_paths_enabled": False})
    result = check_all_command_guards(r"rm -rf C:\Windows\System32", "local")
    assert result["approved"] is True


def test_terminal_guard_blocks_before_any_approval_prompt(monkeypatch):
    """The deny is deterministic: the approval callback is never consulted."""
    from approval.gate import check_all_command_guards

    _approval_config(monkeypatch, {})
    calls = []

    def _callback(*args, **kwargs):
        calls.append(args)
        return "deny"

    result = check_all_command_guards(
        r"rm -rf C:\Windows\System32", "local", approval_callback=_callback)
    assert result["approved"] is False
    assert "protected" in result["message"].lower()
    assert calls == []


def test_terminal_guard_blocks_configured_protected_path(monkeypatch):
    from approval.gate import check_all_command_guards

    _approval_config(monkeypatch, {"protected_paths": [_zone_pattern()]})
    result = check_all_command_guards(f"rm -rf /{_ZONE}/data", "local")
    assert result["approved"] is False
    assert "protected" in result["message"].lower()


def test_terminal_guard_does_not_block_configured_unrelated_path(monkeypatch):
    from approval.gate import check_all_command_guards

    _approval_config(monkeypatch, {"protected_paths": [_zone_pattern()]})
    result = check_all_command_guards("rm -rf /home/user/project", "local")
    assert result["approved"] is True


# ── 2) file tools: write / patch precheck ────────────────────────────────

def _file_tools_config(monkeypatch, config):
    from tools import file_tools
    monkeypatch.setattr(file_tools, "_protected_paths_config", lambda: dict(config))


def test_write_file_refuses_protected_path_and_creates_nothing(monkeypatch, tmp_path):
    from tools.file_tools import write_file_tool

    _file_tools_config(monkeypatch, {"protected_paths": [_zone_pattern()]})
    target = tmp_path / _ZONE / "evil.txt"
    result = json.loads(write_file_tool(str(target), "pwned"))
    assert "error" in result
    assert "protected" in result["error"].lower()
    assert not target.exists()
    assert not target.parent.exists()


def test_write_file_allows_normal_path(monkeypatch, tmp_path, isolated_runtime):
    from tools.file_tools import write_file_tool

    _file_tools_config(monkeypatch, {"protected_paths": [_zone_pattern()]})
    target = tmp_path / "notes.txt"
    result = json.loads(write_file_tool(str(target), "hello"))
    assert "error" not in result
    assert target.read_text(encoding="utf-8") == "hello"


def test_write_file_respects_disabled_flag(monkeypatch, tmp_path, isolated_runtime):
    from tools.file_tools import write_file_tool

    _file_tools_config(monkeypatch, {"protected_paths_enabled": False})
    target = tmp_path / _ZONE / "allowed.txt"
    result = json.loads(write_file_tool(str(target), "data"))
    assert "error" not in result
    assert target.exists()


def test_patch_refuses_protected_path_and_changes_nothing(monkeypatch, tmp_path):
    from tools.file_tools import patch_tool

    _file_tools_config(monkeypatch, {"protected_paths": [_zone_pattern()]})
    target = tmp_path / _ZONE / "config.txt"
    target.parent.mkdir(parents=True)
    target.write_text("original\n", encoding="utf-8")
    result = json.loads(patch_tool(
        mode="replace", path=str(target), old_string="original", new_string="changed"))
    assert "error" in result
    assert "protected" in result["error"].lower()
    assert target.read_text(encoding="utf-8") == "original\n"


# ── 3) execute_code: script precheck ─────────────────────────────────────

def _execute_code_config(monkeypatch, config):
    from tools import code_execution_tool
    monkeypatch.setattr(code_execution_tool, "_protected_paths_config", lambda: dict(config))


def test_execute_code_blocks_protected_code_without_running_it(monkeypatch, tmp_path):
    from tools.code_execution_tool import execute_code

    _execute_code_config(monkeypatch, {})
    marker = tmp_path / "ran.txt"
    code = (
        "import shutil, pathlib\n"
        f"pathlib.Path({str(marker)!r}).write_text('executed')\n"
        "shutil.rmtree('/etc/x')\n"
    )
    result = execute_code(code=code)
    assert "protected" in result.lower()
    assert not marker.exists()


def test_execute_code_blocks_configured_protected_code(monkeypatch, tmp_path):
    from tools.code_execution_tool import execute_code

    _execute_code_config(monkeypatch, {"protected_paths": [_zone_pattern()]})
    marker = tmp_path / "ran.txt"
    code = (
        "import pathlib\n"
        f"pathlib.Path({str(marker)!r}).write_text('executed')\n"
        f"shutil.rmtree('/{_ZONE}/data')\n"
    )
    result = execute_code(code=code)
    assert "protected" in result.lower()
    assert not marker.exists()


def test_execute_code_respects_disabled_flag(monkeypatch, tmp_path):
    """Disabled: the guard does not fire (the script's own guard decides)."""
    from tools.code_execution_tool import _protected_code_error

    monkeypatch.setattr(
        "tools.code_execution_tool._protected_paths_config",
        lambda: {"protected_paths_enabled": False})
    assert _protected_code_error("shutil.rmtree('/etc/x')") is None


# ── Guard module: the pattern the tests rely on ──────────────────────────

def test_zone_pattern_matches_only_the_zone():
    patterns = [_zone_pattern()]
    assert protected_paths.is_protected_path(f"/{_ZONE}/data", patterns)
    assert not protected_paths.is_protected_path("/home/user/project", patterns)


def test_config_pattern_reaches_the_modules():
    """The loader the wiring uses is the one phase 1 shipped."""
    enabled, patterns = protected_paths.load_protected_config(
        {"protected_paths": [_zone_pattern()]})
    assert enabled is True
    assert patterns == [_zone_pattern()]
    assert re.search(patterns[0], f"/{_ZONE}/data")
    assert os.path.sep is not None
