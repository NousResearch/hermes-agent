"""Regression tests for #174461: execute_code must not bypass CLI command approval
when scripts invoke direct process-spawning APIs instead of terminal()."""

import pytest

from approval.gate import _script_bypasses_terminal_guard, check_execute_code_guard


@pytest.mark.parametrize(
    "script",
    [
        'import subprocess; subprocess.run(["rm", "-r", "/tmp/x"])',
        'from subprocess import Popen; Popen(["id"])',
        'import subprocess as sp; sp.check_output(["ls"])',
        'import os; os.system("rm -rf /tmp/x")',
        'from os import system; system("id")',
        'from os import execvp; execvp("sh", ["sh"])',
        'import pty; pty.spawn(["sh"])',
        'import ctypes',
        'import asyncio; asyncio.create_subprocess_exec("ls")',
        '__import__("subprocess").run(["id"])',
    ],
)
def test_detects_direct_process_apis(script):
    assert _script_bypasses_terminal_guard(script) is True


@pytest.mark.parametrize(
    "script",
    [
        "x = 1 + 2\nprint(x)",
        'from hermes_tools import terminal\nterminal("ls")',
        'print("avoid using subprocess directly")',
        "# import os; os.system('noop')",
        "import json\njson.dumps({'a': 1})",
        "role = msg.system",
    ],
)
def test_allows_benign_scripts_without_prompt(script):
    assert _script_bypasses_terminal_guard(script) is False


def test_interactive_cli_prompts_for_subprocess_and_skips_benign(monkeypatch, tmp_path):
    from tools.terminal_tool import set_approval_callback

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    prompts = []

    def _deny(command, description, **kwargs):
        prompts.append((command, description))
        return "deny"

    set_approval_callback(_deny)
    try:
        benign = check_execute_code_guard(
            'from hermes_tools import terminal\nterminal("ls")', env_type="local"
        )
        assert benign["approved"] is True
        assert prompts == []

        bypass = check_execute_code_guard(
            'import subprocess; subprocess.run(["rm", "-r", "/tmp/hermes_poc_dir"])',
            env_type="local",
        )
        assert bypass["approved"] is False
        assert bypass["outcome"] == "denied"
        assert len(prompts) == 1
    finally:
        set_approval_callback(None)


def test_interactive_cli_prompts_for_os_system(monkeypatch, tmp_path):
    from tools.terminal_tool import set_approval_callback

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    prompts = []

    def _once(command, description, **kwargs):
        prompts.append(command)
        return "once"

    set_approval_callback(_once)
    try:
        res = check_execute_code_guard('import os; os.system("echo hi")', env_type="local")
        assert res["approved"] is True
        assert len(prompts) == 1
    finally:
        set_approval_callback(None)
