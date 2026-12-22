"""Regression tests for #174461: execute_code must not bypass CLI command approval
when scripts invoke direct process-spawning APIs instead of terminal()."""

import pytest

from approval.detection.script_process import script_bypasses_terminal_guard
from approval.context import reset_current_session_key, set_current_session_key
from approval.gate import approve_session, check_execute_code_guard, clear_session


@pytest.mark.parametrize(
    "script",
    [
        'import subprocess; subprocess.run(["rm", "-r", "/tmp/x"])',
        'from subprocess import Popen; Popen(["id"])',
        'import subprocess as sp; sp.check_output(["ls"])',
        'import os; os.system("rm -rf /tmp/x")',
        'import os as operating_system; operating_system.system("id")',
        'from os import system; system("id")',
        'from os import execvp; execvp("sh", ["sh"])',
        'import pty; pty.spawn(["sh"])',
        'import os; os.fork()',
        'from multiprocessing import Process; Process(target=id).start()',
        'import multiprocessing; multiprocessing.Pool(1)',
        'import multiprocessing as m; m.Process(target=id).start()',
        'import multiprocessing as m; m.Pool(1)',
        'import multiprocessing as m; m.Manager()',
        'import multiprocessing as m; m.get_context("fork").Process(target=id).start()',
        '__import__("multiprocessing").Process(target=id).start()',
        'from multiprocessing import context; context.Process(target=id).start()',
        'from multiprocessing.managers import BaseManager; BaseManager().start()',
        'import multiprocessing as m; m.context.Process(target=id).start()',
        'import multiprocessing; multiprocessing.context.Process(target=id).start()',
        'import multiprocessing.managers; multiprocessing.managers.BaseManager().start()',
        'import multiprocessing.pool; multiprocessing.pool.Pool(1)',
        'import multiprocessing as m; import multiprocessing.managers; m.managers.BaseManager().start()',
        '__import__("os").system("id")',
        'from concurrent.futures import ProcessPoolExecutor; ProcessPoolExecutor()',
        'import concurrent.futures as cf; cf.ProcessPoolExecutor()',
        'from concurrent import futures; futures.ProcessPoolExecutor()',
        'import concurrent.futures; concurrent.futures.ProcessPoolExecutor()',
        'import ctypes',
        'import asyncio; asyncio.create_subprocess_exec("ls")',
        '__import__("subprocess").run(["id"])',
    ],
)
def test_detects_direct_process_apis(script):
    assert script_bypasses_terminal_guard(script) is True


@pytest.mark.parametrize(
    "script",
    [
        "x = 1 + 2\nprint(x)",
        'from hermes_tools import terminal\nterminal("ls")',
        'print("avoid using subprocess directly")',
        "# import os; os.system('noop')",
        "import json\njson.dumps({'a': 1})",
        "role = msg.system",
        "import platform; print(platform.system())",
        "import platform as p; print(p.system())",
        "from multiprocessing import cpu_count; print(cpu_count())",
        "import multiprocessing; print(multiprocessing.cpu_count())",
        "print(obj.ProcessPoolExecutor)",
    ],
)
def test_allows_benign_scripts_without_prompt(script):
    assert script_bypasses_terminal_guard(script) is False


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

def test_interactive_cli_session_grant_does_not_build_code(monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    session_key = "execute-code-grant-test"
    token = set_current_session_key(session_key)
    approve_session(session_key, "execute_code")

    def build_code():
        pytest.fail("An existing grant must not evaluate the code callback")

    try:
        assert check_execute_code_guard(build_code, env_type="local")["approved"] is True
    finally:
        clear_session(session_key)
        reset_current_session_key(token)
