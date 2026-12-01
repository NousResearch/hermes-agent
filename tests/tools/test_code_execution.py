#!/usr/bin/env python3
"""

Tests for the code execution sandbox (programmatic tool calling).

These tests monkeypatch handle_function_call so they don't require API keys
or a running terminal backend. They verify the core sandbox mechanics:
UDS socket lifecycle, hermes_tools generation, timeout enforcement,
output capping, tool call counting, and error propagation.

Run with:  python -m pytest tests/test_code_execution.py -v
   or:     python tests/test_code_execution.py
"""

import pytest
# pytestmark removed — tests run fine (61 pass, ~99s)

import json
import os
import socket
import time

os.environ["TERMINAL_ENV"] = "local"


@pytest.fixture(autouse=True)
def _force_local_terminal(monkeypatch):
    """Re-set TERMINAL_ENV=local before every test.

    The module-level assignment above covers import time, but under xdist
    another worker can overwrite os.environ between tests.  monkeypatch
    ensures each test starts (and ends) with the correct value.
    """
    monkeypatch.setenv("TERMINAL_ENV", "local")


@pytest.fixture(autouse=True)
def _fresh_kernel_registry():
    """Session kernels are always on: dispose them per-test so a lingering
    kernel child can't outlive the run (hangs pytest at exit) or leak one
    test's interpreter state into the next."""
    from tools.code_kernel import shutdown_all_kernels

    shutdown_all_kernels()
    yield
    shutdown_all_kernels()
import sys
import threading
import unittest
from unittest.mock import patch, MagicMock

from tools.code_execution_tool import (
    SANDBOX_ALLOWED_TOOLS,
    execute_code,
    generate_hermes_tools_module,
    check_sandbox_requirements,
    build_execute_code_schema,
    _TOOL_DOC_LINES,
    _execute_remote,
    _format_interrupted_output,
    _sandbox_tools_for,
    _sandbox_failure_hint,
)
from tools.registry import registry


def _mock_handle_function_call(function_name, function_args, task_id=None, user_task=None, **kwargs):
    """Mock dispatcher that returns canned responses for each tool."""
    if function_name == "terminal":
        cmd = function_args.get("command", "")
        return json.dumps({"output": f"mock output for: {cmd}", "exit_code": 0})
    if function_name == "web_search":
        return json.dumps({"results": [{"url": "https://example.com", "title": "Example", "description": "A test result"}]})
    if function_name == "read_file":
        return json.dumps({"content": "line 1\nline 2\nline 3\n", "total_lines": 3})
    if function_name == "write_file":
        return json.dumps({"status": "ok", "path": function_args.get("path", "")})
    if function_name == "search_files":
        return json.dumps({"matches": [{"file": "test.py", "line": 1, "text": "match"}]})
    if function_name == "patch":
        return json.dumps({"status": "ok", "replacements": 1})
    if function_name == "web_extract":
        return json.dumps("# Extracted content\nSome text from the page.")
    return json.dumps({"error": f"Unknown tool in mock: {function_name}"})


class TestSandboxRequirements(unittest.TestCase):
    def test_available_on_posix(self):
        if sys.platform != "win32":
            self.assertTrue(check_sandbox_requirements())



class TestInterruptedOutput(unittest.TestCase):
    def tearDown(self):
        from tools.context import set_interrupt

        set_interrupt(False)

    def test_uses_recorded_interrupt_source(self):
        from tools.context import set_interrupt

        set_interrupt(True, reason="superseded by a new live turn")

        self.assertEqual(
            _format_interrupted_output("partial output"),
            "partial output\n[execution interrupted — superseded by a new live turn]",
        )



class TestHermesToolsGeneration(unittest.TestCase):
    def test_generates_all_allowed_tools(self):
        src = generate_hermes_tools_module(list(SANDBOX_ALLOWED_TOOLS))
        for tool in SANDBOX_ALLOWED_TOOLS:
            self.assertIn(f"def {tool}(", src)

    def test_patch_stub_keeps_its_positional_order(self):
        """Scripts written against the stub call it positionally; the order is a public contract."""
        ns = {}
        exec(generate_hermes_tools_module(["patch"], transport="file"), ns)
        ns["_call"] = lambda name, args: args
        self.assertEqual(ns["patch"]("f.py", "old", "new", False, "replace"),
                         {"path": "f.py", "old_string": "old", "new_string": "new", "replace_all": False,
                          "mode": "replace", "patch": None, "cross_profile": False})
        sent = ns["patch"](None, None, None, False, "patch", "*** Begin Patch")
        self.assertEqual((sent["patch"], sent["cross_profile"]), ("*** Begin Patch", False))
        self.assertIsNone(ns["patch"](patch="*** Begin Patch")["mode"])








class TestExecuteCodeRemoteTempDir(unittest.TestCase):
    def test_execute_remote_uses_backend_temp_dir_for_sandbox(self):
        class FakeEnv:
            def __init__(self):
                self.commands = []

            def get_temp_dir(self):
                return "/data/data/com.termux/files/usr/tmp"

            def execute(self, command, cwd=None, timeout=None):
                self.commands.append((command, cwd, timeout))
                if "command -v python3" in command:
                    return {"output": "OK\n", "returncode": 0}
                if "python3 script.py" in command:
                    return {"output": "hello\n", "returncode": 0}
                return {"output": "", "returncode": 0}

        env = FakeEnv()
        fake_thread = MagicMock()

        with patch("tools.code_execution_tool._load_config", return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env", return_value=(env, "ssh")), \
             patch("tools.code_execution_tool._remote_write") as ship_mock, \
             patch("tools.code_kernel_remote._remote_write"), \
             patch("tools.code_execution_tool.threading.Thread", return_value=fake_thread):
            result = json.loads(_execute_remote("print('hello')", "task-1", ["terminal"]))

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["exit_code"], 0)
        self.assertFalse(result["stdout_truncated"])
        self.assertEqual(result["stdout_bytes_total"], len(b"hello\n"))
        # The session-kernel path runs first and fails open on this fake env
        # (no PID from nohup), so search for the per-call sandbox commands
        # rather than pinning positions.
        mkdir_cmd = next(cmd for cmd, _, _ in env.commands
                         if "mkdir -p" in cmd and "hermes_exec_" in cmd)
        run_cmd = next(cmd for cmd, _, _ in env.commands if "python3 script.py" in cmd)
        cleanup_cmd = next(cmd for cmd, _, _ in env.commands
                           if "rm -rf" in cmd and "hermes_exec_" in cmd)
        self.assertIn("mkdir -p /data/data/com.termux/files/usr/tmp/hermes_exec_", mkdir_cmd)
        self.assertIn("rm -rf /data/data/com.termux/files/usr/tmp/hermes_exec_", cleanup_cmd)
        self.assertNotIn("mkdir -p /tmp/hermes_exec_", mkdir_cmd)
        # Env vars travel in the shipped sandbox.env (sourced by the remote
        # shell), not on the command line.
        self.assertIn(". ./sandbox.env", run_cmd)
        env_ship = next(c for c in ship_mock.call_args_list
                        if c.args[1].endswith("sandbox.env"))
        self.assertIn("HERMES_RPC_DIR=/data/data/com.termux/files/usr/tmp/hermes_exec_",
                      env_ship.args[2])

    def test_timezone_shell_quoted_in_remote_execution(self):
        """HERMES_TIMEZONE must be shell-quoted in the sourced sandbox.env file
        to prevent injection at source time."""
        class FakeEnv:
            def __init__(self):
                self.commands = []

            def get_temp_dir(self):
                return "/tmp"

            def execute(self, command, cwd=None, timeout=None):
                self.commands.append((command, cwd, timeout))
                if "command -v python3" in command:
                    return {"output": "OK\n", "returncode": 0}
                if "python3 script.py" in command:
                    return {"output": "hello\n", "returncode": 0}
                return {"output": "", "returncode": 0}

        env = FakeEnv()
        fake_thread = MagicMock()

        malicious_tz = "US/Eastern; echo PWNED"

        with patch("tools.code_execution_tool._load_config",
                   return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env",
                   return_value=(env, "ssh")), \
             patch("tools.code_execution_tool._remote_write") as ship_mock, \
             patch("tools.code_kernel_remote._remote_write"), \
             patch("tools.code_execution_tool.threading.Thread",
                   return_value=fake_thread), \
             patch.dict(os.environ, {"HERMES_TIMEZONE": malicious_tz}):
            result = json.loads(_execute_remote("print('hello')", "task-1", ["terminal"]))

        self.assertEqual(result["status"], "success")
        run_cmd = next(cmd for cmd, _, _ in env.commands if "python3 script.py" in cmd)
        # TZ travels in the shipped sandbox.env (sourced by the remote shell),
        # never on the command line.
        self.assertNotIn("TZ=", run_cmd)
        env_ship = next(c for c in ship_mock.call_args_list
                        if c.args[1].endswith("sandbox.env"))
        env_content = env_ship.args[2]
        # The TZ value must be shell-quoted in the sourced env file — an
        # unescaped semicolon would inject a command at source time.
        self.assertNotIn("TZ=US/Eastern; echo PWNED", env_content,
                         "TZ value with shell metacharacters must not appear unquoted")
        self.assertIn("TZ='US/Eastern; echo PWNED'", env_content,
                      "TZ value must be wrapped in single quotes by shlex.quote()")


class TestRemoteSharedHostLockdown(unittest.TestCase):
    """Shared-host hardening for remote backends: sandbox dirs must be
    owner-only, remote writes owner-only, and the RPC token must never ride a
    command line (the remote shell's argv is world-readable via ps)."""

    def test_per_call_sandbox_locks_down_dirs_and_hides_token(self):
        class FakeEnv:
            def __init__(self):
                self.commands = []

            def get_temp_dir(self):
                return "/tmp"

            def execute(self, command, cwd=None, timeout=None):
                self.commands.append((command, cwd, timeout))
                if "command -v python3" in command:
                    return {"output": "OK\n", "returncode": 0}
                if "python3 script.py" in command:
                    return {"output": "hello\n", "returncode": 0}
                return {"output": "", "returncode": 0}

        env = FakeEnv()
        with patch("tools.code_execution_tool._load_config",
                   return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env",
                   return_value=(env, "ssh")), \
             patch("tools.code_execution_tool._remote_write") as ship_mock, \
             patch("tools.code_kernel_remote._remote_write"), \
             patch("tools.code_execution_tool.threading.Thread",
                   return_value=MagicMock()):
            result = json.loads(_execute_remote("print('hello')", "task-1", ["terminal"]))

        self.assertEqual(result["status"], "success")
        commands = [c for c, _, _ in env.commands]
        # The kernel path runs first and fails open here (no PID), so both the
        # kernel.env and sandbox.env ships are recorded. Neither token may
        # appear in any executed command.
        ships, tokens = {}, {}
        for env_name in ("kernel.env", "sandbox.env"):
            env_ship = next((c for c in ship_mock.call_args_list
                             if c.args[1].endswith(env_name)), None)
            self.assertIsNotNone(env_ship, f"{env_name} was not shipped")
            token_line = next(l for l in env_ship.args[2].splitlines()
                              if l.startswith("HERMES_RPC_TOKEN="))
            token = token_line.split("=", 1)[1].strip("'\"")
            self.assertTrue(token)
            self.assertFalse(any(token in c for c in commands),
                             f"{env_name} token appeared in a remote command line")
            ships[env_name], tokens[env_name] = env_ship, token
        run_cmd = next(c for c in commands if "python3 script.py" in c)
        self.assertNotIn("HERMES_RPC_TOKEN=", run_cmd)
        if sys.platform == "win32":
            return
        # Behaviour, not command text: replay the recorded setup + launch
        # commands through a real shell against a private temp root.
        import shutil
        import subprocess
        import tempfile
        mkdir_cmd = next(c for c in commands
                         if "mkdir -p" in c and "hermes_exec_" in c)
        env_ship, token = ships["sandbox.env"], tokens["sandbox.env"]
        sandbox = env_ship.args[1].rsplit("/", 1)[0]
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        local = root + sandbox
        sh = lambda c: subprocess.run(["bash", "-c", c.replace(sandbox, local)],
                                      capture_output=True, text=True, check=False)
        self.assertEqual(sh(mkdir_cmd).returncode, 0)
        for d in (local, f"{local}/rpc"):
            self.assertEqual(os.stat(d).st_mode & 0o777, 0o700, d)
        with open(f"{local}/sandbox.env", "w") as fh:
            fh.write(env_ship.args[2])
        with open(f"{local}/script.py", "w") as fh:
            fh.write("import os, sys\nprint(os.environ['HERMES_RPC_TOKEN'])\nsys.exit(7)\n")
        # The env reaches the child, its exit code is the command's, and the
        # token never leaks into the outer shell (the backend's session
        # snapshot dump; issue #71296 class).
        run = sh(run_cmd + ' ; echo "[${HERMES_RPC_TOKEN:-}]"')
        self.assertEqual(run.stdout.splitlines(), [token, "[]"], run.stderr)
        self.assertEqual(sh(run_cmd).returncode, 7)


@unittest.skipIf(sys.platform == "win32", "UDS not available on Windows")
class TestExecuteCode(unittest.TestCase):
    """Integration tests using the mock dispatcher."""

    def _run(self, code, enabled_tools=None):
        """Helper: run code with mocked handle_function_call."""
        with patch("tools.calls.handle_function_call", side_effect=_mock_handle_function_call):
            result = execute_code(
                code=code,
                task_id="test-task",
                enabled_tools=enabled_tools or list(SANDBOX_ALLOWED_TOOLS),
            )
        return json.loads(result)

    def test_basic_print(self):
        """Script that just prints -- no tool calls."""
        result = self._run('print("hello world")')
        self.assertEqual(result["status"], "success")
        self.assertIn("hello world", result["output"])
        self.assertEqual(result["tool_calls_made"], 0)

    def test_no_tool_call_script_does_not_wait_for_rpc_accept_timeout(self):
        """A no-tool script should not wait seconds for the idle RPC accept thread."""
        start = time.monotonic()
        result = self._run('print("fast")')
        elapsed = time.monotonic() - start

        self.assertEqual(result["status"], "success")
        self.assertIn("fast", result["output"])
        self.assertLess(elapsed, 2.0, f"execute_code took {elapsed:.3f}s")

    def test_repo_root_modules_are_importable(self):
        """Sandboxed scripts can import modules that live at the repo root."""
        result = self._run('import hermes_constants; print(hermes_constants.__file__)')
        self.assertEqual(result["status"], "success")
        self.assertIn("hermes_constants.py", result["output"])

    def test_single_tool_call(self):
        """Script calls terminal and prints the result."""
        code = """
from hermes_tools import terminal
result = terminal("echo hello")
print(result.get("output", ""))
"""
        result = self._run(code)
        self.assertEqual(result["status"], "success")
        self.assertIn("mock output for: echo hello", result["output"])
        self.assertEqual(result["tool_calls_made"], 1)


    def test_concurrent_tool_calls_match_responses(self):
        """Regression for the UDS RPC race: multiple threads inside the
        sandbox calling terminal() concurrently must each receive their own
        response, not another thread's.

        Before the fix, `_sock` and the recv-loop were shared without a
        lock, so responses (written FIFO by the single-threaded server)
        got delivered to whichever client thread happened to win the
        recv() race. That surfaced as each thread seeing another thread's
        output.

        The mock dispatcher sleeps briefly to guarantee the requests
        overlap on the socket.
        """
        code = '''
import threading
from concurrent.futures import ThreadPoolExecutor
from hermes_tools import terminal

N = 10

def call(i):
    r = terminal(f"echo TAG-{i}")
    return i, r.get("output", "")

with ThreadPoolExecutor(max_workers=N) as ex:
    results = list(ex.map(call, range(N)))

mismatches = [(i, out) for i, out in results if f"TAG-{i}" not in out]
if mismatches:
    print(f"MISMATCH {len(mismatches)}/{N}: {mismatches[:3]}")
else:
    print(f"OK {N}/{N}")
'''

        def slow_mock(function_name, function_args, task_id=None, user_task=None, **kwargs):
            import time as _t
            if function_name == "terminal":
                _t.sleep(0.05)  # ensure requests overlap on the socket
                cmd = function_args.get("command", "")
                # Echo semantics: strip leading "echo " and return the rest
                out = cmd[5:] if cmd.startswith("echo ") else f"mock: {cmd}"
                return json.dumps({"output": out, "exit_code": 0})
            return _mock_handle_function_call(
                function_name, function_args, task_id=task_id, user_task=user_task
            )

        with patch("tools.calls.handle_function_call", side_effect=slow_mock):
            raw = execute_code(
                code=code,
                task_id="test-concurrent",
                enabled_tools=list(SANDBOX_ALLOWED_TOOLS),
            )
        result = json.loads(raw)
        self.assertEqual(result["status"], "success", msg=result)
        self.assertIn("OK 10/10", result["output"],
                      msg=f"Concurrent tool calls mismatched: {result['output']!r}")


    def test_stderr_on_error(self):
        """Traceback from stderr is included in the response."""
        code = """
import sys
print("before error")
raise RuntimeError("deliberate crash")
"""
        result = self._run(code)
        self.assertEqual(result["status"], "error")
        self.assertIn("before error", result["output"])
        self.assertIn("RuntimeError", result.get("error", "") + result.get("output", ""))


    def test_shell_quote_helper(self):
        """shell_quote properly escapes dangerous characters."""
        code = """
from hermes_tools import shell_quote
# String with backticks, quotes, and special chars
dangerous = '`rm -rf /` && $(whoami) "hello"'
escaped = shell_quote(dangerous)
print(escaped)
# Verify it's wrapped in single quotes with proper escaping
assert "rm -rf" in escaped
assert escaped.startswith("'")
"""
        result = self._run(code)
        self.assertEqual(result["status"], "success")


    def test_json_parse_helper_bom(self):
        """json_parse strips a leading UTF-8 BOM and tolerates control chars (#57870)."""
        code = """
from hermes_tools import json_parse
# A leading UTF-8 BOM (e.g. from Windows CLI output) must also parse (#57870)
bom_text = "\\ufeff" + '{"body": "bom-ok"}'
bom_result = json_parse(bom_text)
assert bom_result == {"body": "bom-ok"}, bom_result
print("bom:" + bom_result["body"])
"""
        result = self._run(code)
        self.assertEqual(result["status"], "success")
        self.assertIn("bom:bom-ok", result["output"])


    def test_retry_helper_all_fail(self):
        """retry raises the last error when all attempts fail."""
        code = """
from hermes_tools import retry
def always_fail():
    raise ValueError("nope")
try:
    retry(always_fail, max_attempts=2, delay=0.01)
    print("should not reach here")
except ValueError as e:
    print(f"caught: {e}")
"""
        result = self._run(code)
        self.assertEqual(result["status"], "success")
        self.assertIn("caught: nope", result["output"])


class TestStubSchemaDrift(unittest.TestCase):
    """Verify that _TOOL_STUBS in code_execution_tool.py stay in sync with
    the real tool schemas registered in tools/registry.py.

    If a tool gains a new parameter but the sandbox stub isn't updated,
    the LLM will try to use the parameter (it sees it in the system prompt)
    and get a TypeError.  This test catches that drift.
    """

    # Parameters that are internal (injected by the handler, not user-facing)
    _INTERNAL_PARAMS = {"task_id", "user_task"}
    # Parameters intentionally blocked in the sandbox
    _BLOCKED_TERMINAL_PARAMS = {"background", "pty", "notify", "notify_on_complete", "watch_patterns", "heartbeat", "persist_on_release"}

    def test_stubs_cover_all_schema_params(self):
        """Every user-facing parameter in the real schema must appear in the
        corresponding _TOOL_STUBS entry."""
        import re
        from tools.code_execution_tool import _TOOL_STUBS

        # Import the registry and trigger tool registration
        from tools.registry import registry
        import tools.file_tools
        import tools.web_tools

        for tool_name, (sig, doc, args_expr) in _TOOL_STUBS.items():
            entry = registry._tools.get(tool_name)
            if not entry:
                # Tool might not be registered yet (e.g., terminal uses a
                # different registration path).  Skip gracefully.
                continue

            schema_props = entry.schema.get("parameters", {}).get("properties", {})
            schema_params = set(schema_props.keys()) - self._INTERNAL_PARAMS
            if tool_name == "terminal":
                schema_params -= self._BLOCKED_TERMINAL_PARAMS

            # Extract parameter names from the stub signature string
            # Match word before colon: "pattern: str, target: str = ..."
            stub_params = set(re.findall(r'(\w+)\s*:', sig))

            missing = schema_params - stub_params
            self.assertEqual(
                missing, set(),
                f"Stub for '{tool_name}' is missing parameters that exist in "
                f"the real schema: {missing}. Update _TOOL_STUBS in "
                f"code_execution_tool.py to include them."
            )


    def test_generated_module_accepts_all_params(self):
        """Executing the generated hermes_tools module: every stub accepts all of
        its parameters as keyword arguments and forwards each one, by name and
        value, to the RPC call (a dropped or renamed kwarg is a TypeError or a
        silently ignored argument in the sandbox)."""
        import inspect

        for transport in ("uds", "file"):
            src = generate_hermes_tools_module(list(SANDBOX_ALLOWED_TOOLS), transport=transport)
            namespace = {"__name__": "hermes_tools"}
            exec(compile(src, "hermes_tools.py", "exec"), namespace)
            calls = []
            namespace["_call"] = lambda name, args: calls.append((name, args)) or "ok"

            generated = {name for name in SANDBOX_ALLOWED_TOOLS if callable(namespace.get(name))}
            self.assertEqual(generated, set(SANDBOX_ALLOWED_TOOLS), transport)
            for name in sorted(generated):
                params = inspect.signature(namespace[name]).parameters
                kwargs = {p: f"<{name}.{p}>" for p in params}
                calls.clear()
                self.assertEqual(namespace[name](**kwargs), "ok")
                self.assertEqual(calls, [(name, kwargs)], f"{transport}:{name}")

            # The pagination/output controls of search_files and patch's mode
            # must be real keyword parameters, not just mentioned in the docs.
            self.assertTrue(
                {"context", "offset", "output_mode", "order"}
                <= set(inspect.signature(namespace["search_files"]).parameters)
            )
            self.assertIn("mode", inspect.signature(namespace["patch"]).parameters)


# ---------------------------------------------------------------------------
# build_execute_code_schema
# ---------------------------------------------------------------------------

class TestBuildExecuteCodeSchema(unittest.TestCase):
    """Tests for build_execute_code_schema — the dynamic schema generator."""

    def test_default_includes_all_tools(self):
        schema = build_execute_code_schema()
        desc = schema["description"]
        for name, _ in _TOOL_DOC_LINES:
            self.assertIn(name, desc, f"Default schema should mention '{name}'")


    def test_subset_only_lists_enabled_tools(self):
        enabled = {"terminal", "read_file"}
        schema = build_execute_code_schema(enabled)
        desc = schema["description"]
        self.assertIn("terminal(", desc)
        self.assertIn("read_file(", desc)
        self.assertNotIn("web_search(", desc)
        self.assertNotIn("web_extract(", desc)
        self.assertNotIn("write_file(", desc)


    def test_none_defaults_to_all_tools(self):
        schema_none = build_execute_code_schema(None)
        schema_all = build_execute_code_schema(SANDBOX_ALLOWED_TOOLS)
        self.assertEqual(schema_none["description"], schema_all["description"])


# ---------------------------------------------------------------------------
# Environment variable filtering (security critical)
# ---------------------------------------------------------------------------

@unittest.skipIf(sys.platform == "win32", "UDS not available on Windows")
class TestEnvVarFiltering(unittest.TestCase):
    """Verify that execute_code filters environment variables correctly.

    The child process should NOT receive API keys, tokens, or secrets.
    It should receive safe vars like PATH, HOME, LANG, etc.
    """

    def _get_child_env(self, extra_env=None):
        """Run a script that dumps its environment and return the env dict."""
        code = (
            "import os, json\n"
            "print(json.dumps(dict(os.environ)))\n"
        )
        env_backup = os.environ.copy()
        try:
            if extra_env:
                os.environ.update(extra_env)
            with patch("tools.calls.handle_function_call", return_value='{}'), \
                 patch("tools.code_execution_tool._load_config",
                       return_value={"timeout": 10, "max_tool_calls": 50}):
                # reset=True: a session kernel's env is frozen at spawn, so
                # env-building rules are only observable on a FRESH kernel —
                # a reused one would (correctly) show the env from whenever
                # it was first spawned, not this test's os.environ tweaks.
                raw = execute_code(code, task_id="test-env",
                                   enabled_tools=list(SANDBOX_ALLOWED_TOOLS),
                                   reset=True)
        finally:
            os.environ.clear()
            os.environ.update(env_backup)

        result = json.loads(raw)
        self.assertEqual(result["status"], "success", result.get("error", ""))
        return json.loads(result["output"].strip())

    def test_api_keys_excluded(self):
        child_env = self._get_child_env({
            "OPENAI_API_KEY": "sk-secret123",
            "ANTHROPIC_API_KEY": "sk-ant-secret",
            "FIRECRAWL_API_KEY": "fc-secret",
        })
        self.assertNotIn("OPENAI_API_KEY", child_env)
        self.assertNotIn("ANTHROPIC_API_KEY", child_env)
        self.assertNotIn("FIRECRAWL_API_KEY", child_env)

    def test_tokens_excluded(self):
        child_env = self._get_child_env({
            "GITHUB_TOKEN": "ghp_secret",
            "MODAL_TOKEN_ID": "tok-123",
            "MODAL_TOKEN_SECRET": "tok-sec",
        })
        self.assertNotIn("GITHUB_TOKEN", child_env)
        self.assertNotIn("MODAL_TOKEN_ID", child_env)
        self.assertNotIn("MODAL_TOKEN_SECRET", child_env)




    def test_timezone_injected_when_set(self):
        env_backup = os.environ.copy()
        try:
            os.environ["HERMES_TIMEZONE"] = "America/New_York"
            child_env = self._get_child_env()
            if sys.platform == "win32":
                # The MSVC runtime only parses POSIX-form TZ; an IANA name yields a wrong
                # offset (#112233), so Windows children keep the OS zone instead.
                self.assertNotIn("TZ", child_env)
            else:
                self.assertEqual(child_env.get("TZ"), "America/New_York")
        finally:
            os.environ.clear()
            os.environ.update(env_backup)



# ---------------------------------------------------------------------------
# execute_code edge cases
# ---------------------------------------------------------------------------

class TestExecuteCodeEdgeCases(unittest.TestCase):

    def test_command_argument_points_to_terminal(self):
        result = json.loads(registry.dispatch(
            "execute_code",
            {"command": "git status"},
            task_id="test",
            enabled_tools=list(SANDBOX_ALLOWED_TOOLS),
        ))
        self.assertIn("error", result)
        self.assertIn("'command' parameter", result["error"])
        self.assertIn("terminal(command=...)", result["error"])
        self.assertIn("execute_code(code=...)", result["error"])

    def test_terminal_code_argument_points_to_execute_code(self):
        """Mirror recovery: terminal(code=...) names the stray argument and
        redirects to execute_code, instead of the opaque
        'Invalid command: expected string, got NoneType'."""
        from tools.terminal_tool import _handle_terminal
        result = json.loads(_handle_terminal({"code": "print(1)"}, task_id="test"))
        self.assertIn("error", result)
        self.assertIn("'code' parameter", result["error"])
        self.assertIn("execute_code(code=...)", result["error"])
        self.assertIn("terminal(command=...)", result["error"])
        self.assertNotIn("NoneType", result["error"])

    def test_empty_code_explains_required_parameter(self):
        for code in ("", None):
            with self.subTest(code=code):
                result = json.loads(registry.dispatch(
                    "execute_code",
                    {"code": code},
                    task_id="test",
                ))
                self.assertIn("error", result)
                self.assertIn("non-empty 'code' parameter", result["error"])
                self.assertIn("Python source", result["error"])
                self.assertIn("terminal(command=...)", result["error"])

    def test_non_string_code_redirects_instead_of_attributeerror(self):
        for code in (123, {"code": "print(1)"}, ["print(1)"]):
            with self.subTest(code=code):
                result = json.loads(registry.dispatch(
                    "execute_code",
                    {"code": code},
                    task_id="test",
                ))
                self.assertIn("error", result)
                self.assertIn(type(code).__name__, result["error"])
                self.assertIn("Python source as a string", result["error"])
                self.assertNotIn("AttributeError", result["error"])


    @unittest.skipIf(sys.platform == "win32", "UDS not available on Windows")
    def test_empty_enabled_tools_denies_all(self):
        """``enabled_tools=[]`` is an explicit deny-all: no sandbox tool stubs
        are generated, so ``from hermes_tools import terminal`` raises
        ImportError. Previously ``[]`` was conflated with ``None`` and
        broadened to every sandbox tool (#84271)."""
        code = "from hermes_tools import terminal\nprint('should not reach')\n"
        with patch("tools.calls.handle_function_call",
                   side_effect=_mock_handle_function_call):
            result = json.loads(execute_code(
                code, task_id="test-empty-deny-all",
                enabled_tools=[],
            ))
        self.assertEqual(result["status"], "error", msg=result)
        self.assertIn(
            "ImportError",
            result.get("error", "") + result.get("output", ""),
        )


    @unittest.skipIf(sys.platform == "win32", "UDS not available on Windows")
    def test_nonoverlapping_tools_deny_all(self):
        """A non-empty ``enabled_tools`` with no sandbox overlap must not fall
        back to every sandbox tool — the exact authenticated manifest is used,
        and an empty intersection denies all (#84271)."""
        code = "from hermes_tools import terminal\nprint('fallback')\n"
        with patch("tools.calls.handle_function_call",
                   side_effect=_mock_handle_function_call):
            result = json.loads(execute_code(
                code, task_id="test-nonoverlap",
                enabled_tools=["vision_analyze", "browser_snapshot"],
            ))
        self.assertEqual(result["status"], "error", msg=result)
        self.assertIn(
            "ImportError",
            result.get("error", "") + result.get("output", ""),
        )


    @unittest.skipIf(sys.platform == "win32", "UDS not available on Windows")
    def test_none_enabled_tools_legacy_default(self):
        """``enabled_tools=None`` keeps the documented legacy default (every
        sandbox tool) — the mode is explicit (``is None``), not derived from
        truthiness, so the empty-list deny-all does not shadow it (#84271)."""
        code = (
            "from hermes_tools import terminal\n"
            "r = terminal('echo hi')\n"
            "print(r.get('output', ''))\n"
        )
        with patch("tools.calls.handle_function_call",
                   side_effect=_mock_handle_function_call):
            result = json.loads(execute_code(
                code, task_id="test-none-default",
                enabled_tools=None,
            ))
        self.assertEqual(result["status"], "success", msg=result)
        self.assertIn("mock output for: echo hi", result["output"])


class TestResolveSandboxTools(unittest.TestCase):
    """Shared helper used by both the local UDS and remote file-RPC paths."""

    def test_none_is_legacy_default(self):
        self.assertEqual(_sandbox_tools_for(None), SANDBOX_ALLOWED_TOOLS)

    def test_empty_list_is_deny_all(self):
        self.assertEqual(_sandbox_tools_for([]), frozenset())

    def test_nonoverlapping_is_deny_all(self):
        self.assertEqual(
            _sandbox_tools_for(["vision_analyze", "browser_snapshot"]),
            frozenset(),
        )

    def test_intersection_keeps_only_sandbox_tools(self):
        self.assertEqual(
            _sandbox_tools_for(["terminal", "vision_analyze"]),
            frozenset(["terminal"]),
        )


class TestSandboxFailureHints(unittest.TestCase):
    _IMPORT_ERROR = "ImportError: cannot import name 'terminal' from 'hermes_tools'"

    def test_empty_grant_does_not_advertise_sandbox_tools(self):
        hint = _sandbox_failure_hint(self._IMPORT_ERROR, enabled_tools=[])

        assert hint is not None
        self.assertIn("Importable tools here: none.", hint)

    def test_partial_grant_advertises_only_the_intersection(self):
        hint = _sandbox_failure_hint(
            self._IMPORT_ERROR,
            enabled_tools=["terminal", "vision_analyze"],
        )

        assert hint is not None
        self.assertIn("Importable tools here: terminal.", hint)
        self.assertNotIn("write_file", hint)


# ---------------------------------------------------------------------------
# _load_config
# ---------------------------------------------------------------------------

class TestLoadConfig(unittest.TestCase):


    def test_does_not_import_interactive_cli(self):
        from tools.code_execution_tool import _load_config
        mock_cli = MagicMock()
        mock_cli.CLI_CONFIG = {"code_execution": {"timeout": 999}}
        with patch.dict("sys.modules", {"cli": mock_cli}), \
             patch("hermes_cli.config.load_config_readonly", return_value={}):
            result = _load_config()
        self.assertEqual(result, {})


# ---------------------------------------------------------------------------
# Interrupt event
# ---------------------------------------------------------------------------

@unittest.skipIf(sys.platform == "win32", "UDS not available on Windows")
class TestInterruptHandling(unittest.TestCase):
    def test_interrupt_event_stops_execution(self):
        """When interrupt is set for the execution thread, execute_code should stop."""
        code = "import time; time.sleep(60); print('should not reach')"
        from tools.context import set_interrupt

        # Capture the main thread ID so we can target the interrupt correctly.
        # execute_code runs in the current thread; set_interrupt needs its ID.
        main_tid = threading.current_thread().ident

        def set_interrupt_after_delay():
            import time as _t
            _t.sleep(1)
            set_interrupt(True, main_tid)

        t = threading.Thread(target=set_interrupt_after_delay, daemon=True)
        t.start()

        try:
            with patch("tools.calls.handle_function_call",
                        return_value=json.dumps({"ok": True})), \
                 patch("tools.code_execution_tool._load_config",
                       return_value={"timeout": 30, "max_tool_calls": 50}):
                result = json.loads(execute_code(
                    code, task_id="test-interrupt",
                    enabled_tools=list(SANDBOX_ALLOWED_TOOLS),
                ))
            self.assertEqual(result["status"], "interrupted")
            self.assertIn("interrupted", result["output"])
        finally:
            set_interrupt(False, main_tid)
            t.join(timeout=3)


class TestHeadTailTruncation(unittest.TestCase):
    """Tests for head+tail truncation of large stdout in execute_code."""

    def _run(self, code):
        with patch("tools.calls.handle_function_call", side_effect=_mock_handle_function_call):
            result = execute_code(
                code=code,
                task_id="test-task",
                enabled_tools=list(SANDBOX_ALLOWED_TOOLS),
            )
        return json.loads(result)

    def test_short_output_not_truncated(self):
        """Output under MAX_STDOUT_BYTES should not be truncated."""
        result = self._run('print("small output")')
        self.assertEqual(result["status"], "success")
        self.assertIn("small output", result["output"])
        self.assertNotIn("TRUNCATED", result["output"])


    def test_remote_large_output_gets_truncation_metadata(self):
        """Remote backend output capping is explicit in the JSON result."""
        class FakeEnv:
            def __init__(self):
                self.commands = []

            def get_temp_dir(self):
                return "/tmp"

            def execute(self, command, cwd=None, timeout=None):
                self.commands.append((command, cwd, timeout))
                if "command -v python3" in command:
                    return {"output": "OK\n", "returncode": 0}
                if "python3 script.py" in command:
                    return {"output": "HEAD\n" + ("x" * 80_000) + "\nTAIL\n", "returncode": 0}
                return {"output": "", "returncode": 0}

        fake_thread = MagicMock()

        with patch("tools.code_execution_tool._load_config", return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env", return_value=(FakeEnv(), "ssh")), \
             patch("tools.code_execution_tool._remote_write"), \
             patch("tools.code_kernel_remote._remote_write"), \
             patch("tools.code_execution_tool.threading.Thread", return_value=fake_thread):
            result = json.loads(_execute_remote("print('large')", "task-1", ["terminal"]))

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["exit_code"], 0)
        self.assertTrue(result["stdout_truncated"])
        self.assertIn("HEAD", result["output"])
        self.assertIn("TAIL", result["output"])
        self.assertGreater(result["stdout_bytes_total"], result["stdout_bytes_captured"])
        self.assertGreater(result["stdout_bytes_omitted"], 0)
        # Spillover (#96997-adjacent): the warning now points at the saved
        # full-output file instead of advising a narrower re-run.
        self.assertIn("execute_code stdout was truncated", result["warning"])
        self.assertIn("read_file", result["warning"])
        self.assertIn("stdout_spill_path", result)
        with open(result["stdout_spill_path"], encoding="utf-8") as f:
            body = f.read()
        self.assertIn("HEAD", body)
        self.assertIn("TAIL", body)

    def test_remote_stdout_spill_is_sanitized_and_private(self):
        """The spilled full output must not keep on disk the secrets the inline
        result masked; the warning directs the model to read that file."""
        import stat as stat_mod
        secret = "ghp_" + "0123456789abcdef"

        class FakeEnv:
            def get_temp_dir(self):
                return "/tmp"

            def execute(self, command, cwd=None, timeout=None):
                if "command -v python3" in command:
                    return {"output": "OK\n", "returncode": 0}
                if "python3 script.py" in command:
                    return {"output": ("HEAD\n" + secret + "\n\x1b[31m"
                                       + ("x" * 80_000) + "\x1b[0m\nTAIL\n"),
                            "returncode": 0}
                return {"output": "", "returncode": 0}

        fake_thread = MagicMock()

        with patch("tools.code_execution_tool._load_config", return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env", return_value=(FakeEnv(), "ssh")), \
             patch("tools.code_execution_tool._remote_write"), \
             patch("tools.code_kernel_remote._remote_write"), \
             patch("tools.code_execution_tool.threading.Thread", return_value=fake_thread):
            result = json.loads(_execute_remote("print('x')", "task-1", ["terminal"]))

        self.assertEqual(result["status"], "success")
        self.assertNotIn(secret, result["output"])  # inline copy is masked
        spill = result["stdout_spill_path"]
        with open(spill, encoding="utf-8") as f:
            body = f.read()
        from agent.redact import redact_sensitive_text
        self.assertNotIn(secret, body)
        # Masked remnant proves the pipeline ran; derive it so the mask format is not frozen.
        self.assertIn(redact_sensitive_text(secret, code_file=True), body)
        self.assertNotIn("\x1b[", body)       # ANSI-stripped like the inline copy
        self.assertIn("TAIL", body)
        if os.name == "posix":
            self.assertEqual(stat_mod.S_IMODE(os.stat(spill).st_mode), 0o600)
            self.assertEqual(stat_mod.S_IMODE(os.stat(os.path.dirname(spill)).st_mode), 0o700)

    @pytest.mark.platforms("posix")
    def test_spill_keeps_group_bits_of_existing_cache_dir(self):
        """Tightening an existing cache/exec drops world bits only: a shared-group home
        (HERMES_HOME_MODE=2770) keeps group access; the spill file itself is 0600."""
        import stat as stat_mod
        from hermes_constants import get_hermes_dir
        from tools.code_execution_tool import _spill_full_stdout
        cache_dir = get_hermes_dir("cache/exec", "exec_spill")
        cache_dir.mkdir(parents=True, exist_ok=True)
        # macOS gives a new dir its parent's group and drops setgid on chmod when the
        # caller isn't in that group; own the group first, as a shared-group home does.
        os.chown(cache_dir, -1, os.getegid())
        os.chmod(cache_dir, 0o2777)
        spill = _spill_full_stdout("group-shared spill\n")
        self.assertTrue(spill)
        self.assertEqual(os.stat(cache_dir).st_mode & 0o7777, 0o2770)
        self.assertEqual(stat_mod.S_IMODE(os.stat(spill).st_mode), 0o600)


class TestRpcTokenAuthorization(unittest.TestCase):
    """The per-session RPC token must gate socket dispatch (fail-closed).

    Regression coverage for the execute_code tool-socket hardening: a
    request without the matching HERMES_RPC_TOKEN must be rejected before
    the tool is dispatched, while a request carrying the correct token
    round-trips normally.
    """

    def _drive_server(self, rpc_token, requests):
        """Run _rpc_server_loop against a real AF_UNIX socketpair.

        Sends each dict in *requests* as a newline-delimited JSON message
        and returns the list of decoded JSON responses.
        """
        from tools.code_execution_rpc import _rpc_server_loop

        # socketpair gives us a connected client end and a "server" end we
        # can hand to accept() by wrapping it in a tiny listener shim.
        srv, cli = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)

        class _OneShotListener:
            """Minimal object exposing the .accept()/.settimeout() the loop uses."""

            def __init__(self, conn):
                self._conn = conn
                self._served = False

            def settimeout(self, _t):
                pass

            def accept(self):
                if self._served:
                    raise TimeoutError()
                self._served = True
                return self._conn, ("peer", 0)

        listener = _OneShotListener(srv)
        stop_event = threading.Event()
        tool_call_log = []
        tool_call_counter = [0]

        def _run():
            with patch(
                "tools.calls.handle_function_call",
                side_effect=_mock_handle_function_call,
            ):
                _rpc_server_loop(
                    listener,
                    "test-task",
                    tool_call_log,
                    tool_call_counter,
                    max_tool_calls=10,
                    allowed_tools=frozenset({"terminal"}),
                    stop_event=stop_event,
                    rpc_token=rpc_token,
                )

        t = threading.Thread(target=_run, daemon=True)
        t.start()

        responses = []
        try:
            for req in requests:
                cli.sendall((json.dumps(req) + "\n").encode())
            cli.settimeout(5)
            buf = b""
            while len(responses) < len(requests):
                chunk = cli.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if line:
                        responses.append(json.loads(line.decode()))
        finally:
            stop_event.set()
            cli.close()
            srv.close()
            t.join(timeout=5)
        return responses

    def test_missing_token_rejected(self):
        """A request with no token is rejected as Unauthorized."""
        resp = self._drive_server(
            "secret-token", [{"tool": "terminal", "args": {"command": "echo hi"}}]
        )
        self.assertEqual(len(resp), 1)
        self.assertIn("Unauthorized", resp[0].get("error", ""))




class TestRpcSessionIdForwarding(unittest.TestCase):
    """Regression tests for #51931: nested tool calls (invoked by
    execute_code via RPC) must receive the parent's session_id so plugin
    hooks (on_pre_tool_call / on_post_tool_call) can correlate them with
    the originating turn."""

    def test_registry_dispatch_forwards_session_id_to_execute_code(self):
        """registry.dispatch must not drop the explicit session_id kwarg."""
        from tools.registry import registry

        captured = {}

        def fake_execute_code(code, task_id=None, enabled_tools=None,
                              reset=False, session_id=None, turn_id=None, conversation_id=None):
            captured["code"] = code
            captured["task_id"] = task_id
            captured["enabled_tools"] = enabled_tools
            captured["session_id"] = session_id
            captured["turn_id"] = turn_id
            captured["conversation_id"] = conversation_id
            return json.dumps({"status": "ok"})

        with patch("tools.code_execution_tool.execute_code",
                   side_effect=fake_execute_code):
            raw = registry.dispatch(
                "execute_code",
                {"code": "print('hi')"},
                task_id="test-task",
                enabled_tools=["read_file"],
                session_id="session-contract",
                turn_id="turn-contract",
                conversation_id="conversation-contract",
            )

        assert isinstance(raw, str), raw
        self.assertEqual(json.loads(raw), {"status": "ok"})
        self.assertEqual(captured, {
            "code": "print('hi')",
            "task_id": "test-task",
            "enabled_tools": ["read_file"],
            "session_id": "session-contract",
            "turn_id": "turn-contract",
            "conversation_id": "conversation-contract",
        })

    def test_rpc_server_loop_forwards_session_id(self):
        """_rpc_server_loop must pass session_id to handle_function_call."""
        from tools.code_execution_rpc import _rpc_server_loop

        captured = {}

        def fake_handle_function_call(tool_name, tool_args, task_id=None,
                                      session_id=None, **kwargs):
            captured["session_id"] = session_id
            return json.dumps({"status": "ok"})

        # Build a minimal mock socket that delivers one request then closes.
        server_sock = MagicMock()
        conn = MagicMock()
        # Simulate one JSON request line then EOF (b"" ends the loop).
        request = json.dumps({"tool": "read_file", "args": {"path": "/tmp/x"},
                              "token": "test-rpc-token"})
        conn.recv.side_effect = [(request + "\n").encode(), b""]
        server_sock.accept.return_value = (conn, ("127.0.0.1", 12345))

        stop_event = threading.Event()
        with patch("model_tools.handle_function_call",
                   side_effect=fake_handle_function_call):
            _rpc_server_loop(
                server_sock, "test-task", [], [0], 100,
                frozenset({"read_file"}), stop_event, "test-rpc-token",
                session_id="test-session-123",
            )

        self.assertEqual(captured.get("session_id"), "test-session-123",
                         "session_id must be forwarded to handle_function_call")

    def test_rpc_server_loop_defaults_session_id_empty(self):
        """When session_id is not provided, it defaults to empty string
        (backward compatibility — no crash)."""
        from tools.code_execution_rpc import _rpc_server_loop

        captured = {}

        def fake_handle_function_call(tool_name, tool_args, task_id=None,
                                      session_id=None, **kwargs):
            captured["session_id"] = session_id
            return json.dumps({"status": "ok"})

        server_sock = MagicMock()
        conn = MagicMock()
        request = json.dumps({"tool": "read_file", "args": {"path": "/tmp/x"},
                              "token": "test-rpc-token"})
        conn.recv.side_effect = [(request + "\n").encode(), b""]
        server_sock.accept.return_value = (conn, ("127.0.0.1", 12345))

        stop_event = threading.Event()
        with patch("model_tools.handle_function_call",
                   side_effect=fake_handle_function_call):
            _rpc_server_loop(
                server_sock, "test-task", [], [0], 100,
                frozenset({"read_file"}), stop_event, "test-rpc-token",
                # session_id not passed — should default to ""
            )

        self.assertEqual(captured.get("session_id"), "",
                         "session_id should default to empty string")

    def test_rpc_poll_loop_forwards_session_id(self):
        """_rpc_poll_loop (remote backend) must also forward session_id."""
        from tools.code_execution_rpc import _rpc_poll_loop

        captured = {}

        def fake_handle_function_call(tool_name, tool_args, task_id=None,
                                      session_id=None, **kwargs):
            captured["session_id"] = session_id
            return json.dumps({"status": "ok"})

        # Build a mock env that returns one request file, then the request
        # content, then marks it done.
        env = MagicMock()
        request = json.dumps({"tool": "read_file", "args": {"path": "/tmp/x"},
                              "token": "test-rpc-token"})

        # First ls: finds one request file. Subsequent ls: empty (no more).
        ls_call_count = [0]

        def env_execute(cmd, **kwargs):
            if cmd.startswith("ls "):
                ls_call_count[0] += 1
                if ls_call_count[0] == 1:
                    return {"output": "/rpc/req_001\n"}
                return {"output": ""}
            if cmd.startswith("cat "):
                return {"output": request}
            if cmd.startswith("rm "):
                return {"output": ""}
            return {"output": ""}

        env.execute.side_effect = env_execute

        stop_event = threading.Event()

        def fake_handle_and_stop(*args, **kwargs):
            result = fake_handle_function_call(*args, **kwargs)
            # Stop the poll loop after the first dispatch.
            stop_event.set()
            return result

        with patch("model_tools.handle_function_call",
                   side_effect=fake_handle_and_stop):
            _rpc_poll_loop(
                env, "/rpc", "test-task", [], [0], 100,
                frozenset({"read_file"}), stop_event, "test-rpc-token",
                session_id="remote-session-456",
            )

        self.assertEqual(captured.get("session_id"), "remote-session-456",
                         "session_id must be forwarded in remote RPC path too")

    def test_execute_code_forwards_session_id_to_session_kernel(self):
        """Local execute_code is session-kernel-only; session_id must reach it."""
        from tools.code_execution_tool import execute_code

        captured = {}

        def fake_kernel(code, **kwargs):
            captured["session_id"] = kwargs.get("session_id")
            return json.dumps({"status": "ok"})

        with patch("tools.code_kernel.execute_in_session_kernel",
                   side_effect=fake_kernel), \
             patch("tools.approval.check_execute_code_guard",
                   return_value={"approved": True}), \
             patch("tools.terminal_tool._get_env_config",
                   return_value={"env_type": "local"}), \
             patch("tools.process_registry._is_supervised_gateway_process",
                   return_value=False):
            raw = execute_code(
                "print('hi')",
                task_id="test-task",
                enabled_tools=["read_file"],
                session_id="kernel-session",
            )

        self.assertEqual(json.loads(raw), {"status": "ok"})
        self.assertEqual(captured.get("session_id"), "kernel-session")

    def test_execute_code_session_id_falls_back_to_session_context(self):
        """Without an explicit id, execute_code uses the legacy session context."""
        captured = {}

        def fake_kernel(code, **kwargs):
            captured["session_id"] = kwargs.get("session_id")
            return json.dumps({"status": "ok"})

        with patch("tools.code_kernel.execute_in_session_kernel",
                   side_effect=fake_kernel), \
             patch("tools.approval.check_execute_code_guard",
                   return_value={"approved": True}), \
             patch("tools.terminal_tool._get_env_config",
                   return_value={"env_type": "local"}), \
             patch("tools.process_registry._is_supervised_gateway_process",
                   return_value=False), \
             patch("tools.code_execution_tool.get_session_env",
                   return_value="context-session"):
            raw = execute_code(
                "print('hi')",
                task_id="test-task",
                enabled_tools=["read_file"],
            )

        self.assertEqual(json.loads(raw), {"status": "ok"})
        self.assertEqual(captured.get("session_id"), "context-session")


if __name__ == "__main__":
    unittest.main()
