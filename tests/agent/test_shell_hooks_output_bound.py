"""A shell hook's output is bounded before it reaches memory or the model.

A hook that prints without end (``yes``, a log tail) used to be buffered whole by
``spawn_hook`` until its timeout: one 6-second hook grew the agent past 50 GB RSS. A block
reason is cut at the tool-result limit, like exit-code-2 stderr. Real subprocesses, no mocks.
"""

import json
import sys
import threading
import time

import pytest

from agent.shell_hooks import ShellHookSpec, spawn
from agent.shell_hooks.runner import _evaluate_result
from agent.shell_hooks.spawn import spawn_hook
from tests.waiting import wait_until
from tools.results import DEFAULT_RESULT_SIZE_CHARS

pytestmark = pytest.mark.platforms("posix")


def _script(tmp_path, body: str):
    path = tmp_path / "hook.py"
    path.write_text("import sys, json\nsys.stdin.read()\n" + body, encoding="utf-8")
    return f"{sys.executable} {path}"


def test_runaway_output_is_stopped_at_once_and_fails_closed(tmp_path):
    command = _script(tmp_path, "while True:\n    sys.stdout.write('y' * 65536)\n")
    spec = ShellHookSpec(event="pre_tool_call", command=command, timeout=30, fail_closed=True)
    started = time.monotonic()
    result = spawn_hook(spec, "{}")
    assert time.monotonic() - started < 10  # killed on overflow, not at the 30 s timeout
    assert "1 MiB" in result["error"] and len(result["stdout"]) <= spawn._MAX_HOOK_STREAM_BYTES
    verdict = _evaluate_result(spec, result)
    assert verdict["action"] == "block" and "1 MiB" in verdict["message"]


def test_block_reason_is_cut_at_the_tool_result_limit(tmp_path):
    command = _script(tmp_path, f"print(json.dumps({{'action': 'block', 'reason': 'z' * {DEFAULT_RESULT_SIZE_CHARS * 4}}}))\n")
    spec = ShellHookSpec(event="pre_tool_call", command=command, timeout=30)
    message = _evaluate_result(spec, spawn_hook(spec, "{}"))["message"]
    assert message.startswith("z" * 100) and len(message) <= DEFAULT_RESULT_SIZE_CHARS
    assert f"{DEFAULT_RESULT_SIZE_CHARS * 4:,}" in message  # the cut says how long the text was


def test_a_quiet_background_helper_does_not_leave_reader_threads_behind(tmp_path):
    helper = tmp_path / "helper.py"
    helper.write_text("import time\ntime.sleep(8)\n", encoding="utf-8")
    command = _script(tmp_path, f"import subprocess\nsubprocess.Popen([sys.executable, {str(helper)!r}])\n"
                                "print(json.dumps({'context': 'ok'}))\n")
    spec = ShellHookSpec(event="pre_llm_call", command=command, timeout=30)
    started = time.monotonic()
    assert _evaluate_result(spec, spawn_hook(spec, "{}"))["context"] == "ok"
    assert time.monotonic() - started < 10
    wait_until(lambda: not any(t.name in ("shell-hook-stdout", "shell-hook-stderr") for t in threading.enumerate()),
               timeout=3, what="the hook's pipe readers to stop")
