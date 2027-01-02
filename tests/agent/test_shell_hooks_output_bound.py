"""A shell hook that prints without end costs bounded memory and still runs to its own end.

``communicate()`` buffered a noisy hook (``yes``, a log tail) whole until its timeout: one 6-second
hook grew the agent past 50 GB. Real subprocesses, no mocks.
"""

import sys
import threading

import pytest

from agent.shell_hooks import ShellHookSpec, spawn
from agent.shell_hooks.runner import _evaluate_result
from agent.shell_hooks.spawn import spawn_hook

pytestmark = pytest.mark.platforms("posix")


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(spawn, "_MAX_KEPT_BYTES", 1 << 20, raising=False)

    def _run(body: str, **spec):
        path = tmp_path / "hook.py"
        path.write_text("import json, subprocess, sys\nsys.stdin.read()\n" + body, encoding="utf-8")
        hook = ShellHookSpec(event="pre_tool_call", command=f"{sys.executable} {path}", **{"timeout": 30, **spec})
        result = spawn_hook(hook, "{}")
        return result, _evaluate_result(hook, result)

    return _run


def test_a_noisy_hook_finishes_keeps_its_veto_and_is_not_buffered_whole(run, tmp_path):
    marker = tmp_path / "finished"
    result, verdict = run("for stream in (sys.stdout, sys.stderr):\n    stream.write('no\\n' * (4 << 20))\n"
                          f"open({str(marker)!r}, 'w').close()\nsys.exit(2)\n")
    assert marker.exists() and result["returncode"] == 2 and verdict["action"] == "block"
    assert max(len(result["stdout"]), len(result["stderr"])) <= 1 << 20
    # A veto too long to keep still blocks; a log of small objects is noise, as before.
    _, verdict = run("print(json.dumps({'action': 'block', 'reason': 'z' * (2 << 20)}))\n")
    assert verdict["action"] == "block"
    _, verdict = run("print('{\"level\": \"info\"}\\n' * (1 << 17))\n")
    assert verdict is None


def test_a_helper_holding_the_pipes_leaves_no_reader_behind(run, tmp_path):
    before = set(threading.enumerate())
    # Its parent is gone, so the kill of a timed-out hook's tree does not reach it and the pipes stay held.
    sleeper = "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'], start_new_session=True)"
    helper = f"subprocess.run([sys.executable, '-c', {sleeper!r}])\n"
    _, verdict = run(helper + "print(json.dumps({'action': 'block', 'reason': 'r' * 60000}))\n")
    assert verdict["message"] == "r" * 60000
    result, _ = run(helper + "import time\ntime.sleep(20)\n", timeout=1)
    assert result["timed_out"]
    started = set(threading.enumerate()) - before
    for thread in started:  # a reader sees the stop a moment later; a leaked one waits out the helper's 20 s
        thread.join(timeout=5)
    assert not [thread.name for thread in started if thread.is_alive()]


def test_a_helper_that_keeps_logging_does_not_hold_up_the_answer(run):
    ticker = "import time\nfor _ in range(400): print('tick', flush=True); time.sleep(0.05)"
    helper = f"subprocess.Popen([sys.executable, '-c', {ticker!r}], start_new_session=True)\n"
    result, _ = run(helper + "sys.exit(2)\n")
    assert result["returncode"] == 2 and result["elapsed_seconds"] < 12  # the helper logs for 20 s
