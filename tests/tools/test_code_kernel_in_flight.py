"""A killed cell must name the tool call it left unanswered; other cells must not."""

import json
import threading
import time
from unittest.mock import patch

import pytest

from tools.code_execution_tool import execute_code
from tools.code_kernel import shutdown_all_kernels
from tools.context import set_interrupt


@pytest.fixture(autouse=True)
def _kernels(monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    shutdown_all_kernels()
    yield
    set_interrupt(False)
    shutdown_all_kernels()


def _run(code, timeout=30):
    with patch("tools.code_execution_tool._load_config", return_value={"mode": "strict", "timeout": timeout}):
        return json.loads(execute_code(code, task_id="in-flight"))


@pytest.mark.parametrize("ending", ["timeout", "interrupted"])
def test_killed_cell_names_the_unanswered_call(tmp_path, ending):
    ledger, done = tmp_path / "ledger", tmp_path / "done"
    code = ("from hermes_tools import terminal\nterminal('true')\n"
            f"terminal('echo one >> {ledger}; sleep 4; echo two >> {done}')")
    if ending == "interrupted":
        caller = threading.get_ident()

        def stop():
            deadline = time.monotonic() + 20
            while not ledger.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            set_interrupt(True, caller)
        threading.Thread(target=stop, daemon=True).start()
    result = _run(code, timeout=3 if ending == "timeout" else 30)
    assert result["status"] == ending, result
    assert ledger.read_text() == "one\n"
    assert result["tool_calls_made"] == 1
    assert result["tool_in_flight"] == "terminal"
    set_interrupt(False)
    after = _run("print('fresh')")
    assert after["status"] == "success" and "tool_in_flight" not in after


def test_failed_cell_with_pending_thread(tmp_path):
    ledger = tmp_path / "started"
    result = _run(f"""import threading, time
from pathlib import Path
from hermes_tools import terminal
threading.Thread(target=terminal, args=("touch {ledger}; sleep 3",), daemon=True).start()
deadline = time.monotonic() + 15
while not Path({str(ledger)!r}).exists() and time.monotonic() < deadline:
    time.sleep(0.05)
raise RuntimeError('main thread failed')
""")
    assert ledger.exists() and result["status"] == "error"
    assert result["tool_in_flight"] == "terminal"


@pytest.mark.parametrize("code,timeout,status", [
    ("from hermes_tools import terminal\nterminal('true')\nraise ValueError('x')", 30, "error"),
    ("from hermes_tools import terminal\nterminal('true')", 30, "success"),
    ("from hermes_tools import terminal\nterminal('true')\nimport time; time.sleep(30)", 3, "timeout"),
])
def test_answered_calls_are_not_reported_in_flight(code, timeout, status):
    result = _run(code, timeout)
    assert result["status"] == status, result
    assert result["tool_calls_made"] == 1 and "tool_in_flight" not in result
