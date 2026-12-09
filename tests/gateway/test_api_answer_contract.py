"""Answer-bearing API turns use real admission, durable settlement and a loopback peer."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("mode", ["standard", "fallback"])
def test_api_answer_contract(tmp_path, mode):
    repo = Path(__file__).resolve().parents[2]
    home, state = tmp_path / "home", tmp_path / "state"
    home.mkdir()
    state.mkdir()
    env = {k: os.environ[k] for k in ("PATH", "LANG", "TZ", "SYSTEMROOT") if k in os.environ}
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        HERMES_HOME=str(state),
        PYTHONPATH=str(repo),
        PYTHONDONTWRITEBYTECODE="1",
    )
    subprocess.run(
        [sys.executable, str(repo / "tests/gateway/fixtures/api_answer_peer.py"), mode],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"final_response": None},
        {"final_response": "  \n "},
        {"final_response": "[ SILENT ]"},
        {
            "turn_exit_reason": "empty_response_exhausted",
            "completed": False,
            "final_response": "localized explanation",
        },
    ],
)
def test_required_answer(raw):
    from gateway.session_api_turn import require_api_answer

    result = require_api_answer(raw)
    assert result["failed"] and not result["completed"] and result["failure_reason"] == "empty_response"
    assert result["error"] and result["final_response"] == ""


def test_only_same_adapter_outstanding_wake_is_a_notice():
    from gateway.wake import _wake_receipt, consume_wake_receipt

    adapter = object()
    with _wake_receipt(adapter, "target", "notice") as headers:
        assert not consume_wake_receipt(object(), headers, "target", "notice")
        assert not consume_wake_receipt(adapter, headers, "foreign", "notice")
        assert not consume_wake_receipt(adapter, headers, "target", "other")
        assert consume_wake_receipt(adapter, headers, "target", "notice")
        assert not consume_wake_receipt(adapter, headers, "target", "notice")
    with _wake_receipt(adapter, "target", "notice") as unused:
        pass
    assert not consume_wake_receipt(adapter, unused, "target", "notice")
