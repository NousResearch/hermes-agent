"""Live operation registry: one open op per session, found by op_id, closed on settle."""

import pytest

from tools.connectors import live
from tools.connectors import operation as op


@pytest.fixture(autouse=True)
def _clean():
    live._open.clear()
    yield
    live._open.clear()


def _op(session="s1"):
    return op.ConnectionOperation([op.Target("gmail", "connector", "connect")], session_key=session)


def test_open_then_get_by_session_and_op_id():
    operation = _op()
    live.open(operation)
    assert live.get("s1", operation.op_id) is operation
    assert live.current("s1") is operation
    assert live.get("s2", operation.op_id) is None  # another session cannot see it
    assert live.get("s1", "nope") is None


def test_one_open_operation_per_session():
    first, second = _op(), _op()
    live.open(first)
    with pytest.raises(live.OperationAlreadyOpen):
        live.open(second)
    live.close(first)
    live.open(second)
    assert live.current("s1") is second


def test_close_removes_and_is_idempotent():
    operation = _op()
    live.open(operation)
    live.close(operation)
    live.close(operation)
    assert live.current("s1") is None


def test_an_answer_that_crashes_ends_the_waiting_call_with_the_reason(monkeypatch):
    """#171355: a gateway that outlived an update fails its first import of ``tools.connectors.catalog``.
    The agent's call then waited out the 10-minute deadline and reported only ``not_connected``."""
    import json
    import sys
    import threading
    from tools.connectors import run

    operation = op.ConnectionOperation([op.Target("notion", "mcp", "enable")], session_key="s1")
    shown, results = threading.Event(), []
    kind = run.Kind(prepare=lambda _: None, observe=lambda _: None, note="")
    call = threading.Thread(daemon=True, target=lambda: results.append(run.open_and_drive(
        operation, kind, connection_callback=lambda _: shown.set(), with_urls_in_result=False)))
    call.start()
    assert shown.wait(10)

    monkeypatch.setitem(sys.modules, "tools.connectors.catalog", None)  # ``import`` raises ModuleNotFoundError
    with pytest.raises(ImportError):
        run.respond(operation, '{"targets": [{"name": "notion", "status": "approved"}]}')

    call.join(10)
    assert not call.is_alive(), "the agent's call still waits on an answer that already failed"
    target = json.loads(results[0])["targets"][0]
    assert target["state"] == "not_connected" and "could not process the answer" in target["detail"]
    assert live.current("s1") is None
