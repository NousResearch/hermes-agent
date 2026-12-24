"""Live operation registry: one open op per session, closed on settle."""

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


def test_one_open_operation_per_session():
    first, second = _op(), _op()
    live.open(first)
    with pytest.raises(live.OperationAlreadyOpen):
        live.open(second)
    live.close(first)
    live.open(second)
    assert list(live._open.values()) == [second]


def test_close_removes_and_is_idempotent():
    operation = _op()
    live.open(operation)
    live.close(operation)
    live.close(operation)
    assert not live._open
