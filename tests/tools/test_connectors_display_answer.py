"""``tools.connectors.display.apply_answer`` handles a malformed card answer like the other card
answers do (catalog / mcp): leave the operation unsettled instead of leaking JSONDecodeError."""

from __future__ import annotations

import json

from tools.connectors.contract import SettleReason
from tools.connectors.display import DisplayOperation, apply_answer


def _operation() -> DisplayOperation:
    return DisplayOperation([], session_key="s", tool_call_id="t", suggested=["gmail"])


def test_valid_said_settles_with_continue() -> None:
    operation = _operation()
    apply_answer(operation, json.dumps({"said": "  connect gmail  "}))
    assert operation.said == "connect gmail"
    assert operation.settled_by == SettleReason.continue_


def test_continue_without_said_settles() -> None:
    operation = _operation()
    apply_answer(operation, json.dumps({"settled_by": SettleReason.continue_.value}))
    assert operation.said is None
    assert operation.settled_by == SettleReason.continue_


def test_empty_answer_is_ignored() -> None:
    operation = _operation()
    apply_answer(operation, "{}")
    assert operation.said is None
    assert not operation.settled


def test_malformed_json_leaves_operation_unsettled() -> None:
    operation = _operation()
    apply_answer(operation, "{bad")
    assert operation.said is None
    assert not operation.settled


def test_non_object_json_leaves_operation_unsettled() -> None:
    for raw in ("[1, 2]", '"said"', "null", "3"):
        operation = _operation()
        apply_answer(operation, raw)
        assert operation.said is None
        assert not operation.settled
