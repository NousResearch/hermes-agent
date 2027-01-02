"""Tests for NATIVE_STREAM_KEEP_OPEN_ON_APPROVAL on Approval boundaries."""

import concurrent.futures
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from gateway.run_turn_runner import TurnRunner


def _run_boundary(
    adapter: Any,
    reason: str = "Approval",
    *,
    native_open: bool = True,
    reopen: bool = False,
    placeholder: Any = None,
) -> tuple[bool, list[Any]]:
    fut: concurrent.futures.Future = concurrent.futures.Future()
    fut.set_result(True)
    calls: list[Any] = []

    def _close(*args: Any, **kwargs: Any) -> concurrent.futures.Future:
        calls.append((args, kwargs))
        return fut

    sc = SimpleNamespace(
        _use_native_streaming=native_open,
        adapter=adapter,
        close_for_approval_prompt=_close,
    )
    runner = TurnRunner.__new__(TurnRunner)
    with patch.object(TurnRunner, "_stream_consumer", return_value=sc):
        ok = runner._close_native_stream_boundary(reason, placeholder, reopen=reopen)
    return ok, calls


def test_approval_boundary_kept_open_for_opted_in_adapter() -> None:
    adapter = SimpleNamespace(NATIVE_STREAM_KEEP_OPEN_ON_APPROVAL=True)
    ok, calls = _run_boundary(adapter, "Approval")
    assert ok is True
    assert calls == []


def test_approval_boundary_still_closes_without_opt_in() -> None:
    adapters = (
        SimpleNamespace(),
        SimpleNamespace(NATIVE_STREAM_KEEP_OPEN_ON_APPROVAL=False),
    )
    for adapter in adapters:
        ok, calls = _run_boundary(adapter, "Approval")
        assert ok is True
        assert len(calls) == 1


def test_clarify_boundary_unaffected_by_approval_keep_open_flag() -> None:
    adapter = SimpleNamespace(NATIVE_STREAM_KEEP_OPEN_ON_APPROVAL=True)
    ok, calls = _run_boundary(adapter, "Clarify", reopen=True, placeholder="Clarifying...")
    assert ok is True
    assert len(calls) == 1
    assert calls[0][1].get("reopen") is True


def test_inactive_native_stream_still_short_circuits() -> None:
    adapter = SimpleNamespace(NATIVE_STREAM_KEEP_OPEN_ON_APPROVAL=True)
    ok, calls = _run_boundary(adapter, "Approval", native_open=False)
    assert ok is True
    assert calls == []
