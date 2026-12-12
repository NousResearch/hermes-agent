"""A local desktop chat's exec approval must take the interactive lane, not the discarded text lane.

``LocalSessionAdapter.send`` acknowledges and drops its content (delivery is the canonical event stream),
so the plain-text ``/approve`` prompt was logged as "sent" while nothing reached the chat. The adapter
overrides the whole ``send_exec_approval`` (an ACK; ``TurnRunner._approval_notify_sync`` registers the
``approval.request`` event with ``PendingControls``), but ``supports_exec_approval_buttons`` only looked for the
``_send_exec_approval_prompt`` hook, so the runner never took that path.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

# Module-level on purpose: gateway.run's import side effects stat the checkout's git dir (see
# test_approval_delivery_observability.py).
import gateway.run as gateway_run
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.run_turn_runner import TurnRunner, _renders_exec_approval_buttons
from gateway.session_local import LocalSessionAdapter

SESSION = "agent:main:local:dm:local-abc"
APPROVAL = {"command": "rm -rf /tmp/x", "description": "recursive delete", "pattern_key": "k", "request_id": "req-1"}


def _local_adapter():
    adapter = LocalSessionAdapter(SimpleNamespace(runner=None))
    adapter.sent_text = []
    original = adapter.send

    async def send(chat_id, content, reply_to=None, metadata=None):
        adapter.sent_text.append(content)
        return await original(chat_id, content, reply_to=reply_to, metadata=metadata)

    adapter.send = send
    return adapter


def test_local_adapter_renders_interactive_approvals():
    assert LocalSessionAdapter.supports_exec_approval_buttons() is True
    assert _renders_exec_approval_buttons(LocalSessionAdapter) is True


def test_full_send_exec_approval_override_counts_as_interactive():
    """The class-level probe is the rule for every adapter: owning the whole interactive send is enough."""

    class _OwnsInteractiveSend(BasePlatformAdapter):
        async def send_exec_approval(self, **kwargs: Any) -> SendResult:
            return SendResult(success=True, message_id="x")

    class _Plain(BasePlatformAdapter):
        pass

    assert _OwnsInteractiveSend.supports_exec_approval_buttons() is True
    assert _Plain.supports_exec_approval_buttons() is False
    assert _renders_exec_approval_buttons(_OwnsInteractiveSend) is True
    assert _renders_exec_approval_buttons(_Plain) is False


def test_local_approval_takes_the_card_lane_and_sends_no_discarded_text(tmp_path, monkeypatch, caplog):
    (tmp_path / "config.yaml").write_text("display: {}")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr("gateway.platforms.base_exec_approval.approval_timeout_seconds", lambda: 300)
    adapter = _local_adapter()
    runner = object.__new__(TurnRunner)
    runner._ctx = SimpleNamespace(
        _status_adapter=adapter, _status_chat_id="local-abc", _status_thread_metadata=None, session_key=SESSION)
    runner._approval_owner = None
    runner._schedule = lambda coro, _label: SimpleNamespace(result=lambda timeout=None, _r=asyncio.run(coro): _r)
    runner._close_native_stream_boundary = lambda _why: None

    with caplog.at_level(logging.INFO, logger="gateway.run"):
        runner._approval_notify_sync(dict(APPROVAL))

    messages = [r.message for r in caplog.records]
    assert [m for m in messages if m.startswith("Exec approval card delivered")], messages
    assert not [m for m in messages if m.startswith("Exec approval text prompt send")], messages
    assert adapter.sent_text == []
