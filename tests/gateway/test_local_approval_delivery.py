"""Local (Desktop/TUI/CLI) exec approvals must take the card path, not the
plain-text fallback.

``LocalSessionAdapter.send()`` is a discard no-op (a turn's output rides the
event stream), so the plain-text ``/approve`` prompt the runner falls back to
would never reach the user -- and the log would still claim ``outcome=sent``.
The canonical ``approval.request`` event (PendingControls) is the only real
delivery, and the runner only takes it when the adapter claims button support.
"""
import asyncio

import pytest


def test_local_adapter_claims_exec_approval_support():
    from gateway.session_local import LocalSessionAdapter

    assert LocalSessionAdapter.supports_exec_approval_buttons() is True


def test_runner_takes_card_path_for_local_adapter():
    from gateway.run_turn_runner import _renders_exec_approval_buttons
    from gateway.session_local import LocalSessionAdapter

    assert _renders_exec_approval_buttons(LocalSessionAdapter) is True


@pytest.mark.asyncio
async def test_local_send_exec_approval_acks():
    from gateway.session_local import LocalSessionAdapter

    adapter = LocalSessionAdapter.__new__(LocalSessionAdapter)
    result = await adapter.send_exec_approval(
        chat_id="local-test", command="rm -rf /tmp/x", session_key="local-test",
        description="dangerous", request_id="req-1",
    )
    assert result.success is True
    assert result.message_id
