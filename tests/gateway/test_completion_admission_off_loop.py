"""The completion-ledger read runs off the gateway event loop.

``completion_admission`` decodes every admission row of the session to find a folded
batch's sibling identity, a synchronous SQLite read that grows with the conversation.
On the loop it stalled adapters and heartbeats; three missed liveness probes made the
shutdown watchdog exit the gateway (exit 75). These tests pin the off-loop contract.
"""
import asyncio
import threading

import pytest

import gateway.session_automation as automation
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session_authority import SessionAuthority, initialize_session_authority
from gateway.session_ingress_context import native_callback
from hermes_constants import get_hermes_home
from plugins.platforms.discord.adapter import DiscordAdapter
from tests.gateway.test_completion_admission import pending


@pytest.mark.asyncio
async def test_completion_admission_async_keeps_the_loop_serving(monkeypatch):
    """A slow ledger read must not stop other loop tasks from running."""

    release = threading.Event()

    def blocked_lookup(runner, event):
        # Only the loop can release this: run on the loop, the wait just times out.
        return {"admission_id": "admission-1"} if release.wait(timeout=5) else None

    monkeypatch.setattr(automation, "completion_admission", blocked_lookup)
    asyncio.get_running_loop().call_soon(release.set)
    row = await automation.completion_admission_async(object(), {"type": "async_delegation"})

    assert row == {"admission_id": "admission-1"}, "the loop must keep running while the ledger read is in flight"


@pytest.mark.asyncio
async def test_completion_admission_async_returns_the_sync_answer(monkeypatch):
    """The wrapper is transparent: same row, same None, same exceptions."""

    monkeypatch.setattr(automation, "completion_admission", lambda runner, event: None)
    assert await automation.completion_admission_async(object(), {}) is None

    def boom(runner, event):
        raise RuntimeError("ledger unavailable")

    monkeypatch.setattr(automation, "completion_admission", boom)
    with pytest.raises(RuntimeError, match="ledger unavailable"):
        await automation.completion_admission_async(object(), {})


@pytest.mark.asyncio
async def test_delivery_paths_never_read_the_admission_ledger_on_the_loop(monkeypatch):
    """The delegation-group and process-batch paths await the off-loop read, not the sync one."""
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    runner = GatewayRunner(GatewayConfig())
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False))
    runner.adapters = {Platform.DISCORD: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="off-loop")
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    human = MessageEvent(text="human", source=source, message_id="human")
    with native_callback(runner, human, get_hermes_home()):
        await authority.admit_native(human)
    key = runner.session_store._generate_session_key(source)
    parent = runner.session_store.peek_session_id(key)

    lookup, loop_thread, on_loop = automation.completion_admission, threading.current_thread(), []

    def recording_lookup(runner, event):
        on_loop.append(threading.current_thread() is loop_thread)
        return lookup(runner, event)

    monkeypatch.setattr(automation, "completion_admission", recording_lookup)

    delegations = [dict(pending(key, f"off-loop-{i}"), parent_session_id=parent) for i in range(2)]
    assert await runner._deliver_async_delegation_group(delegations) is True
    assert on_loop and not any(on_loop), "delegation group read the ledger on the loop"

    on_loop.clear()
    process = {"type": "completion", "session_id": "proc_off_loop", "started_at": 1.0, "exit_code": 0,
               "session_key": key, "parent_session_id": parent, "platform": "discord",
               "chat_type": "dm", "chat_id": "42", "user_id": "42"}
    assert await runner._enqueue_process_completion_notification("done", process) is True
    assert on_loop and not any(on_loop), "process batch read the ledger on the loop"
