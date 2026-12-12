"""Heartbeat persistence must not stall gateway event delivery (#163979)."""

import asyncio
import threading

import pytest

from hermes_cli.heartbeat import HeartbeatManager

pytest_plugins = ("tests.gateway.test_heartbeat_poller",)


@pytest.mark.asyncio
async def test_due_heartbeat_does_not_block_the_event_loop(poller, monkeypatch):
    runner, adapter, watch, _key, clock = poller
    entered = threading.Event()
    release = threading.Event()
    released_in_time = []
    original = HeartbeatManager.due_prompt

    def stalled_due(manager, now=None):
        entered.set()
        released_in_time.append(release.wait(timeout=3))
        return original(manager, now=now)

    async def handle(event):
        event._heartbeat_execution_started = True

    monkeypatch.setattr(HeartbeatManager, "due_prompt", stalled_due)
    adapter.set_message_handler(handle)
    clock.now += 60
    poll = asyncio.create_task(runner._heartbeat_poll_once(watch))
    try:
        assert await asyncio.to_thread(entered.wait, 4)
    finally:
        release.set()
    await asyncio.wait_for(poll, 4)
    await asyncio.gather(*adapter._background_tasks)
    assert released_in_time == [True]
    assert HeartbeatManager("heartbeat-session").state.fire_count == 1


@pytest.mark.asyncio
async def test_new_user_work_during_claim_keeps_the_tick_due(poller, monkeypatch):
    runner, adapter, watch, key, clock = poller
    entered, release = threading.Event(), threading.Event()
    original = HeartbeatManager.due_prompt

    def stalled_due(manager, now=None):
        entered.set()
        release.wait(timeout=3)
        return original(manager, now=now)

    async def handle(event):
        event._heartbeat_execution_started = True

    monkeypatch.setattr(HeartbeatManager, "due_prompt", stalled_due)
    adapter.set_message_handler(handle)
    clock.now += 60
    poll = asyncio.create_task(runner._heartbeat_poll_once(watch))
    assert await asyncio.to_thread(entered.wait, 4)
    adapter._active_sessions[key] = object()
    release.set()
    await asyncio.wait_for(poll, 4)
    assert HeartbeatManager("heartbeat-session").state.fire_count == 0
    adapter._active_sessions.pop(key)
    await asyncio.gather(*adapter._background_tasks)


@pytest.mark.asyncio
async def test_cancelled_claim_refunds_the_tick(poller, monkeypatch):
    runner, adapter, watch, _key, clock = poller
    entered, release = threading.Event(), threading.Event()
    original = HeartbeatManager.due_prompt

    def stalled_due(manager, now=None):
        entered.set()
        release.wait(timeout=3)
        return original(manager, now=now)

    async def handle(event):
        event._heartbeat_execution_started = True

    monkeypatch.setattr(HeartbeatManager, "due_prompt", stalled_due)
    adapter.set_message_handler(handle)
    clock.now += 60
    poll = asyncio.create_task(runner._heartbeat_poll_once(watch))
    assert await asyncio.to_thread(entered.wait, 4)
    poll.cancel()
    await asyncio.sleep(0)  # deliver the first cancellation while the worker is blocked
    poll.cancel()  # shutdown may cancel again while waiting for the claim
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await poll
    assert HeartbeatManager("heartbeat-session").state.fire_count == 0
    await asyncio.gather(*adapter._background_tasks)


@pytest.mark.asyncio
async def test_unstarted_turn_refund_does_not_block_the_event_loop(poller, monkeypatch):
    runner, adapter, watch, _key, clock = poller
    runner._background_tasks = set()
    entered, release = threading.Event(), threading.Event()
    released_in_time = []
    original = HeartbeatManager.abandon_fire

    def stalled_refund(manager):
        entered.set()
        released_in_time.append(release.wait(timeout=3))
        return original(manager)

    async def reject(_event):
        return None

    monkeypatch.setattr(HeartbeatManager, "abandon_fire", stalled_refund)
    adapter.set_message_handler(reject)
    clock.now += 60
    await runner._heartbeat_poll_once(watch)
    try:
        assert await asyncio.to_thread(entered.wait, 4)
    finally:
        release.set()
    await asyncio.gather(*adapter._background_tasks)
    await asyncio.gather(*runner._background_tasks)
    assert released_in_time == [True]
    assert HeartbeatManager("heartbeat-session").state.fire_count == 0


@pytest.mark.asyncio
async def test_replaced_watch_survives_stale_manager_load(poller, monkeypatch):
    runner, adapter, watch, key, _clock = poller
    source, session_id = watch[key]
    HeartbeatManager(session_id).clear()
    replacement = HeartbeatManager(session_id)
    entered, release = threading.Event(), threading.Event()
    original = HeartbeatManager.__init__

    def stalled_init(manager, *args, **kwargs):
        original(manager, *args, **kwargs)
        entered.set()
        release.wait(timeout=3)

    async def handle(_event):
        return None

    monkeypatch.setattr(HeartbeatManager, "__init__", stalled_init)
    adapter.set_message_handler(handle)
    poll = asyncio.create_task(runner._heartbeat_poll_once(watch))
    assert await asyncio.to_thread(entered.wait, 4)
    replacement.set("new heartbeat", 60)
    watch[key] = (source, session_id)  # same route/session, newly registered watch
    release.set()
    await asyncio.wait_for(poll, 4)
    assert key in watch


@pytest.mark.asyncio
async def test_cancel_during_refund_waits_until_tick_is_restored(poller, monkeypatch):
    runner, adapter, watch, key, clock = poller
    claiming, finish_claim = threading.Event(), threading.Event()
    refunding, finish_refund = threading.Event(), threading.Event()
    original_due, original_refund = HeartbeatManager.due_prompt, HeartbeatManager.abandon_fire

    def stalled_due(manager, now=None):
        claiming.set()
        finish_claim.wait(timeout=3)
        return original_due(manager, now=now)

    def stalled_refund(manager):
        refunding.set()
        finish_refund.wait(timeout=3)
        return original_refund(manager)

    async def handle(_event):
        return None

    monkeypatch.setattr(HeartbeatManager, "due_prompt", stalled_due)
    monkeypatch.setattr(HeartbeatManager, "abandon_fire", stalled_refund)
    adapter.set_message_handler(handle)
    clock.now += 60
    poll = asyncio.create_task(runner._heartbeat_poll_once(watch))
    assert await asyncio.to_thread(claiming.wait, 4)
    adapter._active_sessions[key] = object()
    finish_claim.set()
    assert await asyncio.to_thread(refunding.wait, 4)
    poll.cancel()
    await asyncio.sleep(0)
    try:
        assert not poll.done()
    finally:
        finish_refund.set()
    with pytest.raises(asyncio.CancelledError):
        await poll
    assert HeartbeatManager("heartbeat-session").state.fire_count == 0
    adapter._active_sessions.pop(key)


@pytest.mark.asyncio
async def test_local_authority_claim_does_not_block_the_event_loop(tmp_path, monkeypatch):
    from gateway.run_heartbeat_restore import restore_heartbeat_watches
    from tests.gateway.test_local_chat_delivery import _heartbeat_admissions, _overdue_heartbeat
    from tests.gateway.test_session_end_delegations import _local

    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    _overdue_heartbeat(ref.session_id)
    await restore_heartbeat_watches(runner)
    entered, release = threading.Event(), threading.Event()
    released_in_time = []
    original = HeartbeatManager.due_prompt

    def stalled_due(manager, now=None):
        entered.set()
        released_in_time.append(release.wait(timeout=3))
        return original(manager, now=now)

    monkeypatch.setattr(HeartbeatManager, "due_prompt", stalled_due)
    poll = asyncio.create_task(runner._heartbeat_poll_once(runner._heartbeat_watch))
    try:
        assert await asyncio.to_thread(entered.wait, 4)
    finally:
        release.set()
    await asyncio.wait_for(poll, 4)
    assert released_in_time == [True]
    assert len(_heartbeat_admissions(authority, ref)) == 1


@pytest.mark.asyncio
async def test_refund_when_executor_is_already_closing(poller):
    runner, adapter, watch, _key, clock = poller
    runner._executor_closing = True

    async def reject(_event):
        return None

    adapter.set_message_handler(reject)
    clock.now += 60
    await runner._heartbeat_poll_once(watch)
    await asyncio.gather(*adapter._background_tasks)
    await asyncio.sleep(0)
    assert HeartbeatManager("heartbeat-session").state.fire_count == 0
