"""Synthetic completion turns must not adopt other platforms' inbound-message UI."""

import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager
from unittest.mock import AsyncMock

import pytest

from gateway.session_ingress import deliver_settled, execute_admission
from gateway.session_authority import admission_row
from tests.waiting import async_wait_until


@asynccontextmanager
async def _recovered_owner(adapter, authority, ref, recovered_adapter):
    """Reopen the committed database with a fresh runner, adapter, authority and runtime epoch."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from persistence_assembly import open_persistence

    await adapter.cancel_background_tasks()
    runner = GatewayRunner(GatewayConfig())
    runner.adapters = {recovered_adapter.platform: recovered_adapter}
    db = open_persistence(authority.persistence.scope)
    recovered = await initialize_session_authority(
        runner, profile_id=authority.profile_id, instance_id="recovered-owner", persistence=db)
    runner._wire_adapter_handlers(recovered_adapter)
    source = recovered_adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    try:
        assert recovered.epoch != authority.epoch and recovered.persistence is not authority.persistence
        assert await recovered.recover_native_sessions([(ref.session_id, source, recovered_adapter)]) == {
            ref.session_id: "ready"}
        yield runner, recovered_adapter, recovered, source
    finally:
        await recovered_adapter.cancel_background_tasks()
        db.close()
        runner.close_all_session_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True], ids=["live", "recovered"])
@pytest.mark.parametrize("platform, opt_in", [("telegram", True), ("discord", False)])
async def test_automation_typing_requires_adapter_opt_in(monkeypatch, restart, platform, opt_in):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session_authority import SessionAuthority, initialize_session_authority
    from tests.gateway.test_automation_compression_media import _admit_human
    from tests.gateway.test_completion_admission import pending
    from tests.gateway.test_session_background_activity import Adapter

    class TypingAdapter(Adapter):
        supports_automation_typing = True

    # Both implement send_typing. Only the non-Discord adapter opts in.
    adapter_type = TypingAdapter if opt_in else Adapter
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    monkeypatch.setenv(f"{platform.upper()}_ALLOWED_USERS", "42")
    runner = GatewayRunner(GatewayConfig())
    adapter = adapter_type(PlatformConfig(enabled=True, typing_indicator=True), Platform(platform))
    runner.adapters = {adapter.platform: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="typing")
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    async with AsyncExitStack() as stack:
        stack.callback(authority.persistence.close)
        stack.push_async_callback(adapter.cancel_background_tasks)
        receipt = await _admit_human(runner, authority, MessageEvent(text="human", source=source, message_id="human"))
        ref = receipt.ref
        admissions = authority.persistence.admissions
        human = admissions.claim(epoch=authority.epoch, session_id=ref.session_id)
        admissions.settle(epoch=authority.epoch, admission_id=human.admission_id,
                          generation=human.generation, outcome="completed")
        completion = dict(pending(adapter._source_session_key(source), "typing"), parent_session_id=ref.session_id)
        assert await runner._deliver_async_delegation_group([completion]) is True
        if restart:
            runner, adapter, authority, source = await stack.enter_async_context(
                _recovered_owner(adapter, authority, ref, adapter_type(adapter.config, adapter.platform)))
        admissions = authority.persistence.admissions
        row = admission_row(admissions.claim(epoch=authority.epoch, session_id=ref.session_id))
        # The recovery fallback must not mask a missing registration at live admission.
        assert (row["admission_id"] in getattr(authority, "producer_turns", {})) is (opt_in and not restart)
        send_typing = AsyncMock()
        monkeypatch.setattr(adapter, "send_typing", send_typing)

        async def handler(event):
            assert event.internal
            assert (row["admission_id"] in authority.producer_turns) is opt_in
            if opt_in:
                await async_wait_until(lambda: send_typing.await_count, timeout=5, what="automation typing")

        monkeypatch.setattr(runner, "_handle_message", handler)
        await execute_admission(authority, ref, row)
        admissions.settle(epoch=authority.epoch, admission_id=row["admission_id"],
                          generation=row["generation"], outcome="completed")
        await deliver_settled(authority, row["admission_id"])
        assert bool(send_typing.await_count) is opt_in
        assert not authority.producer_turns


@pytest.mark.asyncio
async def test_restored_automation_never_reacts_to_its_producer_identity(tmp_path, monkeypatch):
    from gateway.run_turn_followup_ack import _followup_processing_hooks_apply
    from gateway.session_contract import SessionRef
    from tests.gateway.relay.test_relay_native_turn_lifecycle import (
        EYES, OK, _actions, _gateway, _reacts, _settled, _stub_model,
    )
    from tests.gateway.test_completion_admission import pending

    async with _gateway(tmp_path, "automation-reactions") as (runner, authority, send, outgoing, adapter):
        _stub_model(runner, monkeypatch)
        await send("1700000000.000100", "D1", "hello")
        await async_wait_until(_settled(outgoing, "1700000000.000100", (OK, False)), timeout=20,
                               what="genuine relay input finished")
        assert _reacts(outgoing, "1700000000.000100") == [(EYES, False), (EYES, True), (OK, False)]
        sid, live = next(iter(authority.sessions.items()))
        ref = SessionRef(authority.profile_id, sid)
        monkeypatch.setattr(authority, "_schedule", lambda ref: None)
        completion = dict(pending(live.route, "synthetic"), parent_session_id=sid)
        assert await runner._deliver_async_delegation_group([completion]) is True
        admissions = authority.persistence.admissions
        row = admission_row(admissions.claim(epoch=authority.epoch, session_id=sid))
        before = len(_actions(outgoing))
        seen = []

        async def handler(event):
            seen.append(event)
            assert event.internal and json.loads(event.message_id)[0] == "async_delegation"
            assert not _followup_processing_hooks_apply(adapter, event)
            return "completed"

        monkeypatch.setattr(runner, "_handle_message", handler)
        await execute_admission(authority, ref, row)
        admissions.settle(epoch=authority.epoch, admission_id=row["admission_id"],
                          generation=row["generation"], outcome="completed")
        await deliver_settled(authority, row["admission_id"])
        assert len(seen) == 1
        assert not [a for a in _actions(outgoing)[before:] if a.get("op") in {"react", "typing"}]
        assert not authority.producer_turns


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["failed", "cancelled", "no_reply", "reply"])
async def test_google_chat_automation_does_not_create_inbound_typing_cards(tmp_path, monkeypatch, ending):
    from gateway.config import GatewayConfig, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from plugins.platforms.google_chat.adapter import GoogleChatAdapter
    from tests.gateway.test_automation_compression_media import _admit_human
    from tests.gateway.test_completion_admission import pending

    monkeypatch.setenv("GOOGLE_CHAT_ALLOWED_USERS", "42")
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter = GoogleChatAdapter(PlatformConfig(enabled=True))
    runner.adapters = {adapter.platform: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="google-automation")
    runner._wire_adapter_handlers(adapter)
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)
    source = adapter.build_source(chat_id="spaces/S", chat_type="dm", user_id="42")
    typing_finished, entered = asyncio.Event(), asyncio.Event()
    refreshes = []
    start_typing, send_typing = adapter._start_typing_refresh, adapter.send_typing

    def start(*args):
        task = start_typing(*args)
        if task is not None:
            refreshes.append(task)
        return task

    async def typing(*args, **kwargs):
        await send_typing(*args, **kwargs)
        typing_finished.set()

    monkeypatch.setattr(adapter, "_start_typing_refresh", start)
    monkeypatch.setattr(adapter, "send_typing", typing)
    create = AsyncMock(return_value=SendResult(success=True, message_id="spaces/S/messages/new"))
    patch = AsyncMock(return_value=SendResult(success=True, message_id="spaces/S/messages/new"))
    monkeypatch.setattr(adapter, "_create_message", create)
    monkeypatch.setattr(adapter, "_patch_message", patch)
    task = None
    try:
        receipt = await _admit_human(runner, authority, MessageEvent(text="human", source=source, message_id="human"))
        ref = receipt.ref
        admissions = authority.persistence.admissions
        row = admission_row(admissions.claim(epoch=authority.epoch, session_id=ref.session_id))
        admissions.settle(epoch=authority.epoch, admission_id=row["admission_id"],
                          generation=row["generation"], outcome="completed")
        key = adapter._source_session_key(source)
        completion = dict(pending(key, "google-completion"), parent_session_id=ref.session_id)
        assert await runner._deliver_async_delegation_group([completion]) is True
        row = admission_row(admissions.claim(epoch=authority.epoch, session_id=ref.session_id))

        async def handler(event):
            assert event.internal
            # If the lifecycle started a refresh, let the real card create complete before
            # ending the model turn. No timing race can hide a newly stranded thinking card.
            if refreshes:
                await asyncio.wait_for(typing_finished.wait(), 5)
            entered.set()
            if ending == "failed":
                raise RuntimeError("model failed")
            if ending == "cancelled":
                await asyncio.Event().wait()
            return "completed" if ending == "reply" else None

        monkeypatch.setattr(runner, "_handle_message", handler)
        task = asyncio.create_task(execute_admission(authority, ref, row))
        await asyncio.wait_for(entered.wait(), 5)
        if ending == "cancelled":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif ending == "failed":
            with pytest.raises(RuntimeError, match="model failed"):
                await task
        else:
            await task
        admissions.settle(epoch=authority.epoch, admission_id=row["admission_id"],
                          generation=row["generation"], outcome="completed")
        await deliver_settled(authority, row["admission_id"])
        assert not adapter._typing_messages, "synthetic completion stranded a thinking card"
        assert not refreshes, "automation must preserve Google Chat's preexisting no-typing behavior"
        assert create.await_count == (1 if ending == "reply" else 0)
        patch.assert_not_awaited()
        assert not authority.producer_turns
    finally:
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await adapter.cancel_background_tasks()
        authority.persistence.close()
