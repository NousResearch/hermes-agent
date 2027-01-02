"""Interrupted compression-exhaustion resets recover queued messaging admissions on restart.

Regression for #171418: when the process stops between ``session_store.reset_session`` (route
switch in ``sessions.json``) and ``admissions.rehome_queued`` (SQLite), startup recovery must
reconcile the interrupted handoff before opening the route to new input or draining any FIFO,
preserving admission IDs, FIFO order, retry deduplication, and durable queue holds.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.run_runtime import recover_profile_native_sessions
from gateway.session_authority import SessionAuthority, admission_row, initialize_session_authority
from gateway.session_contract import SessionRef
from gateway.session_ingress_context import native_callback
from gateway.session_results import execution_result
from gateway.session_runtime_workers import mutation_tasks
from hermes_constants import get_hermes_home
from persistence_assembly import close_stores_under
from plugins.platforms.telegram.adapter import TelegramAdapter


class _SimulatedCrash(RuntimeError):
    """Sentinel raised at an injected crash boundary during an exhaustion reset."""


async def _boot_telegram_gateway(monkeypatch, *, instance_id: str):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "42")
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig())
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False))

    async def send(chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="fixture-reply")

    monkeypatch.setattr(adapter, "send", send)
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id=instance_id)
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    return SimpleNamespace(runner=runner, adapter=adapter, authority=authority, source=source)


async def _shutdown_gateway(gw):
    await asyncio.gather(*mutation_tasks(gw.authority), return_exceptions=True)
    close_stores_under(gw.authority.persistence.scope.profile_dir)


async def _admit(gw, text: str, *, message_id: str | None = None):
    event = MessageEvent(text=text, source=gw.source, message_id=message_id or f"tg-{text}")
    with native_callback(gw.runner, event, get_hermes_home()):
        return event, await gw.authority.admit_native(event)


async def _run_exhausted_turn_until_crash(gw, old_ref: SessionRef):
    """Claim A (leaving it ``started`` in SQLite, as a real SIGKILL/os._exit mid-turn does) and run
    the exhaustion reset until the injected crash fires."""
    claimed = gw.authority.persistence.admissions.claim(epoch=gw.authority.epoch, session_id=old_ref.session_id)
    assert claimed is not None and claimed is not False
    key = gw.runner.session_store._generate_session_key(gw.source)
    entry = gw.runner.session_store.lookup_by_session_key(key)
    result = {"failed": True, "compression_exhausted": True, "messages": []}
    with pytest.raises(_SimulatedCrash):
        await gw.runner._hmwa_compression_exhaustion_reset(
            result, "context exhausted", entry, key, gw.source,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("crash_at", ["before_create", "before_rehome", "after_rehome"])
async def test_interrupted_exhaustion_reset_recovers_queued_telegram_messages(monkeypatch, crash_at):
    gw1 = await _boot_telegram_gateway(monkeypatch, instance_id="proc-1")
    try:
        _, rec_a = await _admit(gw1, "A")
        _, rec_b = await _admit(gw1, "B")
        _, rec_c = await _admit(gw1, "C")
        old_ref = rec_a.ref
        db1 = gw1.authority.persistence

        if crash_at == "before_create":
            def crash_create(*_a, **_kw):
                raise _SimulatedCrash("crash before new session row")
            monkeypatch.setattr(db1.sessions, "create", crash_create)
        elif crash_at == "before_rehome":
            def crash_rehome(**_kw):
                raise _SimulatedCrash("crash before rehome_queued")
            monkeypatch.setattr(db1.admissions, "rehome_queued", crash_rehome)
        else:
            real_rehome = db1.admissions.rehome_queued
            def crash_after_rehome(**kw):
                real_rehome(**kw)
                raise _SimulatedCrash("crash right after rehome_queued commit")
            monkeypatch.setattr(db1.admissions, "rehome_queued", crash_after_rehome)

        await _run_exhausted_turn_until_crash(gw1, old_ref)
    finally:
        await _shutdown_gateway(gw1)

    gw2 = await _boot_telegram_gateway(monkeypatch, instance_id="proc-2")
    try:
        outcome = await recover_profile_native_sessions(gw2.runner, gw2.authority)
        key = gw2.runner.session_store._generate_session_key(gw2.source)
        new_entry = gw2.runner.session_store.lookup_by_session_key(key)
        assert new_entry is not None and new_entry.session_id != old_ref.session_id
        new_sid = new_entry.session_id
        assert outcome.get(new_sid) == "ready"
        assert old_ref.session_id not in outcome

        _, rec_d = await _admit(gw2, "D")
        _, retry_b = await _admit(gw2, "B", message_id="tg-B")
        assert retry_b.admission_id == rec_b.admission_id

        executed = []

        async def post_restart_turn(event, source, session_key, run_generation):
            entry = gw2.runner.session_store.lookup_by_session_key(session_key)
            executed.append((event.text, entry.session_id))
            execution_result.get()["result"] = {"final_response": "ok", "messages": []}
            return "ok"

        monkeypatch.setattr(gw2.runner, "_handle_message_with_agent", post_restart_turn)
        if old_ref.session_id in gw2.authority.sessions:
            await gw2.authority._drain(SessionRef(gw2.authority.profile_id, old_ref.session_id))
        await gw2.authority._drain(SessionRef(gw2.authority.profile_id, new_sid))

        assert executed == [("B", new_sid), ("C", new_sid), ("D", new_sid)]
        db2 = gw2.authority.persistence
        old_rows = [admission_row(r) for r in db2.admissions.list(session_id=old_ref.session_id, pending_only=False)]
        assert [(r["request_id"], r["status"]) for r in old_rows] == [("tg-A", "terminal")]
        new_rows = [admission_row(r) for r in db2.admissions.list(session_id=new_sid, pending_only=False)]
        assert [(r["admission_id"], r["request_id"], r["status"], r["outcome"]) for r in new_rows] == [
            (rec_b.admission_id, "tg-B", "terminal", "completed"),
            (rec_c.admission_id, "tg-C", "terminal", "completed"),
            (rec_d.admission_id, "tg-D", "terminal", "completed"),
        ]
    finally:
        await _shutdown_gateway(gw2)


@pytest.mark.asyncio
async def test_held_queue_survives_interrupted_reset_and_interrupted_recovery(monkeypatch):
    gw1 = await _boot_telegram_gateway(monkeypatch, instance_id="proc-1")
    try:
        _, rec_a = await _admit(gw1, "A")
        _, rec_b = await _admit(gw1, "B")
        _, rec_c = await _admit(gw1, "C")
        old_ref = rec_a.ref
        gw1.authority.persistence.admissions.hold_queue(
            epoch=gw1.authority.epoch, session_id=old_ref.session_id, request_ids=("tg-B", "tg-C"),
        )
        monkeypatch.setattr(
            gw1.authority.persistence.admissions, "rehome_queued",
            lambda **_kw: (_ for _ in ()).throw(_SimulatedCrash("crash before rehome")),
        )
        await _run_exhausted_turn_until_crash(gw1, old_ref)
    finally:
        await _shutdown_gateway(gw1)

    # Second boot crashes right after rehome_queued commits during boot recovery, before clearing the marker.
    from persistence.sqlite.authority.admissions import SQLiteAdmissionRepository
    real_rehome = SQLiteAdmissionRepository.rehome_queued
    tripped = []

    def crash_recovery_after_rehome(self, **kw):
        moved = real_rehome(self, **kw)
        if moved and not tripped:
            tripped.append(True)
            raise _SimulatedCrash("crash during recovery after rehome commit")
        return moved

    monkeypatch.setattr(SQLiteAdmissionRepository, "rehome_queued", crash_recovery_after_rehome)
    with pytest.raises(_SimulatedCrash, match="crash during recovery"):
        await _boot_telegram_gateway(monkeypatch, instance_id="proc-2")
    monkeypatch.setattr(SQLiteAdmissionRepository, "rehome_queued", real_rehome)

    gw3 = await _boot_telegram_gateway(monkeypatch, instance_id="proc-3")
    try:
        await recover_profile_native_sessions(gw3.runner, gw3.authority)
        key = gw3.runner.session_store._generate_session_key(gw3.source)
        new_sid = gw3.runner.session_store.lookup_by_session_key(key).session_id
        _, retry_b = await _admit(gw3, "B", message_id="tg-B")
        assert retry_b.admission_id == rec_b.admission_id

        executed = []

        async def turn(event, source, session_key, run_generation):
            executed.append(event.text)
            execution_result.get()["result"] = {"final_response": "ok", "messages": []}
            return "ok"

        monkeypatch.setattr(gw3.runner, "_handle_message_with_agent", turn)
        new_ref = SessionRef(gw3.authority.profile_id, new_sid)
        await gw3.authority._drain(new_ref)
        assert executed == []  # queue hold preserved across both crashes

        from gateway.session_controls import AuthorityConnection
        conn = AuthorityConnection(gw3.authority, SimpleNamespace(write=lambda _frame: None), {"user_id": "42"})
        resumed = await conn.dispatch({"id": 1, "method": "prompt.resume_queue", "params": {"session_id": new_sid}})
        assert "result" in resumed, resumed
        await gw3.authority._drain(new_ref)
        assert executed == ["B", "C"]
        new_rows = gw3.authority.persistence.admissions.list(session_id=new_sid, pending_only=False)
        assert [r.admission_id for r in new_rows] == [rec_b.admission_id, rec_c.admission_id]
    finally:
        await _shutdown_gateway(gw3)


@pytest.mark.asyncio
async def test_crash_before_route_switch_keeps_queue_on_old_session(monkeypatch):
    gw1 = await _boot_telegram_gateway(monkeypatch, instance_id="proc-1")
    try:
        _, rec_a = await _admit(gw1, "A")
        _, rec_b = await _admit(gw1, "B")
        _, rec_c = await _admit(gw1, "C")
        old_ref = rec_a.ref
        monkeypatch.setattr(
            gw1.runner.session_store, "reset_session",
            lambda *_a, **_kw: (_ for _ in ()).throw(_SimulatedCrash("crash before reset_session")),
        )
        await _run_exhausted_turn_until_crash(gw1, old_ref)
    finally:
        await _shutdown_gateway(gw1)

    gw2 = await _boot_telegram_gateway(monkeypatch, instance_id="proc-2")
    try:
        outcome = await recover_profile_native_sessions(gw2.runner, gw2.authority)
        assert outcome.get(old_ref.session_id) == "ready"
        executed = []

        async def turn(event, source, session_key, run_generation):
            executed.append(event.text)
            execution_result.get()["result"] = {"final_response": "ok", "messages": []}
            return "ok"

        monkeypatch.setattr(gw2.runner, "_handle_message_with_agent", turn)
        await gw2.authority._drain(SessionRef(gw2.authority.profile_id, old_ref.session_id))
        assert executed == ["B", "C"]
        rows = gw2.authority.persistence.admissions.list(session_id=old_ref.session_id, pending_only=False)
        assert [r.admission_id for r in rows[1:]] == [rec_b.admission_id, rec_c.admission_id]
    finally:
        await _shutdown_gateway(gw2)
