"""Regression tests for turn-end steer sealing across gateway, API server, and session controls."""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from agent.interrupt_control import InterruptControlMixin
from gateway import session_finite
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore, build_session_key
from gateway.session_authority import initialize_session_authority
from gateway.session_busy_controls import correct
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.gateway.test_api_unknown_resolution import _AUTH_HEADERS, _adapter, _runs_client
from tests.gateway.test_prompt_queued_controls import _call, _connection, _ledger, interactive
from tests.gateway.test_session_authority_cancel_settlement import (
    ACTOR,
    REF,
    _authority,
    _submit,
    _wire_turn_agent,
)
from tests.gateway.test_steer_command import _make_event, _make_runner, _make_source, _session_entry


class _SealableAgent(InterruptControlMixin):
    def __init__(self, children=()):
        self._pending_steer = None
        self._pending_steer_lock = threading.Lock()
        self._interrupt_requested = False
        self._active_children = list(children)
        self._active_children_lock = threading.Lock()

    def interrupt(self, *args, **kwargs) -> bool:
        self._interrupt_requested = True
        return True

    def clear_interrupt(self, *args, **kwargs) -> bool:
        self._interrupt_requested = False
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["busy_steer_mode", "priority", "explicit_command"])
async def test_gateway_sealed_agent_falls_back_to_queue_without_fanout(route, tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    child = _SealableAgent()
    parent = _SealableAgent(children=[child])
    parent._drain_leftover_steer()

    if route == "explicit_command":
        runner, adapter = _make_runner(_session_entry())
        sk = build_session_key(_make_source())
        runner._running_agents[sk] = parent
        reply = await runner._handle_message(_make_event("/steer second message"))
        assert reply is not None
        assert "queued" in reply.lower()
        assert sk in adapter._pending_messages
        assert adapter._pending_messages[sk].text == "second message"
    elif route == "priority":
        runner, adapter = _make_runner(_session_entry())
        sk = build_session_key(_make_source())
        runner._session_state(sk).turn.agent = parent
        runner._hm_busy_steer(_make_event("second message"), parent, sk)
        assert sk in adapter._pending_messages
        assert adapter._pending_messages[sk].text == "second message"
    else:
        runner = GatewayRunner(config=GatewayConfig())
        runner._session_state("key").turn.agent = parent
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="c", user_id="u", chat_type="dm")
        event = MessageEvent(text="second message", message_type=MessageType.TEXT, source=source, message_id="m")
        outcome = await runner._resolve_busy_steer_or_redirect(event, "key", "steer", parent)
        assert outcome.steered is False

    assert parent._pending_steer is None
    assert child._pending_steer is None


@pytest.mark.asyncio
async def test_api_run_steer_after_turn_seal_returns_409_for_owned_and_unowned_runs(tmp_path, monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer

    from tests.gateway.test_api_server_runs import _claim_run, _create_runs_app, _make_adapter

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    db = storage_handle(tmp_path)
    agent = _SealableAgent()
    sealed, release = asyncio.Event(), threading.Event()
    runner = SimpleNamespace(session_store=store, _draining=False, persistence=db)

    async def answer(event):
        from gateway.session_results import execution_result

        authority = runner.session_authority
        sid = next(iter(authority.sessions))
        generation = authority._handle(SimpleNamespace(profile_id=authority.profile_id, session_id=sid)).execution_generation
        await asyncio.to_thread(authority.adopt_agent, sid, generation, agent)
        agent._drain_leftover_steer()
        sealed.set()
        await asyncio.to_thread(release.wait, 5)
        slot = execution_result.get()
        assert slot is not None
        slot["result"] = {"final_response": "ok", "messages": []}
        return "ok"

    runner._handle_message = answer
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="api-seal")
    adapter = _adapter(runner, db)
    runner._adapter_for_source = lambda source: adapter
    client = _runs_client(adapter)
    await client.start_server()
    try:
        started = await client.post(
            "/v1/runs",
            json={"input": "first", "session_id": "api-seal-session"},
            headers=_AUTH_HEADERS | {"Idempotency-Key": "seal-run"},
        )
        assert started.status == 202, await started.text()
        run_id = (await started.json())["run_id"]
        await asyncio.wait_for(sealed.wait(), 5)

        response = await client.post(
            f"/v1/runs/{run_id}/steer",
            json={"input": "late steer"},
            headers=_AUTH_HEADERS,
        )
        assert response.status == 409, await response.text()
        payload = await response.json()
        assert payload["error"]["code"] == "steer_not_accepted"
        assert agent._pending_steer is None

        release.set()
        await asyncio.wait_for(authority.sessions["api-seal-session"].task, 5)
    finally:
        release.set()
        for task in list(getattr(adapter, "_active_run_tasks", {}).values()):
            task.cancel()
        await client.close()
        adapter._response_store.close()
        getattr(adapter, "_run_idempotency_store", SimpleNamespace(close=lambda: None)).close()
        db.close()
        store.close_all_db_handles()

    unowned_adapter = _make_adapter()
    unowned = _SealableAgent()
    unowned._drain_leftover_steer()
    unowned_adapter._set_run_status("run_unowned_sealed", "running")
    unowned_adapter._active_run_agents["run_unowned_sealed"] = unowned
    _claim_run(unowned_adapter, "run_unowned_sealed")
    try:
        async with TestClient(TestServer(_create_runs_app(unowned_adapter))) as unowned_client:
            unowned_resp = await unowned_client.post(
                "/v1/runs/run_unowned_sealed/steer",
                json={"input": "late unowned steer"},
            )
            assert unowned_resp.status == 409, await unowned_resp.text()
            assert (await unowned_resp.json())["error"]["code"] == "steer_not_accepted"
            assert unowned._pending_steer is None
    finally:
        unowned_adapter._response_store.close()
        getattr(unowned_adapter, "_run_idempotency_store", SimpleNamespace(close=lambda: None)).close()


@pytest.mark.asyncio
async def test_adopt_agent_reopens_reused_sealed_agent_before_replaying_latched_steers(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    reused = _SealableAgent()
    reused._drain_leftover_steer()
    claimed, steered = asyncio.Event(), asyncio.Event()
    seen = {}

    async def execute(authority, ref, row):
        claimed.set()
        await asyncio.wait_for(steered.wait(), 5)
        await asyncio.to_thread(_wire_turn_agent, authority, row["generation"], reused)
        seen["drained"] = reused._drain_pending_steer()
        return "done"

    monkeypatch.setattr(session_finite, "execute_finite_admission", execute)
    connection = SimpleNamespace(authority=authority, actor=ACTOR)
    with db:
        await _submit(authority, "turn-2")
        await asyncio.wait_for(claimed.wait(), 5)
        generation = authority._handle(REF).execution_generation
        reply = await correct(
            connection,
            REF,
            {"session_id": "s", "text": "arrived before adopt", "execution_generation": generation},
            verb="steer",
        )
        assert reply["status"] == "queued"
        steered.set()
        await asyncio.wait_for(authority.sessions["s"].task, 5)
    assert seen["drained"] == "arrived before adopt"


@pytest.mark.asyncio
async def test_session_steer_on_sealed_agent_marks_delivered_false(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    agent = _SealableAgent()
    claimed, release = asyncio.Event(), asyncio.Event()

    async def execute(authority, ref, row):
        await asyncio.to_thread(_wire_turn_agent, authority, row["generation"], agent)
        agent._drain_leftover_steer()
        claimed.set()
        await asyncio.wait_for(release.wait(), 5)
        return "done"

    monkeypatch.setattr(session_finite, "execute_finite_admission", execute)
    connection = SimpleNamespace(authority=authority, actor=ACTOR)
    with db:
        await _submit(authority, "finishing")
        await asyncio.wait_for(claimed.wait(), 5)
        generation = authority._handle(REF).execution_generation
        reply = await correct(
            connection,
            REF,
            {"session_id": "s", "text": "re-admit me", "execution_generation": generation},
            verb="steer",
        )
        assert reply == {
            "status": "rejected",
            "text": "re-admit me",
            "delivered": False,
            "execution_generation": generation,
            "authority_epoch": authority.epoch,
        }
        assert agent._pending_steer is None
        release.set()
        await asyncio.wait_for(authority.sessions["s"].task, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("seals_during_call", [True, False])
async def test_session_steer_post_call_refusal_sets_delivered_false_only_when_sealed(
    seals_during_call, tmp_path, monkeypatch
):
    db, authority = _authority(tmp_path, monkeypatch)

    class _RacingAgent(_SealableAgent):
        def steer(self, text: str, *, ticket=None) -> bool:
            if seals_during_call:
                self._seal_steer()
            return False

    agent = _RacingAgent()
    claimed, release = asyncio.Event(), asyncio.Event()

    async def execute(authority, ref, row):
        await asyncio.to_thread(_wire_turn_agent, authority, row["generation"], agent)
        claimed.set()
        await asyncio.wait_for(release.wait(), 5)
        return "done"

    monkeypatch.setattr(session_finite, "execute_finite_admission", execute)
    connection = SimpleNamespace(authority=authority, actor=ACTOR)
    with db:
        await _submit(authority, "running")
        await asyncio.wait_for(claimed.wait(), 5)
        generation = authority._handle(REF).execution_generation
        reply = await correct(
            connection,
            REF,
            {"session_id": "s", "text": "race", "execution_generation": generation},
            verb="steer",
        )
        assert reply["status"] == "rejected"
        if seals_during_call:
            assert reply.get("delivered") is False
        else:
            assert "delivered" not in reply
        release.set()
        await asyncio.wait_for(authority.sessions["s"].task, 5)


@pytest.mark.asyncio
async def test_queued_steer_transfer_refuses_sealed_agent_and_runs_as_next_turn(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    agent = _SealableAgent()
    sealed, release, ran = asyncio.Event(), asyncio.Event(), []

    async def execute(authority, ref, row):
        ran.append(row["payload"]["text"])
        authority.adopt_agent(ref.session_id, row["generation"], agent)
        if len(ran) == 1:
            agent._drain_leftover_steer()
            sealed.set()
            await asyncio.wait_for(release.wait(), 5)
        return "done"

    monkeypatch.setattr(session_finite, "execute_finite_admission", execute)
    with db:
        await _submit(authority, "running")
        await asyncio.wait_for(sealed.wait(), 5)
        queued = await _submit(authority, "follow-up")
        reply = await _call(_connection(authority), "prompt.steer_queued", admission_id=queued.admission_id)
        assert reply.get("error", {}).get("data", {}).get("reason") == "steer_unavailable", reply
        assert agent._pending_steer is None
        release.set()
        await asyncio.wait_for(authority.sessions["s"].task, 5)

    assert ran == ["running", "follow-up"]
    assert _ledger(authority.persistence) == [
        ("running", "terminal", "completed"),
        ("follow-up", "terminal", "completed"),
    ]
