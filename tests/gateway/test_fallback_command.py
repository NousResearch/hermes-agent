"""Messaging dispatch and real primary route writes for /fallback."""
import asyncio
import threading
from unittest.mock import AsyncMock, Mock

import pytest
import json

from gateway.platforms.event import MessageEvent
from gateway.session import SessionStore
from hermes_constants import get_hermes_home
from tests.gateway import test_compression_exhaustion_reset_policy as pause

routed = pause.routed

KEY = "manual_fallback_index"
ENTRY = dict(provider="custom", model="fixture", base_url="https://fixture.invalid/private-path",
             api_key="fixture-manual-key", api_mode="chat_completions", service_tier_override="normal")


@pytest.fixture
def manual(routed, monkeypatch):
    runner, source, entry = routed
    get_hermes_home().joinpath("config.yaml").write_text(json.dumps({"fallback_providers": [ENTRY]}))
    monkeypatch.setattr("gateway.run._hermes_home", get_hermes_home())
    monkeypatch.setattr(runner, "_hm_admit_event", pause._admission(source))
    monkeypatch.setattr(runner, "_handle_message_with_agent", AsyncMock(return_value="went to model"))
    return runner, source, entry


async def send(env, command):
    runner, source, _ = env
    return str(await runner._handle_message(MessageEvent(text=command, source=source)))


def reopen(store, key):
    other = SessionStore(store.sessions_dir, store.config)
    try:
        return other.lookup_by_session_key(key)
    finally:
        other.close_all_db_handles()


@pytest.mark.asyncio
async def test_dispatch_and_cold_reopen(manual):
    runner, source, entry = manual
    store, key = runner.session_store, entry.session_key
    store.set_model_override(key, {"provider": "openai", "model": "pin"})
    store.set_session_metadata(key, "compression_paused", True)
    stamp = entry.updated_at
    assert "Manual fallback: ON" in await send(manual, "/fallback ON")
    row = reopen(store, key)
    assert row.metadata == {"compression_paused": True, KEY: 0}
    assert row.updated_at == stamp and row.model_override["model"] == "pin"
    model, route = runner._resolve_session_agent_runtime(source=source)
    assert model == "fixture" and route[KEY] == 0 and route["fallback_model"] == []
    get_hermes_home().joinpath("config.yaml").write_text("bad: [")
    with pytest.raises(RuntimeError, match="/fallback off"):
        runner._resolve_session_agent_runtime(source=source)
    assert "Manual fallback: OFF" in await send(manual, "/fallback off")
    assert reopen(store, key).metadata == {"compression_paused": True}


@pytest.mark.asyncio
async def test_read_only_and_grammar(manual, monkeypatch):
    runner, _, entry = manual
    evict = Mock()
    monkeypatch.setattr(runner, "_evict_cached_agent", evict)
    for arg in ("", "status", "1", "on extra", "--global", "custom"):
        reply = await send(manual, "/fallback " + arg)
        assert ("Automatic" if arg in ("", "status") else "Usage") in reply
        assert KEY not in entry.metadata and "fixture-manual-key" not in reply
    evict.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["on", "off"])
async def test_failed_primary(manual, monkeypatch, action):
    runner, _, entry = manual
    if action == "off":
        assert "ON" in await send(manual, "/fallback on")
    store = runner.session_store
    old = dict(entry.metadata)
    monkeypatch.setattr(type(store._routing_persistence.routing), "replace_routing_entries",
                        Mock(side_effect=OSError("secret-sentinel")))
    evict = Mock()
    monkeypatch.setattr(runner, "_evict_cached_agent", evict)
    reply = await send(manual, "/fallback " + action)
    assert "could not" in reply.lower() and "secret-sentinel" not in reply
    assert entry.metadata == old == reopen(store, entry.session_key).metadata
    evict.assert_not_called()


@pytest.mark.parametrize("bad", [None, False, -1, 1, "0", 0.0])
def test_corrupt_marker_never_selects_normal_route(manual, bad):
    runner, source, entry = manual
    entry.metadata[KEY] = bad
    with pytest.raises(RuntimeError, match="/fallback off"):
        runner._resolve_session_agent_runtime(source=source)


@pytest.mark.asyncio
@pytest.mark.parametrize("writing", [True, False])
async def test_repeated_cancel_settles_and_rejects_competing_turn(manual, monkeypatch, writing):
    from gateway import run_manual_fallback as mf
    runner, source, entry = manual
    owner, name = (runner.session_store, "set_manual_fallback") if writing else (mf, "_manual_fallback_runtime")
    original = getattr(owner, name)
    entered, release = threading.Event(), threading.Event()

    def park(*a, **kw):
        entered.set()
        assert release.wait(10)
        return original(*a, **kw)

    monkeypatch.setattr(owner, name, park)
    task = asyncio.create_task(send(manual, "/fallback on"))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done()
        from dataclasses import replace
        alias = replace(source, thread_id="alias")
        monkeypatch.setattr(runner, "_normalize_source_for_session_key", lambda s: source if s == alias else s)
        monkeypatch.setattr(runner, "_hm_admit_event", pause._admission(alias))
        assert "retry" in (await send((runner, alias, entry), "turn")).lower()
        assert runner._claim_active_session_slot(entry.session_key, source)[1]
        runner._handle_message_with_agent.assert_not_awaited()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (KEY in reopen(runner.session_store, entry.session_key).metadata) is writing
    assert "Manual fallback" in await send(manual, "/fallback")
