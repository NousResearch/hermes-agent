"""Exercise LOCAL delegation delivery through durable admission, without running a turn."""
import time

import pytest

from agent.subagents import background
from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_contract import SessionActor
from gateway.session_local import LocalSessionAdapter, SessionSource, create_local_session


@pytest.mark.asyncio
@pytest.mark.parametrize("case,count,expected", [
    ("live", 1, "delivered"),
    ("copy", 1, "delivered"),
    ("copy", 3, "delivered"),
    ("user", 2, "pending"),
    ("profile", 2, "pending"),
    ("route", 2, "pending"),
    ("unregistered", 2, "pending"),
    ("parent", 1, "dropped"),
])
async def test_local_delegation_origin(monkeypatch, case, count, expected):
    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="test")
    monkeypatch.setattr(authority, "_schedule", lambda *args, **kwargs: None)
    actor = SessionActor("uid:test", "default", frozenset({"session:create", "session:read",
                         "session:submit", "session:control"}), "local")
    sid = create_local_session(authority, actor, {"source": "cli", "request_id": "test"}).session_id
    live = authority.sessions[sid]
    key = live.route
    entry = runner.session_store.lookup_by_session_key(key)
    assert entry is not None
    if case != "live":
        entry.origin = SessionSource.from_dict(live.source.to_dict())
        assert entry.origin is not live.source
    assert entry.origin is not None
    match case:
        case "user":
            entry.origin.user_id = "other"
        case "profile":
            entry.origin.profile = "other"
        case "route":
            live.route += "-other"
        case "unregistered":
            adapter = runner.adapters[Platform.LOCAL]
            assert isinstance(adapter, LocalSessionAdapter)
            adapter.forget(live.source, key)

    events = []
    for index in range(count):
        name = f"test-{case}-{index}"
        event = dict(type="async_delegation", session_key=key, delegation_id=name,
                     parent_session_id="other" if case == "parent" else sid,
                     summary=name, status="completed", dispatched_at=time.time())
        background._persist_dispatch(event)
        background._persist_completion(event, dict(status="completed", summary=name))
        events.append(event)

    origin = entry.origin
    await runner._deliver_async_delegation_group(events)
    assert entry.origin is origin
    rows = authority.persistence.admissions.list(session_id=sid, pending_only=False)
    assert len(rows) == (1 if expected == "delivered" else 0)
    for event in events:
        name = event["delegation_id"]
        assert background.get_durable_delegation(name)["delivery_state"] == expected
        if rows:
            assert name in rows[0].payload["text"]
