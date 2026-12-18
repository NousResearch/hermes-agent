"""Gateway-side session binding for async delegations (#57498, #55578).

Three invariants on the messaging-gateway surface, mirroring the TUI rules:

1. Completions are pinned to the spawning session (contributor commit).
2. A dead/ended spawning session is never resurrected: the injection is
   dropped, fail-closed (never rerouted to the peer's current session).
3. /new interrupts the old conversation's in-flight async delegations.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import agent.subagents.background as ad
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from persistence_assembly import store_location


def _record(row):
    """A session row as the storage interface's record: the fields the resolver reads, as attributes."""
    if row is None:
        return None
    return SimpleNamespace(**{"ended_at": None, "end_reason": None, "source": None, "created_source": None, "model_config": {}, **row})


@pytest.fixture(autouse=True)
def _reset_async_delegation():
    ad._reset_for_tests()
    yield
    ad._reset_for_tests()


def _seed_record(delegation_id, session_key="", parent_session_id="", status="running"):
    fn = MagicMock()
    with ad._records_lock:
        ad._records[delegation_id] = {
            "delegation_id": delegation_id,
            "status": status,
            "session_key": session_key,
            "parent_session_id": parent_session_id,
            "interrupt_fn": fn,
        }
    return fn


class TestInterruptForSessionByParentId:
    def test_parent_session_id_selector(self):
        mine = _seed_record("d1", session_key="agent:main:telegram:dm:1", parent_session_id="sess_old")
        other = _seed_record("d2", session_key="agent:main:telegram:dm:2", parent_session_id="sess_other")
        n = ad.interrupt_for_session(parent_session_id="sess_old")
        assert n == 1
        mine.assert_called_once()
        other.assert_not_called()


class TestGatewayPinningFailsClosed:
    """The gateway must follow only verified compression continuations."""

    @staticmethod
    def _entry(session_id):
        from datetime import datetime

        from gateway.config import Platform
        from gateway.session import SessionEntry

        return SessionEntry(
            session_key="agent:main:telegram:group:-100:4",
            session_id=session_id,
            created_at=datetime.now(),
            updated_at=datetime.now(),
            platform=Platform.TELEGRAM,
            chat_type="group",
        )

    def _make_runner(
        self,
        rows,
        *,
        compression_tip=None,
        compression_error=None,
        switched_entry=None,
    ):
        from gateway.run import GatewayRunner
        from gateway.session import AsyncSessionStore

        runner = object.__new__(GatewayRunner)
        handle = MagicMock()
        handle.aio.sessions.get = AsyncMock(side_effect=lambda session_id: _record(rows.get(session_id)))
        handle.aio.lineage.tip = AsyncMock(
            return_value=compression_tip,
            side_effect=compression_error,
        )
        runner.session_store = MagicMock()
        runner.session_store.persistence = handle
        runner.session_store.switch_session = MagicMock(return_value=switched_entry)
        runner.session_store.advance_compression_session = MagicMock(
            return_value=switched_entry
        )
        runner._async_session_store = AsyncSessionStore(runner.session_store)
        return runner

    @staticmethod
    def _assert_no_route_change(runner):
        runner.session_store.switch_session.assert_not_called()
        runner.session_store.advance_compression_session.assert_not_called()

    @pytest.mark.asyncio
    async def test_subagent_pinned_completion_never_rebinds_chat_route(self):
        current = self._entry("sess_chat")
        runner = self._make_runner(
            {
                "sess_chat": {"id": "sess_chat", "source": "telegram", "created_source": "telegram"},
                "sess_sub": {"id": "sess_sub", "source": "telegram", "created_source": "subagent",
                             "parent_session_id": "sess_chat"},
            }
        )
        resolved = await runner._resolve_async_delegation_session(current, "sess_sub")
        assert resolved is None
        self._assert_no_route_change(runner)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ownership", [{"_chat_adopted": True}, {"_reset_from": "sess_prev"}])
    async def test_chat_owned_subagent_continuation_still_delivers(self, ownership):
        runner = self._make_runner(
            {"sess_cont": {"id": "sess_cont", "source": "telegram", "created_source": "subagent",
                           "model_config": ownership}}
        )
        verdict, owner, _row = await runner._lookup_completion_owner("sess_cont", "", "")
        assert (verdict, owner) == ("deliver", "sess_cont")
        self._assert_no_route_change(runner)

    @pytest.mark.asyncio
    async def test_subagent_without_resolvable_parent_fails_closed(self):
        current = self._entry("sess_chat")
        runner = self._make_runner(
            {"sess_sub": {"id": "sess_sub", "source": "telegram", "created_source": "subagent",
                          "parent_session_id": "sess_gone"}}
        )
        resolved = await runner._resolve_async_delegation_session(current, "sess_sub")
        assert resolved is None
        self._assert_no_route_change(runner)


    @pytest.mark.asyncio
    async def test_live_spawning_session_rebinds_from_different_route(self):
        current = self._entry("sess_current")
        pinned = self._entry("sess_live")
        runner = self._make_runner(
            {"sess_live": {"id": "sess_live", "ended_at": None}},
            switched_entry=pinned,
        )

        resolved = await runner._resolve_async_delegation_session(
            current, "sess_live"
        )

        assert resolved is pinned
        runner.session_store.switch_session.assert_called_once_with(
            current.session_key, "sess_live", expected_session_id=current.session_id,
        )

    @pytest.mark.asyncio
    async def test_non_compression_ended_parent_drops(self):
        current = self._entry("sess_old")
        runner = self._make_runner(
            {
                "sess_old": {
                    "id": "sess_old",
                    "ended_at": "2026-07-08T00:00:00",
                    "end_reason": "session_reset",
                }
            }
        )

        resolved = await runner._resolve_async_delegation_session(
            current, "sess_old"
        )

        assert resolved is None
        self._assert_no_route_change(runner)


    @pytest.mark.asyncio
    async def test_intermediate_compression_route_advances_to_same_live_tip(self):
        current = self._entry("sess_middle")
        tip = self._entry("sess_tip")
        runner = self._make_runner(
            {
                "sess_parent": {
                    "id": "sess_parent",
                    "ended_at": "2026-07-08T00:00:00",
                    "end_reason": "compression",
                },
                "sess_middle": {
                    "id": "sess_middle",
                    "ended_at": "2026-07-08T00:01:00",
                    "end_reason": "compression",
                    "parent_session_id": "sess_parent",
                },
                "sess_tip": {
                    "id": "sess_tip",
                    "ended_at": None,
                    "parent_session_id": "sess_middle",
                },
            },
            compression_tip="sess_tip",
            switched_entry=tip,
        )

        resolved = await runner._resolve_async_delegation_session(
            current, "sess_parent"
        )

        assert resolved is tip
        runner.session_store.advance_compression_session.assert_called_once_with(current.session_key, "sess_middle", "sess_tip")

    @pytest.mark.asyncio
    async def test_compression_parent_follows_real_sessiondb_lineage(self, tmp_path, request):
        from gateway.run import GatewayRunner
        from gateway.session import AsyncSessionStore
        from persistence_assembly import open_persistence, profile_scope

        session_db = storage_handle(tmp_path)
        seed_session(session_db, "sess_parent", "telegram", end_reason="compression")
        seed_session(
            session_db,
            "sess_tip",
            "telegram",
            parent_session_id="sess_parent",
        )

        current = self._entry("sess_parent")
        tip = self._entry("sess_tip")
        runner = object.__new__(GatewayRunner)
        runner.session_store = MagicMock()
        runner.session_store.persistence = open_persistence(profile_scope(home=tmp_path))
        request.addfinalizer(runner.session_store.persistence.close)
        runner.session_store.switch_session = MagicMock(return_value=tip)
        runner.session_store.advance_compression_session = MagicMock(return_value=tip)
        runner._async_session_store = AsyncSessionStore(runner.session_store)

        resolved = await runner._resolve_async_delegation_session(
            current, "sess_parent"
        )

        assert resolved is tip
        runner.session_store.advance_compression_session.assert_called_once_with(current.session_key, "sess_parent", "sess_tip")




@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["none", "revoke", "replace"])
async def test_pending_pin_respects_concurrent_boundary(tmp_path, boundary, monkeypatch):
    """A non-compression re-pin that resolved its row across an await must not move the route
    after the run was invalidated (/stop) or the route was replaced (/new, /resume) meanwhile;
    an undisturbed pin still lands. Real store + real resolver; the DB lookup is event-gated.
    Scenario by the #113690 reporter."""
    import asyncio

    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session import AsyncSessionStore, SessionSource, SessionStore

    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="test-chat", chat_type="dm", user_id="test-user")
    entry = store.get_or_create_session(source)
    runner = object.__new__(GatewayRunner)
    runner.session_store = store
    runner._async_session_store = AsyncSessionStore(store)
    generation = runner._begin_session_run_generation(entry.session_key)
    entered, release = asyncio.Event(), asyncio.Event()

    async def get_session(session_id):
        entered.set()
        await release.wait()
        return _record({"session_id": session_id, "ended_at": None})

    handle = SimpleNamespace(aio=SimpleNamespace(sessions=SimpleNamespace(get=AsyncMock(side_effect=get_session))))
    monkeypatch.setattr(GatewayRunner, "persistence", handle)
    task = asyncio.create_task(runner._resolve_async_delegation_session(entry, "test-pinned"))
    await asyncio.wait_for(entered.wait(), 3)
    expected = "test-pinned"
    if boundary != "none":
        runner._invalidate_session_run_generation(entry.session_key, reason="test boundary")
        assert not runner._is_session_run_current(entry.session_key, generation)
        expected = entry.session_id
    if boundary == "replace":
        store.switch_session(entry.session_key, "test-replacement")
        expected = "test-replacement"
    release.set()
    result = await asyncio.wait_for(task, 3)

    assert store.lookup_by_session_key(entry.session_key).session_id == expected
    if boundary == "none":
        assert result is not None and result.session_id == expected
    else:
        assert result is None

@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["readiness", "claimed"])
@pytest.mark.parametrize("fault", [
    "parent_tip_error", "parent_tip_none", "parent_tip_self", "tip_row_error",
    "tip_row_missing", "tip_row_ended", "route_row_error", "route_row_missing",
    "route_tip_error", "route_tip_none",
])
async def test_compression_uncertainty_keeps_durable_completion_retryable(
    tmp_path, monkeypatch, phase, fault, request, private_db_probe_cleanup,
):
    """Uncertain lineage never consumes the result or mutates its route; replay recovers."""
    import dataclasses
    from typing import Any, cast

    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.run import GatewayRunner, _profile_runtime_scope
    from gateway.session import SessionSource

    with _profile_runtime_scope(tmp_path):
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
        store = runner.session_store
        request.addfinalizer(runner.close_all_session_db_handles)
        request.addfinalizer(store.close_all_db_handles)
        entry = store.get_or_create_session(SessionSource(
            platform=Platform.TELEGRAM, chat_id="compression-owner", chat_type="dm",
        ))
        db = store.persistence
        parent = entry.session_id
        db.sessions.end(parent, "compression")
        seed_session(db, "middle", "telegram", parent_session_id=parent)
        entry = store.switch_session(entry.session_key, "middle")
        assert entry is not None
        db.sessions.end("middle", "compression")
        seed_session(db, "tip", "telegram", parent_session_id="middle")
        before = {sid: session_row(db, sid) for sid in (parent, "middle", "tip")}
        handle = runner.persistence
        get_session = handle.sessions.get
        get_tip = handle.lineage.tip
        parent_reads = 0
        enabled = True
        resolver_probe = True

        def failing():
            return enabled and (resolver_probe or phase == "readiness" or parent_reads >= 2)

        def lookup_session(sid):
            nonlocal parent_reads
            if sid == parent:
                parent_reads += 1
            if failing() and sid == {"tip_row_error": "tip", "tip_row_missing": "tip",
                                    "tip_row_ended": "tip", "route_row_error": "middle",
                                    "route_row_missing": "middle"}.get(fault):
                if fault.endswith("error"):
                    raise RuntimeError("temporary session lookup failure")
                if fault.endswith("missing"):
                    return None
                row = get_session(sid)
                return dataclasses.replace(row, ended_at=1, end_reason="compression")
            return get_session(sid)

        def lookup_tip(sid):
            if failing() and ((sid == parent and fault.startswith("parent_tip"))
                              or (sid == "middle" and fault.startswith("route_tip"))):
                if fault.endswith("error"):
                    raise RuntimeError("temporary compression lookup failure")
                return sid if fault.endswith("self") else None
            return get_tip(sid)

        monkeypatch.setattr(handle.sessions, "get", lookup_session)
        monkeypatch.setattr(handle.lineage, "tip", lookup_tip)
        assert await runner._resolve_async_delegation_session(entry, parent) is None
        current = store.lookup_by_session_key(entry.session_key)
        assert current is not None and current.session_id == "middle"
        for sid, row in before.items():
            assert get_session(sid).as_session_row() == row
        resolver_probe = False
        parent_reads = 0
        resolved = []

        async def accept(event):
            current = store.lookup_by_session_key(entry.session_key)
            assert current is not None
            result = await runner._resolve_async_delegation_session(current, event.metadata["gateway_session_id"])
            assert result is not None
            resolved.append(result.session_id)
            event._gateway_accepted = True

        runner.adapters[Platform.TELEGRAM] = cast(BasePlatformAdapter, SimpleNamespace(handle_message=accept))
        event: dict[str, Any] = {"type": "async_delegation", "delegation_id": "uncertain-compression",
                                "session_key": entry.session_key, "parent_session_id": parent,
                                "dispatched_at": 1.0, "summary": "completed result", "status": "completed"}
        ad._persist_dispatch(event)
        ad._persist_completion(event, {"status": "completed", "summary": event["summary"]})
        assert await runner._deliver_completion_notification("completed result", event) is False
        row = ad.get_durable_delegation(event["delegation_id"])
        assert row is not None
        assert (row["delivery_state"], row["delivery_attempts"]) == ("pending", 0)
        import sqlite3
        with sqlite3.connect(store_location(ad._scope())) as conn:
            assert conn.execute("SELECT delivery_claim FROM async_delegations WHERE delegation_id=?",
                                (event["delegation_id"],)).fetchone() == (None,)
        assert not resolved
        current = store.lookup_by_session_key(entry.session_key)
        assert current is not None and current.session_id == "middle"
        for sid, original in before.items():
            assert get_session(sid).as_session_row() == original
        enabled = False
        assert await runner._deliver_completion_notification("completed result", event) is True
        assert resolved == ["tip"]
        current = store.lookup_by_session_key(entry.session_key)
        assert current is not None and current.session_id == "tip"
        row = ad.get_durable_delegation(event["delegation_id"])
        assert row is not None and row["delivery_state"] == "delivered"
        assert await runner._deliver_completion_notification("completed result", event) is None
        assert resolved == ["tip"]


def _build_delegate_chain(db, parent, case):
    """Delegate children of ``parent`` recorded the way delegate_tool records them, plus the case's corruption."""
    import json
    import sqlite3

    from persistence_assembly import store_location

    previous = parent
    children = []
    for index in range({"nested": 2, "intermediate_boundary": 2, "limit": 16, "over_limit": 17}.get(case, 1)):
        child = f"worker-{index}"
        seed_session(db, child, "telegram" if case == "relabeled" else "subagent",
                     parent_session_id=previous, model_config={"_delegate_from": previous})
        children.append(child)
        previous = child
    pinned = children[-1]
    configs = {
        "missing": {"_delegate_from": "missing-parent"}, "cycle": {"_delegate_from": pinned},
        "malformed": "{broken", "nonobject": [], "invalid_marker": {"_delegate_from": 7},
        "empty_marker": {"_delegate_from": ""}, "null_marker": {"_delegate_from": None},
        "markerless": {}, "null_config": "null", "absent_config": None,
        "generic_parent": {}, "current_malformed": "{broken",
    }
    if case in configs:
        config = configs[case]
        raw = config if config is None or isinstance(config, str) else json.dumps(config)
        with sqlite3.connect(store_location(db.scope)) as conn:
            conn.execute("UPDATE sessions SET model_config=? WHERE id=?", (raw, pinned))
    if case == "generic_parent":
        with sqlite3.connect(store_location(db.scope)) as conn:
            conn.execute("UPDATE sessions SET source='telegram' WHERE id=?", (pinned,))
    return children, pinned


def _apply_route_case(store, db, source, entry, parent, pinned, children, case):
    """Move the route or end sessions as the case describes; ``children`` collects every session created."""
    if case == "foreground":
        pinned = parent
    if case in {"current", "current_malformed", "current_boundary", "child_to_current"}:
        entry = store.switch_session(entry.session_key, pinned)
        assert entry is not None
        if case == "child_to_current":
            seed_session(db, "grandchild", "subagent", model_config={"_delegate_from": pinned})
            children.append("grandchild")
            pinned = "grandchild"
    if case == "current_boundary":
        db.sessions.end(pinned, "session_reset")
    if case == "parent_boundary":
        db.sessions.end(parent, "session_reset")
    if case == "child_ended":
        db.sessions.end(pinned, "agent_close")
    if case == "child_boundary":
        db.sessions.end(pinned, "session_reset")
    if case == "intermediate_boundary":
        db.sessions.end(children[0], "session_reset")
    if case in {"child_boundary", "intermediate_boundary"}:
        # The live ancestor must not override a newer user-selected route.
        entry = store.get_or_create_session(source, force_new=True)
        children.append(entry.session_id)
    if case == "idle":
        db.sessions.end(parent, "idle")
    if case in {"compression", "compression_foreign"}:
        seed_session(db, "continuation", "telegram", parent_session_id=parent)
        db.sessions.end(parent, "compression")
        children.append("continuation")
        if case == "compression_foreign":
            entry = store.get_or_create_session(source, force_new=True)
            children.append(entry.session_id)
    return entry, pinned


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["single", "group"])
@pytest.mark.parametrize("case", [
    "single", "nested", "relabeled", "limit", "over_limit", "missing", "cycle",
    "malformed", "nonobject", "invalid_marker", "empty_marker", "null_marker",
    "markerless", "null_config", "absent_config", "generic_parent", "foreground",
    "current", "current_malformed", "child_to_current", "current_boundary",
    "parent_boundary", "child_ended", "child_boundary", "intermediate_boundary",
    "compression", "compression_foreign", "idle",
])
async def test_delegate_completion_preserves_real_route_ownership(
    tmp_path, case, delivery, request, private_db_probe_cleanup,
):
    """Real durable admission and route resolution agree before any destructive switch."""
    from types import SimpleNamespace
    from typing import Any, cast

    from gateway.platforms.base import BasePlatformAdapter
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner, _profile_runtime_scope
    from gateway.session import SessionSource
    from agent.subagents import background as ad

    with _profile_runtime_scope(tmp_path):
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
        store = runner.session_store
        request.addfinalizer(runner.close_all_session_db_handles)
        request.addfinalizer(store.close_all_db_handles)
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="owner-chat", chat_type="dm")
        entry = store.get_or_create_session(source)
        db = store.persistence
        parent = entry.session_id
        children, pinned = _build_delegate_chain(db, parent, case)
        entry, pinned = _apply_route_case(store, db, source, entry, parent, pinned, children, case)
        before = {sid: session_row(db, sid) for sid in [parent, *children]}
        current = store.lookup_by_session_key(entry.session_key)
        assert current is not None
        route_before = current.session_id
        rejected = case in {
            "over_limit", "missing", "cycle", "malformed", "nonobject", "invalid_marker",
            "empty_marker", "null_marker", "markerless", "null_config", "absent_config", "generic_parent",
            "current_boundary", "parent_boundary", "child_boundary", "intermediate_boundary", "compression_foreign",
        }
        resolved = []

        async def accept(event):
            current = store.lookup_by_session_key(event.metadata["gateway_session_key"])
            assert current is not None
            result = await runner._resolve_async_delegation_session(current, event.metadata["gateway_session_id"])
            resolved.append(result.session_id if result else None)
            event._gateway_accepted = True

        runner.adapters[Platform.TELEGRAM] = cast(
            BasePlatformAdapter, SimpleNamespace(handle_message=accept),
        )
        events = []
        for index in range(2 if delivery == "group" else 1):
            event: dict[str, Any] = {"type": "async_delegation", "delegation_id": f"deleg-{index}",
                     "session_key": entry.session_key, "parent_session_id": pinned,
                     "dispatched_at": 1.0, "summary": "completed result", "status": "completed"}
            ad._persist_dispatch(event)
            ad._persist_completion(event, {"status": "completed", "summary": event["summary"]})
            events.append(event)
        if delivery == "group":
            await runner._deliver_async_delegation_group(events)
        else:
            await runner._deliver_completion_notification("completed result", events[0])
        # This detects the deterministic false ack: live child accepted, resolver
        # rejects its provenance, yet the durable row previously became delivered.
        for event in events:
            row = ad.get_durable_delegation(event["delegation_id"])
            assert row is not None
            assert row["delivery_state"] == ("dropped" if rejected else "delivered")
            if case in {"parent_boundary", "child_boundary", "missing"}:
                assert row["drop_reason"] == ("owner_lost" if case == "missing" else "user_boundary")
                assert row["dropped_at"] > 0
            elif not rejected:
                assert row["drop_reason"] is None and row["dropped_at"] is None
        if case == "parent_boundary":
            from agent.subagents.registry import _list_payload
            original = _list_payload(SimpleNamespace(session_id=pinned))
            assert {item["delegation_id"] for item in original["dropped_reports"]} == {
                event["delegation_id"] for event in events
            }
            assert all(set(item) == {"delegation_id", "drop_reason", "dropped_at"}
                       for item in original["dropped_reports"])
            assert "dropped_reports" not in _list_payload(SimpleNamespace(session_id="unrelated"))
        expected = "continuation" if case == "compression" else route_before
        assert resolved == ([] if rejected else [expected])
        current = store.lookup_by_session_key(entry.session_key)
        assert current is not None
        result = await runner._resolve_async_delegation_session(current, pinned)
        assert (result.session_id if result else None) == (None if rejected else expected)
        current = store.lookup_by_session_key(entry.session_key)
        assert current is not None
        assert current.session_id == (route_before if rejected else expected)
        if case != "compression":
            for sid, row in before.items():
                after = session_row(db, sid)
                for field in ("ended_at", "end_reason", "source", "session_key", "model_config"):
                    assert after[field] == row[field], (case, sid, field)


@pytest.mark.asyncio
@pytest.mark.parametrize("config, delivered_to", [
    ({}, None), ({"_delegate_from": ""}, None), ({"_delegate_from": "gone-parent"}, None),
    ({"_chat_adopted": True}, "worker"), ("marked", "parent"), ("over_hop_limit", None), ("taken_over", "parent"),
    ("taken_over_newer_chat", None), ("taken_over_other_key", None), ("taken_over_keyless_worker", "parent"),
    ("taken_over_adopted_owner", "parent"), ("compressed_tip", None), ("compressed_tip_marked_worker", "parent"),
    ("compressed_tip_marked_worker_taken_over", None), ("taken_over_suspended", None),
    ("resumed_worker_owner", "parent"), ("resumed_worker_owner_newer_chat", None),
    ("resumed_worker_owner_suspended", None),
], ids=["markerless", "blank_marker", "missing_parent", "adopted", "marked", "over_hop_limit", "taken_over",
        "taken_over_newer_chat", "taken_over_other_key", "taken_over_keyless_worker", "taken_over_adopted_owner",
        "compressed_tip", "compressed_tip_marked_worker", "compressed_tip_marked_worker_taken_over",
        "taken_over_suspended", "resumed_worker_owner", "resumed_worker_owner_newer_chat",
        "resumed_worker_owner_suspended"])
async def test_a_completion_pinned_to_the_worker_a_stale_route_names(
    tmp_path, request, private_db_probe_cleanup, config, delivered_to,
):
    """A capture left the route naming a relabelled worker row (#141940) and a completion pinned to that worker
    arrives before the next message heals the route. Preflight and the turn, which heals the route first, agree:
    a completion the turn drops is recorded as dropped, never acked as delivered."""
    from dataclasses import replace
    from typing import Any, cast

    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.run import GatewayRunner, _profile_runtime_scope
    from gateway.session import SessionSource

    with _profile_runtime_scope(tmp_path):
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
        store = runner.session_store
        request.addfinalizer(runner.close_all_session_db_handles)
        request.addfinalizer(store.close_all_db_handles)
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="owner-chat", chat_type="dm")
        entry = store.get_or_create_session(source)
        db = store.persistence
        parent = entry.session_id
        seed_messages(db, parent, {"role": "user", "content": "host apps on the cluster"})
        taken_over = isinstance(config, str) and "taken_over" in config
        compressed = isinstance(config, str) and config.startswith("compressed_tip")
        resumed = isinstance(config, str) and config.startswith("resumed_worker_owner")
        marked = config == "marked" or taken_over or resumed
        model_config = {"_delegate_from": parent} if marked else config
        if compressed:  # the tip carries no marker; only the _marked_worker legs mark the worker itself
            model_config = {"_delegate_from": parent} if "marked_worker" in config else {}
        if config == "over_hop_limit":  # worker -> link-1 .. link-16 -> parent: one climb past the walk's budget
            from gateway.run_notifications_ownership import _MAX_DELEGATE_PROVENANCE_HOPS as limit
            links = [f"link-{i}" for i in range(1, limit + 1)]
            for link, up in reversed(list(zip(links, links[1:] + [parent]))):
                seed_session(db, link, "subagent", parent_session_id=up, model_config={"_delegate_from": up})
            model_config = {"_delegate_from": links[0]}
        seed_session(db, "worker", "subagent", parent_session_id=parent, model_config=model_config)
        db.routing.record_session_peer("worker", source="telegram", session_key=entry.session_key,
                                       chat_id="owner-chat", chat_type="dm")
        if taken_over:  # a pre-#136225 completion re-pin: the chat's row ended session_switch
            assert store.switch_session(entry.session_key, "worker") is not None
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET model_config = json_remove(model_config, '$._chat_adopted') WHERE id = 'worker'"))
        if config in ("taken_over_newer_chat", "resumed_worker_owner_newer_chat"):  # the owner proof fails
            seed_session(db, "newer-chat", "telegram", session_key=entry.session_key, chat_id="owner-chat")
        if config == "taken_over_keyless_worker":  # the proof runs on the route's key, not the worker row's
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET session_key = NULL WHERE id = 'worker'"))
        if resumed:  # the chat is a worker the user resumed; /resume closed the older chat
            seed_session(db, "older", "telegram", session_key=entry.session_key)
            parent_row = session_row(db, parent)
            assert parent_row is not None
            started = parent_row["started_at"]
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET started_at = ?, ended_at = ?, end_reason = 'session_switch' WHERE id = 'older'",
                (started - 60, started)))
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET model_config = ? WHERE id = ?",
                ('{"_delegate_from": "older", "_chat_adopted": true}', parent)))
        if config == "taken_over_adopted_owner":  # the proven owner keeps a marker to an older, closed row
            seed_session(db, "older", "telegram", end_reason="new_session")
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET model_config = ? WHERE id = ?",
                ('{"_delegate_from": "older", "_chat_adopted": true}', parent)))
        route_id = "worker"
        if compressed:  # the route already names the worker's compression tip, which carries no marker
            assert db.coordination.try_acquire_compression_lock(session_id="worker", holder="h", ttl_seconds=60)
            route_id = "worker-c1"
            db.lineage.publish_compression_child(
                "worker", CompressionChild(session_id=route_id, source="subagent", system_prompt="p", model_config={}),
                [NewMessage.from_live({"role": "user", "content": "summary"})], compression_lock_holder="h")
        if config == "taken_over_other_key":  # the chat row belongs to another route key
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET session_key = 'agent:main:telegram:dm:elsewhere' WHERE id = ?", (parent,)))
        suspended = isinstance(config, str) and config.endswith("_suspended")
        with store._lock:  # the capture: the route names the worker, written without switch_session
            # A suspended route: the turn resets it to a fresh session instead of handing it back.
            store._entries[entry.session_key] = replace(entry, session_id=route_id, suspended=suspended)
            store._save()
        resolved, admitted = [], []

        async def accept(event):  # the turn path: get_or_create_session heals the route, then resolution
            admitted.append(event.metadata["gateway_session_id"])
            current = await runner.async_session_store.get_or_create_session(source)
            result = await runner._resolve_async_delegation_session(current, event.metadata["gateway_session_id"])
            resolved.append(result.session_id if result else None)
            event._gateway_accepted = True

        runner.adapters[Platform.TELEGRAM] = cast(BasePlatformAdapter, SimpleNamespace(handle_message=accept))
        event: dict[str, Any] = {"type": "async_delegation", "delegation_id": "deleg-0",
                                 "session_key": entry.session_key, "parent_session_id": "worker",
                                 "dispatched_at": 1.0, "summary": "done", "status": "completed"}
        ad._persist_dispatch(event)
        ad._persist_completion(event, {"status": "completed", "summary": "done"})
        await runner._deliver_completion_notification("done", event)

        row = ad.get_durable_delegation("deleg-0")
        assert row is not None
        target = {"worker": "worker", "parent": parent}.get(delivered_to)
        assert (row["delivery_state"], resolved) == (("delivered", [target]) if target else ("dropped", []))
        # Admission checks the route as saved, before the turn heals it: a deliverable completion names that row.
        assert admitted == (["worker"] if target else [])


@pytest.mark.asyncio
async def test_reset_mid_delivery_survives_restart_as_owner_only_drop_metadata(
    tmp_path, request, private_db_probe_cleanup,
):
    """A real /new lands while a completion's claim is held: it is dropped as ``user_boundary``, a restart
    never replays it, a sibling's transient defer stays pending unstamped and is recovered, and only the
    original conversation's list shows the drop (id, reason, time: never the report)."""
    import asyncio
    import json
    import queue
    import sqlite3
    from typing import Any, cast

    from agent.subagents.registry import _handle_control_action
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner, _profile_runtime_scope
    from gateway.session import SessionSource

    with _profile_runtime_scope(tmp_path):
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
        store = runner.session_store
        request.addfinalizer(runner.close_all_session_db_handles)
        request.addfinalizer(store.close_all_db_handles)
        owner_src = SessionSource(platform=Platform.TELEGRAM, chat_id="owner-chat", chat_type="dm", user_id="u1")
        owner = store.get_or_create_session(owner_src)
        other = store.get_or_create_session(SessionSource(platform=Platform.TELEGRAM, chat_id="other-chat",
                                                          chat_type="dm", user_id="u2"))
        delivered: list[tuple[str, str]] = []

        async def accept(event):
            delivered.append((event.source.chat_id, event.text))
            event._gateway_accepted = True

        runner.adapters[Platform.TELEGRAM] = cast(BasePlatformAdapter, SimpleNamespace(handle_message=accept))
        events: dict[str, dict[str, Any]] = {}
        for did, entry in (("gone", owner), ("deferred", other)):
            events[did] = {"type": "async_delegation", "delegation_id": did, "session_key": entry.session_key,
                           "parent_session_id": entry.session_id, "dispatched_at": 1.0,
                           "summary": f"secret report {did}", "status": "completed"}
            ad._persist_dispatch(events[did])
            ad._persist_completion(events[did], {"status": "completed", "summary": events[did]["summary"]})

        def claimed(did):
            with sqlite3.connect(store_location(ad._scope())) as conn:
                return conn.execute("SELECT delivery_claim FROM async_delegations WHERE delegation_id=?",
                                    (did,)).fetchone()[0]

        sessions, get = runner.persistence.sessions, runner.persistence.sessions.get
        failed: list[str] = []

        def flaky(sid, *a, **k):
            if sid == other.session_id and not failed:
                failed.append(sid)
                raise RuntimeError("transient session lookup failure")
            return get(sid, *a, **k)

        sessions.get = flaky
        assert await runner._deliver_completion_notification("x", events["deferred"]) is False
        sessions.get = get
        assert failed

        entered, release = asyncio.Event(), asyncio.Event()
        classify = runner._classify_completion_owner

        async def gated(parent_session_id, *a, **k):
            if parent_session_id == owner.session_id and claimed("gone") and not release.is_set():
                entered.set()
                await release.wait()
            return await classify(parent_session_id, *a, **k)

        runner._classify_completion_owner = gated
        task = asyncio.create_task(runner._deliver_completion_notification("x", events["gone"]))
        await asyncio.wait_for(entered.wait(), 5)
        await runner._handle_reset_command(MessageEvent(text="/new", source=owner_src))
        replacement = store.lookup_by_session_key(owner.session_key)
        assert replacement is not None and replacement.session_id != owner.session_id
        release.set()
        assert await asyncio.wait_for(task, 5) is None

        gone, deferred = ad.get_durable_delegation("gone"), ad.get_durable_delegation("deferred")
        assert gone is not None and deferred is not None
        assert (gone["delivery_state"], gone["drop_reason"]) == ("dropped", "user_boundary") and gone["dropped_at"]
        assert (deferred["delivery_state"], deferred["delivery_attempts"]) == ("pending", 0)
        assert deferred["drop_reason"] is None and deferred["dropped_at"] is None

        ad._reset_for_tests()  # cold restart: no in-memory offers or records survive
        recovered: queue.Queue = queue.Queue()
        assert ad.restore_undelivered_completions(recovered) == 1
        replayed = recovered.get_nowait()
        assert replayed["delegation_id"] == "deferred"
        assert await runner._deliver_completion_notification("x", replayed) is True
        assert [chat for chat, _ in delivered] == ["other-chat"]

        def listed(sid):
            return json.loads(_handle_control_action("list", None, None, SimpleNamespace(session_id=sid)))

        drops = listed(owner.session_id)["dropped_reports"]
        assert [(d["delegation_id"], d["drop_reason"], set(d)) for d in drops] == [
            ("gone", "user_boundary", {"delegation_id", "drop_reason", "dropped_at"})]
        assert "secret report" not in json.dumps(listed(replacement.session_id))
        assert "dropped_reports" not in listed(replacement.session_id)
