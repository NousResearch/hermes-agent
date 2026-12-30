"""Regression for #165070: Desktop reconnect must reuse session inventory instead of rebuilding.

On a transient WebSocket drop + reconnect, ``session.resume`` / ``session.info`` used to:
- call ``local_session_info`` synchronously on the event loop;
- re-run ``session_inventory`` (full ``get_tool_definitions`` + ``check_tool_availability``
  probing across the global registry) on every reconnect once the 30 s ``check_fn`` TTL lapsed;
- fan out duplicate concurrent ``session_inventory`` builds during a reconnect retry storm;
- re-run ``refresh_resumed_policy`` and ``refresh_profile_hooks`` on a live same-epoch reconnect.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from agent.compaction.context_compressor import ContextCompressor

from tests.module_clock import install_module_clock


def _probe_schema(name: str) -> dict:
    return {
        "name": name,
        "description": "Reconnect probe tool.",
        "parameters": {"type": "object", "properties": {}},
    }


async def _make_authority(tmp_path, monkeypatch, *, extra_config: str = ""):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from hermes_cli import banner
    from utils import files as files_mod

    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        'model: {default: gpt-5.4, provider: custom, base_url: "http://127.0.0.1:9/v1"}\n'
        "platform_toolsets: {cli: [file, terminal, reconnect-probe]}\n"
        + extra_config
    )
    # The inventory key carries config.yaml's racy content digest, which turns "" once the file is
    # 2 s old: on a slow runner that lands between two RPCs and rebuilds the inventory mid-test.
    # Treat the config as already settled; the config-edit case changes its size, so stat still moves.
    monkeypatch.setattr(files_mod, "mtime_is_racy", lambda _mtime_ns: False)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(run, "_hermes_home", home)
    monkeypatch.setattr(banner, "_available_skills_cache", None)
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner = SimpleNamespace(
        session_store=store,
        _session_db=store.persistence,
        adapters={},
        _draining=False,
        _cached_agent_for=lambda route: None,
    )
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id="inst-1")
    return home, store, runner, authority


async def _rpc(connection, method: str, **params):
    reply = await connection.dispatch({"id": 1, "method": method, "params": params})
    assert "result" in reply, reply
    return reply["result"]


@pytest.mark.asyncio
async def test_reconnect_reuses_session_inventory_past_check_fn_ttl(tmp_path, monkeypatch):
    """After the 30 s check_fn TTL expires, a live same-epoch WS reconnect reuses cached inventory
    without re-probing check_fns, rebuilding tool definitions, or re-syncing profile hooks."""
    from gateway import session_local_inventory, session_policy
    from gateway.session_controls import AuthorityConnection
    from tools import registry as registry_mod, schemas as tool_schemas

    tool_name = "reconnect_probe_tool"
    probe_calls = []
    registry_mod.registry.register(
        name=tool_name,
        toolset="reconnect-probe",
        schema=_probe_schema(tool_name),
        handler=lambda args, **kw: "ok",
        check_fn=lambda: (probe_calls.append(1), True)[1],
    )
    tool_schemas._clear_tool_defs_cache()
    registry_mod.invalidate_check_fn_cache()
    clock = install_module_clock(monkeypatch, registry_mod)
    monkeypatch.setattr(tool_schemas, "time", clock)

    inventory_calls = []
    real_inventory = session_local_inventory.session_inventory

    def counting_inventory(*args, **kwargs):
        inventory_calls.append(1)
        return real_inventory(*args, **kwargs)

    hook_calls = []
    real_refresh_hooks = session_policy.refresh_profile_hooks

    def counting_hooks(policy):
        hook_calls.append(1)
        return real_refresh_hooks(policy)

    monkeypatch.setattr(session_local_inventory, "session_inventory", counting_inventory)
    monkeypatch.setattr(session_policy, "refresh_profile_hooks", counting_hooks)

    _home, store, _runner, authority = await _make_authority(tmp_path, monkeypatch)
    conn1 = AuthorityConnection(authority, SimpleNamespace(), {"user_id": "human"})
    conn2 = AuthorityConnection(authority, SimpleNamespace(), {"user_id": "human"})
    conn3 = AuthorityConnection(authority, SimpleNamespace(), {"user_id": "human"})
    try:
        created = await _rpc(conn1, "session.create", request_id="r1", source="gui", cwd=str(tmp_path))
        sid = created["session_id"]
        assert len(inventory_calls) == 1
        assert len(hook_calls) == 1
        probes_after_create = len(probe_calls)
        assert probes_after_create >= 1

        # Simulate >30 s elapsed so tools.registry's check_fn TTL and tools.schemas memo both expire.
        clock.now += registry_mod._CHECK_FN_TTL_SECONDS + 5.0
        # Live DB metadata changed while connected — local_session_info must still stay fresh.
        authority.persistence.sessions.set_title(sid, "Renamed Before Drop")

        # Reconnect #1 on a brand-new AuthorityConnection: session.events.since + session.resume.
        replay = await _rpc(
            conn2,
            "session.events.since",
            session_id=sid,
            replay_epoch=created["replay_epoch"],
            last_sequence=created["last_sequence"],
        )
        assert replay["snapshot_required"] is False
        resumed = await _rpc(conn2, "session.resume", session_id=sid)
        info_reply = await _rpc(conn2, "session.info", session_id=sid)

        # Reconnect #2 past another TTL window via folded client.hello + session.resume.
        clock.now += registry_mod._CHECK_FN_TTL_SECONDS + 5.0
        hello = await _rpc(
            conn3,
            "client.hello",
            watermarks={sid: resumed["last_sequence"]},
            session_epochs={sid: resumed["replay_epoch"]},
        )
        assert hello["per_session_replay"][0]["snapshot_required"] is False
        resumed_after_hello = await _rpc(conn3, "session.resume", session_id=sid)

        assert len(inventory_calls) == 1, f"expected cached inventory reuse, got {len(inventory_calls)} builds"
        assert len(probe_calls) == probes_after_create, (
            f"expected zero check_fn re-probes on reconnect, got {len(probe_calls) - probes_after_create}"
        )
        assert len(hook_calls) == 1, f"expected live same-epoch reconnect to skip hook resync, got {len(hook_calls)}"
        assert resumed["info"]["title"] == "Renamed Before Drop"
        assert info_reply["title"] == "Renamed Before Drop"
        assert resumed_after_hello["info"]["title"] == "Renamed Before Drop"
        assert resumed["info"]["tools"] == created["info"]["tools"]
        assert info_reply["tools"] == created["info"]["tools"]
        assert resumed_after_hello["info"]["tools"] == created["info"]["tools"]
        assert "read_file" in resumed["info"]["tools"].get("file", [])
        assert "terminal" in resumed["info"]["tools"].get("terminal", [])
    finally:
        await conn1.close()
        await conn2.close()
        await conn3.close()
        store.close_all_db_handles()
        registry_mod.registry.deregister(tool_name)
        tool_schemas._clear_tool_defs_cache()
        registry_mod.invalidate_check_fn_cache()


@pytest.mark.asyncio
async def test_concurrent_reconnect_coalesces_inventory_build_single_flight(tmp_path, monkeypatch):
    """Concurrent / retried session.resume calls during a slow inventory build share one worker
    and survive cancellation of the first caller (timeout retry storm)."""
    from gateway import session_local_inventory
    from gateway.session_controls import AuthorityConnection
    from tools import registry as registry_mod

    _home, store, _runner, authority = await _make_authority(tmp_path, monkeypatch)
    conn1 = AuthorityConnection(authority, object(), {"user_id": "human"})
    conn2 = AuthorityConnection(authority, object(), {"user_id": "human"})
    conn3 = AuthorityConnection(authority, object(), {"user_id": "human"})
    try:
        created = await _rpc(conn1, "session.create", request_id="sf1", source="gui", cwd=str(tmp_path))
        sid = created["session_id"]

        # Force the next build to be cold via a real invalidation event.
        registry_mod.invalidate_check_fn_cache()

        started = threading.Event()
        release = threading.Event()
        build_count = []
        real_inventory = session_local_inventory.session_inventory

        def gated_inventory(*args, **kwargs):
            build_count.append(1)
            started.set()
            assert release.wait(5.0), "timed out waiting for release gate"
            return real_inventory(*args, **kwargs)

        monkeypatch.setattr(session_local_inventory, "session_inventory", gated_inventory)

        # Two reconnect retries arrive concurrently while the inventory build is in flight.
        t1 = asyncio.create_task(_rpc(conn1, "session.resume", session_id=sid))
        assert await asyncio.to_thread(started.wait, 5.0)
        t2 = asyncio.create_task(_rpc(conn2, "session.resume", session_id=sid))

        # Cancel the first caller (simulates client 10 s timeout) and start a third reconnect.
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        t3 = asyncio.create_task(_rpc(conn3, "session.info", session_id=sid))

        release.set()
        res2, res3 = await asyncio.gather(t2, t3)
        assert len(build_count) == 1, f"expected single-flight coalescing (1 build), got {len(build_count)}"
        assert res2["info"]["tools"] == res3["tools"]
        assert res2["info"]["tool_count"] == res3["tool_count"]
    finally:
        await conn1.close()
        await conn2.close()
        await conn3.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_reconnect_snapshot_info_keeps_local_session_info_off_event_loop(tmp_path, monkeypatch):
    """``local_session_info`` does synchronous SQLite/policy reads and must run off the event loop."""
    from gateway import session_local
    from gateway.session_controls import AuthorityConnection

    _home, store, _runner, authority = await _make_authority(tmp_path, monkeypatch)
    conn = AuthorityConnection(authority, object(), {"user_id": "human"})
    loop_thread = threading.current_thread()
    caller_threads: list[threading.Thread] = []
    real_local_info = session_local.local_session_info

    def recording_local_info(*args, **kwargs):
        caller_threads.append(threading.current_thread())
        return real_local_info(*args, **kwargs)

    monkeypatch.setattr(session_local, "local_session_info", recording_local_info)
    try:
        created = await _rpc(conn, "session.create", request_id="offloop", source="gui", cwd=str(tmp_path))
        sid = created["session_id"]
        await _rpc(conn, "session.resume", session_id=sid)
        await _rpc(conn, "session.info", session_id=sid)
        assert len(caller_threads) >= 3
        assert all(t is not loop_thread for t in caller_threads), (
            "local_session_info ran synchronously on the event loop thread"
        )
    finally:
        await conn.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_inventory_cache_invalidates_on_config_registry_check_fn_or_agent_change(tmp_path, monkeypatch):
    """Cached inventory invalidates on check_fn epoch, registry mutation, config edit, or agent change."""
    from gateway import session_local_inventory
    from gateway.session_controls import AuthorityConnection
    from tools import registry as registry_mod

    inventory_calls = []
    real_inventory = session_local_inventory.session_inventory

    def counting_inventory(*args, **kwargs):
        inventory_calls.append(1)
        return real_inventory(*args, **kwargs)

    monkeypatch.setattr(session_local_inventory, "session_inventory", counting_inventory)

    home, store, runner, authority = await _make_authority(tmp_path, monkeypatch)
    conn = AuthorityConnection(authority, object(), {"user_id": "human"})
    extra_tool = "reconnect_inv_dynamic_tool"
    try:
        created = await _rpc(conn, "session.create", request_id="inv1", source="gui", cwd=str(tmp_path))
        sid = created["session_id"]
        assert len(inventory_calls) == 1

        # Mutating caller's returned dict must not poison the cache.
        first_info = await _rpc(conn, "session.info", session_id=sid)
        assert len(inventory_calls) == 1
        first_info["tools"]["poisoned"] = ["bad"]
        second_info = await _rpc(conn, "session.info", session_id=sid)
        assert len(inventory_calls) == 1
        assert "poisoned" not in second_info["tools"]

        # 1. Explicit check_fn cache invalidation (/reload-mcp, reprobe_tool_availability).
        registry_mod.invalidate_check_fn_cache()
        await _rpc(conn, "session.info", session_id=sid)
        assert len(inventory_calls) == 2

        # 2. Tool registry mutation (plugin load / MCP tool registration).
        registry_mod.registry.register(
            name=extra_tool,
            toolset="reconnect-probe",
            schema=_probe_schema(extra_tool),
            handler=lambda args, **kw: "ok",
        )
        await _rpc(conn, "session.info", session_id=sid)
        assert len(inventory_calls) == 3

        # 3. Profile config.yaml edit (distinct size guarantees config_version changes even on coarse mtime FS).
        cfg_path = home / "config.yaml"
        cfg_path.write_text(cfg_path.read_text() + "# config edited for cache invalidation test\n")
        await _rpc(conn, "session.info", session_id=sid)
        assert len(inventory_calls) == 4

        # 4. Resident agent built/attached for the session.
        agent = SimpleNamespace(
            model="gpt-5.4",
            provider="custom",
            requested_provider="custom",
            base_url="http://127.0.0.1:9/v1",
            api_mode="chat_completions",
            tools=[{"function": {"name": "terminal"}}],
            enabled_toolsets=["terminal"],
            _cached_system_prompt="sys",
            context_compressor=ContextCompressor(model="gpt-5.4", config_context_length=64000, quiet_mode=True),
        )
        runner._cached_agent_for = lambda route: agent
        warm_info = await _rpc(conn, "session.info", session_id=sid)
        assert len(inventory_calls) == 5
        assert warm_info["tools"] == {"terminal": ["terminal"]}
        assert warm_info["context_length"] == 64000

        # Repeated poll with the same unchanged agent hits cache again.
        await _rpc(conn, "session.info", session_id=sid)
        assert len(inventory_calls) == 5
    finally:
        await conn.close()
        store.close_all_db_handles()
        registry_mod.registry.deregister(extra_tool)


@pytest.mark.asyncio
async def test_post_restart_reconnect_still_refreshes_policy_and_hooks(tmp_path, monkeypatch):
    """When replay_epoch mismatches (gateway restart / overflow), replay_from is None so resume
    still runs full policy refresh and profile hook sync."""
    from gateway import session_policy, session_policy_refresh
    from gateway.session_controls import AuthorityConnection

    policy_refresh_attached: list[bool] = []
    real_refresh_policy = session_policy_refresh.refresh_resumed_policy

    async def recording_refresh_policy(authority, ref, *, attached=False):
        policy_refresh_attached.append(attached)
        return await real_refresh_policy(authority, ref, attached=attached)

    hook_calls = []
    real_refresh_hooks = session_policy.refresh_profile_hooks

    def recording_hooks(policy):
        hook_calls.append(1)
        return real_refresh_hooks(policy)

    monkeypatch.setattr(session_policy_refresh, "refresh_resumed_policy", recording_refresh_policy)
    monkeypatch.setattr(session_policy, "refresh_profile_hooks", recording_hooks)

    _home, store, _runner, authority = await _make_authority(tmp_path, monkeypatch)
    conn1 = AuthorityConnection(authority, object(), {"user_id": "human"})
    conn2 = AuthorityConnection(authority, object(), {"user_id": "human"})
    try:
        created = await _rpc(conn1, "session.create", request_id="restart1", source="gui", cwd=str(tmp_path))
        sid = created["session_id"]
        assert len(hook_calls) == 1

        # Mismatched replay_epoch -> snapshot_required=True -> replay_from is None.
        replay = await _rpc(
            conn2,
            "session.events.since",
            session_id=sid,
            replay_epoch="previous-process-epoch",
            last_sequence=0,
        )
        assert replay["snapshot_required"] is True
        await _rpc(conn2, "session.resume", session_id=sid)

        assert policy_refresh_attached[-1] is False
        assert len(hook_calls) == 2
    finally:
        await conn1.close()
        await conn2.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_cached_inventory_refreshes_volatile_branch_project_and_update_fields(tmp_path, monkeypatch):
    """Cache hits must still reflect live git branch, project, and update_behind changes."""
    from gateway import session_local_inventory
    from gateway.session_controls import AuthorityConnection
    from hermes_cli import banner
    from tui_gateway import git_probe

    branch = ["main"]
    project = [{"id": "p1", "slug": "proj-a", "name": "proj-a"}]
    behind = [None]
    inventory_calls = []
    real_inventory = session_local_inventory.session_inventory

    def counting_inventory(*args, **kwargs):
        inventory_calls.append(1)
        return real_inventory(*args, **kwargs)

    monkeypatch.setattr(session_local_inventory, "session_inventory", counting_inventory)
    monkeypatch.setattr(git_probe, "branch", lambda cwd: branch[0])
    monkeypatch.setattr(session_local_inventory, "_project", lambda cwd: project[0])
    monkeypatch.setattr(banner, "get_update_result", lambda timeout=0.5: behind[0])

    _home, store, _runner, authority = await _make_authority(tmp_path, monkeypatch)
    conn = AuthorityConnection(authority, object(), {"user_id": "human"})
    try:
        created = await _rpc(conn, "session.create", request_id="vol1", source="gui", cwd=str(tmp_path))
        sid = created["session_id"]
        assert len(inventory_calls) == 1

        branch[0], project[0], behind[0] = "feature-x", {"id": "p2", "slug": "proj-b", "name": "proj-b"}, 7
        second = await _rpc(conn, "session.info", session_id=sid)
        assert len(inventory_calls) == 1, "should hit inventory cache"
        assert second["branch"] == "feature-x"
        assert second["project"] == {"id": "p2", "slug": "proj-b", "name": "proj-b"}
        assert second["update_behind"] == 7
    finally:
        await conn.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_fresh_info_rebuilds_after_fresh_ttl_while_live_reconnect_reuses_longer(tmp_path, monkeypatch):
    """Fresh session.info expires after session_local_inventory._FRESH_INVENTORY_TTL_S (30 s) so TTL-driven tool availability
    changes surface, while live same-epoch reconnects still reuse inside _RECONNECT_INVENTORY_TTL_S."""
    from gateway import session_local_inventory
    from gateway.session_controls import AuthorityConnection

    now = [1000.0]
    monkeypatch.setattr(session_local_inventory.time, "monotonic", lambda: now[0])
    inventory_calls = []
    real_inventory = session_local_inventory.session_inventory

    def counting_inventory(*args, **kwargs):
        inventory_calls.append(1)
        return real_inventory(*args, **kwargs)

    monkeypatch.setattr(session_local_inventory, "session_inventory", counting_inventory)

    _home, store, _runner, authority = await _make_authority(tmp_path, monkeypatch)
    conn1 = AuthorityConnection(authority, object(), {"user_id": "human"})
    conn2 = AuthorityConnection(authority, object(), {"user_id": "human"})
    try:
        created = await _rpc(conn1, "session.create", request_id="ttl1", source="gui", cwd=str(tmp_path))
        sid = created["session_id"]
        replay_epoch = created["replay_epoch"]
        assert len(inventory_calls) == 1

        # Advance 90 s (past 30 s fresh TTL, inside 300 s live-reconnect TTL):
        # a live same-epoch reconnect still reuses the cached inventory.
        now[0] += 90.0
        replay = await _rpc(
            conn2, "session.events.since", session_id=sid, replay_epoch=replay_epoch, last_sequence=0,
        )
        assert replay["snapshot_required"] is False
        await _rpc(conn2, "session.resume", session_id=sid)
        assert len(inventory_calls) == 1

        # A fresh session.info at the same timestamp (90 s > 30 s) rebuilds.
        await _rpc(conn2, "session.info", session_id=sid)
        assert len(inventory_calls) == 2

        # Once past the 300 s reconnect TTL too, even a live reconnect rebuilds.
        now[0] += 305.0
        conn3 = AuthorityConnection(authority, object(), {"user_id": "human"})
        try:
            await _rpc(conn3, "session.events.since", session_id=sid, replay_epoch=replay_epoch, last_sequence=0)
            await _rpc(conn3, "session.resume", session_id=sid)
            await asyncio.gather(*authority._inventory_inflight.values())  # resume refreshes in the background
            assert len(inventory_calls) == 3
        finally:
            await conn3.close()
    finally:
        await conn1.close()
        await conn2.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_session_info_deleted_during_off_loop_read_refuses_not_found(tmp_path, monkeypatch):
    """A session deleted/pruned after ``session.info`` authorized it but before (or while) the off-loop
    ``local_session_info`` read runs answers ``not_found``, never a ``KeyError``."""
    from gateway import session_local
    from gateway.session_controls import AuthorityConnection
    from gateway.session_mutations import retire_live_sessions

    _home, store, _runner, authority = await _make_authority(tmp_path, monkeypatch)
    conn = AuthorityConnection(authority, object(), {"user_id": "human"})
    try:
        created = await _rpc(conn, "session.create", request_id="del1", source="gui", cwd=str(tmp_path))
        sid = created["session_id"]

        entered = threading.Event()
        release = threading.Event()
        real_local_info = session_local.local_session_info

        def held_local_info(*args, **kwargs):
            entered.set()
            assert release.wait(5.0), "timed out waiting for release gate"
            return real_local_info(*args, **kwargs)

        monkeypatch.setattr(session_local, "local_session_info", held_local_info)
        pending = asyncio.create_task(conn.dispatch({"id": 2, "method": "session.info", "params": {"session_id": sid}}))
        assert await asyncio.to_thread(entered.wait, 5.0)
        # Another connection's delete/prune retires the live entry while the worker is held.
        retire_live_sessions(authority, [sid])
        assert sid not in authority.sessions
        release.set()
        reply = await pending
        assert "error" in reply, reply
        assert reply["error"].get("data", {}).get("reason") == "not_found", reply
    finally:
        await conn.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_resume_past_fresh_ttl_answers_from_stale_inventory_and_refreshes_in_background(tmp_path, monkeypatch):
    """#166279: a phone open (``omit_messages``) past the 30 s TTL never waits on the inventory rebuild."""
    from gateway import session_local_inventory
    from gateway.session_controls import AuthorityConnection

    now = [1000.0]  # this module's clock only: the loop's own timeout must still run
    monkeypatch.setattr(session_local_inventory, "time", SimpleNamespace(monotonic=lambda: now[0]))
    _home, store, _runner, authority = await _make_authority(tmp_path, monkeypatch)
    conn = AuthorityConnection(authority, object(), {"user_id": "human"})
    try:
        created = await _rpc(conn, "session.create", request_id="stale1", source="gui", cwd=str(tmp_path))
        sid = created["session_id"]
        release, builds = threading.Event(), []
        real_inventory = session_local_inventory.session_inventory

        def held_inventory(*args, **kwargs):
            builds.append(1)
            assert release.wait(5.0)
            return real_inventory(*args, **kwargs)

        monkeypatch.setattr(session_local_inventory, "session_inventory", held_inventory)
        now[0] += 120.0
        pending = asyncio.ensure_future(_rpc(conn, "session.resume", session_id=sid, omit_messages=True))
        done, _ = await asyncio.wait({pending}, timeout=2.0)
        release.set()
        resumed = await pending
        assert done, "session.resume waited on the inventory rebuild"
        assert resumed["info"]["tools"] == created["info"]["tools"]
        await asyncio.gather(*authority._inventory_inflight.values())
        await _rpc(conn, "session.info", session_id=sid)  # the background rebuild refreshed the cache
        assert len(builds) == 1
    finally:
        await conn.close()
        store.close_all_db_handles()
