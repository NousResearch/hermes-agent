"""MCP servers connect beside the gateway's start, and an agent waits only for its own profile's."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from agent.agent_init import _load_tools
from agent.secret_scope import is_multiplex_active, set_multiplex_active
from gateway import run as gateway_run
from gateway.run_bootstrap import _start_gateway_run_runner
from gateway.run_mcp_startup import _run_queued, queue_mcp_discovery, start_mcp_discovery
from gateway.session_execution import wait_for_mcp_servers
from hermes_cli import mcp_startup
from hermes_constants import get_hermes_home, hermes_home_key


class _Runner:
    should_exit_cleanly, _running = False, True

    def __init__(self, homes):
        self.config = SimpleNamespace(multiplex_profiles=True, _runtime_profile_homes=homes)

    async def start(self):
        return True


@pytest.fixture
def profile_homes(tmp_path):
    homes = [(f"p{i}", tmp_path / f"p{i}") for i in range(6)]
    for name, home in homes:
        home.mkdir()
        (home / "config.yaml").write_text("{}\n")
    was_active = is_multiplex_active()
    set_multiplex_active(True)
    yield homes
    set_multiplex_active(was_active)


@pytest.mark.asyncio
async def test_start_and_a_queued_profiles_agent_do_not_wait_for_other_profiles(profile_homes, monkeypatch):
    """Every profile but the last has a server that never answers, and they hold every slot. The last
    one's outlives every configured wait, and is still waited for, by name."""
    release, noticed, found, statuses = threading.Event(), threading.Event(), [], []
    wanted_name, wanted_home = profile_homes[-1]
    (wanted_home / "config.yaml").write_text("mcp_single_query_discovery_timeout: 0.05\n")

    def discover():
        home = get_hermes_home()
        (noticed if home == wanted_home else release).wait(30)
        found.append(home.name)

    def on_status(text):
        statuses.append(text)
        noticed.set()

    def build_agent():
        with gateway_run._profile_runtime_scope(wanted_home):
            _load_tools(SimpleNamespace(quiet_mode=True, _emit_status=on_status), ["todo"], None)
        return list(found)

    monkeypatch.setattr("tools.mcp.manager.discover_mcp_tools", discover)
    monkeypatch.setattr("tools.mcp.manager.get_mcp_status", lambda: [
        {"name": "ready", "status": "connected"}, {"name": "cold", "status": "connecting"}])
    runner = _Runner(profile_homes)
    try:
        assert await asyncio.wait_for(_start_gateway_run_runner(runner, [False]), timeout=10) is None
        assert await asyncio.wait_for(asyncio.to_thread(build_agent), timeout=10) == [wanted_name]
        assert statuses == ["Waiting for MCP servers to connect: cold"]
    finally:
        release.set()
        await asyncio.gather(*getattr(runner, "_background_tasks", ()))
    assert sorted(found) == [name for name, _home in profile_homes]


@pytest.mark.asyncio
async def test_profiles_discover_side_by_side_in_their_own_scope(profile_homes, monkeypatch):
    lock, all_slots_busy = threading.Lock(), threading.Event()
    active, peak, seen = 0, 0, []

    def discover():
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 4:
                all_slots_busy.set()
        all_slots_busy.wait(5)
        with lock:
            active -= 1
            seen.append(get_hermes_home())
        if get_hermes_home().name == "p3":
            raise ValueError("one profile's servers failed")

    monkeypatch.setattr("tools.mcp.manager.discover_mcp_tools", discover)
    await gateway_run._discover_gateway_mcp_tools(_Runner(profile_homes).config)
    assert peak == 4
    assert sorted(seen) == [home for _name, home in profile_homes]


@pytest.mark.asyncio
async def test_a_stop_ends_the_wait_of_that_turn_alone(profile_homes, monkeypatch):
    """No agent exists to interrupt yet; the profile's discovery goes on for its other turns."""
    release, waiting = threading.Event(), threading.Event()
    monkeypatch.setattr("tools.mcp.manager.discover_mcp_tools", lambda: release.wait(30))
    monkeypatch.setattr("tools.mcp.manager.get_mcp_status", list)
    authority = SimpleNamespace(pending_stops={})
    context = SimpleNamespace(_run_still_current=lambda: True, _status_callback_sync=lambda *_: waiting.set())
    turn = SimpleNamespace(_ctx=context, _approval_owner=(authority, "s1", 7))

    def wait():
        with gateway_run._profile_runtime_scope(profile_homes[0][1]):
            return wait_for_mcp_servers(turn)

    discovery = asyncio.create_task(gateway_run._discover_gateway_mcp_tools(_Runner(profile_homes[:1]).config))
    workers = []
    try:
        waiter = asyncio.create_task(asyncio.to_thread(wait))
        workers.append(waiter)
        assert await asyncio.to_thread(waiting.wait, 10)
        authority.pending_stops["s1"] = 7
        assert await asyncio.wait_for(waiter, timeout=10) is False
        assert not discovery.done()

        # The whole gateway stopping ends the discovery too, and an agent that waited is never built.
        waiting.clear()

        def build_agent():
            with gateway_run._profile_runtime_scope(profile_homes[0][1]):
                _load_tools(SimpleNamespace(quiet_mode=True, _emit_status=lambda _: waiting.set()), ["todo"], None)
        builder = asyncio.create_task(asyncio.to_thread(build_agent))
        workers.append(builder)
        assert await asyncio.to_thread(waiting.wait, 10)
        mcp_startup.interrupt_boot_mcp_discovery()
        # A discovery blocked on another process's lock can outlive shutdown grace.
        with pytest.raises(InterruptedError):
            await asyncio.wait_for(asyncio.shield(builder), timeout=3)
        assert not discovery.done()
    finally:
        release.set()
        await asyncio.gather(*workers, return_exceptions=True)
        await discovery


@pytest.mark.asyncio
async def test_a_hot_added_profile_owes_its_discovery_before_it_can_run_a_turn(profile_homes, monkeypatch):
    name, home = profile_homes[0]
    owed = []

    async def reserve(*_args):
        return None

    async def serve(*_args):
        owed.append(hermes_home_key(home) in mcp_startup._boot_discoveries)
        raise OSError("the store cannot be opened")

    monkeypatch.setattr("gateway.run_runtime.reserve_profile_home_in_worker", reserve)
    monkeypatch.setattr("gateway.run_runtime.serve_profile_runtime", serve)
    monkeypatch.setattr("gateway.run_runtime.release_profile_home", lambda *_: None)
    runner = SimpleNamespace(session_authorities=SimpleNamespace(for_home=lambda _home: None))
    assert "store" in await gateway_run.GatewayRunner._serve_profile_runtime(runner, name, home)
    assert owed == [True] and hermes_home_key(home) not in mcp_startup._boot_discoveries


@pytest.mark.asyncio
async def test_hot_add_keeps_early_agent_waiting_on_the_same_shutdown_signal(profile_homes, monkeypatch):
    name, home = profile_homes[0]
    release, waiting = threading.Event(), threading.Event()
    monkeypatch.setattr("tools.mcp.manager.discover_mcp_tools", lambda: release.wait(30))
    monkeypatch.setattr("tools.mcp.manager.get_mcp_status", list)
    runner = _Runner([(name, home)])

    def build_agent():
        with gateway_run._profile_runtime_scope(home):
            _load_tools(SimpleNamespace(quiet_mode=True, _emit_status=lambda _: waiting.set()), ["todo"], None)

    # Serving queues the profile before adapters start. A first request can start discovery itself.
    queue_mcp_discovery([(name, home)])
    builder = asyncio.create_task(asyncio.to_thread(build_agent))
    try:
        assert await asyncio.to_thread(waiting.wait, 10)
        start_mcp_discovery(runner, [(name, home)])  # _after_profiles_added schedules the same home
        mcp_startup.interrupt_boot_mcp_discovery()
        release.set()
        with pytest.raises(InterruptedError):
            await asyncio.wait_for(builder, timeout=10)
    finally:
        release.set()
        await asyncio.gather(builder, *getattr(runner, "_background_tasks", ()), return_exceptions=True)


@pytest.mark.asyncio
async def test_old_batch_cannot_start_a_readded_profile(profile_homes, monkeypatch):
    seen = []
    monkeypatch.setattr("tools.mcp.manager.discover_mcp_tools", lambda: seen.append(get_hermes_home()))
    home = profile_homes[0][1]
    stale = queue_mcp_discovery(profile_homes[:1])
    mcp_startup.stop_boot_mcp_discovery(hermes_home_key(home))
    replacement = queue_mcp_discovery(profile_homes[:1])
    await _run_queued(stale)
    before = list(seen)
    await _run_queued(replacement)
    assert before == [] and seen == [home]


@pytest.mark.asyncio
async def test_slow_sibling_finishing_preserves_readded_profiles_wait_and_shutdown(profile_homes, monkeypatch):
    home = profile_homes[0][1]
    key = hermes_home_key(home)
    sibling, release, started = threading.Event(), threading.Event(), threading.Event()
    first = threading.Event()
    stopped = []

    def discover():
        if get_hermes_home() != home:
            sibling.wait(30)
        elif not first.is_set():
            first.set()
        else:
            started.set()
            release.wait(30)
            stopped.append(mcp_startup.discovery_stopped())

    def wait():
        with gateway_run._profile_runtime_scope(home):
            return mcp_startup.wait_for_boot_mcp_discovery(lambda _: None, stopped=lambda: True)

    monkeypatch.setattr("tools.mcp.manager.discover_mcp_tools", discover)
    monkeypatch.setattr("tools.mcp.manager.get_mcp_status", list)
    monkeypatch.setattr(mcp_startup, "_WAIT_NOTICE_AFTER_S", 0)
    batch = asyncio.create_task(_run_queued(queue_mcp_discovery(profile_homes[:2])))
    try:
        assert await asyncio.to_thread(first.wait, 10)
        thread = mcp_startup._mcp_discovery_thread.get(key)
        if thread is not None:
            await asyncio.to_thread(thread.join, 10)
            assert not thread.is_alive()
        mcp_startup.stop_boot_mcp_discovery(key)
        replacement = asyncio.create_task(_run_queued(queue_mcp_discovery(profile_homes[:1])))
        try:
            assert await asyncio.to_thread(started.wait, 10)
            sibling.set()
            await asyncio.wait_for(batch, 10)
            allowed = await asyncio.to_thread(wait)
            mcp_startup.interrupt_boot_mcp_discovery()
        finally:
            release.set()
            await replacement
        assert (allowed, stopped) == (False, [True])
    finally:
        sibling.set()
        await batch


@pytest.mark.parametrize("ends", ["after the interrupt", "as the interrupt lands"])
def test_an_interrupted_discovery_leaves_no_interrupt_on_its_thread_ident(monkeypatch, ends):
    """The OS gives the ident to a later thread, whose first command then ended as "[Command interrupted]"."""
    from tools import context

    release, saw = threading.Event(), []

    def discover():
        release.wait(30)
        saw.append(context.is_interrupted())

    queued = mcp_startup.queue_boot_mcp_discovery({"home": mcp_startup.BootDiscovery(discover)})
    thread = mcp_startup.start_boot_mcp_discovery("home", queued["home"])
    ident, set_interrupt = thread.ident, context.set_interrupt

    def discovery_ends_first(active, *args, **kwargs):
        if active:
            release.set()
            if not mcp_startup._mcp_discovery_lock.locked():  # held, the discovery cannot leave its slot
                thread.join(10)
                assert not thread.is_alive()
        set_interrupt(active, *args, **kwargs)

    if ends == "as the interrupt lands":
        monkeypatch.setattr(context, "set_interrupt", discovery_ends_first)
    try:
        mcp_startup.interrupt_boot_mcp_discovery()
        release.set()
        thread.join(10)
        assert not thread.is_alive()
        assert not context.is_thread_interrupted(ident)
        if ends == "after the interrupt":
            assert saw == [True]  # the discovery itself was still told to stop
    finally:
        release.set()
        set_interrupt(False, ident)


def test_boot_warns_for_missing_config_without_skipping_discovery(profile_homes, monkeypatch, caplog):
    from gateway.run_mcp_startup import _discover

    seen = []
    monkeypatch.setattr(mcp_startup, "_missing_config_warned", set())
    monkeypatch.setattr(mcp_startup, "_discover_mcp_tools_without_interactive_oauth",
                        lambda: seen.append(get_hermes_home()))
    for name, home in profile_homes[:2]:
        _discover(name, home)
        _discover(name, home)
    assert seen == [home for _, home in profile_homes[:2] for _ in range(2)]
    warnings = [r.message for r in caplog.records if "No mcp_servers" in r.message]
    assert len(warnings) == 2
    assert "p0" in warnings[0] and "p1" in warnings[1]
