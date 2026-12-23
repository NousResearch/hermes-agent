"""MCP servers connect beside the gateway's start, and an agent waits only for its own profile's."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from agent.agent_init import _load_tools
from agent.secret_scope import is_multiplex_active, set_multiplex_active
from gateway import run as gateway_run
from gateway.run_bootstrap import _start_gateway_run_runner
from hermes_constants import get_hermes_home


class _Runner:
    should_exit_cleanly, _running = False, True
    _retain_background_task = gateway_run.GatewayRunner._retain_background_task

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
