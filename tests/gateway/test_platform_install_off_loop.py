"""A platform's lazy dependency install never runs on the gateway event loop (#125607).

``ensure_deps_fn`` (Telegram: ``check_telegram_requirements`` -> ``pm.ensure_import`` ->
``sync_venv``) can take minutes. Run inline from ``_create_adapter`` it froze the loop until the
liveness watchdog exited the gateway with code 75.
"""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platform_registry import PlatformEntry, platform_registry
from gateway.platforms.base import BasePlatformAdapter
from gateway.run import GatewayRunner
from tests.waiting import async_wait_until
from hermes_constants import get_hermes_home


@pytest.mark.asyncio
@pytest.mark.parametrize("install_ok", [True, False])
async def test_install_runs_off_loop_and_is_not_retried_on_it(tmp_path, monkeypatch, install_ok):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    loop = asyncio.get_running_loop()
    loop_answered = threading.Event()
    installs = []

    def ensure_deps():
        # The install finishes only once the event loop has run a callback while it was in progress:
        # an install on the loop thread can never see that happen.
        installs.append(threading.get_ident())
        loop.call_soon_threadsafe(loop_answered.set)
        return loop_answered.wait(timeout=5) and install_ok

    adapter = MagicMock()
    monkeypatch.setitem(platform_registry._entries, "slowdeps", PlatformEntry(
        name="slowdeps", label="Slowdeps", adapter_factory=lambda cfg: adapter,
        check_fn=lambda: False, ensure_deps_fn=ensure_deps, source="plugin"))
    platform = Platform("slowdeps")
    runner = GatewayRunner(GatewayConfig(platforms={platform: PlatformConfig(enabled=True, token="t")},
                                         sessions_dir=tmp_path / "sessions"))

    created = await runner._create_adapter_off_loop_deps(platform, PlatformConfig(enabled=True))

    assert loop_answered.is_set(), "the event loop was blocked for the whole dependency install"
    assert len(installs) == 1, "the install was re-run on the event loop by create_adapter"
    assert installs[0] != threading.get_ident()
    assert (created is adapter) is install_ok


class _Adapter(BasePlatformAdapter):
    takeover_seen: dict = {}
    other_check_seen: dict = {}

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        _Adapter.takeover_seen[self.platform.value] = self._platform_lock_takeover_allowed
        if "faildeps" in platform_registry._entries:  # another platform's check, from inside this connect
            _Adapter.other_check_seen[self.platform.value] = await asyncio.to_thread(
                platform_registry.ensure_deps, "faildeps")
        self._mark_connected()
        return True

    async def disconnect(self) -> None:
        self._mark_disconnected()

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        raise NotImplementedError

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


def _boot_with_slow_install(tmp_path, monkeypatch, extra=()):
    """A gateway booting ``slowdeps`` (its install blocks until ``release``) and ``healthydeps``."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    release, installed, installs = threading.Event(), threading.Event(), []

    def ensure_deps():
        installs.append(True)
        release.wait(timeout=5)  # an install still running when boot finishes
        installed.set()
        return True

    for name, check, ensure in (("slowdeps", installed.is_set, ensure_deps), ("healthydeps", lambda: True, None),
                                *extra):
        monkeypatch.setitem(platform_registry._entries, name, PlatformEntry(
            name=name, label=name, check_fn=check, ensure_deps_fn=ensure, source="plugin",
            adapter_factory=lambda cfg, n=name: _Adapter(PlatformConfig(enabled=True, token="t"), Platform(n))))
    slow, healthy = Platform("slowdeps"), Platform("healthydeps")
    runner = GatewayRunner(GatewayConfig(
        platforms={slow: PlatformConfig(enabled=True, token="t"), healthy: PlatformConfig(enabled=True, token="t")},
        sessions_dir=tmp_path / "sessions"))
    monkeypatch.setattr(runner, "_start_secondary_profile_adapters", AsyncMock(return_value=0))
    _Adapter.takeover_seen, _Adapter.other_check_seen = {}, {}
    return runner, release, installed, installs, slow, healthy


@pytest.mark.asyncio
async def test_boot_serves_other_platforms_while_one_installs_its_dependencies(tmp_path, monkeypatch):
    """#147606: boot built the platforms one by one and connected none before the last, so one
    platform's dependency install (up to uv's 30-minute timeout on a slow link) held every other
    platform offline. The install now runs in the background; its platform starts once it lands,
    with boot's ``--replace`` authority for that first connect. Its verdict is for its own adapter
    build only: another platform's dependency check made from inside the connect still runs."""
    runner, release, installed, installs, slow, healthy = _boot_with_slow_install(
        tmp_path, monkeypatch, extra=(("faildeps", lambda: False, None),))
    runner._platform_lock_takeover_on_start = True  # `gateway run --replace`

    await asyncio.wait_for(runner.start(), timeout=60)

    assert not installed.is_set(), "boot waited for the dependency install before serving the other platforms"
    assert healthy in runner.adapters and slow in runner._failed_platforms
    release.set()
    await asyncio.wait_for(asyncio.gather(*runner._deferred_install_tasks), timeout=30)
    assert installs == [True], "the install ran again"
    assert slow in runner.adapters and slow not in runner._failed_platforms
    assert _Adapter.takeover_seen == {"healthydeps": True, "slowdeps": True}
    assert _Adapter.other_check_seen == {"healthydeps": False, "slowdeps": False}, \
        "the deferred install's verdict answered another platform's dependency check"
    await runner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("resume_mid_install", [False, True])
async def test_platform_paused_during_its_boot_install_stays_paused(tmp_path, monkeypatch, resume_mid_install):
    """`/platforms pause` on a platform still installing: the finished install neither connects it nor
    drops its queue slot; `/platforms resume` then starts it. Resumed mid-install, the reconnect watcher
    leaves it to the install still running (no second install) and the install starts it."""
    runner, release, _installed, installs, slow, _healthy = _boot_with_slow_install(tmp_path, monkeypatch)
    await asyncio.wait_for(runner.start(), timeout=60)

    def command(text):
        return runner._handle_platform_command(SimpleNamespace(content=text))

    await command("/platforms pause slowdeps")
    assert runner._failed_platforms[slow]["paused"]
    if resume_mid_install:
        await command("/platforms resume slowdeps")
        await runner._reconnect_failed_platform(slow, time.monotonic())  # a watcher tick during the install
        assert installs == [True], "the watcher ran a second install beside the running one"
    release.set()
    await asyncio.wait_for(asyncio.gather(*runner._deferred_install_tasks), timeout=30)
    if not resume_mid_install:
        assert slow not in runner.adapters, "a paused platform was connected"
        assert runner._failed_platforms[slow]["paused"] and runner._failed_platforms[slow]["next_retry"] == float("inf")
        await command("/platforms resume slowdeps")
        await runner._reconnect_failed_platform(slow, time.monotonic())
    assert slow in runner.adapters and slow not in runner._failed_platforms
    assert installs == [True]
    await runner.stop()


@pytest.mark.asyncio
async def test_secondary_boot_install_waits_for_the_background_primary_install(tmp_path, monkeypatch):
    """Boot's inline secondary-profile install shares the lock the launch profile's background install
    holds: run beside it, the dependency lock would refuse it after 10 s and park the platform for good."""
    sec_installed = threading.Event()
    sec_installs = []

    def sec_ensure():
        sec_installs.append(installed.is_set())
        if installs and not installed.is_set():
            return False  # the shared dependency lock is busy with the other install: refused
        sec_installed.set()
        return True

    runner, release, installed, installs, _slow, _healthy = _boot_with_slow_install(
        tmp_path, monkeypatch, extra=(("secdeps", sec_installed.is_set, sec_ensure),))
    sec, home = Platform("secdeps"), tmp_path / "profile-b"
    home.mkdir()
    runner._served_profile_signatures = {}
    profile_cfg = GatewayConfig(platforms={sec: PlatformConfig(enabled=True, token="t")})
    monkeypatch.setattr(runner, "_load_secondary_profile_config", AsyncMock(return_value=profile_cfg))

    async def secondaries():
        return await runner._start_secondary_profiles_parallel(
            "default", [("profile-b", home)], {}, set(), lambda h: ("sig",), RuntimeError)

    monkeypatch.setattr(runner, "_start_secondary_profile_adapters", secondaries)
    start = asyncio.ensure_future(runner.start())
    # The secondary reaches its install (refused) or the shared lock while the primary's install runs.
    await async_wait_until(lambda: installs and (sec_installs or getattr(runner._deferred_install_lock, "_waiters", None)),
                           what="the secondary install reaching the dependency lock")
    release.set()
    await asyncio.wait_for(start, timeout=60)
    await asyncio.wait_for(asyncio.gather(*runner._deferred_install_tasks), timeout=30)
    assert sec_installs == [True], "the secondary install ran beside the primary's and was refused"
    assert sec in runner._profile_adapters["profile-b"]
    await runner.stop()


@pytest.mark.asyncio
async def test_healthy_secondary_does_not_wait_for_the_background_primary_install(tmp_path, monkeypatch):
    """A secondary platform with nothing to install never takes the boot install lock: startup (which
    awaits every secondary's preparation before opening the inbound gate) finishes while the launch
    profile's install still runs."""
    runner, release, installed, _installs, _slow, healthy = _boot_with_slow_install(tmp_path, monkeypatch)
    home = tmp_path / "profile-b"
    home.mkdir()
    runner._served_profile_signatures = {}
    profile_cfg = GatewayConfig(platforms={healthy: PlatformConfig(enabled=True, token="t2")})
    monkeypatch.setattr(runner, "_load_secondary_profile_config", AsyncMock(return_value=profile_cfg))

    async def secondaries():
        return await runner._start_secondary_profiles_parallel(
            "default", [("profile-b", home)], {}, set(), lambda h: ("sig",), RuntimeError)

    monkeypatch.setattr(runner, "_start_secondary_profile_adapters", secondaries)
    try:
        await asyncio.wait_for(runner.start(), timeout=60)
        assert not installed.is_set(), "startup waited for the launch profile's install"
        assert runner._running and healthy in runner._profile_adapters["profile-b"]
    finally:
        release.set()
    await asyncio.wait_for(asyncio.gather(*runner._deferred_install_tasks), timeout=30)
    await runner.stop()


@pytest.mark.asyncio
async def test_resumed_boot_install_platform_refuses_a_bot_another_profile_serves(tmp_path, monkeypatch):
    """Paused during its boot install, then resumed: the watcher starts it as the install would have,
    with the mid-run start's claim check, so a bot a secondary profile took meanwhile gets no second
    consumer."""
    runner, release, _installed, _installs, slow, _healthy = _boot_with_slow_install(tmp_path, monkeypatch)
    await asyncio.wait_for(runner.start(), timeout=60)
    await runner._handle_platform_command(SimpleNamespace(content="/platforms pause slowdeps"))
    other = _Adapter(PlatformConfig(enabled=True, token="t"), slow)
    monkeypatch.setattr(runner, "_adapter_claims",
                        lambda platform, adapter: (("slowdeps", "bot") if platform is slow else None, None))
    runner._profile_adapters["other"] = {slow: other}  # a secondary connected the same bot meanwhile
    release.set()
    await asyncio.wait_for(asyncio.gather(*runner._deferred_install_tasks), timeout=30)
    await runner._handle_platform_command(SimpleNamespace(content="/platforms resume slowdeps"))
    await runner._reconnect_failed_platform(slow, time.monotonic())
    assert slow not in runner.adapters, "a second consumer was connected for a bot another profile serves"
    runner._profile_adapters.pop("other")
    await runner.stop()


def _secondary_profile(runner, tmp_path, monkeypatch, slow, name="profile-b"):
    """Serve ``name`` (multiplexed) with ``slow`` enabled, as boot would; returns its home."""
    runner.config.multiplex_profiles = True
    home = tmp_path / name
    home.mkdir()
    runner._served_profile_signatures, runner._served_profile_homes = {}, {name: home}
    cfg = GatewayConfig(multiplex_profiles=True, platforms={slow: PlatformConfig(enabled=True, token="t")})
    monkeypatch.setattr(runner, "_load_secondary_profile_config", AsyncMock(return_value=cfg))
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda _name: home)
    monkeypatch.setattr("hermes_cli.env_loader.hydrate_profile_secret_sources", lambda _home: None)
    return home


def _secondaries_batch(runner, tmp_path, home):
    return runner._start_secondary_profiles_parallel(
        "default", [("default", tmp_path), ("profile-b", home)], {}, set(), lambda h: ("sig",), RuntimeError)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["plain", "listener_without_route", "disabled_mid_install", "pause_cancelled_mid_boot"])
async def test_secondary_profile_install_does_not_hold_the_boot_batch(tmp_path, monkeypatch, case):
    """#147606 for a multiplexed profile: boot's secondary batch no longer waits for one platform's install.
    Once it lands, the platform's first connect is boot's (a cold connect with ``--replace``, in its profile)
    and reuses the install's verdict (the installer runs once even when its passive check stays False). A
    port binder with no listener of its own and no default one is refused as boot refuses it, and a rescan
    that disables the platform while it installs retires it: it never connects on the config boot read. An
    update pause requested during boot and then cancelled (the production verbs) never strands it: it still
    connects once the gateway runs, as boot would have: the one install's verdict and a cold connect with
    boot's ``--replace`` (asserted after publication)."""
    listener_without_route = case == "listener_without_route"
    runner, release, installed, installs, slow, _healthy = _boot_with_slow_install(tmp_path, monkeypatch)
    home = _secondary_profile(runner, tmp_path, monkeypatch, slow)
    entry = platform_registry._entries["slowdeps"]
    entry.check_fn = lambda: False
    if listener_without_route:
        entry.binds_port_fn = lambda _cfg: True
    connects = []
    connect = _Adapter.connect

    async def observed(self, *, is_reconnect=False):
        connects.append((get_hermes_home().name, is_reconnect, self._platform_lock_takeover_allowed))
        return await connect(self, is_reconnect=is_reconnect)

    monkeypatch.setattr(_Adapter, "connect", observed)
    runner._platform_lock_takeover_on_start = True  # `gateway run --replace`
    try:
        await asyncio.wait_for(_secondaries_batch(runner, tmp_path, home), timeout=10)
        assert not installed.is_set(), "the secondary batch waited for the dependency install"
        runner._platform_lock_takeover_on_start = False  # boot over: only the deferred first connect keeps it
        if case == "pause_cancelled_mid_boot":  # the control socket takes a pause before boot finishes
            from gateway.restart_when_idle import cancel_update_pause, request_service_restart
            monkeypatch.setattr(runner, "_awaitable_work_count", lambda: 1, raising=False)  # waits for idle
            monkeypatch.setattr(runner, "stop", AsyncMock(), raising=False)
            assert request_service_restart(runner) is True
            release.set()
            assert await asyncio.to_thread(installed.wait, 10)
            [deferred] = list(runner._deferred_install_tasks)
            checks: list = []
            abort = runner._startup_should_abort
            monkeypatch.setattr(runner, "_startup_should_abort", lambda: checks.append(1) or abort())
            await async_wait_until(lambda: len(checks) >= 3 or deferred.done(), timeout=10,
                                   what="several readiness checks with the restart pending")
            assert not deferred.done(), "a merely pending restart ended the deferred owner"
            assert cancel_update_pause(runner)["cancelled"] is True
        runner._running = True
        if case == "disabled_mid_install":  # the user disables it in a NEW config read while it installs
            disabled = GatewayConfig(multiplex_profiles=True, platforms={slow: PlatformConfig(enabled=False, token="t")})
            monkeypatch.setattr(runner, "_load_secondary_profile_config", AsyncMock(return_value=disabled))
            monkeypatch.setattr("gateway.config.load_gateway_config", lambda: disabled)
            await asyncio.wait_for(runner._start_one_profile_adapters("profile-b", home, {}), timeout=10)
    finally:
        release.set()
    await asyncio.wait_for(asyncio.gather(*runner._deferred_install_tasks, return_exceptions=True), timeout=30)
    assert installs == [True], "the install ran again"
    if case == "disabled_mid_install":
        assert slow not in runner._profile_adapters.get("profile-b", {}) and connects == []
        assert runner._secondary_platform_states("profile-b").get("slowdeps") != "connected"
    elif listener_without_route:
        assert slow not in runner._profile_adapters.get("profile-b", {}) and connects == []
    else:
        assert slow in runner._profile_adapters["profile-b"]
        assert connects == [("profile-b", False, True)]
        await runner._profile_adapters["profile-b"][slow].disconnect()
    runner._running = False


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["primary_starts_the_same_bot", "profile_unserved_mid_install"])
async def test_deferred_secondary_install_stays_serialized_and_exclusive(tmp_path, monkeypatch, case):
    """A deferred secondary install and the launch profile's deferred start of the same bot: exactly one
    consumer is published, whichever connects first. An unserve during the install keeps the install's turn
    until the installer really returns, so the next queued install never runs beside it."""
    second_ran_beside = []
    running = threading.Event()

    def second_install():
        second_ran_beside.append(running.is_set())
        return False

    runner, release, installed, installs, slow, _healthy = _boot_with_slow_install(
        tmp_path, monkeypatch, extra=(("anotherdeps", lambda: False, second_install),))
    home = _secondary_profile(runner, tmp_path, monkeypatch, slow)
    entered = threading.Event()

    def install():
        running.set()
        entered.set()
        installs.append(True)
        release.wait(timeout=10)
        running.clear()
        installed.set()
        return True

    platform_registry._entries["slowdeps"].ensure_deps_fn = install
    gate, primary_connecting = asyncio.Event(), asyncio.Event()
    connect = _Adapter.connect

    async def held_primary(self, *, is_reconnect=False):
        if not getattr(self, "_hermes_profile_name", None):  # the launch profile's connect waits mid-flight
            primary_connecting.set()
            await gate.wait()
        return await connect(self, is_reconnect=is_reconnect)

    monkeypatch.setattr(_Adapter, "connect", held_primary)
    try:
        if case == "primary_starts_the_same_bot":
            pcfg = runner.config.platforms[slow]
            await runner._prepare_primary_adapter(slow, pcfg, runner._primary_build_print(slow, pcfg),
                                                  defer_install=True)
        await asyncio.wait_for(_secondaries_batch(runner, tmp_path, home), timeout=10)
        assert await asyncio.to_thread(entered.wait, 10)
        runner._running = True
        if case == "profile_unserved_mid_install":
            await runner._defer_secondary_install("other", tmp_path, Platform("anotherdeps"),
                                                  PlatformConfig(enabled=True, token="t2"), None)
            await runner._unserve_profile("profile-b", home)
        release.set()
        if case == "primary_starts_the_same_bot":  # hold the launch profile mid-connect while the secondary
            # reaches its own start, or let it go once the secondary already won the bot
            await async_wait_until(lambda: slow in runner._profile_adapters.get("profile-b", {}) or (
                primary_connecting.is_set() and slow not in runner._profile_failed_platforms.get("profile-b", {})),
                timeout=20, what="the secondary's start finishing, beside or before the launch profile's")
            await asyncio.sleep(0)
        gate.set()
        await asyncio.wait_for(asyncio.gather(*runner._deferred_install_tasks, return_exceptions=True), timeout=30)
        if case == "primary_starts_the_same_bot":
            consumers = [a for a in (runner.adapters.get(slow), runner._profile_adapters.get("profile-b", {}).get(slow))
                         if a is not None]
            assert len(consumers) == 1, "one bot got two consumers"
        else:
            assert second_ran_beside == [False], "the next install ran beside one still installing"
    finally:
        release.set()
        gate.set()
        runner._running = False
