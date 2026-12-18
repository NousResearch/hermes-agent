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
async def test_secondary_profile_install_does_not_hold_the_boot_batch(tmp_path, monkeypatch):
    """#147606 for a multiplexed profile: boot's secondary batch no longer waits for one platform's
    dependency install; the platform installs in the background and then starts through the secondary
    reconnect, which claim-checks it, in that profile's scope."""
    runner, release, installed, installs, slow, _healthy = _boot_with_slow_install(tmp_path, monkeypatch)
    runner.config.multiplex_profiles = True
    home = tmp_path / "profile-b"
    home.mkdir()
    runner._served_profile_signatures, runner._served_profile_homes = {}, {"profile-b": home}
    profile_cfg = GatewayConfig(multiplex_profiles=True, platforms={slow: PlatformConfig(enabled=True, token="t")})
    monkeypatch.setattr(runner, "_load_secondary_profile_config", AsyncMock(return_value=profile_cfg))
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: profile_cfg)
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: home)
    monkeypatch.setattr("hermes_cli.env_loader.hydrate_profile_secret_sources", lambda home: None)
    try:
        await asyncio.wait_for(runner._start_secondary_profiles_parallel(
            "default", [("default", tmp_path), ("profile-b", home)], {}, set(), lambda h: ("sig",),
            RuntimeError), timeout=3)
        assert not installed.is_set(), "the secondary batch waited for the dependency install"
        assert runner._secondary_platform_states("profile-b").get("slowdeps") != "connected"
        runner._running = True
    finally:
        release.set()
    for _ in range(100):
        if slow in runner._profile_adapters.get("profile-b", {}):
            break
        await asyncio.sleep(0.1)
    assert slow in runner._profile_adapters["profile-b"]
    assert installs == [True], "the install ran again"
    runner._running = False
    await runner._profile_adapters["profile-b"][slow].disconnect()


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
