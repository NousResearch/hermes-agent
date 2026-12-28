"""A host gateway that booted with ONE profile comes up standalone (``SINGLE_PROFILE_REASON``), and
multiplexing is settled once per boot. A profile created afterwards (Desktop's New Agent, ``hermes
profile create``) was then never served: every ticket the Desktop minted for it through the host's
control socket was refused, so its sessions, chat and Delete all failed with "Invalid gateway ticket
response" (#141623). The creator's ``rescan-profiles`` signal (and the 30 s watcher) must start serving
it from the SAME process: no restart, no drain, and unscoped secret reads fail closed from then on.
"""
import asyncio
import os
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_constants
from agent.secret_scope import is_multiplex_active
from gateway.config import GatewayConfig
from gateway.run import GatewayRunner
from gateway.run_bootstrap import _start_gateway_start_cron_and_housekeeping
from gateway.status import flush_runtime_status, write_runtime_status
from hermes_cli import gateway_migrate as gm
from hermes_cli.gateway_multiplex_mode import SINGLE_PROFILE_REASON


@pytest.fixture
def standalone_host(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    (home / "profiles").mkdir(parents=True)
    (home / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("GATEWAY_MULTIPLEX_PROFILES", raising=False)
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    # The migration preflight's service-manager probes: nothing else on this host runs a gateway.
    monkeypatch.setattr(gm, "_installed_services", lambda _home: [])
    monkeypatch.setattr(gm, "_live_gateway_pid", lambda _home: None)
    monkeypatch.setattr(gm, "_host_supports_migration", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "launch-key")
    runner = GatewayRunner(GatewayConfig(multiplex_profiles=False))
    runner._running = True
    runner.session_runtime_descriptor = {"state": "ready", "served_profiles": [], "capabilities": []}
    runner.session_ticket_store = None
    restarts = []
    runner.request_restart = lambda **kw: restarts.append(kw) or True
    write_runtime_status(gateway_state="running", multiplex_standalone_reason=SINGLE_PROFILE_REASON,
                         served_profiles=[])
    flush_runtime_status()
    yield runner, home, restarts
    from gateway.runtime_ownership import process_ownership
    for profile in (home / "profiles").iterdir():
        process_ownership.release(profile.resolve())


async def _rescan(home, runner):
    """The creator's ``rescan-profiles`` ask. The verb waits 5 s for the reconcile, so on a loaded host it
    can answer ``pending`` while the reconcile it started still runs (an added profile's startup work
    included): then await that reconcile's own result, or its error, instead of the 5 s snapshot."""
    from gateway import control_socket
    from tests.waiting import async_wait_until
    real_reconcile = runner.reconcile_served_profiles
    finished = []

    async def recorded(**kwargs):
        ours = kwargs.get("reason") == "control-socket"  # not the 30 s watcher's
        try:
            result = await real_reconcile(**kwargs)
        except Exception as exc:
            if ours:
                finished.append(exc)
            raise
        if ours:
            finished.append(result)
        return result

    runner.reconcile_served_profiles = recorded
    try:
        answer = await asyncio.to_thread(control_socket.rescan_gateway_profiles, home)
        if answer.get("pending"):
            await async_wait_until(lambda: finished, what="the pending rescan's reconcile to finish")
            if isinstance(finished[0], Exception):
                raise finished[0]
            answer = {"multiplex": bool(getattr(runner.config, "multiplex_profiles", False)), **finished[0]}
    finally:
        del runner.reconcile_served_profiles
    return answer


def _mkprofile(home, name):
    d = home / "profiles" / name
    d.mkdir()
    (d / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    return d


@pytest.mark.asyncio
async def test_rescan_retires_chronos_identity_fallback(standalone_host, monkeypatch):
    from cron.scheduler_provider import InProcessCronScheduler
    from plugins.cron_providers.chronos import ChronosCronScheduler

    runner, home, _ = standalone_host
    provider = ChronosCronScheduler()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: provider)
    monkeypatch.setattr("gateway.run._start_gateway_housekeeping", lambda *a, **kw: None)
    monkeypatch.setattr(provider, "reconcile", provider._note_identity_rejected)
    starts = []
    ready = threading.Event()

    def record(self, stop_event, **kw):
        starts.append(stop_event)
        ready.set()

    monkeypatch.setattr(InProcessCronScheduler, "start", record)
    housekeeping_stop, _, thread, _ = _start_gateway_start_cron_and_housekeeping(runner)
    thread.join(5)
    assert ready.wait(5)
    ready.clear()
    _mkprofile(home, "worker")
    await runner._reconcile_cron_scheduler()
    assert ready.wait(5)
    old, new = starts
    assert old.is_set(), "Chronos fallback still polling the launch profile"
    assert not new.is_set() and not housekeeping_stop.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling", ["served", "standalone", "first-start-fails"])
async def test_external_cron_gateway_starts_the_builtin_ticker_once_a_second_profile_exists(
        standalone_host, monkeypatch, sibling):
    """Once a second profile exists no process arms the external provider any more, a standalone
    sibling included. A gateway that booted on it ran no ticker, so new and edited jobs had no trigger
    until a restart; the creator's rescan now starts the built-in ticker in place, whether or not the
    gateway then multiplexes, and cancels the triggers armed before. A ticker that fails to start
    leaves the external provider in place, so the next rescan retries."""
    import gateway.run_bootstrap as bootstrap
    from cron import jobs
    from cron.scheduler_provider import CronScheduler, InProcessCronScheduler

    runner, home, restarts = standalone_host

    class _External(CronScheduler):
        @property
        def name(self):
            return "chronos"

        def __init__(self):
            self.unregistered = []

        def start(self, stop_event, **kw):
            pass  # arms its triggers and returns: no ticker thread stays alive

        def unregister_job(self, job_id):
            self.unregistered.append(job_id)

    external = _External()
    job_id = jobs.create_job(prompt="p", schedule="every 1h")["id"]
    returned = threading.Thread(target=lambda: None)
    returned.start()
    returned.join()
    runner._cron_provider, runner._cron_thread, runner._cron_ticker_stop = external, returned, threading.Event()
    started = []

    def _start(_runner, provider, stop, homes):
        if sibling == "first-start-fails" and not started:
            started.append(None)
            raise RuntimeError("can't start new thread")
        started.append((provider, stop, homes))
        return "ticker"

    monkeypatch.setattr(bootstrap, "_start_cron_ticker", _start)

    await runner.reconcile_served_profiles(reason="control-socket")
    assert runner._cron_provider is external and started == []  # one profile: Chronos stays

    worker = _mkprofile(home, "worker")
    if sibling == "standalone":
        (worker / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
        runner._draining = True
        await runner._reconcile_cron_scheduler()
        assert started == []
        runner._draining = False

        async def watch_once():
            runner._running = False
            return False

        monkeypatch.setattr(runner, "_multiplex_for_added_profile", watch_once)
        await asyncio.wait_for(runner._profile_reconcile_watcher(interval=0), timeout=5)
    else:
        await runner.reconcile_served_profiles(reason="control-socket")
    if sibling == "first-start-fails":
        assert runner._cron_provider is external and runner._cron_thread is returned
        await runner.reconcile_served_profiles(reason="control-socket")
        started.pop(0)
    for thread in threading.enumerate():
        if thread.name == "cron-disarm-external":
            thread.join(5)

    assert runner._multiplex_on() is (sibling != "standalone")
    assert isinstance(runner._cron_provider, InProcessCronScheduler)
    assert runner._cron_thread == "ticker"
    [(provider, stop, _homes)] = started
    assert provider is runner._cron_provider and stop is runner._cron_ticker_stop
    assert external.unregistered == [job_id]
    assert restarts == []


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_transport_can_reread_gateway_topology_without_reconnecting(standalone_host):
    from gateway.config import Platform, PlatformConfig
    from gateway.platforms.plugin import PluginAdapter

    class Listener:
        async def connect(self, dispatch, *, report_failure, is_reconnect, gateway_topology=None):
            self.read = gateway_topology
            self.fail = report_failure
            return True

        async def disconnect(self):
            pass

    runner, home, _ = standalone_host
    transport = Listener()
    adapter = PluginAdapter(PlatformConfig(enabled=True), Platform.TELEGRAM, transport)
    runner._wire_adapter_handlers(adapter, fatal_error_handler=lambda _adapter: None)
    assert await adapter.connect()
    read = transport.read
    assert read is not None
    initial = await read()
    assert initial.primary_profile == "default" and initial.multiplexed is False
    bot = _mkprofile(home, "news")
    assert "news" in (await runner.reconcile_served_profiles())["added"]
    multi = await read()
    assert multi.primary_profile == "default" and multi.multiplexed is True
    assert initial.multiplexed is False and multi.revision > initial.revision
    await runner.reconcile_served_profiles()
    assert await read() == multi

    secondary = PluginAdapter(PlatformConfig(enabled=True), Platform.DISCORD, Listener())
    runner._configure_profile_adapter(secondary, "news", Platform.DISCORD)
    assert await secondary.connect()
    peer = await secondary.transport.read()
    assert peer.primary_profile == "default" and peer.multiplexed is True
    await secondary.disconnect()
    assert await secondary.transport.read() is None

    shutil.rmtree(bot)
    assert "news" in (await runner.reconcile_served_profiles())["removed"]
    after = await read()
    assert after.multiplexed is True and after.revision > multi.revision
    await adapter.disconnect()
    assert await read() is None
    assert await adapter.connect(is_reconnect=True)
    assert await read() is None and (await transport.read()).multiplexed is True
    await transport.fail("listener stopped", retryable=False)
    assert await transport.read() is None
    await adapter.disconnect()


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
async def test_gateway_topology_reader_retires_on_failed_connect(standalone_host, raises):
    from gateway.config import Platform, PlatformConfig
    from gateway.platforms.plugin import PluginAdapter

    class Listener:
        async def connect(self, dispatch, *, report_failure, is_reconnect, gateway_topology=None):
            self.read = gateway_topology
            self.initial = await gateway_topology()
            if raises:
                raise OSError("bind failed")
            return False

    runner, _, _ = standalone_host
    transport = Listener()
    adapter = PluginAdapter(PlatformConfig(enabled=True), Platform.TELEGRAM, transport)
    runner._wire_adapter_handlers(adapter)
    if raises:
        with pytest.raises(OSError, match="bind failed"):
            await adapter.connect()
    else:
        assert not await adapter.connect()
    assert transport.initial.primary_profile == "default"
    assert await transport.read() is None


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_profile_created_after_a_single_profile_boot_is_served_without_a_restart(standalone_host):
    """End to end through the creator's real signal: the control socket's ``rescan-profiles`` verb."""
    from gateway import control_socket
    from gateway.run_bootstrap import _start_gateway_start_control_socket

    runner, home, restarts = standalone_host
    server = await _start_gateway_start_control_socket(runner)
    assert server is not None
    try:
        answer = await asyncio.to_thread(control_socket.rescan_gateway_profiles, home)
        assert answer["multiplex"] is False and not is_multiplex_active()

        bot = _mkprofile(home, "daily-news-bot")
        (bot / ".env").write_text("OPENAI_API_KEY=bot-own-key\n", encoding="utf-8")
        answer = await _rescan(home, runner)
        assert answer["multiplex"] is True
        assert answer["added"] == ["daily-news-bot"]
        assert answer["served_profiles"] == ["default", "daily-news-bot"]
        assert restarts == [] and not runner._draining
        # The new profile reads its own credentials and never borrows the launch profile's env.
        assert is_multiplex_active()
        from agent.secret_scope import UnscopedSecretError, get_secret
        from gateway.run import _profile_runtime_scope
        with _profile_runtime_scope(bot.resolve()):
            assert get_secret("OPENAI_API_KEY") == "bot-own-key"
        # The default profile's next message goes through the production handler the switch re-wired.
        seen = []

        async def fake_handle(event):
            seen.append(get_secret("OPENAI_API_KEY"))

        runner._handle_message = fake_handle
        source = SimpleNamespace(platform=None, profile=None, chat_id="1", user_id="u")
        await runner._primary_message_handler()(SimpleNamespace(source=source))
        assert seen == ["launch-key"]
        with pytest.raises(UnscopedSecretError):
            get_secret("OPENAI_API_KEY")

        # Deleting it again unserves it in place; the host keeps running.
        shutil.rmtree(bot)
        answer = await _rescan(home, runner)
        assert answer["removed"] == ["daily-news-bot"] and answer["served_profiles"] == ["default"]
        assert restarts == []
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_a_blocked_new_profile_is_served_once_the_blocker_clears(standalone_host, monkeypatch):
    """A preflight blocker (the new profile still runs its own gateway) keeps the host standalone. It
    is not latched: the next rescan after the blocker clears serves the profile."""
    runner, home, restarts = standalone_host
    _mkprofile(home, "coder")
    own = {"coder": True}
    monkeypatch.setattr(gm, "_live_gateway_pid", lambda h: os.getpid() if own.get(
        hermes_constants.profile_name_for_home(h)) else None)
    result = await runner.reconcile_served_profiles(reason="watcher")
    assert result["multiplex"] is False and not is_multiplex_active()

    own["coder"] = False
    result = await runner.reconcile_served_profiles(reason="watcher")
    assert result["added"] == ["coder"] and restarts == []


@pytest.mark.asyncio
async def test_auto_multiplex_migration_false_keeps_a_single_profile_boot_standalone(standalone_host):
    """``gateway.auto_multiplex_migration: false`` on the default profile opts out of the in-place
    switch: a second profile stays unserved by this process on the creator's signal and the watcher, and
    setting the key back to true converges on the next rescan without a restart."""
    runner, home, restarts = standalone_host
    (home / "config.yaml").write_text(
        "model: {default: m}\ngateway:\n  auto_multiplex_migration: false\n", encoding="utf-8")
    _mkprofile(home, "coder")
    for reason in ("control-socket", "watcher"):
        result = await runner.reconcile_served_profiles(reason=reason)
        assert result["multiplex"] is False and result["served_profiles"] == ["default"]
    assert not is_multiplex_active() and not runner.config.multiplex_profiles

    (home / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    result = await runner.reconcile_served_profiles(reason="watcher")
    assert result["added"] == ["coder"] and is_multiplex_active() and restarts == []


def test_launch_profile_work_on_a_standalone_host_binds_its_scope_once_a_second_home_is_hosted(standalone_host):
    """Desktop's ``profiles.create`` hosts the new home before any rescan: from then on unscoped
    secret reads fail closed, so the launch profile's own ``session.create`` (owner dispatch on a
    still-standalone gateway) must bind the launch scope, not crash with UnscopedSecretError."""
    from types import SimpleNamespace

    from agent.secret_scope import get_secret
    from gateway.session_authorities import owner_scope
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting

    runner, home, _restarts = standalone_host
    activate_multi_profile_hosting()
    with owner_scope(SimpleNamespace(runner=runner, profile_id=str(home))):
        assert get_secret("XAI_API_KEY") is None


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_the_single_profile_switch_hashes_the_launch_profile_off_the_loop(standalone_host, monkeypatch):
    """The switch hashes the launch profile before it arms multiplexing, off the loop (#153063), and
    counts the profiles (a ``config.yaml`` stat each) off the loop too (#165417)."""
    from gateway import run_profile_reconcile as reconcile_mod
    from hermes_cli import profiles

    runner, home, _restarts = standalone_host
    loop_thread = threading.get_ident()
    seen = []
    real = reconcile_mod.profile_serve_signature

    def spy(profile_home):
        seen.append((threading.get_ident(), profile_home))
        return real(profile_home)

    monkeypatch.setattr(reconcile_mod, 'profile_serve_signature', spy)
    real_standalone = profiles.profile_is_standalone
    monkeypatch.setattr(profiles, 'profile_is_standalone',
                        lambda h: seen.append((threading.get_ident(), h)) or real_standalone(h))
    _mkprofile(home, 'daily-news-bot')
    result = await runner.reconcile_served_profiles(reason='control-socket')

    assert result.get('multiplex', True) and result['added'] == ['daily-news-bot'], result
    assert any(Path(h).resolve() == home.resolve() for _t, h in seen), 'the launch profile was not hashed'
    assert all(t != loop_thread for t, _h in seen), 'a profile was hashed or stat()ed on the event loop thread'
