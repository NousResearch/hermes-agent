"""A plugin screen provider serves a profile's Bot Screen through core's own contracts.

``ctx.register_screen_provider`` puts a :class:`bots.desktop.screen_provider.BotScreenProvider` in
``bots.desktop.screen_registry``; ``bots.desktop.runtime``, ``bots.desktop.thumbnail`` and the
``/api/display/ws`` bridge ask it first and keep their Linux path otherwise. These tests pin the
properties the hook promises:

* per-profile opt-in: a profile the provider does not claim keeps byte-identical core behaviour;
* no provider registered = nothing changes;
* a provider that serves or owns a profile never falls back to core: any failure of it is an error for
  that profile, so a human is never shown (or the agent sent to) a screen other than the one named;
* core names the screen from the provider's ``screen_id`` and binds the profile to it, so profiles that
  share a screen share one takeover;
* core's Host/Origin policy, single-use display ticket and control lease run BEFORE any provider
  stream is opened, and stay authoritative over the bytes that do flow (Take Over still gates input);
* unload / force-reload unregisters.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from pathlib import Path

import pytest

from bots.desktop import lease, runtime, screen_registry, thumbnail
from bots.desktop.screen_provider import BotScreenProvider
from tests.bot_desktop_lease import reset_lease

HOME = "/srv/hermes/bot-a"


class RecordingScreen(BotScreenProvider):
    """A screen that reports exactly what the test tells it to, and records every call."""

    def __init__(self, name="fake-screen", *, serves=(HOME,), running=False, socket=None,
                 status_error=None, thumbnail_url=None, sid=None):
        self._name = name
        self.claimed = set(serves)
        self.running = running
        self.socket = socket
        self.status_error = status_error
        self.thumbnail_url = thumbnail_url
        self.sid = sid
        self.serves_error = None
        self.screen_error = None
        self.calls: list[tuple] = []

    @property
    def name(self):
        return self._name

    def serves(self, profile_key):
        self.calls.append(("serves", profile_key))
        if self.serves_error is not None:
            raise self.serves_error
        return profile_key in self.claimed

    def screen_id(self, profile_key):
        if self.screen_error is not None:
            raise self.screen_error
        return self.sid

    def status(self, profile_key):
        self.calls.append(("status", profile_key))
        if self.status_error is not None:
            raise self.status_error
        return {"running": self.running, "display": "Test Desk", "geometry": "800x600",
                "socket": self.socket}

    def start(self, *, wait_seconds):
        self.calls.append(("start", wait_seconds))
        self.running = True

    def stop(self):
        self.calls.append(("stop",))
        was, self.running = self.running, False
        return was

    def socket_path(self):
        return Path(self.socket) if self.socket and self.running else None

    def thumbnail(self, max_size, quality):
        self.calls.append(("thumbnail", max_size, quality))
        return self.thumbnail_url


class FakeScreen(RecordingScreen):
    """Same, but a screen whose default ``open_rfb()`` is deliberately never used (no socket)."""

    async def open_rfb(self):
        self.calls.append(("open_rfb",))
        raise OSError("this test does not serve frames")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The served profile's home, and the ACTIVE home the registry resolves against."""
    served = tmp_path / "bot-a"
    served.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(served))
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))  # shared screens' leases live here
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]
    yield str(served.resolve())  # /var -> /private/var: the bridge and the lease must agree on the home
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]


def _ctx():
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    return PluginContext(PluginManifest(name="probe-screen", source="user"), PluginManager())


def _register(provider):
    """Register through the public plugin API (the path a plugin's ``register(ctx)`` takes)."""
    return _ctx().register_screen_provider(provider)  # type: ignore[attr-defined]


# -- the hook registers, and the runtime reads through it -------------------------------------------

def test_a_registered_provider_supplies_status_start_and_stop(home):
    fake = FakeScreen(serves=(home,))
    handle = _register(fake)
    try:
        assert screen_registry.active() is fake

        st = runtime.status()
        assert (st.supported, st.running, st.display, st.geometry) == (True, False, "Test Desk", "800x600")
        assert st.placement == "gateway"

        started = runtime.start(wait_seconds=3)
        assert started.running is True and ("start", 3) in fake.calls
        assert runtime.screen_available() is True

        assert runtime.stop() is True
        assert runtime.status().running is False
    finally:
        handle.dispose()
    assert screen_registry.active() is None


def test_a_providers_refusal_reaches_the_caller_as_core_s_own_would(home):
    fake = FakeScreen(serves=(home,))

    def refuse(*, wait_seconds):
        raise RuntimeError("Screen Recording permission is not granted")

    fake.start = refuse  # type: ignore[method-assign]
    handle = _register(fake)
    try:
        with pytest.raises(RuntimeError, match="Screen Recording"):
            runtime.start()
    finally:
        handle.dispose()


# -- per profile ------------------------------------------------------------------------------------

def test_a_profile_the_provider_does_not_claim_keeps_core_behaviour(home):
    fake = FakeScreen(serves=("/srv/hermes/somewhere-else",))
    handle = _register(fake)
    try:
        assert screen_registry.active() is None
        st = runtime.status()  # core's own answer for this profile
        assert st.display is None and st.running is False
        assert runtime.stop() is False
        assert [c for c in fake.calls if c[0] != "serves"] == [], "core never called the provider"
    finally:
        handle.dispose()


def test_several_providers_resolve_deterministically_and_skip_a_raising_serves(home):
    broken = FakeScreen(name="aaa-broken", serves=(home,))

    def boom(profile_key):
        raise RuntimeError("config unreadable")

    broken.serves = boom  # type: ignore[method-assign]
    good = FakeScreen(name="zzz-good", serves=(home,))
    first, second = _register(broken), _register(good)
    try:
        assert screen_registry.active() is good
        assert ("serves", home) in good.calls
    finally:
        first.dispose()
        second.dispose()


# -- fail-safe --------------------------------------------------------------------------------------

def test_a_provider_whose_status_fails_reports_the_failure_not_core_state(home):
    """A claimed profile never silently shows the host's own desktop: the failure is the status."""
    fake = FakeScreen(serves=(home,), status_error=RuntimeError("driver died"))
    handle = _register(fake)
    try:
        st = runtime.status()
        assert st.supported is False and st.running is False
        assert "driver died" in (st.blocker or "")
    finally:
        handle.dispose()


@pytest.fixture
def core_untouched(monkeypatch):
    """Core's own screen paths record a call here; a test asserts the list stayed empty."""
    touched: list[str] = []
    for name in ("_launcher_pid", "published_env", "rfb_socket_path", "sandbox_screen_running",
                 "_reap_orphaned_server"):
        monkeypatch.setattr(runtime, name, lambda *a, _n=name, **k: touched.append(_n) or None)
    return touched


def test_a_provider_failing_stop_is_an_error_not_a_core_fallback(home, caplog, core_untouched):
    """Was: an unexpected stop() error ran core's path. Now the screen the human was shown is the only one
    that may be stopped, so the failure surfaces and core stops nothing."""
    fake = FakeScreen(serves=(home,), running=True)

    def explode():
        raise OSError("socket vanished")

    fake.stop = explode  # type: ignore[method-assign]
    handle = _register(fake)
    try:
        with caplog.at_level("WARNING"), pytest.raises(RuntimeError, match="socket vanished"):
            runtime.stop()
        assert any("failed stop()" in r.getMessage() for r in caplog.records)
        assert core_untouched == []
    finally:
        handle.dispose()


def test_a_provider_failing_start_is_an_error_not_a_core_fallback(home, caplog, core_untouched):
    fake = FakeScreen(serves=(home,))

    def explode(*, wait_seconds):
        raise OSError("no route to the vm")

    fake.start = explode  # type: ignore[method-assign]
    handle = _register(fake)
    try:
        with caplog.at_level("WARNING"), pytest.raises(RuntimeError, match="no route to the vm"):
            runtime.start()
        assert any("failed start()" in r.getMessage() for r in caplog.records)
        assert core_untouched == []
    finally:
        handle.dispose()


def test_a_raising_thumbnail_is_none_with_one_warning_and_never_core(home, caplog, core_untouched):
    """Was: fell back to core's own grab. Now there is no preview rather than a different screen's."""
    fake = FakeScreen(serves=(home,), running=True)

    def grab(max_size, quality):
        raise RuntimeError("grab failed")

    fake.thumbnail = grab  # type: ignore[method-assign]
    handle = _register(fake)
    try:
        with caplog.at_level("WARNING"):
            assert thumbnail.thumbnail_data_url() is None
        assert len([r for r in caplog.records if "failed thumbnail()" in r.getMessage()]) == 1
        assert core_untouched == []
    finally:
        handle.dispose()


def test_a_provider_whose_status_fails_in_thumbnail_is_none_and_never_core(home, caplog, core_untouched):
    fake = FakeScreen(serves=(home,), status_error=RuntimeError("driver died"))
    handle = _register(fake)
    try:
        with caplog.at_level("WARNING"):
            assert thumbnail.thumbnail_data_url() is None
        assert len([r for r in caplog.records if "failed thumbnail()" in r.getMessage()]) == 1
        assert core_untouched == []
    finally:
        handle.dispose()


# -- which screen: screen_id, binding, ownership ----------------------------------------------------

@contextlib.contextmanager
def registered(*providers):
    handles = [_register(p) for p in providers]
    try:
        yield providers[0] if len(providers) == 1 else providers
    finally:
        for handle in handles:
            handle.dispose()


def _other_home(tmp_path, name="bot-b"):
    other = tmp_path / name
    other.mkdir()
    return str(other.resolve())


def test_a_plugin_without_screen_id_keeps_working_as_a_private_screen(home):
    class Legacy(BotScreenProvider):
        name = "legacy"

        def serves(self, profile_key):
            return True

        def status(self, profile_key):
            return {"running": True}

        def start(self, *, wait_seconds):
            pass

        def stop(self):
            return False

        def socket_path(self):
            return None

    with registered(Legacy()):
        assert runtime.screen_provider() is not None
        assert runtime.status().running is True
        assert lease.binding() == lease.ScreenBinding("legacy", None)


@pytest.mark.parametrize("sid, screen", [(None, None), ("vm1", "fake-screen:vm1"), ("host", "host")])
def test_core_names_the_screen_from_the_providers_id(home, sid, screen):
    with registered(FakeScreen(serves=(home,), sid=sid)):
        assert runtime.screen_provider() is not None
        assert lease.binding() == lease.ScreenBinding("fake-screen", screen)


@pytest.mark.parametrize("sid", ["", 5, b"vm"])
def test_an_empty_or_non_string_screen_id_is_an_error_never_private(home, sid, core_untouched):
    with registered(FakeScreen(serves=(home,), sid=sid)):
        with pytest.raises(runtime.ScreenUnavailable, match="screen_id"):
            runtime.screen_provider()
        assert lease.binding() is None
        st = runtime.status()
        assert (st.supported, st.running) == (False, False) and "screen_id" in (st.blocker or "")
        assert core_untouched == []


def test_a_raising_screen_id_is_an_error_for_the_profile(home, core_untouched):
    fake = FakeScreen(serves=(home,), sid="vm1")
    fake.screen_error = RuntimeError("vm list unreadable")
    with registered(fake):
        with pytest.raises(runtime.ScreenUnavailable, match="vm list unreadable"):
            runtime.screen_provider()
        assert runtime.screen_available() is False
        with pytest.raises(RuntimeError, match="vm list unreadable"):
            runtime.start()
        with pytest.raises(RuntimeError, match="vm list unreadable"):
            runtime.stop()
        assert core_untouched == []


@contextlib.contextmanager
def _also_in(monkeypatch, other, provider):
    """Switch to profile ``other``, where the same plugin is registered too (registration is per profile)."""
    monkeypatch.setenv("HERMES_HOME", other)
    handle = _register(provider)
    try:
        yield
    finally:
        handle.dispose()


def test_profiles_on_one_provider_screen_share_a_takeover(home, tmp_path, monkeypatch):
    other = _other_home(tmp_path)
    fake = FakeScreen(serves=(home, other), sid="vm1")
    with registered(fake):
        runtime.screen_provider()
        lease.acquire("human")  # taken over through profile A
        with _also_in(monkeypatch, other, fake):
            with pytest.raises(lease.HumanHasControl, match="human has taken over"):
                runtime.agent_admission()
            assert lease.human_holds()


def test_profiles_on_different_ids_or_private_screens_stay_independent(home, tmp_path, monkeypatch):
    other = _other_home(tmp_path)
    fake = FakeScreen(serves=(home, other), sid="vm1")
    with registered(fake):
        runtime.screen_provider()
        lease.acquire("human")
        fake.sid = "vm2"
        with _also_in(monkeypatch, other, fake):
            assert runtime.agent_admission()


def test_the_owner_failing_serves_is_an_error_never_a_fallback(home, core_untouched):
    fake = FakeScreen(serves=(home,), sid="vm1")
    with registered(fake):
        runtime.screen_provider()  # now the owner
        fake.serves_error = RuntimeError("config unreadable")
        with pytest.raises(runtime.ScreenUnavailable, match="config unreadable"):
            runtime.screen_provider()
        st = runtime.status()
        assert (st.supported, st.running) == (False, False) and "config unreadable" in (st.blocker or "")
        assert runtime.screen_available() is False
        for call in (runtime.start, runtime.stop):
            with pytest.raises(RuntimeError, match="config unreadable"):
                call()
        assert thumbnail.thumbnail_data_url() is None
        assert core_untouched == []
        assert lease.binding() == lease.ScreenBinding("fake-screen", "fake-screen:vm1"), "binding left alone"


def test_a_raising_serves_from_a_provider_that_does_not_own_the_profile_is_skipped(home):
    broken = FakeScreen(name="aaa-broken", serves=(home,))
    broken.serves_error = RuntimeError("boom")
    good = FakeScreen(name="zzz-good", serves=(home,), sid="vm1")
    with registered(broken, good):
        assert runtime.screen_provider()[0] is good
        broken.serves_error = None
        assert runtime.screen_provider()[0] is good, "once bound, the owner is asked first"


def test_the_owner_is_asked_first_so_a_new_claimant_cannot_take_the_screen(home):
    owner = FakeScreen(name="zzz-owner", serves=(home,), sid="vm1")
    with registered(owner):
        runtime.screen_provider()
        late = FakeScreen(name="aaa-late", serves=(home,), sid="vm9")
        with registered(late):
            assert runtime.screen_provider()[0] is owner
            assert lease.binding().provider == "zzz-owner"
            assert ("serves", home) not in late.calls


def test_the_registry_reraises_only_for_the_named_owner(home):
    owner = FakeScreen(name="the-owner", serves=())
    owner.serves_error = RuntimeError("owner broke")
    bystander = FakeScreen(name="aaa-bystander", serves=())
    bystander.serves_error = RuntimeError("bystander broke")
    with registered(owner, bystander):
        assert screen_registry.active() is None
        with pytest.raises(screen_registry.OwnerFailed, match="owner broke"):
            screen_registry.active(owner="the-owner")


def test_the_owner_answering_false_releases_its_screen(home):
    fake = FakeScreen(serves=(home,), sid="vm1")
    with registered(fake):
        runtime.screen_provider()
        fake.claimed.clear()
        assert runtime.screen_provider() is None
        assert lease.binding() is None
        assert runtime.status().display is None  # core's own answer again


def test_the_owner_answering_false_while_a_human_holds_is_an_error_until_hand_back(home):
    fake = FakeScreen(serves=(home,), sid="vm1")
    with registered(fake):
        runtime.screen_provider()
        lease.acquire("human")
        fake.claimed.clear()
        with pytest.raises(runtime.ScreenUnavailable, match="hand control back"):
            runtime.screen_provider()
        assert lease.binding().screen == "fake-screen:vm1" and lease.human_holds()
        lease.release("human")
        assert runtime.screen_provider() is None
        assert lease.binding() is None


def test_another_provider_takes_over_after_the_owner_declines(home):
    first = FakeScreen(name="aaa", serves=(home,), sid="vm1")
    second = FakeScreen(name="bbb", serves=(home,), sid="vm2")
    with registered(first, second):
        assert runtime.screen_provider()[0] is first
        first.claimed.clear()
        assert runtime.screen_provider()[0] is second
        assert lease.binding() == lease.ScreenBinding("bbb", "bbb:vm2")


def test_an_owner_that_is_not_registered_leaves_core_in_charge_and_the_binding_alone(home):
    lease.bind_screen("uninstalled", "uninstalled:vm1")
    assert runtime.screen_provider() is None
    stranger = FakeScreen(name="other", serves=())
    with registered(stranger):
        assert runtime.screen_provider() is None
        assert runtime.status().display is None
    assert lease.binding() == lease.ScreenBinding("uninstalled", "uninstalled:vm1")
    lease.acquire("human")  # a takeover recorded on that screen still stops the agent
    with pytest.raises(lease.HumanHasControl, match="human has taken over"):
        runtime.agent_admission()


def _break_registry(monkeypatch):
    def broken():
        raise RuntimeError("plugin discovery failed")

    monkeypatch.setattr(screen_registry, "list_providers", broken)


def test_a_failed_registry_lookup_is_an_error_for_a_bound_profile(home, monkeypatch, core_untouched):
    """The binding says a plugin owns this screen, so core must not report or start its own instead."""
    lease.bind_screen("fake-screen", "fake-screen:vm")
    _break_registry(monkeypatch)

    status = runtime.status()
    assert status.running is False and "plugin discovery failed" in (status.blocker or "")
    for call in (runtime.start, runtime.stop):
        with pytest.raises(runtime.ScreenUnavailable, match="plugin discovery failed"):
            call()
    assert core_untouched == []
    with pytest.raises(lease.HumanHasControl, match="plugin discovery failed"):
        runtime.agent_admission()
    assert lease.binding() == lease.ScreenBinding("fake-screen", "fake-screen:vm")


def test_a_failed_registry_lookup_leaves_an_unbound_profile_on_core(home, monkeypatch):
    _break_registry(monkeypatch)
    assert runtime.screen_provider() is None
    assert runtime.status().blocker is None


def test_core_start_does_not_take_over_when_its_own_checks_fail(home, monkeypatch):
    lease.bind_screen("uninstalled", "uninstalled:vm1")
    monkeypatch.setattr(runtime, "is_supported_host", lambda: False)
    with pytest.raises(RuntimeError, match="Linux"):
        runtime.start()
    assert lease.binding() == lease.ScreenBinding("uninstalled", "uninstalled:vm1")


def _core_start_passes_its_checks(monkeypatch):
    from bots.desktop import resources

    spawned = []
    monkeypatch.setattr(runtime, "is_supported_host", lambda: True)
    monkeypatch.setattr(runtime, "missing_binaries", list)
    monkeypatch.setattr(runtime, "_launcher_pid", lambda: None)
    monkeypatch.setattr(runtime, "_reap_orphaned_server", lambda sd: False)
    monkeypatch.setattr(resources, "memory_info", lambda: resources.MemoryInfo(None, None))
    monkeypatch.setattr(resources, "memory_blocker", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "_spawn_and_wait", lambda sd, wait, lock: spawned.append(wait) or "started")
    monkeypatch.setattr(runtime, "_ALLOC_LOCK", Path(os.environ["HERMES_HOME"]) / "alloc" / "lock")
    return spawned


def test_core_start_takes_over_from_an_unregistered_owner_after_its_checks(home, monkeypatch):
    lease.bind_screen("uninstalled", "uninstalled:vm1")
    spawned = _core_start_passes_its_checks(monkeypatch)
    assert runtime.start() == "started" and spawned
    assert lease.binding() is None


def test_core_start_refuses_to_take_over_a_screen_a_human_holds(home, monkeypatch):
    lease.bind_screen("uninstalled", "uninstalled:vm1")
    lease.acquire("human")
    spawned = _core_start_passes_its_checks(monkeypatch)
    with pytest.raises(RuntimeError, match="hand control back"):
        runtime.start()
    assert not spawned and lease.binding().screen == "uninstalled:vm1"


def test_core_start_keeps_a_takeover_that_moved_to_an_unregistered_owners_screen(home, monkeypatch):
    """Taken on core's screen, then the profile moved to a provider's. Neither the end of core's old screen nor a
    reboot of this machine says that the person left the provider's."""
    from bots.desktop import screen_lock

    old = "this-boot 7 1.0"
    monkeypatch.setattr(screen_lock, "claim", lambda sd: (None, old))
    monkeypatch.setattr(screen_lock, "booted_at", lambda sd: time.time() + 60)
    spawned = _core_start_passes_its_checks(monkeypatch)
    lease.acquire("human", screen=old)
    lease.bind_screen("uninstalled", None)
    runtime.start()
    assert spawned and lease.binding() is None and lease.human_holds()

    lease.release("human")
    lease.acquire("human", screen=old)
    runtime.start()
    assert not lease.human_holds(), "a takeover of core's own screen still ends with that screen"


def test_a_takeover_beside_cores_sandbox_screen_is_recorded_as_the_providers(home, monkeypatch):
    from bots.desktop import sandbox_host

    monkeypatch.setattr(sandbox_host, "_read_marker", lambda: {"container": "one"})
    assert runtime.screen_instance() == "sandbox:one"
    with registered(FakeScreen(serves=(home,))):
        runtime.screen_provider()
        assert runtime.screen_instance() == lease.PROVIDER_SCREEN


# -- the unreadable binding file --------------------------------------------------------------------

def _corrupt_binding(home):
    path = Path(home) / "bot-desktop" / "screen.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    return path


def test_a_serving_provider_rewrites_an_unknown_binding(home):
    _corrupt_binding(home)
    with registered(FakeScreen(serves=(home,), sid="vm1")):
        assert runtime.screen_provider() is not None
    assert lease.binding() == lease.ScreenBinding("fake-screen", "fake-screen:vm1")


@pytest.mark.parametrize("registered_but_idle", [False, True])
def test_an_unknown_binding_with_no_serving_provider_refuses_the_agent_and_names_the_file(
        home, registered_but_idle):
    path = _corrupt_binding(home)
    with registered(FakeScreen(serves=())) if registered_but_idle else contextlib.nullcontext():
        st = runtime.status()
        assert str(path) in (st.blocker or "")
        with pytest.raises(lease.HumanHasControl) as refused:
            runtime.agent_admission()
        assert str(path) in str(refused.value) and "human has taken over" not in str(refused.value)
    assert path.read_text() == "{not json", "core never repairs or deletes it"


# -- the agent's admission --------------------------------------------------------------------------

def test_screen_unavailable_refuses_the_agent_with_its_own_message(home):
    fake = FakeScreen(serves=(home,), sid="vm1")
    with registered(fake):
        runtime.screen_provider()
        fake.serves_error = RuntimeError("config unreadable")
        with pytest.raises(lease.HumanHasControl, match="config unreadable") as refused:
            runtime.agent_admission()
        assert "human has taken over" not in str(refused.value)


def test_a_human_hold_outranks_screen_unavailable_in_the_message(home):
    fake = FakeScreen(serves=(home,), sid="vm1")
    with registered(fake):
        runtime.screen_provider()
        lease.acquire("human")
        fake.serves_error = RuntimeError("config unreadable")
        with pytest.raises(lease.HumanHasControl, match="human has taken over"):
            runtime.agent_admission()


def test_admission_binds_a_profile_whose_screen_was_never_opened(home, tmp_path, monkeypatch):
    other = _other_home(tmp_path)
    fake = FakeScreen(serves=(home, other), sid="vm1")
    with registered(fake):
        runtime.screen_provider()
        lease.acquire("human")
        with _also_in(monkeypatch, other, fake):
            assert lease.binding() is None  # B has never opened its Screen pane
            with pytest.raises(lease.HumanHasControl, match="human has taken over"):
                runtime.agent_admission()
            assert lease.binding() == lease.ScreenBinding("fake-screen", "fake-screen:vm1")


def test_admission_covers_the_host_screen_only_when_the_agent_drives_it(home, tmp_path, monkeypatch):
    other = _other_home(tmp_path)
    lease.bind_screen("somebody", "host", profile_key=other)
    lease.acquire("human", profile_key=other)
    assert runtime.drives_host_screen() is True
    with pytest.raises(lease.HumanHasControl, match="human has taken over"):
        runtime.agent_admission()
    monkeypatch.setattr(runtime, "drives_host_screen", lambda: False)
    assert isinstance(runtime.agent_admission(), lease.Admission)


def test_drives_host_screen_follows_placement_and_the_published_display(home, monkeypatch):
    from bots.desktop import placement

    started = []
    monkeypatch.setattr(runtime, "start", lambda *a, **k: started.append(1))
    monkeypatch.setattr(placement, "resolve", lambda: placement.Placement(placement.GATEWAY, "local"))
    monkeypatch.setattr(runtime, "published_env", dict)
    assert runtime.drives_host_screen() is True
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":20"})
    assert runtime.drives_host_screen() is False
    monkeypatch.setattr(runtime, "published_env", dict)
    monkeypatch.setattr(placement, "resolve", lambda: placement.Placement(placement.TERMINAL, "docker"))
    assert runtime.drives_host_screen() is False
    monkeypatch.setattr(placement, "resolve", lambda: placement.Placement(placement.REFUSED, "x", "no"))
    assert runtime.drives_host_screen() is True
    assert started == []


@pytest.mark.parametrize("broken", ["placement.resolve", "runtime.published_env"])
def test_an_error_working_out_drives_host_screen_counts_as_true(home, monkeypatch, broken):
    from bots.desktop import placement

    def boom(*args):
        raise OSError("config unreadable")

    monkeypatch.setattr(placement, "resolve", lambda: placement.Placement(placement.GATEWAY, "local"))
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":20"})
    assert runtime.drives_host_screen() is False
    if broken == "placement.resolve":
        monkeypatch.setattr(placement, "resolve", boom)
    else:
        monkeypatch.setattr(runtime, "published_env", boom)
    assert runtime.drives_host_screen() is True


# -- cheap and silent when nothing is registered ----------------------------------------------------

def test_with_nothing_registered_screen_provider_is_only_a_registry_lookup(home, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("touched the binding")

    monkeypatch.setattr(lease, "binding", forbidden)
    monkeypatch.setattr(lease, "bind_screen", forbidden)
    assert runtime.screen_provider() is None


def _tree(root: Path):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
@pytest.mark.parametrize("registered_but_idle", [False, True])
def test_admission_and_screen_provider_write_nothing_on_a_read_only_home(
        home, tmp_path, registered_but_idle):
    from gateway.status import _get_lock_dir

    locks = _get_lock_dir()
    locks.mkdir(parents=True, exist_ok=True)
    runtime.drives_host_screen()  # the first config read in a process seeds the home; that is not admission
    before = _tree(tmp_path)
    Path(home).chmod(0o500)
    locks.chmod(0o500)
    try:
        with registered(FakeScreen(serves=())) if registered_but_idle else contextlib.nullcontext():
            assert runtime.screen_provider() is None
            assert isinstance(runtime.agent_admission(), lease.Admission)
            assert runtime.drives_host_screen() in (True, False)
    finally:
        Path(home).chmod(0o700)
        locks.chmod(0o700)
    assert _tree(tmp_path) == before


# -- stop and status --------------------------------------------------------------------------------

def test_stop_with_still_due_never_reaches_a_provider_but_an_explicit_stop_does(home, monkeypatch):
    """``still_due`` marks core's own idle stop (A16): it judges core's screen, never the provider's."""
    monkeypatch.setattr(runtime, "is_supported_host", lambda: False)
    fake = FakeScreen(serves=(home,), running=True)
    with registered(fake):
        for due in (False, True):
            assert runtime.stop(still_due=lambda due=due: due) is False
        assert ("stop",) not in fake.calls and fake.running is True
        assert runtime.stop() is True
        assert fake.running is False


@pytest.mark.parametrize("breakage", ["not_a_mapping", "socket_path_raises", "display_name_raises"])
def test_status_never_raises_for_a_broken_provider(home, breakage):
    class Broken(FakeScreen):
        @property
        def display_name(self):
            raise RuntimeError("no label")

    fake = Broken(serves=(home,), running=True)
    if breakage == "not_a_mapping":
        fake.status = lambda profile_key: 5  # type: ignore[method-assign]
    elif breakage == "socket_path_raises":
        fake.status = lambda profile_key: {"running": True}  # type: ignore[method-assign]

        def no_socket():
            raise OSError("gone")

        fake.socket_path = no_socket  # type: ignore[method-assign]
    else:
        fake.status_error = RuntimeError("driver died")
    with registered(fake):
        st = runtime.status()
        assert (st.supported, st.running) == (False, False) and st.blocker


def test_status_says_why_a_move_is_refused_and_does_not_hide_the_hold(home):
    fake = FakeScreen(serves=(home,), sid="vm1")
    with registered(fake):
        runtime.screen_provider()
        lease.acquire("human")
        fake.sid = "vm2"
        st = runtime.status()
        assert st.supported is False and "hand control back" in (st.blocker or "")
        assert lease.get().holder == lease.HUMAN


# -- no provider = unchanged ------------------------------------------------------------------------

def test_no_provider_registered_registers_nothing_and_answers_as_before(home):
    assert screen_registry.list_providers() == []  # type: ignore[attr-defined]
    assert screen_registry.active() is None
    st = runtime.status()
    assert st.profile and st.running is False
    assert runtime.screen_available() == (runtime.rfb_socket_path() is not None
                                          or runtime.sandbox_screen_running())


def test_a_wrong_object_is_refused_by_the_registrar(home, caplog):
    with caplog.at_level("WARNING"):
        assert _ctx().register_screen_provider(object()) is None  # type: ignore[attr-defined]
    assert screen_registry.list_providers() == []  # type: ignore[attr-defined]
    assert any("does not inherit from BotScreenProvider" in r.getMessage() for r in caplog.records)


# -- the display side: ticket first, provider second ------------------------------------------------

def test_observe_refuses_while_the_provider_screen_is_down(home):
    """``display.observe``'s precondition is the provider's own ``running``: no host socket required."""
    from tui_gateway import methods_display

    fake = FakeScreen(serves=(home,), running=False)
    handle = _register(fake)
    try:
        assert runtime.screen_available() is False
        assert runtime.rfb_socket_path() is None and runtime.sandbox_screen_running() is False

        fake.running = True
        assert runtime.screen_available() is True
        assert runtime.rfb_socket_path() is None, "the provider owns the stream, not the host"

        # The handler asks runtime, not the host layout it used to read directly.
        import inspect
        source = inspect.getsource(methods_display)
        observe = source[source.index('@method("display.observe")'):]
        observe = observe[:observe.index('@method(', 1)]
        assert "_bd_runtime.screen_available()" in observe
    finally:
        handle.dispose()


@pytest.fixture
def webapp(monkeypatch):
    from starlette.testclient import TestClient

    from hermes_cli import web_server
    from hermes_cli.dashboard_auth import ws_tickets

    ws_tickets._reset_for_tests()
    prev = {k: getattr(web_server.app.state, k, None) for k in ("auth_required", "bound_host")}
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "a" * 43)
    web_server.app.state.auth_required = False
    web_server.app.state.bound_host = None
    client = TestClient(web_server.app)
    yield ws_tickets, client
    client.close()
    ws_tickets._reset_for_tests()
    for k, v in prev.items():
        if v is None:
            if hasattr(web_server.app.state, k):
                delattr(web_server.app.state, k)
        else:
            setattr(web_server.app.state, k, v)


def _mint(ws_tickets, served_home, viewer_id="viewer-1"):
    return ws_tickets.mint_ticket(user_id=f"display:{viewer_id}", provider="bot-desktop",
                                  extra={"hermes_home": served_home, "viewer_id": viewer_id})


def test_a_missing_or_reused_ticket_never_reaches_the_provider(home, webapp):
    ws_tickets, client = webapp
    fake = FakeScreen(serves=(home,), running=True)
    handle = _register(fake)
    try:
        with client.websocket_connect("/api/display/ws") as conn:
            with pytest.raises(Exception):
                conn.receive_bytes()
        used = _mint(ws_tickets, home)
        ws_tickets.consume_ticket(used)
        with client.websocket_connect(f"/api/display/ws?display_ticket={used}") as conn:
            with pytest.raises(Exception):
                conn.receive_bytes()
        assert ("open_rfb",) not in fake.calls
    finally:
        handle.dispose()


# -- end to end over the real bridge ----------------------------------------------------------------

_VERSION = b"RFB 003.008\n"
# version(12) + security choice(1) + ClientInit(1): the handshake the core filter rewrites in place
_HANDSHAKE = b"RFB 003.008\n\x01\x01"
_SET_PIXEL_FORMAT = bytes([0]) + bytes(19)   # SetPixelFormat (20 bytes): non-input, always forwarded
# NOTE: core's RfbClientFilter frames a FramebufferUpdateRequest as 10 bytes, not RFC 6143's 8
# (bots/desktop/rfb_filter.py _FIXED), so the padding message here is a fixed 20-byte one instead.
_KEY_EVENT = bytes([4]) + bytes(6) + b"a"     # KeyEvent "a" (8 bytes): only a lease holder may send it


class _RfbWs:
    """Just enough of a Starlette WebSocket to drive ``display._bridge`` with real bytes."""

    def __init__(self):
        self.received = bytearray()
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.close_code = None

    def queue_params(self):  # pragma: no cover - not read by the bridge
        return {}

    @property
    def query_params(self):
        return {}

    @property
    def headers(self):
        return {"user-agent": "test"}

    async def accept(self):
        pass

    async def send_bytes(self, data):
        self.received.extend(data)

    async def close(self, code=1000, reason=""):
        self.close_code = code
        await self.incoming.put({"type": "websocket.disconnect", "code": code})

    async def receive(self):
        return await self.incoming.get()


async def _fake_screen(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, seen: bytearray):
    """A minimal RFB 3.8 server: it announces itself, then records everything the client sends."""
    writer.write(_VERSION)
    await writer.drain()
    try:
        while (chunk := await reader.read(4096)):
            seen.extend(chunk)
    finally:
        writer.close()


async def _drive_bridge(ws: _RfbWs, home: str, script) -> None:
    from hermes_cli.web_routers import display

    task = asyncio.create_task(display._bridge(ws, {"hermes_home": home, "viewer_id": "viewer-1"}))
    await script(ws)
    for pending in asyncio.all_tasks():
        if pending is not task and pending is not asyncio.current_task():
            pending.cancel()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def _short_socket() -> str:
    """AF_UNIX caps a socket path at ~104 bytes; a pytest tmp_path is longer than that."""
    import tempfile
    handle = tempfile.NamedTemporaryFile(prefix="hsprov-", suffix=".sock", delete=True)
    path = handle.name
    handle.close()
    with contextlib.suppress(OSError):
        os.unlink(path)
    return path


def test_the_core_bridge_serves_a_providers_frames_and_keeps_the_lease_authoritative(home):
    """The provider hands core a plain RFB stream; core keeps the lease gate over the client bytes."""
    reset_lease()
    sock = _short_socket()
    seen = bytearray()
    fake = RecordingScreen(serves=(home,), running=True, socket=sock)
    handle = _register(fake)
    ws = _RfbWs()

    async def script(conn: _RfbWs) -> None:
        # The provider's own bytes reach the viewer through the core bridge, untouched.
        deadline = time.monotonic() + 3
        while not conn.received and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert bytes(conn.received).startswith(_VERSION)
        conn.received.clear()

        await conn.incoming.put({"type": "websocket.receive", "bytes": _HANDSHAKE})
        await conn.incoming.put({"type": "websocket.receive", "bytes": _SET_PIXEL_FORMAT})
        await conn.incoming.put({"type": "websocket.receive", "bytes": _KEY_EVENT})  # the agent's lease
        expected = len(_HANDSHAKE) + len(_SET_PIXEL_FORMAT)
        deadline = time.monotonic() + 3
        while len(seen) < expected and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.2)  # a forwarded key event would land in this window  # health: allow HX013 -- the window IS the behaviour: the test proves a key event is NOT forwarded, so there is no condition to wait for
        assert bytes(seen) == _HANDSHAKE + _SET_PIXEL_FORMAT, "core's filter dropped non-holder input"

        # A human takes over: the very next key event crosses, still through core's filter.
        lease.acquire("viewer-1", profile_key=str(Path(home).resolve()))
        await conn.incoming.put({"type": "websocket.receive", "bytes": _KEY_EVENT})
        deadline = time.monotonic() + 3
        while len(seen) < expected + len(_KEY_EVENT) and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert bytes(seen) == _HANDSHAKE + _SET_PIXEL_FORMAT + _KEY_EVENT

    async def run() -> None:
        server = await asyncio.start_unix_server(lambda r, w: _fake_screen(r, w, seen), path=sock)
        try:
            await _drive_bridge(ws, home, script)
        finally:
            server.close()

    try:
        asyncio.run(run())
        # The default ``open_rfb()`` dialled ``socket_path()``: the provider needed no stream adapter.
        assert ("open_rfb",) not in fake.calls
    finally:
        lease.release("viewer-1", profile_key=str(Path(home).resolve()))
        handle.dispose()
        reset_lease()
        with contextlib.suppress(OSError):
            os.unlink(sock)

# -- safeguards that no other test pins -------------------------------------------------------------

def _sandbox_start(monkeypatch):
    """A sandbox placement whose environment exists; records whether the sandbox was really started."""
    from bots.desktop import placement, sandbox_host

    started = []
    monkeypatch.setattr(placement, "resolve", lambda: placement.Placement(placement.TERMINAL, "docker"))
    monkeypatch.setattr(runtime, "_sandbox_env", lambda *, create: object())
    monkeypatch.setattr(sandbox_host, "chromium_executable", lambda env: None)
    monkeypatch.setattr(sandbox_host, "start",
                        lambda *a, **k: started.append(1) or {"DISPLAY": ":9"})
    monkeypatch.setattr(runtime, "status", lambda *a, **k: "started")
    return started


def test_sandbox_start_refuses_to_leave_an_unregistered_owner_while_a_human_holds(home, monkeypatch):
    started = _sandbox_start(monkeypatch)
    lease.bind_screen("uninstalled", "uninstalled:vm1")
    lease.acquire("human")
    with pytest.raises(RuntimeError, match="hand control back"):
        runtime.start()
    assert not started and lease.binding().screen == "uninstalled:vm1" and lease.human_holds()


def test_sandbox_start_ends_an_unregistered_owners_binding_once_it_may_start(home, monkeypatch):
    started = _sandbox_start(monkeypatch)
    lease.bind_screen("uninstalled", "uninstalled:vm1")
    assert runtime.start() == "started" and started
    assert lease.binding() is None


class AttachOnlyScreen(FakeScreen):
    """Shows a machine somebody else runs: start() only attaches, so it never publishes a DISPLAY."""


def _cold_sandbox(monkeypatch):
    """A docker placement whose screen is down until ``sandbox_host.start`` really runs."""
    from bots.desktop import placement, sandbox_host

    started: list[str] = []
    env = object()
    monkeypatch.setattr(placement, "resolve", lambda: placement.Placement(placement.TERMINAL, "docker"))
    monkeypatch.setattr(runtime, "_sandbox_env", lambda *, create: env)
    monkeypatch.setattr(sandbox_host, "chromium_executable", lambda _env: None)
    monkeypatch.setattr(sandbox_host, "_user_for", lambda _env: "pn")
    monkeypatch.setattr(runtime, "sandbox_screen_running", lambda: bool(started))
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":20"} if started else {})

    def start(*_args, **_kwargs):
        started.append("sandbox")
        return {"DISPLAY": ":20"}

    monkeypatch.setattr(sandbox_host, "start", start)
    return started


@pytest.mark.parametrize("sid", [None, "vm1"])
def test_a_tool_in_a_cold_sandbox_gets_the_sandboxs_own_display(home, monkeypatch, sid):
    """The provider's start() is not what the browser and cua-driver wait for: they need the DISPLAY inside
    the terminal sandbox. The profile stays on the provider's screen, whose takeover still pauses them."""
    from browser import session_sandbox
    from bots.desktop import placement
    from terminal_backends import streams
    from tools.computer_use import cua_backend

    started = _cold_sandbox(monkeypatch)
    monkeypatch.setattr(streams, "exec_prefix", lambda _env, *, user=None, interactive=True: ["docker", "exec", "c0"])
    with registered(AttachOnlyScreen(serves=(home,), sid=sid)) as fake:
        assert runtime.tool_placement() == placement.TERMINAL
        assert started == ["sandbox"]
        assert not [call for call in fake.calls if call[0] == "start"]
        (command, args), _env = cua_backend.sandbox_mcp_invocation()
        assert command == "docker" and "export DISPLAY=:20" in args[-1]
        assert session_sandbox._sandbox()[1]["DISPLAY"] == ":20"

        assert lease.binding().provider == fake.name
        runtime.agent_admission()
        lease.acquire("human")
        with pytest.raises(lease.HumanHasControl):
            runtime.agent_admission()
        lease.release("human")


def test_a_tool_start_keeps_the_binding_of_a_screen_a_human_holds(home, monkeypatch):
    """Dropping it, even for a moment, would let another profile's agent back onto a screen in human hands."""
    started = _cold_sandbox(monkeypatch)
    with registered(AttachOnlyScreen(serves=(home,), sid="vm1")):
        runtime.status()
        lease.acquire("human")
        runtime.ensure_started_for_tool()
        assert started == ["sandbox"]
        assert lease.binding().screen == "fake-screen:vm1" and lease.human_holds()
        lease.release("human")


@pytest.mark.parametrize("sid", [None, "vm1"])
def test_a_tools_new_sandbox_screen_keeps_a_takeover_of_the_providers_screen(home, monkeypatch, sid):
    """The person took over core's sandbox screen and still held it when the profile moved to the provider's.
    That the old sandbox screen is gone says nothing about where they are now."""
    from bots.desktop import sandbox_host

    _cold_sandbox(monkeypatch)
    told = []

    def start(*_args, on_new_screen, **_kwargs):
        on_new_screen("sandbox:one")
        told.append("sandbox:one")
        return {"DISPLAY": ":20"}

    monkeypatch.setattr(sandbox_host, "start", start)
    lease.acquire("human", screen="sandbox:one")
    with registered(AttachOnlyScreen(serves=(home,), sid=sid)):
        runtime.ensure_started_for_tool()
        assert told and lease.human_holds()
        lease.release("human")


def test_a_new_screen_keeps_a_takeover_while_the_binding_cannot_be_read(home):
    lease.acquire("human", screen="sandbox:one")
    _corrupt_binding(home)
    assert lease.screen_replaced("sandbox:one").holder == lease.HUMAN


def test_the_idle_stop_ends_a_tools_sandbox_screen_beside_a_provider(home, monkeypatch):
    """Nothing in the pane shows that screen, so the idle stop is what ends it; the provider's is left alone."""
    from bots.desktop import sandbox_host

    started = _cold_sandbox(monkeypatch)
    monkeypatch.setattr(runtime, "_owned_sandbox_env", object)
    monkeypatch.setattr(sandbox_host, "stop", lambda _env, _profile: bool(started.clear() or True))
    monkeypatch.setattr(runtime, "idle_stop_seconds", lambda: 60.0)
    with registered(AttachOnlyScreen(serves=(home,), sid="vm1")) as fake:
        runtime.tool_placement()
        assert runtime.stop_if_idle() is False, "it was just used"
        monkeypatch.setattr(runtime, "idle_seconds", lambda: 61.0)
        assert runtime.stop_if_idle() is True and started == []
        assert ("stop",) not in fake.calls and lease.binding().screen == "fake-screen:vm1"


def test_start_from_the_screen_pane_is_still_the_providers_with_a_sandbox_backend(home, monkeypatch):
    started = _cold_sandbox(monkeypatch)
    with registered(AttachOnlyScreen(serves=(home,))) as fake:
        assert runtime.start(wait_seconds=3).running is True
        assert ("start", 3) in fake.calls and started == []


def test_screen_available_is_false_when_the_provider_cannot_say_even_if_core_has_a_screen(home, monkeypatch):
    """Core's own leftover socket must not answer for a screen the provider owns."""
    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: Path("/tmp/core-leftover.sock"))
    monkeypatch.setattr(runtime, "sandbox_screen_running", lambda: True)
    with registered(FakeScreen(serves=(home,), status_error=RuntimeError("driver died"))):
        assert runtime.screen_available() is False


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
def test_a_serving_provider_on_a_read_only_home_is_admitted_once_bound(home):
    with registered(FakeScreen(serves=(home,), sid="vm1")):
        runtime.status()  # records the binding
        folders = (Path(home) / "bot-desktop", Path(home))
        locks = list(folders[0].glob("*.lock"))
        for folder in folders:
            folder.chmod(0o500)
        for lock in locks:
            lock.chmod(0o400)
        try:
            assert isinstance(runtime.agent_admission(), lease.Admission)
        finally:
            for folder in reversed(folders):
                folder.chmod(0o700)
            for lock in locks:
                lock.chmod(0o600)
