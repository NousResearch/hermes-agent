"""computer_use obeys the takeover of the SCREEN its profile is on, not just its own profile's record.

Profiles A and B share one plugin-provided screen; a human takes it over through B. A's agent must be
refused, a command that ran across any takeover (even one already handed back, even one made through the
other profile) loses its result, and a provider that cannot answer refuses with its own reason."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pytest

from bots.desktop import lease, runtime, screen_registry
from bots.desktop.screen_provider import BotScreenProvider
from tests.bot_desktop_lease import reset_lease
from tests.computer_use_fakes import NoopBackend, reset_backend
from tools.computer_use import tool as cu


class _Vm(BotScreenProvider):
    name = "vm-plugin"

    def __init__(self, homes):
        self.homes = set(homes)
        self.error = None

    def serves(self, profile_key):
        if self.error is not None:
            raise self.error
        return profile_key in self.homes

    def screen_id(self, profile_key):
        return "vm1"

    def status(self, profile_key):
        return {"running": True}

    def start(self, *, wait_seconds):
        raise AssertionError("a test must never start a screen")

    def stop(self):
        return False

    def socket_path(self):
        return None


class _Backend(NoopBackend):
    """list_apps runs ``during`` first: that is the human taking over (and maybe handing back)."""

    def __init__(self):
        super().__init__()
        self.during = lambda: None
        self.ran = 0

    def list_apps(self):
        self.ran += 1
        self.during()
        return [{"name": "SECRETAPP"}]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Profile A active, B another; both served by one fake VM; no screen, backend or driver is started."""
    a, b = (tmp_path / n for n in ("a", "b"))
    for home in (a, b):
        home.mkdir()
    a, b = str(a.resolve()), str(b.resolve())
    monkeypatch.setenv("HERMES_HOME", a)
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]
    reset_backend()
    reset_lease()
    backend = _Backend()
    vm = _Vm((a, b))
    monkeypatch.setattr(cu, "_new_backend", lambda mode: backend)
    monkeypatch.setattr(cu, "_request_approval", lambda *a_, **k: None)
    monkeypatch.setattr(runtime, "ensure_started_for_tool", lambda: None)
    handles = []

    def register_in(home):
        from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

        monkeypatch.setenv("HERMES_HOME", home)
        ctx = PluginContext(PluginManifest(name="vm-plugin", source="user"), PluginManager())
        handles.append(ctx.register_screen_provider(vm))  # type: ignore[attr-defined]

    register_in(b)
    runtime.screen_provider()  # B opened its Screen pane: it is bound to the VM
    register_in(a)  # A is served too, but its Screen was never opened
    yield type("World", (), {"a": a, "b": b, "backend": backend, "vm": vm})
    for handle in handles:
        handle.dispose()
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]
    reset_backend()
    reset_lease()


def _call(**kwargs):
    return json.loads(cu.handle_computer_use({"action": "list_apps"}, **kwargs))


def test_a_takeover_through_another_profile_refuses_this_one_even_before_its_screen_was_opened(world):
    lease.acquire("human", profile_key=world.b)
    assert lease.binding() is None, "A was never bound"
    res = _call()
    assert res["code"] == "human_has_control" and "human has taken over" in res["error"]
    assert world.backend.ran == 0
    assert lease.binding() == lease.ScreenBinding("vm-plugin", "vm-plugin:vm1"), "admission bound it"


def test_the_other_profiles_agent_is_admitted_once_control_is_handed_back(world):
    lease.acquire("human", profile_key=world.b)
    lease.release("human", profile_key=world.b)
    assert "SECRETAPP" in json.dumps(_call())
    assert world.backend.ran == 1


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("hand_back", [False, True])
def test_a_takeover_through_the_other_profile_during_a_command_discards_the_result(world, hand_back, bound):
    if bound:
        runtime.agent_admission()  # A is bound already, as after its first tool call

    def human():
        lease.acquire("human", profile_key=world.b)
        if hand_back:
            lease.release("human", profile_key=world.b)

    world.backend.during = human
    res = _call()
    assert world.backend.ran == 1
    assert res["code"] == "human_has_control" and "SECRETAPP" not in json.dumps(res)


@pytest.mark.parametrize("hand_back", [False, True])
def test_a_takeover_through_this_profile_during_a_command_discards_the_result(world, hand_back):
    def human():
        lease.acquire("human")
        if hand_back:
            lease.release("human")

    world.backend.during = human
    res = _call()
    assert res["code"] == "human_has_control" and "SECRETAPP" not in json.dumps(res)


def test_an_unavailable_provider_refuses_with_its_own_reason_and_nothing_escapes(world):
    runtime.agent_admission()
    world.vm.error = RuntimeError("vm config unreadable")
    res = _call()
    assert res["code"] == "human_has_control"
    assert "vm config unreadable" in res["error"] and "human has taken over" not in res["error"]
    assert world.backend.ran == 0


def test_an_unavailable_provider_does_not_hide_a_human_hold(world):
    runtime.agent_admission()
    lease.acquire("human", profile_key=world.b)
    world.vm.error = RuntimeError("vm config unreadable")
    assert "human has taken over" in _call()["error"]


def test_a_provider_that_fails_while_the_command_runs_refuses_with_its_reason(world):
    runtime.agent_admission()

    def fail():
        world.vm.error = RuntimeError("vm went away")

    world.backend.during = fail
    res = _call()
    assert res["code"] == "human_has_control" and "vm went away" in res["error"]


def test_the_users_own_device_skips_the_lease_exactly_as_before(world, monkeypatch):
    from tools.user_device import binding

    lease.acquire("human", profile_key=world.b)
    monkeypatch.setattr(binding, "device_task_for", lambda task_id: "dev" if task_id == "dev" else None)

    @contextlib.contextmanager
    def backend_for_call(session_id, device_task=None):
        yield object()

    monkeypatch.setattr(cu, "_backend_for_call", backend_for_call)
    monkeypatch.setattr(cu, "_dispatch", lambda backend, action, args, **_: json.dumps({"ok": True}))
    monkeypatch.setattr(runtime, "agent_admission", lambda: pytest.fail("device=user was admitted"))
    assert json.loads(cu.handle_computer_use({"action": "capture"}, task_id="dev")) == {"ok": True}


def test_a_host_takeover_refuses_an_agent_that_drives_the_host_screen_only(world, monkeypatch):
    lease.bind_screen("somebody", lease.HOST_SCREEN, profile_key=world.b)
    lease.acquire("human", profile_key=world.b)
    monkeypatch.setattr(runtime, "drives_host_screen", lambda: True)
    assert _call()["code"] == "human_has_control"
    monkeypatch.setattr(runtime, "drives_host_screen", lambda: False)
    assert _call()  # its own screen is another one


def test_a_screen_that_starts_during_admission_is_not_a_takeover(world, monkeypatch):
    """Auto-start publishes a DISPLAY, so the host record stops applying between admission and the fence."""
    drives = iter([True])
    monkeypatch.setattr(runtime, "drives_host_screen", lambda: next(drives, False))
    assert "SECRETAPP" in json.dumps(_call())


# -- nothing registered, nothing shared: identical to main ----------------------------------------------

@pytest.fixture
def plain(tmp_path, monkeypatch):
    home = tmp_path / "plain"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]
    reset_backend()
    reset_lease()
    backend = _Backend()
    monkeypatch.setattr(cu, "_new_backend", lambda mode: backend)
    monkeypatch.setattr(runtime, "ensure_started_for_tool", lambda: None)
    yield home, backend
    reset_backend()
    reset_lease()


def _tree(root: Path):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_with_no_provider_and_no_shared_takeover_results_messages_and_files_are_main_s(plain):
    home, backend = plain
    first = _call()
    assert "SECRETAPP" in json.dumps(first) and first.get("code") is None
    after_first = _tree(home)
    assert not any("screen.json" in p or "bot-screens" in p for p in after_first)
    assert _call() == first and _tree(home) == after_first, "an admitted call writes nothing more"
    lease.acquire("human")
    refused = _call()
    assert refused == {"ok": False, "action": "list_apps", "code": "human_has_control",
                       "error": lease.HUMAN_CONTROL_MESSAGE}
    assert not any("screen.json" in p for p in _tree(home))
    lease.release("human")

    def human():
        lease.acquire("human")
        lease.release("human")

    backend.during = human
    discarded = _call()
    assert discarded["code"] == "human_has_control"
    assert discarded["error"] == ("A human took over this desktop while the action ran; its result was "
                                  "discarded. Tell the user what you need and re-capture once they hand back.")


@pytest.mark.parametrize("hand_back", [False, True])
def test_a_host_takeover_during_a_command_discards_the_result(world, hand_back, monkeypatch):
    """The host record is no part of this profile's own record, so one record's epoch would miss it."""
    monkeypatch.setattr(runtime, "drives_host_screen", lambda: True)
    lease.bind_screen("somebody", lease.HOST_SCREEN, profile_key=world.b)
    runtime.agent_admission()

    def human():
        lease.acquire("human", profile_key=world.b)
        if hand_back:
            lease.release("human", profile_key=world.b)

    world.backend.during = human
    res = _call()
    assert res["code"] == "human_has_control" and "SECRETAPP" not in json.dumps(res)
