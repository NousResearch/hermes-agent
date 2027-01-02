"""The bot's browser tools obey the screen lease: while a human holds the shared browser, nothing is
dispatched, and a command whose run crossed a takeover loses its result."""

from __future__ import annotations

import json
import subprocess

import pytest

from bots.desktop import lease, runtime, screen_registry
from bots.desktop.screen_provider import BotScreenProvider
from tests.bot_desktop_lease import reset_lease


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    reset_lease()
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":37"})
    yield
    reset_lease()


def _wire_browser_exec(monkeypatch, run_cli):
    """Route browser_exec through the local session layer without starting a real browser."""
    from browser import lightpanda as browser_lightpanda, session as browser_session, session_cdp as browser_session_cdp, session_cloud as browser_session_cloud
    from tools import browser_use_cli as browser_use

    monkeypatch.setattr(browser_use, "_find_cli", lambda: ["browser-use"])
    monkeypatch.setattr(browser_use, "_base_subprocess_env", dict)
    monkeypatch.setattr(browser_use, "_real_profile_consented", lambda: False)
    monkeypatch.setattr(browser_lightpanda, "using_lightpanda_engine", lambda: False)
    monkeypatch.setattr(browser_session_cdp, "get_cdp_override", lambda: "")
    monkeypatch.setattr(browser_session_cdp, "get_cdp_override_raw", lambda: "")
    monkeypatch.setattr(browser_session_cloud, "get_cloud_provider", lambda: None)
    monkeypatch.setattr(browser_session, "get_session_info", lambda *_a, **_kw: {
        "session_name": "review", "cdp_url": "http://127.0.0.1:9222", "features": {"local": True}})
    monkeypatch.setattr(browser_use, "_attach_vault_supervisor", lambda *a: None)
    monkeypatch.setattr(browser_use, "_run_cli_killing_process_group", run_cli)
    return browser_use


def test_browser_exec_is_fenced_while_human_controls_shared_browser(monkeypatch):
    dispatched: list[str] = []

    def run_cli(*_args):
        dispatched.append("browser-use")
        return subprocess.CompletedProcess([], 0, "WHAT-THE-HUMAN-TYPED", "")

    browser_use = _wire_browser_exec(monkeypatch, run_cli)
    lease.acquire("human-viewer")
    raw = browser_use.browser_exec("print(page_info())", task_id="review")
    assert isinstance(raw, str)
    result = json.loads(raw)
    assert dispatched == [], "human holds the lease, yet browser_exec was dispatched"
    assert "WHAT-THE-HUMAN-TYPED" not in raw
    assert result.get("code") == "human_has_control"


def test_browser_exec_result_crossing_a_takeover_is_discarded(monkeypatch):
    def run_cli(*_args):
        lease.acquire("human-viewer")
        lease.release("human-viewer")
        return subprocess.CompletedProcess([], 0, "WHAT-THE-HUMAN-TYPED", "")

    browser_use = _wire_browser_exec(monkeypatch, run_cli)
    raw = browser_use.browser_exec("print(page_info())", task_id="review")
    assert isinstance(raw, str)
    result = json.loads(raw)
    assert "WHAT-THE-HUMAN-TYPED" not in raw
    assert result.get("code") == "human_has_control"


def test_run_fenced_refuses_a_local_session_while_human_controls_shared_browser():
    from browser.session import run_fenced

    dispatched: list = []
    lease.acquire("human-viewer")
    result = run_fenced({"session_name": "review", "cdp_url": None, "features": {"local": True}},
                        lambda: dispatched.append("cmd") or {"success": True})
    assert dispatched == [], f"human holds the lease, yet a browser command was dispatched: {dispatched}"
    assert result.get("code") == "human_has_control"


def test_run_fenced_discards_a_result_crossing_a_takeover():
    from browser.session import run_fenced

    def run_then_takeover():
        lease.acquire("human-viewer")
        lease.release("human-viewer")  # a full cycle, control is back — the frame is still theirs
        return {"success": True, "data": {"secret": "WHAT-THE-HUMAN-TYPED"}}

    result = run_fenced({"session_name": "review", "cdp_url": None, "features": {"local": True}},
                        run_then_takeover)
    assert "WHAT-THE-HUMAN-TYPED" not in json.dumps(result)
    assert "Do not repeat" in result["error"] and "outcome is unknown" in result["error"]


def test_real_profile_local_browser_is_fenced_by_provenance_even_without_a_live_display(monkeypatch):
    """A real-profile session attaches over a loopback cdp_url but is launched with the Bot Desktop
    DISPLAY, so it IS the human's browser: the fence keys on the ``local`` feature, not on the
    transport. And a stranded human lease with the screen already down must still fence (computer_use
    does), not silently unfence the browser."""
    from browser.session import run_fenced

    dispatched: list = []
    monkeypatch.setattr(runtime, "published_env", dict)
    lease.acquire("human-viewer")
    result = run_fenced({"session_name": "rp_1", "cdp_url": "ws://127.0.0.1:9222/devtools/browser/x",
                         "features": {"local": True, "real_profile": True}},
                        lambda: dispatched.append("cmd") or {"success": True})
    assert dispatched == [], f"human holds the lease, yet a real-profile browser command was dispatched: {dispatched}"
    assert result.get("code") == "human_has_control"


def test_vault_page_operations_respect_the_human_lease(monkeypatch):
    """The vault tools reach the page over the supervisor socket, outside `_run_browser_command`: while a
    human holds the screen they must be refused like every other page access, and never focus, inspect or
    write to the form the human is typing into."""
    from browser import session as browser_session
    from tools import browser_vault_tool as vault

    monkeypatch.setitem(browser_session._active_sessions, "default",
                        {"session_name": "review", "cdp_url": None, "features": {"local": True}})
    touched = []
    for name in ("browser_vault_fill", "browser_vault_enter_code", "browser_vault_save_login"):
        monkeypatch.setattr(vault, name, lambda *a, **k: touched.append(name) or json.dumps({"success": True}))
    lease.acquire("human")
    for action in ("fill", "enter_code", "save_login"):
        res = json.loads(vault._handle_vault({"action": action, "handle": "vault_x"}, task_id="default"))
        assert res["code"] == "human_has_control", action
    assert touched == [], "no vault page access while the human holds the screen"
    lease.release("human")
    assert json.loads(vault._handle_vault({"action": "fill", "handle": "vault_x"}, task_id="default"))["success"] is True


def test_secret_write_re_admits_after_a_takeover_during_the_code_prompt(monkeypatch):
    """`enter_code` blocks on the user's code INSIDE the handler fence. A takeover during that wait must
    refuse the write itself: the outer fence only discards the result afterwards, and by then the code is
    already in the page the human is typing into."""
    from browser import session as browser_session
    from tools import browser_vault_tool as vault

    monkeypatch.setitem(browser_session._active_sessions, "default",
                        {"session_name": "review", "cdp_url": None, "features": {"local": True}})
    evaluated = []

    class Sup:
        def evaluate_runtime(self, expr, *, session_id=None, **kwargs):
            evaluated.append(expr)
            return {"ok": True, "result": "{}"}

    monkeypatch.setattr(vault, "_ensure_supervisor", lambda tid: Sup())
    assert vault._eval_js_secret("default", "fill()")["success"] is True  # agent holds: writes
    lease.acquire("human")  # takeover while the prompt was open
    res = vault._eval_js_secret("default", "fill()")
    assert res["success"] is False and res["error_type"] == "human_has_control"
    assert evaluated == ["fill()"], "the credential must not reach the page under a human lease"


# -- which browser is fenced by which takeover (private, shared, host) --------------------------------

class _Vm(BotScreenProvider):
    name = "vm-plugin"

    def __init__(self, homes):
        self.homes, self.error = set(homes), None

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


@pytest.fixture
def screens(tmp_path, monkeypatch):
    """Profile A (active, never opened its Screen) and B, one fake VM serving both; nothing is started.
    No Bot Desktop DISPLAY is published and the browser is headless unless a test says otherwise."""
    from browser import session_cloud
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    a, b = (tmp_path / n for n in ("a", "b"))
    for home in (a, b):
        home.mkdir()
    a, b = str(a.resolve()), str(b.resolve())
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]
    monkeypatch.setattr(runtime, "published_env", dict)
    headed = {"on": False}
    monkeypatch.setattr(session_cloud, "is_headed_mode", lambda: headed["on"])
    vm, handles = _Vm((a, b)), []
    for home in (b, a):
        monkeypatch.setenv("HERMES_HOME", home)
        ctx = PluginContext(PluginManifest(name="vm-plugin", source="user"), PluginManager())
        handles.append(ctx.register_screen_provider(vm))  # type: ignore[attr-defined]
        if home == b:
            runtime.screen_provider()
    reset_lease()
    yield type("Screens", (), {"a": a, "b": b, "vm": vm, "headed": headed})
    for handle in handles:
        handle.dispose()
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]
    reset_lease()


def _take_over_through_b(screens, screen):
    if screen == "host":
        lease.bind_screen("somebody", lease.HOST_SCREEN, profile_key=screens.b)
    lease.acquire("human", profile_key=screens.b)


def _may_switch_tabs(files):
    from tools.browser_use_shot import _agent_may_switch_tabs
    return _agent_may_switch_tabs(files)


@pytest.mark.parametrize("screen", ["vm", "host"])
def test_a_running_browser_call_switches_no_tab_while_the_admission_would_refuse(screens, screen):
    """The call's own process reads the lease files itself, on a profile whose Screen pane was never opened."""
    assert lease.binding() is None
    files = runtime.admission_files()  # collected before the call is admitted
    runtime.agent_admission()
    assert _may_switch_tabs(files)
    _take_over_through_b(screens, screen)
    assert not _may_switch_tabs(files)
    lease.release("human", profile_key=screens.b)
    assert _may_switch_tabs(files)
    lease.acquire("human")
    assert not _may_switch_tabs(files)
    lease.release("human")
    lease._write(lease._path(None), lease.Lease(holder=lease.HUMAN, viewer_id="old"))  # an older process's takeover
    assert not _may_switch_tabs(files)


def test_a_running_browser_call_switches_no_tab_after_its_profile_moved_to_another_screen(screens, monkeypatch):
    files = runtime.admission_files()
    monkeypatch.setattr(screens.vm, "screen_id", lambda profile_key: "vm2")
    runtime.agent_admission()
    assert not _may_switch_tabs(files)
    assert _may_switch_tabs(runtime.admission_files())


def test_an_unreadable_screen_binding_switches_no_tab(screens, monkeypatch):
    files = runtime.admission_files()
    lease._binding_path(None).write_text("{", encoding="utf-8")
    assert not _may_switch_tabs(files)
    monkeypatch.setattr(runtime, "screen_provider", lambda: None)  # nothing repairs the file
    assert runtime.admission_files() is None and not _may_switch_tabs(None)


LOCAL = {"local": True}
_CASES = [  # (features, browser.headed, fenced by a shared or host takeover)
    (LOCAL, True, True),
    (LOCAL, False, False),
    ({**LOCAL, "lightpanda": True}, True, False),
    ({**LOCAL, "real_profile": True}, False, True),
    ({**LOCAL, "sandbox": True}, False, True),
    ({"cdp_override": True}, True, False),
    ({}, True, False),
]


@pytest.mark.parametrize("screen", ["vm", "host"])
@pytest.mark.parametrize("features, headed, fenced", _CASES)
def test_only_a_browser_the_human_can_see_is_fenced_by_a_shared_or_host_takeover(
        screens, screen, features, headed, fenced):
    from browser.session import human_holds_shared_browser, run_fenced

    screens.headed["on"] = headed
    _take_over_through_b(screens, screen)
    info = {"session_name": "s", "cdp_url": None, "features": features}
    ran = []
    result = run_fenced(info, lambda: ran.append(1) or {"success": True})
    assert (ran == []) is fenced, result
    assert (result.get("code") == "human_has_control") is fenced
    assert human_holds_shared_browser(info) is fenced


def test_a_remote_browser_is_never_fenced_even_with_a_screen_published_and_a_private_hold(screens, monkeypatch):
    from browser.session import human_holds_shared_browser, run_fenced

    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":37"})
    lease.acquire("human")
    for features in ({}, {"cdp_override": True}):
        info = {"session_name": "s", "cdp_url": "ws://x", "features": features}
        assert run_fenced(info, lambda: {"success": True}) == {"success": True}
        assert human_holds_shared_browser(info) is False


@pytest.mark.parametrize("published", [False, True])
def test_a_headless_local_browser_is_still_fenced_by_a_private_hold_or_a_published_screen(
        screens, monkeypatch, published):
    """As today: a human-held private lease fences any local browser; so does a published DISPLAY."""
    from browser.session import human_holds_shared_browser, run_fenced

    if published:
        monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":37"})
    monkeypatch.setattr(runtime, "screen_provider", lambda: None)  # A keeps a private screen
    lease.acquire("human")  # profile A's own, private takeover
    info = {"session_name": "s", "cdp_url": None, "features": LOCAL}
    assert human_holds_shared_browser(info) is True
    assert run_fenced(info, lambda: {"success": True})["code"] == "human_has_control"


def test_a_headless_browser_on_a_published_screen_is_fenced_by_a_shared_takeover(screens, monkeypatch):
    from browser.session import run_fenced

    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":37"})
    _take_over_through_b(screens, "vm")
    result = run_fenced({"features": LOCAL}, lambda: {"success": True})
    assert result["code"] == "human_has_control"


@pytest.mark.parametrize("screen", ["vm", "host"])
@pytest.mark.parametrize("hand_back", [False, True])
@pytest.mark.parametrize("headed", [True, False])
def test_a_shared_takeover_during_a_command_discards_only_a_visible_browsers_result(
        screens, screen, hand_back, headed):
    """A full take over and hand back, through the OTHER profile, still voids what a headed browser read."""
    from browser.session import run_fenced

    screens.headed["on"] = headed
    if screen == "host":
        lease.bind_screen("somebody", lease.HOST_SCREEN, profile_key=screens.b)

    def command():
        lease.acquire("human", profile_key=screens.b)
        if hand_back:
            lease.release("human", profile_key=screens.b)
        return {"success": True, "data": "WHAT-THE-HUMAN-TYPED"}

    result = run_fenced({"features": LOCAL}, command)
    if headed:
        assert result["code"] == "human_has_control" and "WHAT-THE-HUMAN-TYPED" not in json.dumps(result)
    else:
        assert result["data"] == "WHAT-THE-HUMAN-TYPED"


def test_a_screen_that_starts_during_a_command_is_not_a_takeover(screens, monkeypatch):
    from browser.session import run_fenced

    screens.headed["on"] = True
    drives = iter([True])
    monkeypatch.setattr(runtime, "drives_host_screen", lambda: next(drives, False))
    assert run_fenced({"features": LOCAL}, lambda: {"success": True}) == {"success": True}


def test_an_unavailable_provider_refuses_a_visible_browser_with_its_own_reason(screens):
    from browser.session import run_fenced

    screens.headed["on"] = True
    runtime.agent_admission()
    screens.vm.error = RuntimeError("vm config unreadable")
    result = run_fenced({"features": LOCAL}, lambda: {"success": True})
    assert result["code"] == "human_has_control"
    assert "vm config unreadable" in result["error"] and "human has taken over" not in result["error"]


def test_undeterminable_headedness_counts_as_visible(screens, monkeypatch):
    from browser import session_cloud
    from browser.session import run_fenced

    def broken():
        raise OSError("config unreadable")

    monkeypatch.setattr(session_cloud, "is_headed_mode", broken)
    _take_over_through_b(screens, "vm")
    assert run_fenced({"features": LOCAL}, lambda: {"success": True})["code"] == "human_has_control"


def test_the_janitor_answer_never_raises_and_keeps_a_session_it_cannot_judge(screens, monkeypatch):
    from browser.session import human_holds_shared_browser

    screens.headed["on"] = True
    info = {"features": LOCAL}
    assert human_holds_shared_browser(info) is False
    screens.vm.error = RuntimeError("provider broke")  # a broken provider is not a human hold
    assert human_holds_shared_browser(info) is False
    _take_over_through_b(screens, "vm")
    assert human_holds_shared_browser(info) is True

    def boom(*args, **kwargs):
        raise OSError("lock directory unreadable")

    lease.release("human", profile_key=screens.b)
    assert human_holds_shared_browser(info) is False
    monkeypatch.setattr(lease, "agent_admission", boom)
    assert human_holds_shared_browser(info) is True  # in doubt a human's login is never reaped


def test_the_janitor_binds_a_profile_whose_screen_was_never_opened(screens):
    """A's headed browser sits on the VM B's human holds; A itself never ran a fenced command."""
    from browser.session import human_holds_shared_browser

    screens.headed["on"] = True
    _take_over_through_b(screens, "vm")
    assert lease.binding() is None
    assert human_holds_shared_browser({"features": LOCAL}) is True
    assert lease.binding() == lease.ScreenBinding("vm-plugin", "vm-plugin:vm1")


@pytest.mark.parametrize("headed, refused", [(True, True), (False, False)])
def test_vault_writes_re_admit_against_the_shared_takeover_for_a_visible_browser(
        screens, monkeypatch, headed, refused):
    from browser import session as browser_session
    from tools import browser_vault_tool as vault

    screens.headed["on"] = headed
    monkeypatch.setitem(browser_session._active_sessions, "default",
                        {"session_name": "review", "cdp_url": None, "features": LOCAL})
    _take_over_through_b(screens, "vm")
    res = vault._human_lease_refusal("default")
    assert (res is not None) is refused
    if refused:
        assert res["error_type"] == "human_has_control"


def test_vault_refusal_gives_the_providers_reason(screens, monkeypatch):
    from browser import session as browser_session
    from tools import browser_vault_tool as vault

    screens.headed["on"] = True
    monkeypatch.setitem(browser_session._active_sessions, "default",
                        {"session_name": "review", "cdp_url": None, "features": LOCAL})
    runtime.agent_admission()
    screens.vm.error = RuntimeError("vm config unreadable")
    assert "vm config unreadable" in vault._human_lease_refusal("default")["error"]


@pytest.mark.parametrize("engine, always_visible, expected", [
    ("local", None, {"local": True}),
    ("lightpanda", None, {"local": True, "lightpanda": True}),
    ("local", "real_profile", {"local": True, "real_profile": True}),
    ("local", "sandbox", {"local": True, "sandbox": True}),
])
def test_the_session_record_browser_exec_fences_with_says_what_kind_of_browser_it_drove(
        engine, always_visible, expected):
    from tools import browser_use_cli as browser_use

    assert browser_use._fence_session(engine, always_visible) == {"features": expected}


@pytest.mark.parametrize("kind, refused", [("real_profile", True), ("sandbox", True), (None, False)])
@pytest.mark.parametrize("cloud_failed", [False, True])
def test_browser_exec_fences_a_browser_that_is_always_visible_when_the_config_says_headless(
        screens, monkeypatch, kind, refused, cloud_failed):
    """The user's own profile and the sandbox's browser have a window whatever ``browser.headed`` says, also
    when the session layer picked them: the fallback for a cloud provider that failed is one such way in."""
    ran = []

    def run_cli(*_args):
        ran.append(1)
        return subprocess.CompletedProcess([], 0, "WHAT-THE-HUMAN-TYPED", "")

    browser_use = _wire_browser_exec(monkeypatch, run_cli)
    from browser import session as browser_session, session_cloud as browser_session_cloud

    if cloud_failed:
        monkeypatch.setattr(browser_session_cloud, "get_cloud_provider", lambda: type("Cloud", (), {"name": "cloud"})())
    monkeypatch.setattr(browser_session, "get_session_info", lambda *_a, **_kw: {
        "session_name": "review", "cdp_url": "http://127.0.0.1:9222", "fallback_from_cloud": cloud_failed,
        "features": {"local": True, **({kind: True} if kind else {})}})
    _take_over_through_b(screens, "vm")
    raw = browser_use.browser_exec("print(page_info())", task_id="review")
    assert (ran == []) is refused
    assert ("WHAT-THE-HUMAN-TYPED" not in raw) is refused
    assert ("human_has_control" in raw) is refused


def test_browser_exec_fences_the_real_profile_it_reached_directly(screens, monkeypatch):
    from browser import session_real_profile

    ran = []
    browser_use = _wire_browser_exec(monkeypatch, lambda *_a: ran.append(1))
    monkeypatch.setattr(browser_use, "_real_profile_consented", lambda: True)
    monkeypatch.setattr(browser_use, "register_real_profile_session", lambda *_a: {})
    monkeypatch.setattr(session_real_profile, "real_profile_cdp", lambda: ("http://127.0.0.1:9222", None))
    _take_over_through_b(screens, "vm")
    raw = browser_use.browser_exec("print(page_info())", task_id="review")
    assert ran == [] and "human_has_control" in raw


@pytest.mark.parametrize("engine, headed, dispatched", [("local", True, False), ("lightpanda", True, True)])
def test_browser_exec_fences_a_headed_browser_on_a_shared_takeover_but_not_lightpanda(
        screens, monkeypatch, engine, headed, dispatched):
    ran = []

    def run_cli(*_args):
        ran.append(1)
        return subprocess.CompletedProcess([], 0, "WHAT-THE-HUMAN-TYPED", "")

    browser_use = _wire_browser_exec(monkeypatch, run_cli)
    from browser import session as browser_session

    features = {"local": True, **({"lightpanda": True} if engine == "lightpanda" else {})}
    monkeypatch.setattr(browser_session, "get_session_info", lambda *_a, **_kw: {
        "session_name": "review", "cdp_url": "http://127.0.0.1:9222", "features": features})
    screens.headed["on"] = headed
    _take_over_through_b(screens, "vm")
    raw = browser_use.browser_exec("print(page_info())", task_id="review")
    assert bool(ran) is dispatched
    assert ("WHAT-THE-HUMAN-TYPED" in raw) is dispatched
