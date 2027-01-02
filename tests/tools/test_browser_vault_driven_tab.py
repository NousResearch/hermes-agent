"""browser_vault fills land in the tab the session's browser_exec drives (#140196).

On a shared CDP browser several tabs can sit on the same login origin (another session's, a stale
one). ``focus_page`` used to attach to the FIRST same-origin tab whose form probe passed; it now
prefers the target browser_exec's harness daemon reports as its current tab.

The supervisor runs against a real local WebSocket speaking just enough CDP; the harness daemon's
``current_tab`` answer comes from a real AF_UNIX listener at the path the harness binds.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import tempfile
import threading

import pytest

from browser.supervisor import _SupervisorRegistry

_ORIGIN = "https://accounts.example"
_TABS = [
    {"targetId": "T-stale", "type": "page", "url": f"{_ORIGIN}/login?old"},
    {"targetId": "T-other", "type": "page", "url": f"{_ORIGIN}/login"},
    {"targetId": "T-own", "type": "page", "url": f"{_ORIGIN}/login"},
]


class _FakeCDP:
    """Three same-origin page targets; every tab passes the form probe. Records attaches."""

    def __init__(self) -> None:
        self.attached: list[str] = []
        self.formless: set[str] = set()  # sessions whose form probe is falsy (form not rendered yet)
        self.tabs = _TABS
        self.url = ""
        self.loop = asyncio.new_event_loop()
        ready = threading.Event()
        threading.Thread(target=self._serve, args=(ready,), daemon=True).start()
        assert ready.wait(5)

    def _serve(self, ready: threading.Event) -> None:
        from websockets.asyncio.server import serve

        async def main():
            async with serve(self._handle, "127.0.0.1", 0) as server:
                self.url = f"ws://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}/devtools/browser/x"
                ready.set()
                await asyncio.Event().wait()

        self.loop.run_until_complete(main())

    async def _handle(self, ws) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            method, params = msg["method"], msg.get("params") or {}
            result: dict = {}
            if method == "Target.getTargets":
                result = {"targetInfos": self.tabs}
            elif method == "Target.attachToTarget":
                self.attached.append(params["targetId"])
                result = {"sessionId": f"S-{params['targetId']}"}
            elif method == "Runtime.evaluate" and params.get("expression") == "window.location.href":
                tab = next((t for t in self.tabs if f"S-{t['targetId']}" == msg.get("sessionId")), {})
                result = {"result": {"type": "string", "value": tab.get("url", "")}}
            elif method == "Runtime.evaluate":
                result = {"result": {"type": "boolean", "value": msg.get("sessionId") not in self.formless}}
            await ws.send(json.dumps({"id": msg["id"], "result": result}))


@pytest.fixture
def supervisor():
    cdp, registry = _FakeCDP(), _SupervisorRegistry()
    sup = registry.get_or_start("t", cdp.url, start_timeout=5)
    cdp.attached.clear()  # the initial attach
    try:
        yield sup, cdp
    finally:
        registry.stop_all()


def test_fill_focuses_the_tab_browser_exec_drives_not_the_first_on_the_origin(supervisor):
    sup, cdp = supervisor
    sup.set_driven_target("T-own")
    out = sup.focus_page(_ORIGIN, accept="!!document.querySelector('input[type=password]')")
    assert out["ok"] is True
    assert cdp.attached == ["T-own"]  # the stale and the other session's tab are never attached


@pytest.mark.parametrize("origin", [_ORIGIN, ""])  # "" = a fill that names no site (save_login)
def test_driven_tab_whose_form_has_not_rendered_is_still_the_only_candidate(supervisor, origin):
    sup, cdp = supervisor
    cdp.formless.add("S-T-own")
    sup.set_driven_target("T-own")
    assert sup.focus_page(origin, accept="!!document.querySelector('input[type=password]')")["ok"] is True
    assert cdp.attached == ["T-own"]  # no fall-through to a same-origin tab whose form did render


def test_inspecting_an_unrelated_page_keeps_the_exec_tab(supervisor):
    """browser_cdp inspecting another tab records that page (``has_driven_page``) with ``by_exec=False``:
    it must not become the tab every later fill focuses — browser_exec's tab still wins when it is on the
    origin, and only a tab browser_exec actually drove displaces it."""
    sup, cdp = supervisor
    sup.set_driven_target("T-own")  # browser_exec COMPLETED on this tab
    sup.set_driven_target("T-stale", by_exec=False)  # browser_cdp then inspected a different page
    assert sup.focus_page(_ORIGIN, accept="!!document.querySelector('input[type=password]')")["ok"] is True
    assert cdp.attached == ["T-own"]


def test_driven_tab_elsewhere_falls_back_to_the_origin_walk(supervisor):
    sup, cdp = supervisor
    sup.set_driven_target("T-closed-or-on-another-site")
    assert sup.focus_page(_ORIGIN, accept="true")["ok"] is True
    assert cdp.attached == ["T-stale"]


def test_the_driven_tab_wins_across_every_saved_origin_of_the_item(supervisor):
    """A login saved for two sites (#129715): another session's login tab on the first site must not
    outrank the tab browser_exec drives on the second, or the password lands in the wrong tab."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from tools import browser_vault_tool

    sup, cdp = supervisor
    cdp.tabs = [{"targetId": "T-other", "type": "page", "url": "https://first.example/login"},
                {"targetId": "T-own", "type": "page", "url": f"{_ORIGIN}/login"}]
    sup.set_driven_target("T-own")
    meta = SimpleNamespace(id="h", kind="login", origin="https://first.example",
                           allowed_origins=("https://first.example", _ORIGIN))
    with patch.object(browser_vault_tool, "_ensure_supervisor", return_value=sup):
        page = browser_vault_tool._bound_page_origin("t", meta, "login")
    assert (page.origin, page.session) == (_ORIGIN, "S-T-own")
    assert cdp.attached == ["T-own"]


def test_idle_time_starts_when_browser_exec_records_its_tab(monkeypatch):
    """browser_exec attaches at launch, can run long, then records the tab it drove
    (``set_driven_target``): the idle clock must restart at that record. The sweep 60 s later keeps the
    tab; once the recorded moment itself is idle past the timeout, the supervisor is reaped."""
    from browser import session as bs
    from browser import session_lifecycle as lifecycle
    from browser.supervisor import CDPSupervisor, SUPERVISOR_REGISTRY

    class _Clock:
        now = 0.0

        def time(self) -> float:
            return self.now

    clock = _Clock()
    monkeypatch.setattr(lifecycle, "time", clock)
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 120)
    monkeypatch.setattr(lifecycle, "_stop_idle_named_daemons", lambda: None)
    # Isolate the process-global tracking the fake clock is relative to.
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    sup = CDPSupervisor(task_id="drive-task", cdp_url="http://127.0.0.1:1")
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {"drive-task": sup})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})

    lifecycle.update_session_activity("drive-task")  # t=0: browser_exec attaches (get_or_start)
    clock.now = 90.0
    sup.set_driven_target("T-own")  # browser_exec completes at t=90
    assert bs._session_last_activity["drive-task"] == 90.0
    bs._session_owner_homes.pop("drive-task", None)  # the sweep must not re-enter a profile scope

    clock.now = 150.0  # 60 s after the record: still in use
    lifecycle.cleanup_inactive_sessions()
    assert SUPERVISOR_REGISTRY.get("drive-task") is sup
    assert lifecycle._supervisor_driven_target("drive-task", {}) == "T-own"
    assert bs._session_last_activity["drive-task"] == 90.0

    clock.now = 300.0  # 210 s after the recorded tab: genuinely idle now
    lifecycle.cleanup_inactive_sessions()
    assert SUPERVISOR_REGISTRY.get("drive-task") is None
    assert "drive-task" not in bs._session_last_activity


@pytest.mark.platforms("linux", "macos")
def test_a_long_browser_exec_keeps_its_supervisor_until_the_tab_is_recorded(monkeypatch):
    """A 150 s browser_exec call outlives the idle timeout: the pin around the command and the driven-tab
    record keeps the supervisor out of the janitor, and idle expiry resumes from the release."""
    from types import SimpleNamespace

    import tools.browser_use_cli as bu_cli
    from browser import session as bs
    from browser import session_lifecycle as lifecycle
    from browser import supervisor as browser_supervisor

    class _Clock:
        now = 1_000.0

        def time(self) -> float:
            return self.now

    clock = _Clock()
    monkeypatch.setattr(lifecycle, "time", clock)
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 120)
    monkeypatch.setattr(lifecycle, "_stop_idle_named_daemons", lambda: None)
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {"t": 1_000.0})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    recorded: list = []
    stopped: list = []
    during: dict[str, bool] = {}

    class _Sup:
        def set_driven_target(self, target_id):
            recorded.append(target_id)

    class _Registry:
        def __init__(self):
            self.sups = {"t": _Sup()}

        def get_or_start(self, task_id, cdp_url, **kw):
            return self.sups.setdefault(task_id, _Sup())

        def get(self, task_id, **kw):
            return self.sups.get(task_id)

        def stop(self, task_id):
            stopped.append(task_id)
            self.sups.pop(task_id, None)

    registry = _Registry()
    monkeypatch.setattr(browser_supervisor, "SUPERVISOR_REGISTRY", registry)
    monkeypatch.setattr(bs, "get_session_info",
                        lambda key: {"cdp_url": "ws://127.0.0.1:47000/devtools/browser/x", "features": {"local": True}})
    monkeypatch.setattr(bu_cli, "harness_current_target", lambda env: "T-own")
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: ["/bin/true"])

    def run_cli(cmd, code, env, timeout):
        clock.now += 150  # the browser-use call outlives the idle timeout
        lifecycle.cleanup_inactive_sessions()
        during["alive"] = "t" in registry.sups
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", run_cli)

    result = json.loads(bu_cli.browser_exec("print(1)", task_id="t"))
    assert result["success"] is True, result
    assert during["alive"] is True and recorded == ["T-own"]
    assert bs._session_last_activity["t"] == 1_150.0
    bs._session_owner_homes.pop("t", None)  # the sweeps must not re-enter a profile scope
    clock.now += 60
    lifecycle.cleanup_inactive_sessions()
    assert stopped == [] and "t" in registry.sups
    clock.now += 61
    lifecycle.cleanup_inactive_sessions()
    assert stopped == ["t"]


@pytest.mark.platforms("linux", "macos")
def test_a_named_session_call_pins_its_own_session_key(monkeypatch):
    """A named session's record lives under ``bu-named-<name>``, which ``owner_task_id`` cannot map to the
    task: the call pins that key too, so a 150 s sweep keeps it alive and its clock refreshes on exit."""
    from types import SimpleNamespace

    import tools.browser_use_cli as bu_cli
    from browser import session as bs
    from browser import session_lifecycle as lifecycle
    from browser import supervisor as browser_supervisor

    class _Clock:
        now = 1_000.0

        def time(self) -> float:
            return self.now

    named_key = bu_cli._backend_cache_key("t", "demo")
    clock = _Clock()
    monkeypatch.setattr(lifecycle, "time", clock)
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 120)
    monkeypatch.setattr(lifecycle, "_stop_idle_named_daemons", lambda: None)
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {named_key: 1_000.0, "t": 1_000.0})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    recorded: list = []
    stopped: list = []
    during: dict[str, bool] = {}

    class _Sup:
        def set_driven_target(self, target_id):
            recorded.append(target_id)

    class _Registry:
        def __init__(self):
            self.sups = {named_key: _Sup(), "t": _Sup()}

        def get_or_start(self, task_id, cdp_url, **kw):
            return self.sups.setdefault(task_id, _Sup())

        def get(self, task_id, **kw):
            return self.sups.get(task_id)

        def stop(self, task_id):
            stopped.append(task_id)
            self.sups.pop(task_id, None)

    registry = _Registry()
    monkeypatch.setattr(browser_supervisor, "SUPERVISOR_REGISTRY", registry)
    monkeypatch.setattr(bs, "get_session_info",
                        lambda key: {"cdp_url": "ws://127.0.0.1:47000/devtools/browser/x", "features": {"local": True}})
    monkeypatch.setattr(bu_cli, "harness_current_target", lambda env: "T-own")
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: ["/bin/true"])

    def run_cli(cmd, code, env, timeout):
        clock.now += 150  # the named-session call outlives the idle timeout
        lifecycle.cleanup_inactive_sessions()
        during["pinned"] = named_key in bs._pinned_activity_tasks
        during["alive"] = named_key in registry.sups
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", run_cli)

    result = json.loads(bu_cli.browser_exec("print(1)", session="demo", task_id="t"))
    assert result["success"] is True, result
    assert during == {"pinned": True, "alive": True}, during
    assert recorded == ["T-own"]
    assert bs._session_last_activity[named_key] == 1_150.0
    assert bs._session_last_activity["t"] == 1_150.0
    bs._session_owner_homes.clear()  # the sweeps must not re-enter a profile scope
    clock.now += 60
    lifecycle.cleanup_inactive_sessions()
    assert stopped == [] and named_key in registry.sups
    clock.now += 61  # 121 s after the release: genuinely idle
    lifecycle.cleanup_inactive_sessions()
    assert sorted(stopped) == sorted([named_key, "t"])


@pytest.mark.platforms("linux", "macos")
def test_a_worker_target_keeps_the_page_browser_exec_recorded(supervisor, monkeypatch):
    """Inspecting a worker target is not driving a tab: the page browser_exec recorded stays the driven
    target, and a later vault fill still focuses it."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from browser import session_cdp
    from browser.supervisor import SUPERVISOR_REGISTRY
    from tools import browser_cdp_tool, browser_vault_tool

    sup, cdp = supervisor
    cdp.tabs = [*cdp.tabs, {"targetId": "W-1", "type": "worker", "url": "https://acme.test/sw.js"}]
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {"t": sup})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    monkeypatch.setattr(session_cdp, "get_cdp_override", lambda: cdp.url)
    monkeypatch.setattr(session_cdp, "ensure_cdp_supervisor", lambda task_id: None)
    sup.set_driven_target("T-own")  # browser_exec recorded the login tab

    out = json.loads(browser_cdp_tool.browser_cdp(method="Runtime.evaluate", params={"expression": "1"},
                                                  target_id="W-1", task_id="t"))
    assert out["success"] is True, out
    assert sup._driven_target_id == "T-own"

    cdp.attached.clear()
    meta = SimpleNamespace(id="h", kind="login", origin=_ORIGIN, allowed_origins=(_ORIGIN,))
    with patch.object(browser_vault_tool, "_ensure_supervisor", return_value=sup):
        page = browser_vault_tool._bound_page_origin("t", meta, "login")
    assert (page.origin, page.session) == (_ORIGIN, "S-T-own")
    assert cdp.attached == ["T-own"]


@pytest.mark.platforms("linux", "macos")
def test_a_targeted_browser_cdp_call_sets_the_tab_a_later_vault_fill_focuses(supervisor, monkeypatch):
    """browser_cdp(target_id=...) drove that tab: it is recorded as the task's page, so a vault fill
    focuses it instead of the first same-origin tab."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from browser import session_cdp
    from browser.supervisor import SUPERVISOR_REGISTRY
    from tools import browser_cdp_tool, browser_vault_tool

    sup, cdp = supervisor
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {"t": sup})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    monkeypatch.setattr(session_cdp, "get_cdp_override", lambda: cdp.url)
    monkeypatch.setattr(session_cdp, "ensure_cdp_supervisor", lambda task_id: None)

    out = json.loads(browser_cdp_tool.browser_cdp(method="Runtime.evaluate", params={"expression": "1"},
                                                  target_id="T-own", task_id="t"))
    assert out["success"] is True, out
    assert sup._driven_target_id == "T-own" and sup.has_driven_page is True

    cdp.attached.clear()
    meta = SimpleNamespace(id="h", kind="login", origin=_ORIGIN, allowed_origins=(_ORIGIN,))
    with patch.object(browser_vault_tool, "_ensure_supervisor", return_value=sup):
        page = browser_vault_tool._bound_page_origin("t", meta, "login")
    assert (page.origin, page.session) == (_ORIGIN, "S-T-own")
    assert cdp.attached == ["T-own"]


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize(("owners", "expected"), [
    ({"BH_OWNER": "selected", "CLAUDE_CODE_SESSION_ID": "parent"}, "selected"),
    ({"CLAUDE_CODE_SESSION_ID": "parent", "CODEX_THREAD_ID": "thread"}, "parent"),
    ({"CODEX_THREAD_ID": "thread"}, "thread"),
    ({}, "default"),
])
def test_harness_current_target_reads_the_daemons_attached_tab(owners, expected):
    """Both vault and teardown query the actual owner without allocating a tab."""
    from browser import session_lifecycle
    from hermes_constants import socket_safe_tmpdir
    from tools import browser_use_cli as cli
    from tools.browser_harness_dirs import daemon_identity, harness_current_target, harness_owner

    runtime = tempfile.mkdtemp(prefix="bhct-", dir=socket_safe_tmpdir())
    env = {"BH_RUNTIME_DIR": runtime, "BU_NAME": "s1", **owners}
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # windows-footgun: ok — posix-only test
    server.bind(os.path.join(runtime, "bu-s1.sock"))
    server.listen(1)
    requests: list[dict] = []

    daemon = daemon_identity(env)
    current = {"target_id": "T-own", "page": None}  # a live blank tab
    replies = [current, current, {"target_id": None}, {"error": "No target with given id found"}]

    def answer():
        for reply in replies:
            conn, _ = server.accept()
            with conn:
                requests.append(json.loads(conn.recv(4096)))
                conn.sendall((json.dumps(reply) + "\n").encode())

    thread = threading.Thread(target=answer, daemon=True)
    thread.start()
    try:
        assert harness_current_target(env) == "T-own"
        cli.register_driven_daemon(daemon, harness_owner(env))
        cli.release_driven_daemon(daemon)
        assert session_lifecycle._daemon_current_targets([daemon]) == {"T-own"}
        assert harness_current_target(env) is None
        assert harness_current_target(env) is None
        thread.join(5)
        assert requests == [{"meta": "connection_status", "owner": expected}] * len(replies)
        assert harness_current_target({**env, "BU_NAME": "no-daemon"}) is None
    finally:
        cli.forget_driven_daemons([daemon])
        server.close()
        shutil.rmtree(runtime, ignore_errors=True)


@pytest.mark.platforms("linux", "macos")  # the fake CLI is a shell script
def test_browser_exec_records_its_daemons_tab_on_the_vault_supervisor(tmp_path, monkeypatch):
    import stat

    import tools.browser_use_cli as bu_cli
    from browser import session as bs
    from browser import supervisor as browser_supervisor

    recorded: list = []

    class _Sup:
        def set_driven_target(self, target_id):
            recorded.append(target_id)

    class _Registry:
        def get_or_start(self, task_id, cdp_url, **kw):
            return _Sup()

        def get(self, task_id):
            return _Sup() if task_id == "t" else None

    monkeypatch.setattr(browser_supervisor, "SUPERVISOR_REGISTRY", _Registry())
    monkeypatch.setattr(bs, "get_session_info",
                        lambda key: {"cdp_url": "ws://127.0.0.1:47000/devtools/browser/x", "features": {"local": True}})
    monkeypatch.setattr(bu_cli, "harness_current_target", lambda env: "T-own")
    cli = tmp_path / "browser-use"
    cli.write_text("#!/bin/sh\ncat > /dev/null\necho ok\n", encoding="utf-8")
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [str(cli)])

    result = json.loads(bu_cli.browser_exec("print(1)", task_id="t"))
    assert result["success"] is True, result
    assert recorded == ["T-own"]


@pytest.mark.platforms("linux", "macos")  # the fake CLI is a shell script
def test_a_call_the_bot_desktop_fence_refuses_leaves_the_driven_tab_alone(tmp_path, monkeypatch):
    import stat

    import tools.browser_use_cli as bu_cli
    from browser import session as bs
    from browser import supervisor as browser_supervisor

    recorded: list = []

    class _Sup:
        def set_driven_target(self, target_id):
            recorded.append(target_id)

    class _Registry:
        def get_or_start(self, task_id, cdp_url, **kw):
            return _Sup()

        def get(self, task_id):
            return _Sup()

    route = bu_cli._route_exec_current

    def bot_desktop_route(env, *a):
        env, err, sidecar, generation = route(env, *a)
        env[bu_cli._BOT_DESKTOP_BROWSER_SENTINEL] = "local"
        return env, err, sidecar, generation

    monkeypatch.setattr(browser_supervisor, "SUPERVISOR_REGISTRY", _Registry())
    monkeypatch.setattr(bs, "get_session_info",
                        lambda key: {"cdp_url": "ws://127.0.0.1:47000/devtools/browser/x", "features": {"local": True}})
    monkeypatch.setattr(bs, "run_fenced", lambda info, fn: {"success": False, "code": "human_has_control", "error": "x"})
    monkeypatch.setattr(bu_cli, "_route_exec_current", bot_desktop_route)
    monkeypatch.setattr(bu_cli, "harness_current_target", lambda env: "T-sidecar")
    cli = tmp_path / "browser-use"
    cli.write_text("#!/bin/sh\ncat > /dev/null\necho ok\n", encoding="utf-8")
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [str(cli)])

    assert json.loads(bu_cli.browser_exec("print(1)", task_id="t"))["code"] == "human_has_control"
    assert recorded == []  # the refused call never ran, so the supervisor keeps the tab it had


def test_turn_cleanup_keeps_the_driven_override_tab_until_idle(monkeypatch):
    """A standalone browser.cdp_url supervisor (no session record) holds the tab browser_exec drove, so
    per-turn cleanup defers it to the idle reaper; an explicit cleanup_browser still stops it (#179925)."""
    from types import SimpleNamespace

    from agent import chat_completion_helpers as helpers
    from browser import session as bs
    from browser import session_lifecycle as lifecycle
    from browser.supervisor import SUPERVISOR_REGISTRY

    bs._active_sessions.pop("task-driven", None)
    stopped, touched, started = [], [], []
    sup = SimpleNamespace(_driven_target_id="T-own",
                          snapshot=lambda: SimpleNamespace(pending_dialogs=()))
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "get", lambda task_id: sup)
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "stop", stopped.append)
    monkeypatch.setattr(lifecycle, "update_session_activity", touched.append)
    monkeypatch.setattr(lifecycle, "start_cleanup_thread", lambda: started.append(True))
    monkeypatch.setattr(helpers, "cleanup_browser", lambda task_id: stopped.append(task_id))
    monkeypatch.setattr(helpers, "is_persistent_env", lambda task_id: True)  # the VM half is not under test
    monkeypatch.setattr("browser.session_cloud.is_headed_mode", lambda: False)

    helpers.cleanup_task_resources(SimpleNamespace(verbose_logging=False), "task-driven")

    assert stopped == []  # the driven tab survives the turn ...
    assert touched == ["task-driven"] and started  # ... and the idle reaper now owns it

    lifecycle.cleanup_browser("task-driven")  # an explicit teardown still stops it
    assert stopped == ["task-driven"]
