"""Supervisor lifetime across idle sweeps: read-only lookups and user-prompt pins (browser/session_lifecycle.py)."""

import asyncio
import json
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from browser import session as bs
from browser import session_lifecycle as lifecycle
from terminal_backends.terminal_scope import bind_terminal_task

_ORIGIN = "https://accounts.example"


class _FakeCDP:
    """Two same-origin page targets: ``T-stale`` (another session's) and ``T-own`` (this task's)."""

    tabs = [
        {"targetId": "T-stale", "type": "page", "url": f"{_ORIGIN}/login?old"},
        {"targetId": "T-own", "type": "page", "url": f"{_ORIGIN}/login"},
    ]

    def __init__(self) -> None:
        self.attached: list[str] = []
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
            params = msg.get("params") or {}
            result: dict = {}
            if msg["method"] == "Target.getTargets":
                result = {"targetInfos": self.tabs}
            elif msg["method"] == "Target.attachToTarget":
                self.attached.append(params["targetId"])
                result = {"sessionId": f"S-{params['targetId']}"}
            elif msg["method"] == "Runtime.evaluate":
                result = {"result": {"type": "boolean", "value": True}}
            await ws.send(json.dumps({"id": msg["id"], "result": result}))


def test_read_only_supervisor_lookups_do_not_refresh_the_janitor_clock(monkeypatch):
    """The janitor's 30 s sweeps read the registry (``cleanup_inactive_sessions`` →
    ``_sweep_shared_browser_tabs`` → ``_supervisor_driven_target`` → ``get``): none of those reads may
    refresh the idle clock, or a shared-profile session nobody uses could never expire. A browser tool's
    ``touch=True`` still refreshes it."""
    from browser.supervisor import SUPERVISOR_REGISTRY

    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {})
    monkeypatch.setattr(bs, "_session_owner_homes", {"idle-task": ""})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    sup = SimpleNamespace(_driven_target_id=None,
                          snapshot=lambda: SimpleNamespace(pending_dialogs=()))
    with (
        patch.object(SUPERVISOR_REGISTRY, "_by_task", {"idle-task": sup}),
        patch.object(lifecycle, "_human_holds_in_scope", lambda key, info: False),
        patch.object(lifecycle, "_prune_shared_browser_tabs"),
        patch.object(lifecycle, "_stop_idle_named_daemons"),
    ):
        bs._active_sessions["idle-task"] = {
            "session_name": "s", "launcher_key": "L-idle", "shared_profile": True,
            "cdp_url": "ws://127.0.0.1:1/devtools/browser/x",
        }
        bs._session_last_activity["idle-task"] = last = time.time()

        lifecycle.cleanup_inactive_sessions()
        assert lifecycle._supervisor_driven_target("idle-task", {"owner_task_id": None}) is None
        assert SUPERVISOR_REGISTRY.get("idle-task") is sup
        assert bs._session_last_activity["idle-task"] == last

        assert SUPERVISOR_REGISTRY.get("idle-task", touch=True) is sup
        assert bs._session_last_activity["idle-task"] > last


def test_inactive_cleanup_keeps_no_selection_without_a_cdp_override(monkeypatch):
    """Only a task on a configured CDP override (the user's own browser) may keep its driven tab across an
    idle close: a managed browser (``bu-named-<name>``, ``<task>@<home>``, a ``::local`` sidecar) has no
    override and its endpoint dies with it, so remembering that tab would leak a dead entry into
    ``_idle_tabs`` and steal browser_vault's preview default for good."""
    from agent import inline_tool_executors as executors
    from browser import session_cdp
    from browser import supervisor as supervisor_mod
    from browser.supervisor import CDPSupervisor, SUPERVISOR_REGISTRY

    class _Clock:
        now = 1_000.0

        def time(self) -> float:
            return self.now

    monkeypatch.setattr(lifecycle, "time", _Clock())
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 10)
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {"managed": 0.0})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    monkeypatch.setattr(lifecycle, "_sweep_shared_browser_tabs", lambda: None)
    monkeypatch.setattr(lifecycle, "_stop_idle_named_daemons", lambda: None)
    monkeypatch.setattr("browser.session.session_for_task", lambda task_id: {})
    monkeypatch.setattr("agent.browser_page_registry.backend_for_task", lambda task_id: None)
    # No override configured (BROWSER_CDP_URL unset, no live ``/browser connect``).
    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: "")
    monkeypatch.setattr(supervisor_mod, "hermes_home_key", lambda: "/profile/home")
    monkeypatch.setattr(supervisor_mod, "_touch_activity", lambda task_id: None)  # keep the fake clock
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_idle_tabs", {})
    sup = CDPSupervisor(task_id="managed", cdp_url="ws://127.0.0.1:1/devtools/browser/x")
    sup.set_driven_target("T-managed")
    SUPERVISOR_REGISTRY._by_task["managed"] = sup
    SUPERVISOR_REGISTRY._home_by_task["managed"] = "/profile/home"  # a selection COULD be kept

    lifecycle.cleanup_inactive_sessions()
    assert SUPERVISOR_REGISTRY.get("managed") is None  # torn down like any managed browser
    assert SUPERVISOR_REGISTRY._idle_tabs == {}  # no dead endpoint remembered
    agent = SimpleNamespace(valid_tool_names=("drive_preview",))
    assert executors._preview_is_default_vault_target(agent, "managed") is True


def test_preview_ignores_a_saved_tab_that_is_no_longer_open(monkeypatch):
    """A saved idle selection must not pin browser_vault away from the Desktop preview once the external
    browser or the tab it names is gone: the probe discards the stale entry instead of trusting a dead
    endpoint for the rest of the process."""
    from agent import inline_tool_executors as executors
    from browser import session_cdp
    from browser import supervisor as supervisor_mod
    from browser.supervisor import SUPERVISOR_REGISTRY

    class _Clock:
        now = 1_000.0

        def time(self) -> float:
            return self.now

    clock = _Clock()
    cdp = _FakeCDP()

    def _mark(task_id: str) -> None:
        bs._session_last_activity[task_id] = clock.now

    monkeypatch.setattr(lifecycle, "time", clock)
    monkeypatch.setattr(lifecycle, "update_session_activity", _mark)
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 120)
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    monkeypatch.setattr(lifecycle, "_sweep_shared_browser_tabs", lambda: None)
    monkeypatch.setattr(lifecycle, "_stop_idle_named_daemons", lambda: None)
    monkeypatch.setattr("browser.session.session_for_task", lambda task_id: {})
    monkeypatch.setattr("agent.browser_page_registry.backend_for_task", lambda task_id: None)
    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: cdp.url)  # the user's own browser
    monkeypatch.setattr(session_cdp, "get_cdp_override", lambda: cdp.url)
    monkeypatch.setattr(supervisor_mod, "hermes_home_key", lambda: "/profile/home")
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_idle_tabs", {})
    agent = SimpleNamespace(valid_tool_names=("drive_preview",))
    try:
        sup = SUPERVISOR_REGISTRY.get_or_start("task", cdp.url, start_timeout=5)
        sup.set_driven_target("T-own")
        clock.now = 1_130.0
        lifecycle.cleanup_inactive_sessions()
        assert SUPERVISOR_REGISTRY._idle_tabs["task"][2:] == ("T-own", "T-own")

        # Browser and T-own are still open: the saved tab really is this task's page.
        assert executors._preview_is_default_vault_target(agent, "task") is False

        cdp.tabs = [t for t in cdp.tabs if t["targetId"] != "T-own"]  # the user closed that tab
        assert executors._preview_is_default_vault_target(agent, "task") is True
        assert "task" not in SUPERVISOR_REGISTRY._idle_tabs  # stale selection discarded, not trusted
    finally:
        SUPERVISOR_REGISTRY.stop_all()


def test_timed_out_idle_probe_preserves_the_saved_tab(monkeypatch):
    """A slow external browser must not cost the user their tab: an inconclusive probe (timeout) keeps the
    saved selection, so the vault call stays on the external browser and the retry still finds the tab
    browser_exec drove instead of silently falling back to the Desktop preview."""
    from agent import inline_tool_executors as executors
    from browser import session_cdp
    from browser import supervisor as supervisor_mod
    from browser.supervisor import SUPERVISOR_REGISTRY

    class _Clock:
        now = 1_000.0

        def time(self) -> float:
            return self.now

    clock = _Clock()
    cdp = _FakeCDP()

    def _mark(task_id: str) -> None:
        bs._session_last_activity[task_id] = clock.now

    monkeypatch.setattr(lifecycle, "time", clock)
    monkeypatch.setattr(lifecycle, "update_session_activity", _mark)
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 120)
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    monkeypatch.setattr(lifecycle, "_sweep_shared_browser_tabs", lambda: None)
    monkeypatch.setattr(lifecycle, "_stop_idle_named_daemons", lambda: None)
    monkeypatch.setattr("browser.session.session_for_task", lambda task_id: {})
    monkeypatch.setattr("agent.browser_page_registry.backend_for_task", lambda task_id: None)
    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: cdp.url)  # the user's own browser
    monkeypatch.setattr(session_cdp, "get_cdp_override", lambda: cdp.url)
    monkeypatch.setattr(supervisor_mod, "hermes_home_key", lambda: "/profile/home")
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_idle_tabs", {})
    agent = SimpleNamespace(valid_tool_names=("drive_preview",))
    try:
        sup = SUPERVISOR_REGISTRY.get_or_start("task", cdp.url, start_timeout=5)
        sup.set_driven_target("T-own")
        clock.now = 1_130.0
        lifecycle.cleanup_inactive_sessions()
        assert SUPERVISOR_REGISTRY._idle_tabs["task"][2:] == ("T-own", "T-own")

        def _slow_probe(*args, **kwargs):
            raise TimeoutError("slow browser")

        real_cdp_call = session_cdp._cdp_call
        monkeypatch.setattr(session_cdp, "_cdp_call", _slow_probe)
        assert executors._preview_is_default_vault_target(agent, "task") is False  # unknown ≠ gone
        assert "task" in SUPERVISOR_REGISTRY._idle_tabs

        monkeypatch.setattr(session_cdp, "_cdp_call", real_cdp_call)
        again = SUPERVISOR_REGISTRY.get_or_start("task", cdp.url, start_timeout=5)
        assert again is not sup and again._driven_target_id == "T-own"
        cdp.attached.clear()  # the fresh attach picks the first page; the fill must move to ours
        assert again.focus_page(_ORIGIN, accept="true")["session_id"] == "S-T-own"
        assert cdp.attached == ["T-own"]
    finally:
        SUPERVISOR_REGISTRY.stop_all()


def test_text_turn_after_idle_does_not_forget_the_driven_tab(monkeypatch):
    """After the janitor retires the socket, a text-only turn must NOT restart that task's idle clock:
    there is no socket to reap, and the saved selection has to survive until the browser is used again.
    Restarting it made the next sweep discard the tab, so the next fill landed on another page of a
    shared browser instead of the tab browser_exec drove."""
    from browser import session_cdp
    from browser import supervisor as supervisor_mod
    from browser.supervisor import SUPERVISOR_REGISTRY

    class _Clock:
        now = 1_000.0

        def time(self) -> float:
            return self.now

    clock = _Clock()
    cdp = _FakeCDP()

    def _mark(task_id: str) -> None:
        bs._session_last_activity[task_id] = clock.now

    monkeypatch.setattr(lifecycle, "time", clock)
    monkeypatch.setattr(lifecycle, "update_session_activity", _mark)  # no owner-home scopes in this test
    monkeypatch.setattr(lifecycle, "start_cleanup_thread", lambda: None)
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 120)
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    monkeypatch.setattr(lifecycle, "_sweep_shared_browser_tabs", lambda: None)
    monkeypatch.setattr(lifecycle, "_stop_idle_named_daemons", lambda: None)
    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: cdp.url)  # the user's own browser
    monkeypatch.setattr(supervisor_mod, "hermes_home_key", lambda: "/profile/home")
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_idle_tabs", {})
    try:
        sup = SUPERVISOR_REGISTRY.get_or_start("task", cdp.url, start_timeout=5)
        sup.set_driven_target("T-own")  # browser_exec COMPLETED at t=1000

        clock.now = 1_130.0  # idle past the timeout: only the socket is retired
        lifecycle.cleanup_inactive_sessions()
        assert SUPERVISOR_REGISTRY.get("task") is None
        assert SUPERVISOR_REGISTRY._idle_tabs["task"][2:] == ("T-own", "T-own")

        # A text-only turn: nothing to reap, so the idle clock must not restart.
        assert lifecycle.defer_browser_cleanup("task", headed=False) is True
        assert "task" not in bs._session_last_activity

        clock.now = 1_260.0  # a restarted clock would expire here and drop the tab
        lifecycle.cleanup_inactive_sessions()
        assert "task" in SUPERVISOR_REGISTRY._idle_tabs

        again = SUPERVISOR_REGISTRY.get_or_start("task", cdp.url, start_timeout=5)
        assert again is not sup and again._driven_target_id == "T-own"
        cdp.attached.clear()  # the fresh attach picks the first page; the fill must move to ours
        assert again.focus_page(_ORIGIN, accept="true")["session_id"] == "S-T-own"
        assert cdp.attached == ["T-own"]
    finally:
        SUPERVISOR_REGISTRY.stop_all()


def test_idle_override_keeps_selection_without_holding_the_socket(monkeypatch):
    """The janitor closes a standalone supervisor's socket on idle but KEEPS the tab browser_exec drove
    (``_idle_tabs``): the next call on the same endpoint restores that selection, so a fill never falls back
    to the first page of a shared browser. Preview also stays off that kept tab while the socket is down."""
    from browser import supervisor as supervisor_mod
    from browser.supervisor import CDPSupervisor, _SupervisorRegistry

    monkeypatch.setattr(supervisor_mod, "hermes_home_key", lambda: "/profile/home")
    monkeypatch.setattr(supervisor_mod, "_touch_activity", lambda task_id: None)
    registry = _SupervisorRegistry()
    sup = CDPSupervisor(task_id="t", cdp_url="ws://127.0.0.1:1/devtools/browser/x")
    sup.set_driven_target("T-own")
    registry._by_task["t"] = sup
    registry._home_by_task["t"] = "/profile/home"

    assert registry.retire_idle_tab("t") is True
    assert registry.get("t") is None  # the socket is gone, not the tab
    assert registry._idle_tabs["t"] == ("/profile/home", sup.cdp_url, "T-own", "T-own")
    assert registry.has_idle_tab("t") is True

    monkeypatch.setattr(CDPSupervisor, "start", lambda self, timeout=15.0: None)  # no endpoint needed
    fresh = registry.get_or_start("t", sup.cdp_url)
    assert fresh is not sup and fresh._has_driven_page is True
    assert (fresh._driven_target_id, fresh._exec_target_id) == ("T-own", "T-own")
    assert registry.has_idle_tab("t") is False


def test_a_pin_never_plants_activity_for_an_untracked_key(monkeypatch):
    """A sessionless route (``bu-named-kept``, a Desktop preview prompt) never registered activity:
    releasing its pin must not add a record, or the janitor would treat it as a live session."""
    monkeypatch.setattr(bs, "_session_last_activity", {})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})

    with lifecycle.pin_session_activity("bu-named-kept"):
        assert bs._pinned_activity_tasks == {"bu-named-kept": 1}

    assert bs._session_last_activity == {}
    assert bs._pinned_activity_tasks == {}


def test_enter_code_prompt_pins_the_standalone_supervisor(monkeypatch):
    """A user can take 150 s to find a code while the janitor runs: the pin keeps the bare task's
    supervisor and the records it owns (``<task>@<home>``) out of the sweep, and both clocks restart
    from the prompt's release — atomically with the unpin, so nothing is reapable in between."""
    from agent.vault_backends import unlock as unlock_mod
    from browser.supervisor import SUPERVISOR_REGISTRY
    from tools import browser_vault_tool

    class _Clock:
        now = 1_000.0

        def time(self) -> float:
            return self.now

    clock = _Clock()
    monkeypatch.setattr(lifecycle, "time", clock)
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 120)
    monkeypatch.setattr(lifecycle, "_stop_idle_named_daemons", lambda: None)
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {"t": 1_000.0, "t@profile": 1_000.0})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    stopped: list[bool] = []
    sup = SimpleNamespace(stop=lambda: stopped.append(True), current_page_session=lambda: "S1")
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {"t": sup})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    during: dict[str, bool] = {}

    def prompt(site, hint):
        clock.now += 150  # the user searches for the code while the janitor runs
        lifecycle.cleanup_inactive_sessions()
        during["alive"] = SUPERVISOR_REGISTRY.get("t") is sup
        during["owned_alive"] = "t@profile" in bs._session_last_activity
        return "246810"

    controls = [{"index": 0, "type": "text", "name": "otp", "label": "Code", "autocomplete": "one-time-code"}]
    fake_eval = lambda t, e: {"success": True,
                              "result": json.dumps(controls) if "querySelectorAll" in e else "https://acme.test/2fa"}
    fake_secret = lambda t, e: {"success": True, "result": json.dumps({"filled": 1})}
    unlock_mod.set_code_prompt_callback(prompt)
    try:
        with patch("agent.vault_backends.unlock.can_prompt_here", return_value=True), \
             patch.object(browser_vault_tool, "_focus_bound_origin", lambda *a, **k: None), \
             patch.object(browser_vault_tool, "_eval_js", side_effect=fake_eval), \
             patch.object(browser_vault_tool, "_eval_js_secret", side_effect=fake_secret):
            out = json.loads(browser_vault_tool.browser_vault_enter_code(task_id="t"))
    finally:
        unlock_mod.set_code_prompt_callback(None)

    assert out["success"] and during == {"alive": True, "owned_alive": True}, out
    assert bs._session_last_activity == {"t": 1_150.0, "t@profile": 1_150.0}
    bs._session_owner_homes.pop("t", None)  # the sweeps must not re-enter a profile scope
    clock.now += 60  # 60 s after the release is not idle yet
    lifecycle.cleanup_inactive_sessions()
    assert stopped == [] and "t" in bs._session_last_activity
    clock.now += 61  # 121 s after the release: genuinely idle
    lifecycle.cleanup_inactive_sessions()
    assert stopped == [True]
    assert "t" not in bs._session_last_activity and "t@profile" not in bs._session_last_activity


def test_save_login_prompt_pins_the_standalone_supervisor(monkeypatch):
    """The user can take minutes to type a login: the masked prompt holds the supervisor out of the
    janitor, and expiry resumes from the prompt's release."""
    from agent.vault_backends import unlock as unlock_mod
    from browser.supervisor import SUPERVISOR_REGISTRY
    from tools import browser_vault_tool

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
    stopped: list[bool] = []
    sup = SimpleNamespace(stop=lambda: stopped.append(True), has_driven_page=True,
                          current_page_session=lambda: "S1")
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {"t": sup})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    monkeypatch.setattr(unlock_mod, "can_prompt_here", lambda *a: True)
    monkeypatch.setattr(browser_vault_tool, "_focus_bound_origin", lambda *a, **k: None)
    monkeypatch.setattr(browser_vault_tool, "_current_page_origin", lambda task_id: "https://acme.test")
    during: dict[str, bool] = {}

    def prompt(origin, host):
        clock.now += 150  # the user types the login while the janitor runs
        lifecycle.cleanup_inactive_sessions()
        during["alive"] = SUPERVISOR_REGISTRY.get("t") is sup
        # Returning None declines the save: it stops here, the pin's job is done.

    monkeypatch.setattr(unlock_mod, "get_save_login_prompt_callback", lambda: prompt)

    out = json.loads(browser_vault_tool.browser_vault_save_login(task_id="t"))
    assert out["error_type"] == "save_declined" and during["alive"], out
    assert bs._session_last_activity["t"] == 1_150.0
    bs._session_owner_homes.pop("t", None)  # the sweeps must not re-enter a profile scope
    clock.now += 60
    lifecycle.cleanup_inactive_sessions()
    assert stopped == [] and "t" in bs._session_last_activity
    clock.now += 61
    lifecycle.cleanup_inactive_sessions()
    assert stopped == [True] and "t" not in bs._session_last_activity


def test_payment_confirmation_pins_the_standalone_supervisor(monkeypatch):
    """An unanswered card confirmation is not idle: the supervisor survives the prompt and is reaped
    only once the released prompt's own idle time runs out."""
    from browser.supervisor import SUPERVISOR_REGISTRY
    from tools import browser_vault_tool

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
    stopped: list[bool] = []
    sup = SimpleNamespace(stop=lambda: stopped.append(True), has_driven_page=True,
                          current_page_session=lambda: "S1")
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {"t": sup})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    meta = SimpleNamespace(kind="payment", label="card")
    backend = SimpleNamespace(name="vault", needs_unlock=False, get_meta=lambda handle: meta)
    monkeypatch.setattr("agent.vault_backends.backend_for_handle", lambda handle: backend)
    monkeypatch.setattr(browser_vault_tool, "_bound_page_origin",
                        lambda *a, **k: SimpleNamespace(origin="https://acme.test"))
    during: dict[str, bool] = {}

    def confirm(label, origin):
        clock.now += 150  # the user decides while the janitor runs
        lifecycle.cleanup_inactive_sessions()
        during["alive"] = SUPERVISOR_REGISTRY.get("t") is sup
        return False  # declined: the fill stops here

    monkeypatch.setattr(browser_vault_tool, "_confirm_payment_fill", confirm)

    out = json.loads(browser_vault_tool.browser_vault_fill("card-handle", task_id="t"))
    assert out["error_type"] == "payment_declined" and during["alive"], out
    assert bs._session_last_activity["t"] == 1_150.0
    bs._session_owner_homes.pop("t", None)  # the sweeps must not re-enter a profile scope
    clock.now += 60
    lifecycle.cleanup_inactive_sessions()
    assert stopped == [] and "t" in bs._session_last_activity
    clock.now += 61
    lifecycle.cleanup_inactive_sessions()
    assert stopped == [True] and "t" not in bs._session_last_activity


def test_http_discovery_timeout_preserves_the_idle_tab(monkeypatch):
    """An HTTP override resolves through ``/json/version``, a network probe. A slow one is inconclusive,
    not "the override changed" (the raw URL never equals the saved websocket URL), so it must keep the
    tab browser_exec drove — otherwise the fill silently falls back to the Desktop preview. A closed
    browser still drops it: there the endpoint really is gone."""
    import requests
    import urllib3

    from agent import inline_tool_executors as executors
    from browser import session_cdp
    from browser import supervisor as supervisor_mod
    from browser.supervisor import SUPERVISOR_REGISTRY

    saved = "ws://127.0.0.1:9333/devtools/browser/abc"
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    monkeypatch.setattr("browser.session.session_for_task", lambda task_id: {})
    monkeypatch.setattr("agent.browser_page_registry.backend_for_task", lambda task_id: None)
    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: "http://127.0.0.1:9333")  # the user's browser
    monkeypatch.setattr(supervisor_mod, "hermes_home_key", lambda: "/profile/home")
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_idle_tabs",
                        {"task": ("/profile/home", saved, "T-own", "T-own")})
    agent = SimpleNamespace(valid_tool_names=("drive_preview",))

    # Discovery times out: unknown is not gone, so the tab is kept and the fill stays off preview.
    monkeypatch.setattr(requests, "get", Mock(side_effect=requests.exceptions.ReadTimeout("slow")))
    assert SUPERVISOR_REGISTRY.has_live_idle_tab("task") is True
    assert executors._preview_is_default_vault_target(agent, "task") is False
    assert "task" in SUPERVISOR_REGISTRY._idle_tabs

    # Headers arrived and then the body stalled: requests reports that as a ConnectionError wrapping
    # urllib3's ReadTimeoutError, not a requests.Timeout — still a slow browser, so still keep the tab.
    monkeypatch.setattr(requests, "get", Mock(side_effect=requests.exceptions.ConnectionError(
        urllib3.exceptions.ReadTimeoutError(None, "/json/version", "Read timed out."))))
    assert SUPERVISOR_REGISTRY.has_live_idle_tab("task") is True
    assert executors._preview_is_default_vault_target(agent, "task") is False
    assert "task" in SUPERVISOR_REGISTRY._idle_tabs

    # Discovery recovers and still names this browser, and the tab it saved is still open.
    monkeypatch.setattr(requests, "get",
                        Mock(return_value=Mock(json=lambda: {"webSocketDebuggerUrl": saved})))

    async def _targets(*_args, **_kwargs):
        return {"targetInfos": [{"targetId": "T-own", "type": "page"}]}

    monkeypatch.setattr(session_cdp, "_cdp_call", _targets)
    assert SUPERVISOR_REGISTRY.has_live_idle_tab("task") is True
    assert executors._preview_is_default_vault_target(agent, "task") is False

    # The browser is gone: nothing listens, so the probe fails and preview takes the fill. requests
    # raises a ConnectionError around a MaxRetryError whose reason/context is a NewConnectionError —
    # which subclasses urllib3's ConnectTimeoutError and hence its TimeoutError, but is NOT a timeout.
    try:
        raise urllib3.exceptions.NewConnectionError(None, "[Errno 111] Connection refused")
    except urllib3.exceptions.NewConnectionError as refused:
        try:
            raise urllib3.exceptions.MaxRetryError(None, "/json/version", reason=refused) from refused
        except urllib3.exceptions.MaxRetryError as retry:
            closed = requests.exceptions.ConnectionError(retry)

    monkeypatch.setattr(requests, "get", Mock(side_effect=closed))
    assert executors._preview_is_default_vault_target(agent, "task") is True
    assert "task" not in SUPERVISOR_REGISTRY._idle_tabs


def _ask_question(wait):
    from tools.clarify_tool import clarify_tool

    def unanswered(questions):
        wait()
        return {"answers": {}, "outcome": "timed_out"}

    clarify_tool([{"question": "Which seat?"}], callback=unanswered)


def _ask_approval(wait):
    from approval.prompt import prompt_dangerous_approval

    def unanswered(*args, **kwargs):
        wait()
        return "timeout"

    prompt_dangerous_approval("rm -rf build", "recursive delete", approval_callback=unanswered)


@pytest.mark.parametrize("session", ["", "booking"])
@pytest.mark.parametrize("ask", [_ask_question, _ask_approval])
def test_an_unanswered_question_or_approval_holds_only_its_own_browser(monkeypatch, ask, session):
    """A person can leave a question or an approval waiting past the idle timeout: the browser the asking turn
    drove, also by name, survives with its page, another task's idle browser does not, and expiry resumes
    from when the prompt ended (#163710)."""
    import tools.browser_use_cli as bu_cli

    class _Clock:
        now = 1_000.0

        def time(self) -> float:
            return self.now

    clock = _Clock()
    key = bu_cli._backend_cache_key("t", session)
    other = bu_cli._backend_cache_key("other", "elsewhere" if session else "")
    monkeypatch.setattr(lifecycle, "time", clock)
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 120)
    monkeypatch.setattr(lifecycle, "_stop_idle_named_daemons", lambda: None)
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {key: 1_000.0, other: 1_000.0})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    for task, driven in (("t", key), ("other", other)):
        bu_cli._dispatch_pinned(task, driven, False, dict)
    open_during_wait: list[str] = []

    def wait():
        clock.now += 150
        lifecycle.cleanup_inactive_sessions()
        open_during_wait.extend(bs._session_last_activity)

    with bind_terminal_task("t"):
        ask(wait)

    assert open_during_wait == [key]
    assert bs._pinned_activity_tasks == {}
    clock.now += 60
    lifecycle.cleanup_inactive_sessions()
    assert key in bs._session_last_activity
    clock.now += 61
    lifecycle.cleanup_inactive_sessions()
    assert bs._session_last_activity == {} and not bs._named_session_tasks


def test_using_one_named_browser_does_not_keep_the_tasks_other_ones_open(monkeypatch):
    """Only a wait for a person reaches every named browser the task drove. An ordinary call holds its own, so a
    name the task stopped using still expires while it works in another."""
    import tools.browser_use_cli as bu_cli

    clock = SimpleNamespace(now=1_000.0)
    clock.time = lambda: clock.now
    booking, research = (bu_cli._backend_cache_key("t", name) for name in ("booking", "research"))
    monkeypatch.setattr(lifecycle, "time", clock)
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 120)
    monkeypatch.setattr(lifecycle, "_stop_idle_named_daemons", lambda: None)
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {booking: 1_000.0, research: 1_000.0})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    monkeypatch.setattr(bs, "_named_session_tasks", {})

    def working():
        clock.now += 90
        lifecycle.cleanup_inactive_sessions()
        return {}

    bu_cli._dispatch_pinned("t", booking, False, dict)
    bu_cli._dispatch_pinned("t", research, False, working)
    assert set(bs._session_last_activity) == {booking, research}
    bu_cli._dispatch_pinned("t", research, False, working)
    assert set(bs._session_last_activity) == {research}


def test_overlapping_prompts_hold_a_browser_first_used_while_one_waits(monkeypatch):
    """A tool call beside a waiting approval can open a named browser: it is held until the last prompt ends."""
    import tools.browser_use_cli as bu_cli

    clock = SimpleNamespace(now=1_000.0)
    clock.time = lambda: clock.now
    booking = bu_cli._backend_cache_key("t", "booking")
    monkeypatch.setattr(lifecycle, "time", clock)
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 120)
    monkeypatch.setattr(lifecycle, "_stop_idle_named_daemons", lambda: None)
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {})
    monkeypatch.setattr(bs, "_session_owner_homes", {})
    monkeypatch.setattr(bs, "_cleanup_failures", {})
    monkeypatch.setattr(bs, "_pinned_activity_tasks", {})
    monkeypatch.setattr(bs, "_named_session_tasks", {})

    def sweep_later():
        clock.now += 150
        lifecycle.cleanup_inactive_sessions()
        assert booking in bs._session_last_activity

    def first_wait():
        bs._session_last_activity[booking] = clock.now
        bu_cli._dispatch_pinned("t", booking, False, dict)
        _ask_question(sweep_later)
        sweep_later()

    with bind_terminal_task("t"):
        _ask_approval(first_wait)
    assert bs._pinned_activity_tasks == {}
    clock.now += 121
    lifecycle.cleanup_inactive_sessions()
    assert bs._session_last_activity == {}


def test_a_question_never_loads_the_browser(monkeypatch):
    monkeypatch.delitem(sys.modules, "browser.session_lifecycle")
    asked: list[bool] = []
    with bind_terminal_task("t"):
        _ask_question(lambda: asked.append(True))
    assert asked and "browser.session_lifecycle" not in sys.modules
