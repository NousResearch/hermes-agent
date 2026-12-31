"""Regression tests for browser session cleanup (browser/session_lifecycle.py)."""

import contextlib
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from browser import launcher
from browser import session as bs
from browser import session_lifecycle as lifecycle


class TestBrowserCleanup:
    def setup_method(self):
        self.orig_active_sessions = bs._active_sessions.copy()
        self.orig_session_last_activity = bs._session_last_activity.copy()
        self.orig_cleanup_done = bs._cleanup_done

    def teardown_method(self):
        bs._active_sessions.clear()
        bs._active_sessions.update(self.orig_active_sessions)
        bs._session_last_activity.clear()
        bs._session_last_activity.update(self.orig_session_last_activity)
        bs._cleanup_done = self.orig_cleanup_done

    def test_cleanup_browser_stops_a_standalone_cdp_override_supervisor(self, monkeypatch):
        """browser_vault/browser_cdp/browser_dialog attach a supervisor straight to browser.cdp_url with
        no session record; the per-turn teardown must stop it by task id (#179925)."""
        from browser import session_cdp

        stopped = []
        monkeypatch.setattr(session_cdp, "stop_cdp_supervisor", stopped.append)

        lifecycle.cleanup_browser("task-override-only")

        assert stopped == ["task-override-only"]

    @pytest.mark.parametrize("key", ["task-owned@profile", "task-owned::local"])
    def test_owned_session_key_keeps_the_immediate_turn_cleanup(self, key, monkeypatch):
        """A task's session record can live under an owned key (<task>@<home> / <task>::local): headless
        turn cleanup must still tear its browser down now, not defer it as a standalone supervisor."""
        from browser.supervisor import SUPERVISOR_REGISTRY

        bs._active_sessions[key] = {"session_name": "s"}
        bs._session_last_activity["task-owned"] = 123.0
        sup = SimpleNamespace(_driven_target_id="T-own",
                              snapshot=lambda: SimpleNamespace(pending_dialogs=()))
        monkeypatch.setattr(SUPERVISOR_REGISTRY, "get", lambda task_id: sup)

        assert lifecycle.defer_browser_cleanup("task-owned", headed=False) is False

        lifecycle.cleanup_browser("task-owned")
        assert "task-owned" not in bs._session_last_activity

    def test_read_only_supervisor_lookups_do_not_refresh_the_janitor_clock(self):
        """The janitor's 30 s sweeps read the registry (``cleanup_inactive_sessions`` →
        ``_sweep_shared_browser_tabs`` → ``_supervisor_driven_target`` → ``get``): none of those reads may
        refresh the idle clock, or a shared-profile session nobody uses could never expire. A browser
        tool's ``touch=True`` still refreshes it."""
        from browser.supervisor import SUPERVISOR_REGISTRY

        sup = SimpleNamespace(_driven_target_id=None,
                              snapshot=lambda: SimpleNamespace(pending_dialogs=()))
        with (
            patch.object(SUPERVISOR_REGISTRY, "_by_task", {"idle-task": sup}),
            patch.object(lifecycle, "_human_holds_in_scope", lambda key, info: False),
            patch.object(lifecycle, "_prune_shared_browser_tabs"),
            patch.object(lifecycle, "_stop_idle_named_daemons"),
            patch.dict(bs._session_owner_homes, {"idle-task": ""}),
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

    def test_cleanup_browser_clears_tracking_state(self):
        bs._active_sessions["task-1"] = {
            "session_name": "sess-1",
            "bb_session_id": None,
            "launcher_key": "task-1",
            "features": {"local": True},
        }
        bs._session_last_activity["task-1"] = 123.0

        with patch("browser.launcher.stop_browser") as mock_stop:
            lifecycle.cleanup_browser("task-1")

        assert "task-1" not in bs._active_sessions
        assert "task-1" not in bs._session_last_activity
        mock_stop.assert_called_once_with("task-1")


    def test_enter_code_prompt_pins_the_standalone_supervisor(self, monkeypatch):
        """A user can take 150 s to find a code while the janitor runs: the pin keeps the bare task's
        supervisor and the records it owns (``<task>@<home>``) out of the sweep, and both clocks restart
        from the prompt's release — atomically with the unpin, so nothing is reapable in between."""
        import json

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

    def test_save_login_prompt_pins_the_standalone_supervisor(self, monkeypatch):
        """The user can take minutes to type a login: the masked prompt holds the supervisor out of the
        janitor, and expiry resumes from the prompt's release."""
        import json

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

    def test_payment_confirmation_pins_the_standalone_supervisor(self, monkeypatch):
        """An unanswered card confirmation is not idle: the supervisor survives the prompt and is reaped
        only once the released prompt's own idle time runs out."""
        import json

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

    def test_emergency_cleanup_clears_all_tracking_state(self):
        bs._cleanup_done = False
        bs._active_sessions["task-1"] = {"session_name": "sess-1"}
        bs._active_sessions["task-2"] = {"session_name": "sess-2"}
        bs._session_last_activity["task-1"] = 1.0
        bs._session_last_activity["task-2"] = 2.0

        with (
            patch("browser.session_lifecycle.cleanup_all_browsers") as mock_cleanup_all,
            patch("browser.session_lifecycle.reap_orphaned_browser_sessions") as mock_reap,
        ):
            lifecycle.emergency_cleanup_all_sessions()

        mock_cleanup_all.assert_called_once_with()
        mock_reap.assert_called_once_with()
        assert bs._active_sessions == {}
        assert bs._session_last_activity == {}
        assert bs._cleanup_done is True


class TestInactivityJanitorMultiplex:
    """#86402 / #100738: the process-global janitor thread has no profile scope."""

    def setup_method(self):
        from agent import secret_scope

        self.saved = {
            name: getattr(bs, name).copy()
            for name in (
                "_active_sessions", "_session_last_activity",
                "_session_owner_homes", "_cleanup_failures",
            )
        }
        self.orig_timeout = bs.BROWSER_SESSION_INACTIVITY_TIMEOUT
        bs.BROWSER_SESSION_INACTIVITY_TIMEOUT = 0
        for name in self.saved:
            getattr(bs, name).clear()
        secret_scope.set_multiplex_active(True)

    def teardown_method(self):
        from agent import secret_scope

        secret_scope.set_multiplex_active(False)
        bs.BROWSER_SESSION_INACTIVITY_TIMEOUT = self.orig_timeout
        for name, saved in self.saved.items():
            live = getattr(bs, name)
            live.clear()
            live.update(saved)

    def test_janitor_tears_down_under_owner_profile_scope(self, tmp_path, monkeypatch):
        from agent import secret_scope
        from hermes_constants import (
            get_hermes_home, reset_hermes_home_override, set_hermes_home_override,
        )

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.delenv("BROWSER_USE_API_KEY", raising=False)
        monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
        p1 = tmp_path / "profiles" / "p1"
        p1.mkdir(parents=True)
        (p1 / ".env").write_text("BROWSER_USE_API_KEY=p1-key\n", encoding="utf-8")

        # Profile p1's turn opens the session; the janitor later runs unscoped.
        home_tok = set_hermes_home_override(str(p1))
        scope_tok = secret_scope.set_secret_scope(secret_scope.build_profile_secret_scope(p1))
        try:
            lifecycle.update_session_activity("t1")
            bs._active_sessions["t1"] = {"session_name": "s1", "bb_session_id": None,
                                         "launcher_key": "t1", "features": {"local": True}}
        finally:
            secret_scope.reset_secret_scope(scope_tok)
            reset_hermes_home_override(home_tok)
        bs._session_last_activity["t1"] -= 10

        seen = {}

        def fake_stop(launcher_key):
            seen["home"] = str(get_hermes_home())
            seen["key"] = secret_scope.get_secret("BROWSER_USE_API_KEY")

        with patch("browser.launcher.stop_browser", side_effect=fake_stop):
            lifecycle.cleanup_inactive_sessions()

        assert seen == {"home": str(p1), "key": "p1-key"}
        assert "t1" not in bs._session_last_activity
        assert "t1" not in bs._active_sessions
        assert "t1" not in bs._session_owner_homes

    def test_repeated_failures_force_reap_and_close_cloud_session(self):
        from unittest.mock import MagicMock

        bs._active_sessions["t1"] = {"session_name": "s1", "bb_session_id": "bb-1"}
        bs._session_last_activity["t1"] = 1.0
        provider = MagicMock()

        with (
            patch("browser.session_lifecycle.cleanup_single_session", side_effect=RuntimeError("boom")),
            patch("browser.session_cloud.get_cloud_provider", return_value=provider),
        ):
            for _ in range(bs.MAX_INACTIVITY_CLEANUP_FAILURES - 1):
                lifecycle.cleanup_inactive_sessions()
            # An activity touch must NOT reset the failure budget.
            lifecycle.update_session_activity("t1")
            bs._session_last_activity["t1"] = 1.0
            assert bs._cleanup_failures["t1"] == bs.MAX_INACTIVITY_CLEANUP_FAILURES - 1
            assert "t1" in bs._active_sessions
            provider.close_session.assert_not_called()

            lifecycle.cleanup_inactive_sessions()

        provider.close_session.assert_called_once_with("bb-1")
        assert "t1" not in bs._active_sessions
        assert "t1" not in bs._session_last_activity
        assert "t1" not in bs._cleanup_failures


class TestAtexitStopSwallowsInterrupt:
    def test_second_ctrl_c_during_join_does_not_propagate(self, monkeypatch):
        """A second Ctrl+C while the atexit hook waits on the janitor must not escape as a
        traceback (#10764): the thread is a daemon, the interpreter is already exiting."""

        class _InterruptedJoin:
            def join(self, timeout=None):
                raise KeyboardInterrupt

        monkeypatch.setattr(bs, "_cleanup_thread", _InterruptedJoin())
        monkeypatch.setattr(bs, "_cleanup_running", True)
        lifecycle.stop_cleanup_thread()  # must not raise
        assert bs._cleanup_running is False


class TestAtexitLifecycleUnimportable:
    def test_hook_stays_silent_when_lifecycle_import_fails(self, monkeypatch):
        """Mid-`hermes update` the on-disk tree can be half-new, so the atexit hook's import of
        the lifecycle module raises; the hook must stay silent (#112437)."""
        monkeypatch.setitem(sys.modules, "browser.session_lifecycle", None)  # import -> ImportError
        bs._atexit_cleanup()  # must not raise


@pytest.fixture
def isolated_sessions(monkeypatch):
    """Empty session + launcher registries, no janitor thread."""
    for name in ("_active_sessions", "_session_last_activity", "_session_owner_homes", "_cleanup_failures"):
        monkeypatch.setattr(bs, name, {})
    monkeypatch.setattr(launcher, "_browsers", {})
    monkeypatch.setattr(lifecycle, "start_cleanup_thread", lambda: None)
    return bs._active_sessions


def _attached_browser(key: str, cdp_url: str) -> launcher.LaunchedBrowser:
    return launcher.LaunchedBrowser(key=key, pid=os.getpid(), start_time=None, cdp_url=cdp_url,
                                    http_url="http://127.0.0.1:1", user_data_dir="/shared", owned=False,
                                    ephemeral=False, home_key="h")


class TestSharedBrowserSessions:
    """Several cache keys share one browser (Bot Desktop profile, browser.user_data_dir, real profile)."""

    def test_a_key_left_on_a_relaunched_shared_browser_rebuilds_on_the_live_endpoint(self, monkeypatch,
                                                                                    isolated_sessions):
        key = "profile:/shared"
        dead, live = "ws://127.0.0.1:9301/devtools/browser/dead", "ws://127.0.0.1:9302/devtools/browser/live"
        # The browser died and key 'b' already relaunched it: the launcher key is alive again, on a new endpoint.
        launcher._browsers[key] = _attached_browser(key, live)
        isolated_sessions.update({
            "a": {"session_name": "h_a", "cdp_url": dead, "launcher_key": key, "features": {"local": True}},
            "b": {"session_name": "h_b", "cdp_url": live, "launcher_key": key, "features": {"local": True}},
        })

        def build_from_launcher(cache_key, force_local):
            browser = launcher.get_browser(key)
            return {**bs._session_record("h", browser.cdp_url, {"local": True}), "launcher_key": key}
        monkeypatch.setattr(bs, "_create_session_for_key", build_from_launcher)

        assert bs.get_session_info("a")["cdp_url"] == live
        assert launcher.get_browser(key) is not None, "b's live browser must survive a's rebuild"


class _FakeSandbox:
    """The terminal sandbox's exec stream: one Chromium on the shared profile, launched by ``setsid``."""

    def __init__(self):
        self.running = None
        self.killed = []
        self.probes = 0  # liveness execs (the /dev/tcp check)
        self.probe_failure = None  # "exit-255" (docker/ssh transport error) or "timeout"
        self.forward_failures = 0  # connections through the port forward that never reached Chromium
        self.browser_id = "abc"  # a relaunch on the same port gets a new /devtools/browser/<id>
        self.launches = 0
        self.port_published = True  # False: the launched Chromium never writes DevToolsActivePort
        self.timeouts = set()  # argv[0] of execs ("cat", "kill") whose docker/ssh exec times out
        self.probe_barrier = None  # holds each liveness probe until a rival session probes too

    def run_in(self, env, argv, **kw):
        cmd = " ".join(argv)
        if _stop_target(argv) is not None and "kill" in self.timeouts:
            raise subprocess.TimeoutExpired(argv, kw.get("timeout"))
        if argv[0] in self.timeouts:
            raise subprocess.TimeoutExpired(argv, kw.get("timeout"))
        if "setsid" in cmd:
            self.running = 4242
            self.launches += 1
            return _Completed(0, b"4242 777\n")  # pid, start time
        if argv[0] == "cat" and not self.port_published:
            return _Completed(1)
        if "/dev/tcp" in cmd:
            self.probes += 1
            if self.probe_failure == "exit-255":
                return _Completed(255)
            if self.probe_failure == "timeout":
                raise subprocess.TimeoutExpired(argv, kw.get("timeout"))
        if "/dev/tcp" in cmd or argv[0] == "cat":
            found = f"9222\n/devtools/browser/{self.browser_id}\n".encode()
            answer = _Completed(0, found) if self.running else _Completed(3)
            if "/dev/tcp" in cmd and self.probe_barrier is not None:  # answered, then held until the rival probes
                with contextlib.suppress(threading.BrokenBarrierError):
                    self.probe_barrier.wait(timeout=1.0)
            return answer
        if _stop_target(argv) is not None:
            self.killed.append(_stop_target(argv))
            self.running = None
            return _Completed(0)
        return _Completed(1)


def _stop_target(argv):
    """The pid a ``stop_sandbox_browser`` exec signals (its identity check passed), else None."""
    if argv[:2] == ["bash", "-c"] and "kill -TERM" in argv[2] and len(argv) > 4:
        return int(argv[4])
    return None


class _Completed:
    def __init__(self, returncode, stdout=b""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, b""


@pytest.fixture
def fake_sandbox(monkeypatch, isolated_sessions):
    from browser import session_sandbox as browser_session_sandbox
    from bots.desktop import runtime, sandbox_host
    from terminal_backends import streams
    sandbox, env = _FakeSandbox(), object()
    monkeypatch.setattr(browser_session_sandbox, "_launched", {}, raising=False)
    monkeypatch.setattr(browser_session_sandbox, "_confirmed", {}, raising=False)
    monkeypatch.setattr(streams, "run_in", sandbox.run_in)
    monkeypatch.setattr(streams, "forward_port", lambda env, port, user=None: 50000 + port)
    monkeypatch.setattr(streams, "forward_failures", lambda env, port: sandbox.forward_failures, raising=False)
    monkeypatch.setattr(streams, "sandbox_temp_dir", lambda env: "/tmp")  # no-tmp: ok — sandbox-side path
    monkeypatch.setattr(runtime, "_sandbox_env", lambda create=False: env)
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":5"})
    monkeypatch.setattr(sandbox_host, "_user_for", lambda env: "hermes")
    monkeypatch.setattr(sandbox_host, "browser_profile_dir", lambda env: "/home/hermes/.bot-browser")
    monkeypatch.setattr(sandbox_host, "chromium_executable", lambda env: "/usr/bin/chromium")
    return sandbox


class TestSandboxSharedBrowser:
    """Every session placed in the terminal sandbox shares the one in-sandbox Chromium on the dock's profile."""

    def test_the_sandbox_browser_is_stopped_only_after_its_last_session_tears_down(self, fake_sandbox,
                                                                                 isolated_sessions):
        from browser.session_sandbox import create_sandbox_session
        isolated_sessions["task-A"] = create_sandbox_session("task-A")  # launches it
        isolated_sessions["task-B"] = create_sandbox_session("task-B")  # attaches to it

        lifecycle.cleanup_single_session("task-A")
        assert fake_sandbox.killed == [] and fake_sandbox.running, "B still uses the sandbox browser"

        lifecycle.cleanup_single_session("task-B")
        assert fake_sandbox.killed == [4242]

    def test_a_sandbox_session_is_dead_once_its_chromium_is_gone(self, fake_sandbox):
        from browser.session_sandbox import create_sandbox_session
        info = create_sandbox_session("task-A")
        assert bs._backend_dead(info) is False

        fake_sandbox.running = None  # crashed inside the sandbox
        fake_sandbox.forward_failures += 1  # the harness's next connection through the forward fails
        assert bs._backend_dead(info) is True

    def test_a_failed_or_timed_out_liveness_exec_keeps_the_live_browser(self, fake_sandbox, isolated_sessions,
                                                                      monkeypatch):
        """Only a definitive answer from inside the sandbox ("no DevTools port file", "port closed") means
        Chromium is gone; a docker/ssh exec that fails or times out says nothing about it."""
        from browser.session_sandbox import create_sandbox_session
        monkeypatch.setattr(bs, "_create_session_for_key", lambda key, force_local: create_sandbox_session(key))
        first = bs.get_session_info("task-A")
        for failure in ("exit-255", "timeout"):
            fake_sandbox.forward_failures += 1  # a connection through the forward failed: liveness is re-checked
            fake_sandbox.probe_failure = failure
            assert bs.get_session_info("task-A") is first, failure
        assert fake_sandbox.killed == [] and fake_sandbox.running == 4242

    def test_a_healthy_sandbox_session_spends_no_exec_per_browser_call(self, fake_sandbox, isolated_sessions,
                                                                     monkeypatch):
        from browser.session_sandbox import create_sandbox_session
        monkeypatch.setattr(bs, "_create_session_for_key", lambda key, force_local: create_sandbox_session(key))
        first = bs.get_session_info("task-A")
        fake_sandbox.probes = 0
        for _ in range(5):
            assert bs.get_session_info("task-A") is first
        assert fake_sandbox.probes == 0

    def test_a_browser_relaunched_on_the_same_port_is_rechecked_once_the_confirmation_expires(
            self, fake_sandbox, monkeypatch):
        """No forward failure surfaces for a relaunch the harness never connected through, so the confirmed
        answer is only trusted for a short while: healthy calls inside it spend no exec."""
        from browser import session_sandbox as browser_session_sandbox
        from browser.session_sandbox import create_sandbox_session
        clock = [1000.0]
        monkeypatch.setattr(browser_session_sandbox, "time", SimpleNamespace(monotonic=lambda: clock[0]))
        info = create_sandbox_session("task-A")
        fake_sandbox.browser_id = "relaunched"  # another process relaunched it on the same port
        fake_sandbox.probes = 0
        clock[0] += 5
        assert bs._backend_dead(info) is False and fake_sandbox.probes == 0, "inside the TTL: no exec"
        clock[0] += 60
        assert bs._backend_dead(info) is True
        assert fake_sandbox.probes == 1


class TestSandboxBrowserOwnership:
    """A sandbox Chromium this process spawned is always stoppable, and one container gets one launch."""

    @pytest.mark.parametrize("failure", ["never-ready", "interrupted"])
    def test_a_failed_start_stops_the_chromium_it_spawned(self, fake_sandbox, monkeypatch, failure):
        from browser import session_sandbox as browser_session_sandbox
        from browser.session_sandbox import create_sandbox_session
        from terminal_backends import streams
        if failure == "never-ready":
            fake_sandbox.port_published = False
            monkeypatch.setattr(browser_session_sandbox, "_LAUNCH_TIMEOUT_S", 0.0)
            expected = RuntimeError
        else:
            def interrupted(env, port, user=None):
                raise KeyboardInterrupt
            monkeypatch.setattr(streams, "forward_port", interrupted)
            expected = KeyboardInterrupt
        with pytest.raises(expected):
            create_sandbox_session("task-A")
        assert fake_sandbox.killed == [4242]
        assert browser_session_sandbox._launched == {}

    def test_a_timed_out_port_wait_is_a_readiness_failure(self, fake_sandbox, monkeypatch):
        from browser import session_sandbox as browser_session_sandbox
        from browser.session_sandbox import create_sandbox_session
        fake_sandbox.timeouts.add("cat")
        monkeypatch.setattr(browser_session_sandbox, "_LAUNCH_TIMEOUT_S", 0.01)
        with pytest.raises(RuntimeError, match="did not expose a DevTools endpoint"):
            create_sandbox_session("task-A")
        assert fake_sandbox.killed == [4242]

    def test_a_timed_out_stop_does_not_crash_the_teardown(self, fake_sandbox, isolated_sessions):
        from browser.session_sandbox import create_sandbox_session
        isolated_sessions["task-A"] = create_sandbox_session("task-A")
        fake_sandbox.timeouts.add("kill")
        lifecycle.cleanup_single_session("task-A")
        assert "task-A" not in isolated_sessions

    def test_sessions_racing_onto_one_container_launch_one_browser(self, fake_sandbox):
        from browser.session_sandbox import create_sandbox_session
        fake_sandbox.probe_barrier = threading.Barrier(2)
        results, errors = [], []

        def create(key):
            try:
                results.append(create_sandbox_session(key))
            except Exception as exc:  # surfaced by the assertion below
                errors.append(exc)
        threads = [threading.Thread(target=create, args=(key,)) for key in ("task-A", "task-B")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert errors == [] and len(results) == 2
        assert fake_sandbox.launches == 1
        assert {info["cdp_url"] for info in results} == {"ws://127.0.0.1:59222/devtools/browser/abc"}


class _FakeContainers:
    """Several terminal sandboxes (one ``env`` object per container), each with its own Chromium."""

    def __init__(self):
        self.current = None
        self.running = {}  # env -> pid
        self.killed = []  # (env, pid)
        self._next_pid = 5000

    def run_in(self, env, argv, **kw):
        cmd = " ".join(argv)
        if "setsid" in cmd:
            self._next_pid += 1
            self.running.setdefault(env, self._next_pid)
            return _Completed(0, f"{self._next_pid} 777\n".encode())
        if "/dev/tcp" in cmd or argv[0] == "cat":
            pid = self.running.get(env)
            return _Completed(0, f"9222\n/devtools/browser/{pid}\n".encode()) if pid else _Completed(3)
        if _stop_target(argv) is not None:
            pid = _stop_target(argv)
            self.killed.append((env, pid))
            if self.running.get(env) == pid:
                del self.running[env]
            return _Completed(0)
        return _Completed(1)


@pytest.fixture
def fake_containers(monkeypatch, isolated_sessions):
    from browser import session_sandbox as browser_session_sandbox
    from bots.desktop import runtime, sandbox_host
    from terminal_backends import streams
    containers = _FakeContainers()
    monkeypatch.setattr(browser_session_sandbox, "_launched", {}, raising=False)
    monkeypatch.setattr(browser_session_sandbox, "_confirmed", {}, raising=False)
    monkeypatch.setattr(streams, "run_in", containers.run_in)
    monkeypatch.setattr(streams, "forward_port", lambda env, port, user=None: 50000 + id(env) % 10000)
    monkeypatch.setattr(streams, "forward_failures", lambda env, port: 0, raising=False)
    monkeypatch.setattr(streams, "sandbox_temp_dir", lambda env: "/tmp")  # no-tmp: ok — sandbox-side path
    monkeypatch.setattr(runtime, "_sandbox_env", lambda create=False: containers.current)
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":5"})
    monkeypatch.setattr(sandbox_host, "_user_for", lambda env: "hermes")
    monkeypatch.setattr(sandbox_host, "browser_profile_dir", lambda env: "/home/hermes/.bot-browser")
    monkeypatch.setattr(sandbox_host, "chromium_executable", lambda env: "/usr/bin/chromium")
    return containers


def _in_home(home, fn):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    token = set_hermes_home_override(str(home))
    try:
        return fn()
    finally:
        reset_hermes_home_override(token)


class TestSandboxBrowserPerContainer:
    """The sandbox Chromium belongs to its container, not to the profile that started it."""

    def test_profiles_sharing_one_container_share_its_browser_until_the_last_session(self, fake_containers,
                                                                                  isolated_sessions, tmp_path):
        from browser.session_sandbox import create_sandbox_session
        shared = fake_containers.current = object()  # terminal.docker_shared_container_key
        isolated_sessions["a"] = _in_home(tmp_path / "a", lambda: create_sandbox_session("a"))
        isolated_sessions["b"] = _in_home(tmp_path / "b", lambda: create_sandbox_session("b"))
        pid = fake_containers.running[shared]

        _in_home(tmp_path / "a", lambda: lifecycle.cleanup_single_session("a"))
        assert fake_containers.killed == [], "profile b still uses the container's browser"
        _in_home(tmp_path / "b", lambda: lifecycle.cleanup_single_session("b"))
        assert fake_containers.killed == [(shared, pid)]

    def test_a_per_session_container_browser_stops_with_that_session(self, fake_containers, isolated_sessions):
        from browser.session_sandbox import create_sandbox_session
        first = fake_containers.current = object()  # container_persistent: false
        isolated_sessions["s1"] = create_sandbox_session("s1")
        second = fake_containers.current = object()
        isolated_sessions["s2"] = create_sandbox_session("s2")
        pids = dict(fake_containers.running)

        lifecycle.cleanup_single_session("s1")
        assert fake_containers.killed == [(first, pids[first])]
        lifecycle.cleanup_single_session("s2")
        assert fake_containers.killed == [(first, pids[first]), (second, pids[second])]


class _FakeCdpBrowser:
    """Real loopback WebSocket CDP server implementing ``Target.getTargets`` and ``Target.closeTarget``."""

    def __init__(self, targets: list[dict], *, hang_close: bool = False, on_close=None, on_get_targets=None):
        self.targets = [dict(t) for t in targets]
        self.closed: list[str] = []
        self._hang_close = hang_close
        self._on_close = on_close
        self._on_get_targets = on_get_targets
        self._lock = threading.Lock()
        self._server = None
        self._thread = None

    def __enter__(self):
        import json
        from websockets.sync.server import serve

        def _handler(ws):
            for raw in ws:
                req = json.loads(raw)
                method = req.get("method")
                if method == "Target.getTargets":
                    if self._on_get_targets is not None:
                        self._on_get_targets(self)
                    with self._lock:
                        result = {"targetInfos": list(self.targets)}
                elif method == "Target.closeTarget":
                    tid = (req.get("params") or {}).get("targetId")
                    with self._lock:
                        self.closed.append(tid)
                        if not self._hang_close:
                            self.targets = [t for t in self.targets if t["targetId"] != tid]
                    if self._on_close is not None:
                        self._on_close(tid)
                    if self._hang_close:
                        continue
                    result = {"success": True}
                else:
                    result = {}
                ws.send(json.dumps({"id": req["id"], "result": result}))

        self._server = serve(_handler, "127.0.0.1", 0)
        port = self._server.socket.getsockname()[1]
        self.cdp_url = f"ws://127.0.0.1:{port}/devtools/browser/fake"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        if self._server is not None:
            self._server.shutdown()
        if self._thread is not None:
            self._thread.join(timeout=5)


def _page(tid: str) -> dict:
    return {"targetId": tid, "type": "page", "url": f"https://example.test/{tid}", "title": tid}


class TestSharedBrowserTabCleanup:
    """Regression for #166411: shared browsers must close ended sessions' tabs and cap open page targets."""

    @pytest.fixture(autouse=True)
    def _clean_tab_state(self, monkeypatch):
        monkeypatch.setattr(lifecycle, "_shared_tab_activity", {}, raising=False)
        monkeypatch.setattr(lifecycle, "_session_targets", {}, raising=False)
        monkeypatch.setattr(lifecycle, "_hermes_created_tabs", {}, raising=False)
        monkeypatch.setattr(lifecycle, "_browser_prune_locks", {}, raising=False)
        monkeypatch.setattr(bs, "human_holds_shared_browser", lambda _info: False)

    def test_non_last_shared_session_teardown_closes_its_tabs_and_preserves_siblings(
            self, fake_sandbox, isolated_sessions, monkeypatch):
        from browser.session_sandbox import create_sandbox_session
        from browser.supervisor import SUPERVISOR_REGISTRY

        targets = [_page("T0"), _page("T-A"), _page("T-B"), {"targetId": "SW1", "type": "service_worker"}]
        with _FakeCdpBrowser(targets) as cdp:
            isolated_sessions["task-A"] = {**create_sandbox_session("task-A"), "cdp_url": cdp.cdp_url}
            isolated_sessions["task-B"] = {**create_sandbox_session("task-B"), "cdp_url": cdp.cdp_url}
            sups = {
                "task-A": SimpleNamespace(_driven_target_id="T-A", stop=lambda: None),
                "task-B": SimpleNamespace(_driven_target_id="T-B", stop=lambda: None),
            }
            monkeypatch.setattr(SUPERVISOR_REGISTRY, "get", sups.get)
            monkeypatch.setattr(SUPERVISOR_REGISTRY, "stop", lambda k: sups.pop(k, None))
            lk = isolated_sessions["task-A"]["launcher_key"]
            lifecycle.record_session_created_targets("task-A", ["T-A"], launcher_key=lk)
            lifecycle.record_session_created_targets("task-B", ["T-B"], launcher_key=lk)
            lifecycle._session_targets.clear()  # attribution comes from the driven target alone

            lifecycle.cleanup_single_session("task-A")

            assert cdp.closed == ["T-A"]
            assert [t["targetId"] for t in cdp.targets] == ["T0", "T-B", "SW1"]
            assert fake_sandbox.killed == [] and fake_sandbox.running, "task-B still uses the sandbox browser"

    @staticmethod
    def _fake_harness(monkeypatch, tmp_path):
        import sys
        import textwrap
        from tools import browser_use_cli as bu_cli

        fake_dir = tmp_path / "fake_transport"
        fake_dir.mkdir()
        (fake_dir / "sitecustomize.py").write_text(textwrap.dedent("""\
            import browser_harness.helpers as h
            import browser_harness.admin as admin, browser_harness.telemetry as telemetry
            seq = iter(["T-A1", "T-A2"])
            # 0.1.16 creates new_tab() via daemon IPC, not the CDP helper.
            def send(req, **kwargs):
                if req.get("meta") == "new_tab":
                    return {"target_id": next(seq)}
                return {}
            h._send = send
            h.cdp = lambda *a, **k: {}
            h.switch_tab = lambda tid: None
            h.goto_url = lambda url: None
            h.current_tab = lambda: {"targetId": "T0", "url": "https://existing.test"}
            admin.ensure_daemon = admin.print_update_banner = lambda *a, **k: None
            admin.daemon_alive = lambda *a, **k: True
            telemetry.is_enabled = lambda: False
            telemetry.capture_cli_event = lambda *a, **k: None
        """), encoding="utf-8")
        orig_site_dir = bu_cli._harness_site_dir() or ""
        combined_site = os.pathsep.join(p for p in (str(fake_dir), orig_site_dir) if p)
        monkeypatch.setattr(bu_cli, "_harness_site_dir", lambda: combined_site)
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable, "-m", "browser_harness.run"])
        monkeypatch.setattr(bu_cli, "_attach_vault_supervisor", lambda env, task_id: None)
        monkeypatch.setattr(bu_cli, "_record_driven_tab", lambda env, task_id: None)
        monkeypatch.setattr(bu_cli, "_reload_if_republished", lambda env, gen: None)
        monkeypatch.setattr(bu_cli, "_own_harness_daemon", lambda env: False)
        monkeypatch.setattr(bu_cli, "_driven_daemons", {})
        monkeypatch.setattr(bu_cli, "_exec_route_is_sidecar", {}, raising=False)
        return bu_cli

    def test_browser_exec_two_new_tabs_in_one_call_both_close_on_teardown(
            self, fake_sandbox, isolated_sessions, monkeypatch, tmp_path):
        import json
        from browser.session_sandbox import create_sandbox_session

        bu_cli = self._fake_harness(monkeypatch, tmp_path)
        with _FakeCdpBrowser([_page("T0"), _page("T-A1"), _page("T-A2")]) as cdp:
            isolated_sessions["task-A"] = {**create_sandbox_session("task-A"), "cdp_url": cdp.cdp_url}
            isolated_sessions["task-B"] = {**create_sandbox_session("task-B"), "cdp_url": cdp.cdp_url}
            monkeypatch.setattr(bu_cli, "_route_exec_current",
                                lambda env, *a: ({**env, "BU_CDP_WS": cdp.cdp_url}, None, False, 0))
            res = json.loads(bu_cli.browser_exec(
                "new_tab(); goto_url('data:text/html,1'); new_tab(); goto_url('data:text/html,2')",
                task_id="task-A", timeout_s=30,
            ))
            assert res["success"] is True, res

            lifecycle.cleanup_single_session("task-A")
            assert set(cdp.closed) == {"T-A1", "T-A2"}
            assert [t["targetId"] for t in cdp.targets] == ["T0"]

    def test_real_profile_teardown_closes_session_tab_and_keeps_last_page(self, isolated_sessions, monkeypatch):
        from browser.supervisor import SUPERVISOR_REGISTRY

        with _FakeCdpBrowser([_page("T0"), _page("T-RP")]) as cdp:
            isolated_sessions["rp-task"] = {
                "session_name": "rp_1", "cdp_url": cdp.cdp_url, "launcher_key": "hermes-real-profile@h",
                "shared_profile": True, "features": {"local": True, "real_profile": True},
            }
            sups = {"rp-task": SimpleNamespace(_driven_target_id="T-RP", stop=lambda: None)}
            monkeypatch.setattr(SUPERVISOR_REGISTRY, "get", sups.get)
            monkeypatch.setattr(SUPERVISOR_REGISTRY, "stop", lambda k: sups.pop(k, None))
            lifecycle.record_session_created_targets("rp-task", ["T-RP"], launcher_key="hermes-real-profile@h")
            lifecycle._session_targets.clear()

            with patch("browser.launcher.stop_browser") as mock_stop:
                lifecycle.cleanup_single_session("rp-task")
                mock_stop.assert_not_called()

            assert cdp.closed == ["T-RP"]
            assert [t["targetId"] for t in cdp.targets] == ["T0"]

            # Never close the sole remaining page target in a browser that stays alive.
            isolated_sessions["rp-last"] = {
                "session_name": "rp_2", "cdp_url": cdp.cdp_url, "launcher_key": "hermes-real-profile@h",
                "shared_profile": True, "features": {"local": True, "real_profile": True},
                "target_ids": ["T0"],
            }
            lifecycle.cleanup_single_session("rp-last")
            assert [t["targetId"] for t in cdp.targets] == ["T0"]

    def test_named_session_teardown_closes_daemon_tab_and_reloads_only_its_daemon(
            self, fake_sandbox, isolated_sessions, monkeypatch):
        from browser.session_sandbox import create_sandbox_session
        from tools import browser_harness_dirs, browser_use_cli as bu_cli

        d1 = ("/rt", "1", "/tmp", "1", "topic1")
        d2 = ("/rt", "1", "/tmp", "1", "topic2")
        reloaded: list = []
        monkeypatch.setattr(bu_cli, "_driven_daemons", {d1: "home1", d2: "home1"})
        monkeypatch.setattr(bu_cli, "_reload_daemons", lambda ds: reloaded.extend(ds))
        monkeypatch.setattr(
            browser_harness_dirs, "harness_current_target",
            lambda env, timeout=1.0: {"topic1": "T1", "topic2": "T2"}.get(env.get("BU_NAME")),
        )
        with _FakeCdpBrowser([_page("T0"), _page("T1"), _page("T2")]) as cdp:
            isolated_sessions["bu-named-topic1"] = {
                **create_sandbox_session("bu-named-topic1"), "cdp_url": cdp.cdp_url, "home_key": "home1",
            }
            isolated_sessions["bu-named-topic2"] = {
                **create_sandbox_session("bu-named-topic2"), "cdp_url": cdp.cdp_url, "home_key": "home1",
            }
            lk = isolated_sessions["bu-named-topic1"]["launcher_key"]
            lifecycle.record_session_created_targets("own-tab-preamble", ["T1", "T2"], launcher_key=lk)
            lifecycle._session_targets.clear()  # attribution comes from the daemon's current tab alone

            lifecycle.cleanup_single_session("bu-named-topic1")

            assert cdp.closed == ["T1"]
            assert [t["targetId"] for t in cdp.targets] == ["T0", "T2"]
            assert reloaded == [d1]
            assert d2 in bu_cli._driven_daemons

    def test_real_profile_record_teardown_keeps_daemon_its_live_cloud_sibling_drives(
            self, isolated_sessions, monkeypatch):
        from tools import browser_harness_dirs, browser_use_cli as bu_cli

        daemon = ("/rt", "1", "/tmp", "1", "topic")
        reloaded: list = []
        monkeypatch.setattr(bu_cli, "_driven_daemons", {daemon: "home1"})
        monkeypatch.setattr(bu_cli, "_reload_daemons", lambda ds: reloaded.extend(ds))
        monkeypatch.setattr(browser_harness_dirs, "harness_current_target", lambda env, timeout=1.0: "T1")
        with _FakeCdpBrowser([_page("T0"), _page("T1")]) as cdp:
            isolated_sessions["bu-named-topic"] = {
                "session_name": "c", "cdp_url": "wss://cloud.test/x", "features": {}, "home_key": "home1",
            }
            isolated_sessions["bu-named-topic::rp"] = {
                "session_name": "rp", "cdp_url": cdp.cdp_url, "launcher_key": "hermes-real-profile@home1",
                "shared_profile": True, "features": {"local": True, "real_profile": True}, "home_key": "home1",
            }
            lifecycle.record_session_created_targets(
                "own-tab-preamble", ["T1"], launcher_key="hermes-real-profile@home1")

            lifecycle.cleanup_single_session("bu-named-topic::rp")

            assert reloaded == []
            assert daemon in bu_cli._driven_daemons
            assert cdp.closed == []

    def test_cloud_sibling_publishing_during_target_read_keeps_the_daemon_running(
            self, isolated_sessions, monkeypatch):
        from tools import browser_harness_dirs, browser_use_cli as bu_cli

        daemon = ("/rt", "1", "/tmp", "1", "topic")
        reloaded: list = []
        reading, published = threading.Event(), threading.Event()

        def paused_target_read(env, timeout=1.0):
            reading.set()
            assert published.wait(5)
            return "T1"

        monkeypatch.setattr(bu_cli, "_driven_daemons", {daemon: "home1"})
        monkeypatch.setattr(bu_cli, "_reload_daemons", lambda ds: reloaded.extend(ds))
        monkeypatch.setattr(browser_harness_dirs, "harness_current_target", paused_target_read)
        with _FakeCdpBrowser([_page("T0"), _page("T1")]) as cdp:
            isolated_sessions["bu-named-topic::rp"] = {
                "session_name": "rp", "cdp_url": cdp.cdp_url, "launcher_key": "hermes-real-profile@home1",
                "shared_profile": True, "features": {"local": True, "real_profile": True}, "home_key": "home1",
            }
            lifecycle.record_session_created_targets("t", ["T1"], launcher_key="hermes-real-profile@home1")
            teardown = threading.Thread(target=lifecycle.cleanup_single_session, args=("bu-named-topic::rp",))
            teardown.start()
            assert reading.wait(5)
            with bs._cleanup_lock:
                bs._publish("bu-named-topic", {"session_name": "c", "cdp_url": "wss://cloud.test/x",
                                               "features": {}}, "home1")
            published.set()
            teardown.join(5)

            assert not teardown.is_alive()
            assert reloaded == []
            assert daemon in bu_cli._driven_daemons
            assert cdp.closed == []

    def test_janitor_evicts_only_unowned_hermes_tabs_preserving_human_and_sibling_tabs(
            self, fake_sandbox, isolated_sessions, monkeypatch):
        from browser.session_sandbox import create_sandbox_session
        from browser.supervisor import SUPERVISOR_REGISTRY

        clock = [1000.0]
        monkeypatch.setattr(lifecycle, "MAX_SHARED_BROWSER_TABS", 5, raising=False)
        monkeypatch.setattr(lifecycle, "SHARED_TAB_IDLE_TIMEOUT_S", 60.0, raising=False)
        monkeypatch.setattr(lifecycle.time, "monotonic", lambda: clock[0])
        sups = {"task-B": SimpleNamespace(_driven_target_id="T-live", stop=lambda: None)}
        monkeypatch.setattr(SUPERVISOR_REGISTRY, "get", sups.get)

        targets = ([_page(f"U{i}") for i in range(4)]
                   + [_page("H0"), _page("H1"), _page("T-B-bg"), _page("T-live")])
        with _FakeCdpBrowser(targets) as cdp:
            info_b = {**create_sandbox_session("task-B"), "cdp_url": cdp.cdp_url}
            lk = info_b["launcher_key"]
            isolated_sessions["task-B"] = info_b
            # Record Hermes-created tabs: U0..U3 are unowned (ended session), T-B-bg & T-live belong to task-B.
            # H0 and H1 are external/human-opened pages never created by Hermes.
            lifecycle.record_session_created_targets("ended", [f"U{i}" for i in range(4)], launcher_key=lk)
            lifecycle._session_targets.pop("ended", None)
            lifecycle.record_session_created_targets("task-B", ["T-B-bg", "T-live"], launcher_key=lk)

            # First sweep caps 8 pages to 5 by evicting 3 unowned Hermes tabs, keeping human + all sibling tabs.
            lifecycle.cleanup_inactive_sessions()
            remaining = [t["targetId"] for t in cdp.targets]
            assert len(remaining) == 5
            assert {"H0", "H1", "T-B-bg", "T-live"}.issubset(remaining)

            # After idle timeout, the last unowned Hermes tab closes; human and sibling non-current tabs stay.
            clock[0] += 120.0
            lifecycle.cleanup_inactive_sessions()
            assert [t["targetId"] for t in cdp.targets] == ["H0", "H1", "T-B-bg", "T-live"]

            # Teardown of another session also protects sibling non-current T-B-bg and human tabs even under cap=1.
            monkeypatch.setattr(lifecycle, "MAX_SHARED_BROWSER_TABS", 1, raising=False)
            isolated_sessions["task-A"] = {**info_b, "target_ids": []}
            lifecycle.cleanup_single_session("task-A")
            assert [t["targetId"] for t in cdp.targets] == ["H0", "H1", "T-B-bg", "T-live"]

    def test_concurrent_teardowns_never_close_last_remaining_page(self, isolated_sessions, monkeypatch):
        from concurrent.futures import ThreadPoolExecutor
        from browser.supervisor import SUPERVISOR_REGISTRY

        barrier = threading.Barrier(2)
        with _FakeCdpBrowser([_page("T-A"), _page("T-B")]) as cdp:
            info = {
                "session_name": "rp", "cdp_url": cdp.cdp_url, "launcher_key": "hermes-real-profile@h",
                "shared_profile": True, "features": {"local": True, "real_profile": True},
            }
            for key, tid in (("A", "T-A"), ("B", "T-B")):
                isolated_sessions[key] = dict(info)
            sups = {
                "A": SimpleNamespace(_driven_target_id="T-A", stop=lambda: None),
                "B": SimpleNamespace(_driven_target_id="T-B", stop=lambda: None),
            }
            monkeypatch.setattr(SUPERVISOR_REGISTRY, "get", sups.get)
            monkeypatch.setattr(SUPERVISOR_REGISTRY, "stop", lambda k: sups.pop(k, None))
            lifecycle.record_session_created_targets("x", ["T-A", "T-B"], launcher_key="hermes-real-profile@h")
            lifecycle._session_targets.clear()
            orig_release = lifecycle.release_session_backend

            def fenced(*args):
                barrier.wait(5)
                orig_release(*args)

            monkeypatch.setattr(lifecycle, "release_session_backend", fenced)
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(lifecycle.cleanup_single_session, ["A", "B"]))

            assert len(cdp.closed) == 1
            assert len(cdp.targets) == 1

    def test_unresponsive_browser_aborts_after_one_bounded_deadline(self, monkeypatch):
        import time as _time

        monkeypatch.setattr(lifecycle, "_TAB_CDP_TIMEOUT_S", 0.4, raising=False)
        lock_free: list[bool] = []

        def _check_lock(_tid):
            got = bs._cleanup_lock.acquire(blocking=False)
            lock_free.append(got)
            if got:
                bs._cleanup_lock.release()

        targets = [_page("T0")] + [_page(f"U{i}") for i in range(5)]
        with _FakeCdpBrowser(targets, hang_close=True, on_close=_check_lock) as cdp:
            t0 = _time.monotonic()
            closed = lifecycle._prune_shared_browser_tabs(
                "lk", cdp.cdp_url, close_ids={f"U{i}" for i in range(5)},
            )
            elapsed = _time.monotonic() - t0

        assert closed == 0
        assert len(cdp.closed) == 1, f"expected immediate abort after 1st timeout, got {cdp.closed}"
        assert elapsed < 2.0, f"prune stalled for {elapsed:.2f}s"
        assert lock_free == [True], "global _cleanup_lock must stay free during CDP I/O"

    def test_human_lease_prevents_shared_tab_closing(self, fake_sandbox, isolated_sessions, monkeypatch):
        from browser.session_sandbox import create_sandbox_session

        monkeypatch.setattr(bs, "human_holds_shared_browser", lambda _info: True)
        monkeypatch.setattr(lifecycle, "MAX_SHARED_BROWSER_TABS", 1, raising=False)
        with _FakeCdpBrowser([_page("T0"), _page("T-A"), _page("T-B")]) as cdp:
            isolated_sessions["task-A"] = {
                **create_sandbox_session("task-A"), "cdp_url": cdp.cdp_url, "target_ids": ["T-A"],
            }
            isolated_sessions["task-B"] = {**create_sandbox_session("task-B"), "cdp_url": cdp.cdp_url}

            lifecycle.cleanup_single_session("task-A")
            lifecycle.cleanup_inactive_sessions()

            assert cdp.closed == []
            assert [t["targetId"] for t in cdp.targets] == ["T0", "T-A", "T-B"]

    def test_concurrent_sibling_tab_creation_during_sweep_is_not_evicted(self, isolated_sessions, monkeypatch):
        monkeypatch.setattr(lifecycle, "MAX_SHARED_BROWSER_TABS", 3, raising=False)
        lk = "sandbox:shared:/profile"

        def _create_tab_mid_sweep(browser):
            if not any(t["targetId"] == "T-NEW" for t in browser.targets):
                browser.targets.append(_page("T-NEW"))
                lifecycle.record_session_created_targets("task-B", ["T-NEW"], launcher_key=lk)

        with _FakeCdpBrowser([_page("H0"), _page("H1"), _page("T-B1")], on_get_targets=_create_tab_mid_sweep) as cdp:
            isolated_sessions["task-B"] = {
                "session_name": "sb_b", "cdp_url": cdp.cdp_url, "launcher_key": lk,
                "shared_profile": True, "features": {"local": True, "sandbox": True},
            }
            lifecycle.record_session_created_targets("task-B", ["T-B1"], launcher_key=lk)

            lifecycle.cleanup_inactive_sessions()

            assert "T-NEW" not in cdp.closed
            assert [t["targetId"] for t in cdp.targets] == ["H0", "H1", "T-B1", "T-NEW"]

    @pytest.mark.parametrize("cloud", [False, True], ids=["auto-upgrade", "local-under-cloud"])
    def test_real_profile_browser_exec_tabs_close_on_cleanup_browser(
            self, isolated_sessions, monkeypatch, tmp_path, cloud):
        import json
        from browser import session_cdp, session_cloud, session_real_profile

        bu_cli = self._fake_harness(monkeypatch, tmp_path)
        monkeypatch.setattr(bu_cli, "_real_profile_consented", lambda: True)
        monkeypatch.setattr(bu_cli, "_real_profile_fallback", {})
        monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: "")
        monkeypatch.setattr(session_cdp, "get_cdp_override", lambda: "")
        monkeypatch.setattr(session_cloud, "get_cloud_provider", lambda: object() if cloud else None)
        monkeypatch.setattr(bu_cli, "is_legacy_browser_use_cloud_config", lambda _cfg: False)
        with _FakeCdpBrowser([_page("T0"), _page("T-A1"), _page("T-A2")]) as cdp:
            monkeypatch.setattr(session_real_profile, "real_profile_cdp", lambda: (cdp.cdp_url, None))
            res = json.loads(bu_cli.browser_exec(
                "new_tab(); goto_url('data:text/html,1'); new_tab(); goto_url('data:text/html,2')",
                task_id="task-RP", timeout_s=30, local=cloud,
            ))
            assert res["success"] is True, res
            key = "task-RP::rp" if cloud else "task-RP"
            assert list(isolated_sessions) == [key]
            assert (isolated_sessions[key]["features"] or {}).get("real_profile") is True

            with patch("browser.launcher.stop_browser") as mock_stop:
                lifecycle.cleanup_browser("task-RP")
                mock_stop.assert_not_called()  # the user's real-profile browser stays up
            assert set(cdp.closed) == {"T-A1", "T-A2"}
            assert [t["targetId"] for t in cdp.targets] == ["T0"]

    def test_unnamed_session_never_closes_preexisting_driven_human_tab(self, isolated_sessions, monkeypatch):
        from browser.supervisor import SUPERVISOR_REGISTRY

        lk = "profile:/shared"
        with _FakeCdpBrowser([_page("H0"), _page("T-B1")]) as cdp:
            base = {"cdp_url": cdp.cdp_url, "launcher_key": lk, "shared_profile": True, "features": {"local": True}}
            isolated_sessions["task-A"] = {**base, "session_name": "h_a"}
            isolated_sessions["task-B"] = {**base, "session_name": "h_b"}
            lifecycle.record_session_created_targets("task-B", ["T-B1"], launcher_key=lk)
            sups = {"task-A": SimpleNamespace(_driven_target_id="H0", stop=lambda: None)}
            monkeypatch.setattr(SUPERVISOR_REGISTRY, "get", sups.get)
            monkeypatch.setattr(SUPERVISOR_REGISTRY, "stop", lambda k: sups.pop(k, None))

            with patch("browser.launcher.stop_browser") as mock_stop:
                lifecycle.cleanup_single_session("task-A")
                mock_stop.assert_not_called()

            assert cdp.closed == []
            assert [t["targetId"] for t in cdp.targets] == ["H0", "T-B1"]

    def test_created_targets_without_a_shared_browser_are_not_tracked(self, isolated_sessions):
        isolated_sessions["cloud-task"] = {"session_name": "c", "cdp_url": "wss://cloud.test/x", "features": {}}
        lifecycle.record_session_created_targets("cloud-task", ["T-C1"])
        lifecycle.cleanup_browser("cloud-task")
        assert lifecycle._session_targets == {} and lifecycle._hermes_created_tabs == {}

    def test_tab_selection_keeps_last_page_and_race_loser_keeps_winner_targets(self, isolated_sessions):
        assert lifecycle._select_tabs_to_close(
            ["T1", "T2"], {}, 100.0, close_ids={"T1", "T2"},
            protected_ids=set(), evictable_ids=set(), max_tabs=20, idle_timeout_s=1800.0,
        ) == ["T1"]

        winner = {"session_name": "w", "cdp_url": "ws://127.0.0.1:1/x", "launcher_key": "lk"}
        loser = {"session_name": "l", "cdp_url": "ws://127.0.0.1:1/x", "launcher_key": "lk"}
        isolated_sessions["task-A"] = winner
        lifecycle._session_targets["task-A"] = {"T-WIN"}
        lifecycle._release_shared_session_tabs("task-A", loser)
        assert lifecycle._session_targets.get("task-A") == {"T-WIN"}
