"""browser_exec tab ownership on shared/CDP-attached browsers.

CDP overrides, BU_CDP_* routes and BU_AUTOSPAWN local-Chrome discovery have no launcher_key
session record, so record_session_created_targets() drops their created tab IDs and named daemon
shutdown closes only its dedicated tab. These tests pin tracking and closing of positively
created target IDs via the harness daemon's own CDP bridge, on idle and on process exit.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from browser import session as bs
from browser import session_lifecycle as lifecycle
from hermes_constants import get_hermes_home
from tools import browser_harness_dirs as dirs
from tools import browser_use_cli as bu_cli


class _FakeBrowser:
    """In-memory browser target list behind the harness daemon's IPC bridge."""

    def __init__(self, pages=()):
        self.pages = {tid: f"https://example.test/{tid}" for tid in pages}
        self.fail_close: set[str] = set()
        self.unreachable = False
        self.close_calls: list[str] = []


def _install_bridge(monkeypatch, bridges: dict[str, _FakeBrowser]):
    """Route _ask_daemon to a _FakeBrowser by env's BU_RUNTIME_DIR so tests exercise the real
    daemon_page_targets / close_daemon_targets logic (target listing, close, read-back verify)."""

    def fake_ask(env, request, timeout=2.0):
        # Owner-guarded daemons refuse Target.closeTarget on another owner's tabs; pin that the
        # production bridge always names the caller's owner on every IPC request.
        assert request.get("owner"), f"IPC request missing owner: {request}"
        bridge = bridges[env.get("BH_RUNTIME_DIR", "default")]
        if bridge.unreachable:
            return None
        method = request.get("method")
        params = request.get("params") or {}
        if method == "Target.getTargets":
            return {
                "result": {
                    "targetInfos": [
                        {"targetId": tid, "type": "page"} for tid in list(bridge.pages)
                    ]
                }
            }
        if method == "Target.closeTarget":
            tid = params.get("targetId")
            bridge.close_calls.append(tid)
            if tid in bridge.fail_close or tid not in bridge.pages:
                return None
            del bridge.pages[tid]
            return {"result": {"success": True}}
        return {"result": {}}

    monkeypatch.setattr(dirs, "_ask_daemon", fake_ask)


@pytest.fixture
def env_tab(monkeypatch, tmp_path):
    rt = str(tmp_path / "rt-a")
    monkeypatch.setattr(lifecycle, "_exec_owned_tabs", {})
    monkeypatch.setattr(lifecycle, "_exec_atexit_registered", True)
    monkeypatch.setattr(lifecycle, "start_cleanup_thread", lambda: None)
    for name in (
        "_active_sessions",
        "_session_last_activity",
        "_session_owner_homes",
        "_cleanup_failures",
    ):
        monkeypatch.setattr(bs, name, {})
    box = {"timeout": 120, "human_holds": False, "rt": rt}
    monkeypatch.setattr(bs, "_get_session_inactivity_timeout", lambda: box["timeout"])
    monkeypatch.setattr(
        bs, "human_holds_shared_browser", lambda _info: box["human_holds"]
    )
    monkeypatch.setattr(bu_cli, "_driven_daemons", {}, raising=False)
    bridges = {rt: _FakeBrowser(["HUMAN"])}
    _BRIDGES_BOX["bridges"] = bridges
    _install_bridge(monkeypatch, bridges)
    box["daemon"] = (rt, "1", "", "", "default")
    box["bridges"] = bridges
    return box


_BRIDGES_BOX: dict = {}


def _seed(key, targets, *, at, home="", bot_desktop=False):
    k = lifecycle.enter_exec_call(
        key[0], key[1], home=home, bot_desktop=bot_desktop
    )
    lifecycle.exit_exec_call(k, targets)
    entry = lifecycle._exec_owned_tabs[k]
    entry["last_used"] = at
    bridge = _BRIDGES_BOX.get("bridges", {}).get(key[0][0])
    if bridge is not None:
        for tid in targets:
            bridge.pages.setdefault(tid, f"https://example.test/{tid}")
    return k


class TestDaemonTargetBridge:
    def test_unreachable_is_none_not_empty(self, env_tab):
        env = {"BH_RUNTIME_DIR": env_tab["rt"], "BU_NAME": "default"}
        assert dirs.daemon_page_targets(env) == {"HUMAN"}
        env_tab["bridges"][env_tab["rt"]].unreachable = True
        assert dirs.daemon_page_targets(env) is None
        assert dirs.close_daemon_targets(env, {"HUMAN"}) is None
        assert "HUMAN" in env_tab["bridges"][env_tab["rt"]].pages

    def test_close_only_requested_targets_and_confirm_absence(self, env_tab):
        bridge = env_tab["bridges"][env_tab["rt"]]
        bridge.pages.update({"A1": "u1", "A2": "u2"})
        env = {"BH_RUNTIME_DIR": env_tab["rt"], "BU_NAME": "default"}
        closed = dirs.close_daemon_targets(env, ["A1", "A2", "ALREADY_GONE"])
        assert closed == {"A1", "A2", "ALREADY_GONE"}
        assert bridge.pages == {"HUMAN": "https://example.test/HUMAN"}
        assert sorted(bridge.close_calls) == ["A1", "A2"]

    def test_unconfirmed_close_reports_not_closed(self, env_tab):
        bridge = env_tab["bridges"][env_tab["rt"]]
        bridge.pages["A1"] = "u1"
        bridge.fail_close.add("A1")
        bridge.fail_close.add("HUMAN")
        env = {"BH_RUNTIME_DIR": env_tab["rt"], "BU_NAME": "default"}
        assert dirs.close_daemon_targets(env, {"A1", "HUMAN"}) == set()
        assert bridge.pages.keys() == {"HUMAN", "A1"}


class TestIdleExecTabCleanup:
    def test_idle_timeout_closes_only_created_tabs_not_preexisting_pages(self, env_tab, monkeypatch):
        monkeypatch.setattr(time, "time", lambda: 1000.0)
        _seed((env_tab["daemon"], "owner-a"), ["A1", "A2"], at=1000.0)
        assert lifecycle.cleanup_idle_exec_tabs(now=1000.0 + 119) == 0
        assert "A1" in env_tab["bridges"][env_tab["rt"]].pages
        assert lifecycle.cleanup_idle_exec_tabs(now=1000.0 + 121) == 2
        assert env_tab["bridges"][env_tab["rt"]].pages == {"HUMAN": "https://example.test/HUMAN"}
        assert lifecycle._exec_owned_tabs == {}

    def test_no_husk_entry_for_tab_less_calls(self, env_tab):
        k = lifecycle.enter_exec_call(env_tab["daemon"], "o", home="/h")
        lifecycle.exit_exec_call(k, [])
        assert lifecycle._exec_owned_tabs == {}

    def test_active_conversation_survives_while_idle_peer_expires_on_same_default_daemon(
        self, env_tab, monkeypatch
    ):
        monkeypatch.setattr(time, "time", lambda: 1000.0)
        daemon = env_tab["daemon"]
        _seed((daemon, "A"), ["A1", "SHARED"], at=700.0)
        _seed((daemon, "B"), ["B1", "SHARED"], at=995.0)
        env_tab["bridges"][env_tab["rt"]].pages.update({"B1": "u", "SHARED": "u"})
        assert lifecycle.cleanup_idle_exec_tabs(now=1000.0) == 1
        assert "A1" not in env_tab["bridges"][env_tab["rt"]].pages
        assert "B1" in env_tab["bridges"][env_tab["rt"]].pages
        assert "SHARED" in env_tab["bridges"][env_tab["rt"]].pages

    def test_in_flight_call_protects_existing_tabs_even_past_timeout(self, env_tab, monkeypatch):
        clock = [1000.0]
        monkeypatch.setattr(time, "time", lambda: clock[0])
        daemon = env_tab["daemon"]
        _seed((daemon, "A"), ["T1"], at=1000.0)
        clock[0] = 5000.0
        k = lifecycle.enter_exec_call(daemon, "A", home="")
        assert lifecycle.cleanup_idle_exec_tabs(now=6000.0) == 0
        assert "T1" in env_tab["bridges"][env_tab["rt"]].pages
        lifecycle.exit_exec_call(k, [])

    def test_idle_clock_starts_at_call_end_not_start(self, env_tab, monkeypatch):
        clock = [1000.0]
        monkeypatch.setattr(time, "time", lambda: clock[0])
        daemon = env_tab["daemon"]
        _seed((daemon, "A"), ["T1"], at=1000.0)
        clock[0] = 1100.0
        k = lifecycle.enter_exec_call(daemon, "A", home="")
        clock[0] = 1400.0  # 300s call: end time is 1400, not 1100
        lifecycle.exit_exec_call(k, ["T2"])
        assert lifecycle.cleanup_idle_exec_tabs(now=1400.0 + 119) == 0
        assert lifecycle.cleanup_idle_exec_tabs(now=1400.0 + 121) == 2

    def test_per_profile_timeout_and_owner_scope(self, env_tab, monkeypatch, tmp_path):
        monkeypatch.setattr(time, "time", lambda: 1000.0)
        home_a = str(get_hermes_home())
        home_b = str(tmp_path / "profile-b")
        (tmp_path / "profile-b").mkdir(exist_ok=True)
        daemon_a = (env_tab["rt"], "1", "", "", "d1")
        rt_b = str(tmp_path / "rt-b")
        daemon_b = (rt_b, "1", "", "", "d2")
        env_tab["bridges"][rt_b] = _FakeBrowser(["TB"])
        _BRIDGES_BOX["bridges"] = env_tab["bridges"]
        env_tab["bridges"][env_tab["rt"]].pages["TA"] = "u"
        _install_bridge(monkeypatch, env_tab["bridges"])

        ka = lifecycle.enter_exec_call(daemon_a, "a", home=home_a)
        lifecycle.exit_exec_call(ka, ["TA"])
        kb = lifecycle.enter_exec_call(daemon_b, "b", home=home_b)
        lifecycle.exit_exec_call(kb, ["TB"])
        with lifecycle._exec_owned_lock:
            lifecycle._exec_owned_tabs[ka]["last_used"] = 1000.0
            lifecycle._exec_owned_tabs[kb]["last_used"] = 1000.0

        seen_homes: list[str] = []

        def timeout_for_profile():
            home = os.path.realpath(str(get_hermes_home()))
            seen_homes.append(home)
            return 60 if home == os.path.realpath(home_a) else 600

        monkeypatch.setattr(bs, "_get_session_inactivity_timeout", timeout_for_profile)
        assert lifecycle.cleanup_idle_exec_tabs(now=1000.0 + 90) == 1
        assert os.path.realpath(home_a) in seen_homes and os.path.realpath(home_b) in seen_homes
        assert "TA" not in env_tab["bridges"][env_tab["rt"]].pages
        assert "TB" in env_tab["bridges"][rt_b].pages

    def test_bot_desktop_human_lease_blocks_only_bot_desktop_entries(self, env_tab, monkeypatch):
        monkeypatch.setattr(time, "time", lambda: 1000.0)
        env_tab["human_holds"] = True
        _seed((env_tab["daemon"], "bd"), ["BD1"], at=100.0, bot_desktop=True)
        assert lifecycle.cleanup_idle_exec_tabs(now=1000.0) == 0
        env_tab["bridges"][env_tab["rt"]].pages.update({"EXT1": "u"})
        _seed((env_tab["daemon"], "ext"), ["EXT1"], at=100.0, bot_desktop=False)
        assert lifecycle.cleanup_idle_exec_tabs(now=1000.0) == 1
        assert "EXT1" not in env_tab["bridges"][env_tab["rt"]].pages
        assert "BD1" in env_tab["bridges"][env_tab["rt"]].pages

    def test_unreachable_daemon_keeps_ids_until_stale_husk_expiry(self, env_tab, monkeypatch):
        monkeypatch.setattr(time, "time", lambda: 1000.0)
        bridge = env_tab["bridges"][env_tab["rt"]]
        bridge.pages["T1"] = "u"
        k = _seed((env_tab["daemon"], "A"), ["T1"], at=1000.0)
        bridge.unreachable = True
        assert lifecycle.cleanup_idle_exec_tabs(now=2000.0) == 0
        assert k in lifecycle._exec_owned_tabs
        assert lifecycle.cleanup_idle_exec_tabs(now=1000.0 + 3601.0) == 0
        assert k not in lifecycle._exec_owned_tabs

    def test_failed_close_retried_on_next_sweep(self, env_tab, monkeypatch):
        monkeypatch.setattr(time, "time", lambda: 1000.0)
        bridge = env_tab["bridges"][env_tab["rt"]]
        bridge.pages["T1"] = "u"
        bridge.fail_close.add("T1")
        _seed((env_tab["daemon"], "A"), ["T1"], at=1000.0)
        assert lifecycle.cleanup_idle_exec_tabs(now=2000.0) == 0
        assert "T1" in env_tab["bridges"][env_tab["rt"]].pages
        bridge.fail_close.clear()
        assert lifecycle.cleanup_idle_exec_tabs(now=2001.0) == 1
        assert "T1" not in bridge.pages

    def test_permanently_unclosable_target_husk_expires(self, env_tab, monkeypatch):
        monkeypatch.setattr(time, "time", lambda: 1000.0)
        bridge = env_tab["bridges"][env_tab["rt"]]
        bridge.fail_close.add("T1")
        k = _seed((env_tab["daemon"], "A"), ["T1"], at=1000.0)
        assert lifecycle.cleanup_idle_exec_tabs(now=2000.0) == 0
        assert k in lifecycle._exec_owned_tabs
        assert lifecycle.cleanup_idle_exec_tabs(now=1000.0 + 3601.0) == 0
        assert k not in lifecycle._exec_owned_tabs

    def test_janitor_cleanup_inactive_sessions_runs_exec_tab_cleanup(self, env_tab, monkeypatch):
        monkeypatch.setattr(time, "time", lambda: 1000.0)
        env_tab["bridges"][env_tab["rt"]].pages["T1"] = "u"
        _seed((env_tab["daemon"], "A"), ["T1"], at=1000.0)
        lifecycle.cleanup_inactive_sessions()
        assert "T1" in env_tab["bridges"][env_tab["rt"]].pages  # 0s elapsed in time.time mock
        monkeypatch.setattr(time, "time", lambda: 2000.0)
        lifecycle.cleanup_inactive_sessions()
        assert "T1" not in env_tab["bridges"][env_tab["rt"]].pages


class TestProcessExitCleanup:
    def test_exit_closes_own_targets_including_in_flight_and_skips_other_pid(
        self, env_tab, monkeypatch
    ):
        bridge = env_tab["bridges"][env_tab["rt"]]
        bridge.pages.update({"MINE": "u", "OTHER": "u", "BUSY": "u"})
        k_mine = lifecycle.enter_exec_call(env_tab["daemon"], "mine", home="")
        lifecycle.exit_exec_call(k_mine, ["MINE"])
        kb = ((env_tab["daemon"][0], "1", "", "", "d9"), "otherpid")
        lifecycle._exec_owned_tabs[kb] = {
            "targets": {"OTHER"},
            "in_flight": 0,
            "last_used": time.time(),
            "home": "",
            "bot_desktop": False,
            "pid": os.getpid() + 100000,
        }
        kb2 = ((env_tab["daemon"][0], "1", "", "", "d10"), "busy")
        lifecycle._exec_owned_tabs[kb2] = {
            "targets": {"BUSY"},
            "in_flight": 1,
            "last_used": time.time(),
            "home": "",
            "bot_desktop": False,
            "pid": os.getpid(),
        }
        assert lifecycle.close_exec_owned_tabs_on_exit() == 2
        assert "MINE" not in bridge.pages and "BUSY" not in bridge.pages
        assert "OTHER" in bridge.pages

    def test_real_subprocess_exit_runs_atexit_and_closes_recorded_targets(self, tmp_path):
        out = tmp_path / "closed.json"
        code = (
            "import json, sys\n"
            "from browser import session_lifecycle as lc\n"
            "from tools import browser_harness_dirs as d\n"
            "out = sys.argv[1]\n"
            "def fake_close(env, tids, *, timeout=5.0):\n"
            "    with open(out, 'a') as f:\n"
            "        f.write(json.dumps(sorted(tids)) + '\\n')\n"
            "    return set(tids)\n"
            "d.close_daemon_targets = fake_close\n"
            "lc.start_cleanup_thread = lambda: None\n"
            "k = lc.enter_exec_call(('/tmp/rt', '1', '', '', 'default'), 'owner-x', home='/h')\n"
            "lc.exit_exec_call(k, ['SUB1', 'SUB2'])\n"
            "print('child done')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code, str(out)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "child done" in proc.stdout
        lines = [json.loads(line) for line in out.read_text().splitlines()]
        assert lines == [["SUB1", "SUB2"]]


class TestBrowserExecIntegration:
    def _stand_in_cli(self, tmp_path: Path) -> str:
        cli = tmp_path / "harness_stand_in.py"
        cli.write_text(
            "import os, sys\n"
            "sys.stdin.read()\n"
            "p = os.environ.get('HERMES_BROWSER_CREATED_TARGETS_FILE')\n"
            "if p:\n"
            "    with open(p, 'a', encoding='utf-8') as fh:\n"
            "        fh.write('T_CREATED_1\\nT_CREATED_2\\n')\n"
            "print('ok')\n",
            encoding="utf-8",
        )
        return str(cli)

    def test_cdp_override_route_tabs_tracked_without_session_record_and_closed_idle(
        self, env_tab, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("BU_CDP_URL", "http://127.0.0.1:47991")
        monkeypatch.setattr(
            "hermes_cli.config_effective.load_user_config_effective", lambda: {"browser": {}}
        )
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable, self._stand_in_cli(tmp_path)])
        for name in ("_driven_daemons", "_daemon_calls_in_flight", "_daemon_last_use"):
            monkeypatch.setattr(bu_cli, name, {}, raising=False)

        bridge = env_tab["bridges"][env_tab["rt"]]
        bridge.pages.update({"T_CREATED_1": "u", "T_CREATED_2": "u"})

        # Override namespace dirs so the call's daemon identity points at our fake bridge's runtime dir.
        real_base = bu_cli._base_subprocess_env
        monkeypatch.setattr(
            bu_cli,
            "_base_subprocess_env",
            lambda: {**real_base(), "BH_RUNTIME_DIR": env_tab["rt"]},
        )
        clock = [1000.0]
        monkeypatch.setattr(time, "time", lambda: clock[0])

        res = json.loads(
            bu_cli.browser_exec("new_tab('https://example.test')", task_id="t-1", conversation="conv-1")
        )
        assert res.get("success") is True, res
        assert bs._active_sessions == {}  # no session record on CDP override route
        assert any("T_CREATED_1" in e["targets"] for e in lifecycle._exec_owned_tabs.values())

        clock[0] = 1000.0 + 30
        assert lifecycle.cleanup_idle_exec_tabs(now=clock[0]) == 0  # survives rapid next-turn window

        clock[0] = 1000.0 + 121
        assert lifecycle.cleanup_idle_exec_tabs(now=clock[0]) == 2
        assert bridge.pages == {"HUMAN": "https://example.test/HUMAN"}

    def test_conversation_owner_shared_across_task_ids_keeps_tab_until_chat_idle(
        self, env_tab, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(
            "hermes_cli.config_effective.load_user_config_effective", lambda: {"browser": {}}
        )
        stand_in = self._stand_in_cli(tmp_path)
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable, stand_in])
        for name in ("_driven_daemons", "_daemon_calls_in_flight", "_daemon_last_use"):
            monkeypatch.setattr(bu_cli, name, {}, raising=False)
        real_base = bu_cli._base_subprocess_env
        monkeypatch.setattr(
            bu_cli,
            "_base_subprocess_env",
            lambda: {**real_base(), "BH_RUNTIME_DIR": env_tab["rt"]},
        )
        # BU_AUTOSPAWN route: no BU_CDP_URL / BU_CDP_WS in env at all (harness finds local Chrome itself)
        monkeypatch.delenv("BU_CDP_URL", raising=False)
        monkeypatch.delenv("BU_CDP_WS", raising=False)
        monkeypatch.delenv("BROWSER_CDP_URL", raising=False)

        def fake_route(env, _session, _task, _local, _sidecar, _route_key):
            routed = dict(env)
            routed["BU_AUTOSPAWN"] = "1"
            routed.pop("BU_CDP_URL", None)
            routed.pop("BU_CDP_WS", None)
            return routed, None, False, 0

        monkeypatch.setattr(bu_cli, "_route_exec_current", fake_route)
        clock = [1000.0]
        monkeypatch.setattr(time, "time", lambda: clock[0])
        bridge = env_tab["bridges"][env_tab["rt"]]
        bridge.pages.update({"T_CREATED_1": "u", "T_CREATED_2": "u"})

        r1 = json.loads(bu_cli.browser_exec("goto_url('https://a')", task_id="task-A", conversation="chat-1"))
        assert r1.get("success") is True, r1
        clock[0] = 1000.0 + 200

        k_keys = list(lifecycle._exec_owned_tabs)
        assert len(k_keys) == 1, f"expected one conversation owner key, got {k_keys}"
        assert k_keys[0][1] == hashlib.sha256(b"chat-1").hexdigest()[:20]

        # A subsequent turn of the same conversation under a NEW task_id reuses the same owner clock
        r2 = json.loads(bu_cli.browser_exec("goto_url('https://a')", task_id="task-B", conversation="chat-1"))
        assert r2.get("success") is True, r2
        clock[0] = 1000.0 + 200 + 30
        assert lifecycle.cleanup_idle_exec_tabs(now=clock[0]) == 0
        assert "T_CREATED_2" in bridge.pages
        assert lifecycle.cleanup_idle_exec_tabs(now=clock[0] + 121) == 2
        assert bridge.pages.get("HUMAN") == "https://example.test/HUMAN"
