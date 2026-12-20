"""Focused tests for per-task CDP override, placed browser toolset, teardown, and redaction helper."""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import subprocess
import threading
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import pytest

from agent import placement_provider, redact
from agent.placement_provider import (
    PlacementHandle,
    PlacementPlan,
    PlacementProvider,
    register_secret_redaction_value,
)
from agent.redact_vault_values import clear_vault_redaction_values
from agent.subagents import placement as sub_placement
from agent.subagents.child_run import _ChildRun
from browser import session_cdp
from browser.supervisor import SUPERVISOR_REGISTRY
from tools import browser_harness_lease as harness_lease
from tools import browser_use_cli as bu_cli
from tools.browser_harness_dirs import daemon_identity
from tools.toolsets import resolve_toolset
from tools.user_device import binding as ud_binding


class _FakeRoute:
    def __init__(self, *, connected: bool = True, withdrawn: bool = False) -> None:
        self._connected = connected
        self.withdrawn = withdrawn
        self.descriptor = {"os": "linux", "cwd": "/remote/work"}

    def connected(self) -> bool:
        return self._connected


class _DummyProvider(PlacementProvider):
    def __init__(self, handle: PlacementHandle) -> None:
        self._handle = handle

    @property
    def name(self) -> str:
        return "remote-workers"

    def plan_task(self, task: Mapping[str, Any], config: Mapping[str, Any]) -> Optional[PlacementPlan]:
        return None

    def acquire(self, plan: PlacementPlan, child_task_id: str, session_id: Optional[str]) -> PlacementHandle:
        return self._handle


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    sub_placement._reset_placed_state_for_tests()
    session_cdp._reset_task_cdp_overrides_for_tests()
    clear_vault_redaction_values()
    monkeypatch.setattr(session_cdp, "_live_overrides", {})
    monkeypatch.setattr(session_cdp, "_live_generations", {})
    monkeypatch.setattr(bu_cli, "_driven_daemons", {})
    monkeypatch.setattr(bu_cli, "_daemon_calls_in_flight", {})
    monkeypatch.setattr(bu_cli, "_daemon_last_use", {})
    monkeypatch.setattr(bu_cli, "_exec_route_is_sidecar", {})
    monkeypatch.setattr(bu_cli, "_real_profile_fallback", {})
    monkeypatch.setattr(bu_cli, "_real_profile_note_delivered", set())
    yield
    sub_placement._reset_placed_state_for_tests()
    session_cdp._reset_task_cdp_overrides_for_tests()
    clear_vault_redaction_values()


def _stub_browser_exec_runtime(monkeypatch, captured: list[dict[str, Any]], *, attached: list[tuple[str, str]]):
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: ["/fake/python", "-m", "browser_harness.run"])
    monkeypatch.setattr(bu_cli, "_base_subprocess_env", lambda: {"PATH": "/usr/bin"})
    monkeypatch.setattr(bu_cli, "harness_command", lambda cmd, **_kw: list(cmd))
    monkeypatch.setattr(bu_cli, "_workspace_dir", lambda _tid: None)
    monkeypatch.setattr(bu_cli, "_own_harness_daemon", lambda _env: False)
    monkeypatch.setattr(bu_cli, "_own_harness_daemon_until_owned", lambda _env: False)
    monkeypatch.setattr(bu_cli, "_record_driven_tab", lambda _env, _tid: None)
    monkeypatch.setattr(bu_cli, "_create_targets_log", lambda: None)
    monkeypatch.setattr(bu_cli, "_read_browser_cfg", dict)
    monkeypatch.setattr(bu_cli, "check_execute_code_guard", lambda *_a, **_kw: {"approved": True})
    monkeypatch.setattr(harness_lease, "acquire", lambda _p: object())
    monkeypatch.setattr(harness_lease, "release", lambda _l: None)
    monkeypatch.setattr("browser.session_lifecycle.start_cleanup_thread", lambda: None)
    monkeypatch.setattr(
        "agent.periodic_scheduler.schedule",
        lambda *_a, **_kw: SimpleNamespace(cancel=lambda wait=0: None),
    )

    def _fake_get_or_start(task_id: str, cdp_url: str, **_kw):
        attached.append((task_id, cdp_url))
        return SimpleNamespace(cdp_url=cdp_url, set_driven_target=lambda _t: None)

    monkeypatch.setattr(SUPERVISOR_REGISTRY, "get_or_start", _fake_get_or_start)

    def _fake_run(cmd, code, env, timeout):
        captured.append({"cmd": cmd, "code": code, "env": dict(env), "timeout": timeout})
        return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", _fake_run)


def test_task_cdp_override_precedence_isolation_and_compat_move(monkeypatch):
    from hermes_agent.compat.moves import MOVES

    assert MOVES["tools.browser_session_cdp"] == "browser.session_cdp"
    for attr in ("set_task_cdp_override", "clear_task_cdp_override", "get_task_cdp_override"):
        assert hasattr(session_cdp, attr)

    host_live = "ws://127.0.0.1:9222/devtools/browser/host-live"
    monkeypatch.setenv("BROWSER_CDP_URL", "ws://127.0.0.1:9333/devtools/browser/host-env")
    monkeypatch.setattr("browser.session_cloud.browser_cfg", lambda *_a, **_kw: "ws://127.0.0.1:9444/devtools/browser/cfg")
    session_cdp.set_live_cdp_override(host_live)
    gen_before = session_cdp.live_cdp_generation()

    url_a = "ws://127.0.0.1:41001/devtools/browser/worker-a"
    session_cdp.set_task_cdp_override("sa-a", f"  {url_a}  ")
    assert session_cdp.live_cdp_generation() == gen_before
    assert session_cdp.get_task_cdp_override("sa-a") == url_a
    assert session_cdp.get_task_cdp_override("sa-other") == ""

    # Parent (unbound) still sees the host live override.
    assert session_cdp.get_cdp_override_raw() == host_live
    assert session_cdp.get_task_cdp_override() == ""

    # Bound placed task sees its own override ahead of live/env/config.
    with sub_placement.bind_placed_task("sa-a"):
        assert session_cdp.get_cdp_override_raw() == url_a
        assert session_cdp.get_task_cdp_override() == url_a

    # Clearing removes only sa-a and never bumps _live_generations.
    session_cdp.clear_task_cdp_override("sa-a")
    assert session_cdp.live_cdp_generation() == gen_before
    assert session_cdp.get_task_cdp_override("sa-a") == ""

    # A marked placed task whose override is cleared fails closed to "" (never leaks host override).
    sub_placement.mark_placed_task("sa-a", enrolled_target_id="device:w1", allow_browser=True)
    with sub_placement.bind_placed_task("sa-a"):
        assert session_cdp.get_cdp_override_raw() == ""


def test_task_cdp_override_respects_qualified_scope(monkeypatch):
    from tools import terminal_tool

    for scope, url in (("prof-a", "ws://127.0.0.1:41011/devtools/browser/a"), ("prof-b", "ws://127.0.0.1:41012/devtools/browser/b")):
        monkeypatch.setattr(terminal_tool, "_qualify_task_key", lambda tid, s=scope: f"{s}:{tid}")
        session_cdp.set_task_cdp_override("same-task", url)

    monkeypatch.setattr(terminal_tool, "_qualify_task_key", lambda tid: f"prof-a:{tid}")
    assert session_cdp.get_task_cdp_override("same-task").endswith("/a")
    session_cdp.clear_task_cdp_override("same-task")
    assert session_cdp.get_task_cdp_override("same-task") == ""

    monkeypatch.setattr(terminal_tool, "_qualify_task_key", lambda tid: f"prof-b:{tid}")
    assert session_cdp.get_task_cdp_override("same-task").endswith("/b")


def test_concurrent_placed_tasks_isolated_cdp_bu_name_and_cache_key(monkeypatch):
    import requests

    def _forbid_http(*_a, **_kw):
        raise AssertionError("/json/version HTTP discovery must be skipped for /devtools/browser/ URLs")

    monkeypatch.setattr(requests, "get", _forbid_http)
    session_cdp.set_live_cdp_override("ws://127.0.0.1:9222/devtools/browser/host")

    url_a = "ws://127.0.0.1:41001/devtools/browser/aaa"
    url_b = "ws://127.0.0.1:41002/devtools/browser/bbb"
    route_a, route_b = _FakeRoute(), _FakeRoute()
    routes = {"sa-conc-a": route_a, "sa-conc-b": route_b}
    monkeypatch.setattr(ud_binding, "env_route_for_task", lambda tid: routes.get(tid))

    for tid, url in (("sa-conc-a", url_a), ("sa-conc-b", url_b)):
        sub_placement.mark_placed_task(tid, enrolled_target_id=f"device:{tid}", allow_browser=True, cdp_url=url)
        session_cdp.set_task_cdp_override(tid, url)

    captured: list[dict[str, Any]] = []
    attached: list[tuple[str, str]] = []
    lock = threading.Lock()
    _stub_browser_exec_runtime(monkeypatch, captured, attached=attached)

    # Guard shared capture lists across concurrent worker threads.
    orig_run = bu_cli._run_cli_killing_process_group
    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", lambda c, code, e, t: (lock.acquire(), orig_run(c, code, e, t), lock.release())[1])

    barrier = threading.Barrier(2)

    def _worker(tid: str) -> dict[str, Any]:
        with sub_placement.bind_placed_task(tid):
            barrier.wait(timeout=5)
            raw = session_cdp.get_cdp_override_raw()
            resolved = session_cdp.get_cdp_override()
            cache_unnamed = bu_cli._backend_cache_key(tid, "")
            cache_work = bu_cli._backend_cache_key(tid, "work")
            # Call without explicit task_id for unnamed call to verify ContextVar propagation.
            res_unnamed = json.loads(bu_cli.browser_exec("print('u')"))
            # Call with matching explicit session="work".
            res_work = json.loads(bu_cli.browser_exec("print('w')", session="work", task_id=tid))
            return {
                "raw": raw,
                "resolved": resolved,
                "cache_unnamed": cache_unnamed,
                "cache_work": cache_work,
                "res_unnamed": res_unnamed,
                "res_work": res_work,
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(_worker, "sa-conc-a")
        fb = pool.submit(_worker, "sa-conc-b")
        out_a = fa.result(timeout=10)
        out_b = fb.result(timeout=10)

    assert out_a["raw"] == out_a["resolved"] == url_a
    assert out_b["raw"] == out_b["resolved"] == url_b
    assert out_a["res_unnamed"]["success"] is True and out_b["res_unnamed"]["success"] is True
    assert out_a["res_work"]["success"] is True and out_b["res_work"]["success"] is True

    # Identical explicit session="work" still yields distinct cache keys with task IDs embedded.
    assert out_a["cache_work"] != out_b["cache_work"]
    assert "sa-conc-a" in out_a["cache_work"] and "sa-conc-b" in out_b["cache_work"]
    assert out_a["cache_unnamed"] != out_b["cache_unnamed"]
    # Non-placed tasks retain the legacy stable named key.
    assert bu_cli._backend_cache_key("local-1", "work") == "bu-named-work"
    assert bu_cli._backend_cache_key("local-2", "work") == "bu-named-work"

    # Inspect subprocess envs: distinct deterministic BU_NAMEs (never "default"), exact BU_CDP_WS.
    expected_prefix_a = f"placed-{hashlib.sha256(b'sa-conc-a').hexdigest()[:12]}"
    expected_prefix_b = f"placed-{hashlib.sha256(b'sa-conc-b').hexdigest()[:12]}"
    envs_a = [c["env"] for c in captured if c["env"].get("BU_CDP_WS") == url_a]
    envs_b = [c["env"] for c in captured if c["env"].get("BU_CDP_WS") == url_b]
    assert len(envs_a) == 2 and len(envs_b) == 2
    assert {e["BU_NAME"] for e in envs_a} == {expected_prefix_a, f"{expected_prefix_a}-work"}
    assert {e["BU_NAME"] for e in envs_b} == {expected_prefix_b, f"{expected_prefix_b}-work"}
    for e in envs_a + envs_b:
        assert e["BU_NAME"] != "default"
        assert "BU_AUTOSPAWN" not in e
        assert "BU_CDP_URL" not in e

    # Vault supervisor attaches to each task's exact BU_CDP_WS under its own task_id.
    assert ("sa-conc-a", url_a) in attached
    assert ("sa-conc-b", url_b) in attached
    assert all(tid != "default" for tid, _ in attached)


def test_long_placed_session_names_get_their_own_daemon():
    names = [bu_cli.placed_daemon_name("sa-br-1", "s" * 60 + last) for last in "ab"]
    assert len({daemon_identity({"BU_NAME": name}) for name in names}) == 2
    base = bu_cli.placed_daemon_name("sa-br-1")
    assert all(len(name) == 64 and name.startswith(f"{base}-") for name in names)
    assert bu_cli.placed_daemon_name("sa-br-1", "work") == f"{base}-work"


def test_local_true_on_placed_task_uses_override_or_fails_closed(monkeypatch):
    host_real_calls: list[bool] = []
    host_local_calls: list[bool] = []
    monkeypatch.setattr("browser.session_real_profile.real_profile_cdp", lambda: (host_real_calls.append(True), ("", ""))[1])
    monkeypatch.setattr(bu_cli, "_resolve_local_cdp", lambda *_a, **_kw: host_local_calls.append(True) or "err")
    monkeypatch.setattr(bu_cli, "_real_profile_consented", lambda: True)

    route = _FakeRoute(connected=True, withdrawn=False)
    permitted = [True]
    monkeypatch.setattr(ud_binding, "env_route_for_task", lambda _tid: route)
    url = "ws://127.0.0.1:41055/devtools/browser/remote-1"
    sub_placement.mark_placed_task(
        "sa-local",
        enrolled_target_id="device:w1",
        allow_browser=True,
        allow_browser_check=lambda: permitted[0],
        cdp_url=url,
    )
    session_cdp.set_task_cdp_override("sa-local", url)

    captured: list[dict[str, Any]] = []
    attached: list[tuple[str, str]] = []
    _stub_browser_exec_runtime(monkeypatch, captured, attached=attached)

    # Also ensure parent /browser connect publish does not reload the placed daemon.
    reloads: list[Any] = []
    monkeypatch.setattr(bu_cli, "_reload_if_republished", lambda *a: reloads.append(a))

    # Active placed task + local=True keeps the placed per-task CDP override, never host Chromium.
    # Also works when browser.use_real_profile is False.
    monkeypatch.setattr(bu_cli, "_real_profile_consented", lambda: False)
    res_ok = json.loads(bu_cli.browser_exec("print(1)", task_id="sa-local", local=True))
    assert res_ok["success"] is True
    assert captured[-1]["env"]["BU_CDP_WS"] == url
    assert reloads == []

    # Revoked via allow_browser_check -> fail closed.
    monkeypatch.setattr(bu_cli, "_real_profile_consented", lambda: True)
    permitted[0] = False
    res_revoked = json.loads(bu_cli.browser_exec("print(1)", task_id="sa-local", local=True))
    assert "error" in res_revoked and res_revoked.get("code") == "browser_revoked"
    permitted[0] = True

    # Withdrawn route -> fail closed.
    route.withdrawn = True
    res_withdrawn = json.loads(bu_cli.browser_exec("print(1)", task_id="sa-local", local=True))
    assert "error" in res_withdrawn and res_withdrawn.get("code") == "remote_route_withdrawn"
    route.withdrawn = False

    # Disconnected route -> fail closed.
    route._connected = False
    res_disc = json.loads(bu_cli.browser_exec("print(1)", task_id="sa-local", local=True))
    assert "error" in res_disc and res_disc.get("code") == "remote_route_disconnected"
    route._connected = True

    # Cleared/withdrawn CDP override -> fail closed (never falls back to host browser).
    session_cdp.clear_task_cdp_override("sa-local")
    res_no_cdp = json.loads(bu_cli.browser_exec("print(1)", task_id="sa-local", local=True))
    assert "error" in res_no_cdp and res_no_cdp.get("code") == "browser_cdp_unavailable"
    # Direct _route_backend with local=True also fails closed.
    assert bu_cli._route_backend({}, "", "sa-local", True) is not None

    # Placed task with allow_browser=False fails closed.
    sub_placement.mark_placed_task("sa-nob", enrolled_target_id="device:w1", allow_browser=False)
    res_nob = json.loads(bu_cli.browser_exec("print(1)", task_id="sa-nob", local=True))
    assert "error" in res_nob and res_nob.get("code") == "browser_not_allowed"

    # Host browser must never have been contacted across any call above.
    assert host_real_calls == []
    assert host_local_calls == []
    assert len(captured) == 1


def test_placed_browser_toolset_and_dataclass_defaults():
    plan_default = PlacementPlan()
    assert plan_default.allow_browser is False
    assert plan_default.allow_browser_check is None
    assert plan_default.cdp_url is None

    handle_default = PlacementHandle(enrolled_target_id="device:w1")
    assert handle_default.allow_browser is False
    assert handle_default.allow_browser_check is None
    assert handle_default.cdp_url is None

    assert sub_placement.PLACED_BROWSER_TOOLSET == "browser"
    expanded = set(resolve_toolset(sub_placement.PLACED_BROWSER_TOOLSET, include_registry=False))
    assert {"browser_exec", "browser_vault", "browser_cdp", "browser_dialog"} <= expanded

    # Default allow_browser=False drops and disables browser.
    enabled, disabled = sub_placement.finalize_placed_child_toolsets(["terminal", "file", "browser"], [], plan_default)
    assert enabled == ["terminal", "file"]
    assert "browser" in disabled and "code_execution" in disabled

    # Device plan with allow_browser=True keeps browser.
    plan_b = PlacementPlan(kind="device", allow_browser=True)
    assert "browser" in (sub_placement.cap_placed_requested_toolsets(None, plan_b) or [])
    enabled_b, disabled_b = sub_placement.finalize_placed_child_toolsets(["terminal", "file", "browser", "web"], [], plan_b)
    assert enabled_b == ["terminal", "file", "browser"]
    assert "browser" not in disabled_b and "code_execution" in disabled_b

    # Explicit effective_allow_browser=False or live check returning False drops browser.
    enabled_off, disabled_off = sub_placement.finalize_placed_child_toolsets(
        ["terminal", "browser"], [], plan_b, effective_allow_browser=False
    )
    assert enabled_off == ["terminal"] and "browser" in disabled_off

    plan_check_false = PlacementPlan(kind="device", allow_browser=True, allow_browser_check=lambda: False)
    enabled_cf, disabled_cf = sub_placement.finalize_placed_child_toolsets(["terminal", "browser"], [], plan_check_false)
    assert enabled_cf == ["terminal"] and "browser" in disabled_cf

    # SSH plan never keeps browser.
    plan_ssh = PlacementPlan(kind="ssh", allow_browser=True)
    enabled_ssh, disabled_ssh = sub_placement.finalize_placed_child_toolsets(["terminal", "browser"], [], plan_ssh)
    assert enabled_ssh == ["terminal"] and "browser" in disabled_ssh


def test_seed_and_release_placed_workspace_browser_lifecycle_and_downgrade(monkeypatch):
    from hermes_constants import hermes_home_key
    from terminal_backends import lifecycle
    from tools import terminal_tool
    from tools.builtin.files import tool as file_tool
    from tools.user_device import routes as ud_routes

    monkeypatch.setattr(ud_routes, "forget_route", lambda _r: None)
    monkeypatch.setattr(lifecycle, "_evict_environment_for_task", lambda _tid: None)
    monkeypatch.setattr(file_tool, "clear_file_ops_cache", lambda _tid=None: None)
    monkeypatch.setattr(ud_binding, "register_env_route", lambda _tid, _r: None)

    events: list[str] = []
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "stop", lambda tid: events.append(f"stop_sup:{tid}"))
    stopped_daemons: list[list[tuple[str, ...]]] = []

    def _fake_stop_released(daemons):
        stopped_daemons.append(list(daemons))
        events.append("stop_daemons")

    monkeypatch.setattr(bu_cli, "stop_released_daemons", _fake_stop_released)

    url = "ws://127.0.0.1:41099/devtools/browser/sess-1"
    handle = PlacementHandle(
        enrolled_target_id="device:w-browser",
        kind="device",
        worker_id="w-browser",
        route=_FakeRoute(),
        allow_browser=True,
        allow_browser_check=lambda: True,
        cdp_url=url,
        release_fn=lambda: events.append("release_fn"),
    )
    plan = PlacementPlan(kind="device", allow_browser=True)
    child = SimpleNamespace(
        session_id="cs-1",
        _placement_plan=plan,
        _placement_provider=_DummyProvider(handle),
        _delegate_resume=None,
        _interrupt_requested=False,
        tool_progress_callback=None,
        tools=[
            {"type": "function", "function": {"name": "terminal"}},
            {"type": "function", "function": {"name": "browser_exec"}},
            {"type": "function", "function": {"name": "browser_vault"}},
        ],
        valid_tool_names={"terminal", "browser_exec", "browser_vault"},
        enabled_toolsets=["terminal", "file", "browser"],
        disabled_toolsets=[],
    )
    parent = SimpleNamespace(session_id="ps-1", _current_task_id="parent")
    run = _ChildRun(child, parent, 0, "Browse", "sa-br-1", None)

    run.seed_workspace()
    assert session_cdp.get_task_cdp_override("sa-br-1") == url
    assert {"browser_exec", "browser_vault"} <= child.valid_tool_names
    assert "browser" in child.enabled_toolsets
    assert "browser" in run.goal

    # Simulate tracked daemons: unnamed + named for sa-br-1, plus unrelated sibling & default.
    home = hermes_home_key()
    d_self_base = daemon_identity({"BU_NAME": bu_cli.placed_daemon_name("sa-br-1")})
    d_self_work = daemon_identity({"BU_NAME": bu_cli.placed_daemon_name("sa-br-1", "work")})
    d_other = daemon_identity({"BU_NAME": bu_cli.placed_daemon_name("sa-br-other")})
    d_default = daemon_identity({"BU_NAME": "default"})
    for d in (d_self_base, d_self_work, d_other, d_default):
        bu_cli._driven_daemons[d] = home

    sub_placement.release_placed_workspace(run)
    assert session_cdp.get_task_cdp_override("sa-br-1") == ""
    assert events.index("stop_sup:sa-br-1") < events.index("release_fn")
    assert events.index("stop_daemons") < events.index("release_fn")
    assert set(stopped_daemons[0]) == {d_self_base, d_self_work}
    assert set(bu_cli._driven_daemons.keys()) == {d_other, d_default}

    # Idempotent: second release is a complete no-op.
    count_before = len(events)
    sub_placement.release_placed_workspace(run)
    assert len(events) == count_before

    # Downgrade via allow_browser_check=False strips browser tools and never sets override;
    # teardown with no daemon started is a fast no-op and suppresses supervisor stop errors.
    monkeypatch.setattr(
        SUPERVISOR_REGISTRY,
        "stop",
        lambda _tid: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    reload_calls: list[Any] = []
    monkeypatch.setattr(bu_cli, "_reload_daemons", lambda ds: reload_calls.append(ds) or True)
    released_down: list[bool] = []
    handle_down = PlacementHandle(
        enrolled_target_id="device:w-down",
        kind="device",
        route=_FakeRoute(),
        allow_browser=True,
        allow_browser_check=lambda: False,
        cdp_url="ws://127.0.0.1:41100/devtools/browser/down",
        release_fn=lambda: released_down.append(True),
    )
    child_down = SimpleNamespace(
        session_id="cs-2",
        _placement_plan=plan,
        _placement_provider=_DummyProvider(handle_down),
        _delegate_resume=None,
        _interrupt_requested=False,
        tool_progress_callback=None,
        tools=[
            {"type": "function", "function": {"name": "terminal"}},
            {"type": "function", "function": {"name": "browser_exec"}},
            {"type": "function", "function": {"name": "browser_vault"}},
            {"type": "function", "function": {"name": "browser_cdp"}},
            {"type": "function", "function": {"name": "browser_dialog"}},
        ],
        valid_tool_names={"terminal", "browser_exec", "browser_vault", "browser_cdp", "browser_dialog"},
        enabled_toolsets=["terminal", "file", "browser"],
        disabled_toolsets=[],
    )
    run_down = _ChildRun(child_down, parent, 0, "Browse", "sa-br-down", None)
    run_down.seed_workspace()
    assert session_cdp.get_task_cdp_override("sa-br-down") == ""
    assert child_down.valid_tool_names == {"terminal"}
    assert [t["function"]["name"] for t in child_down.tools] == ["terminal"]
    assert "browser" not in child_down.enabled_toolsets and "browser" in child_down.disabled_toolsets
    with contextlib.suppress(Exception):
        terminal_tool.clear_task_env_overrides("sa-br-down")
    sub_placement.release_placed_workspace(run_down)
    assert released_down == [True]
    assert reload_calls == []


def test_register_secret_redaction_value_scrubs_and_is_public_plugin_api(tmp_path):
    from pathlib import Path
    from hermes_cli.plugin_validate_private_imports import private_import_findings

    assert "register_secret_redaction_value" in placement_provider.__all__

    # Empty / non-string inputs are safe no-ops.
    register_secret_redaction_value("")
    register_secret_redaction_value(None)  # type: ignore[arg-type]

    # Arbitrary prefix-less secret is scrubbed unconditionally as an exact substring.
    secret = "opaque-forwarded-credential-9z8y7x6w"
    register_secret_redaction_value(secret)
    scrubbed = redact.redact_sensitive_text(f"before {secret} after", force=False)
    assert secret not in scrubbed
    assert "before " in scrubbed and " after" in scrubbed

    # Published explicitly in plugin_api.json with zero private-import warnings.
    repo_root = Path(__file__).resolve().parents[2]
    data = json.loads((repo_root / "hermes_cli" / "data" / "plugin_api.json").read_text(encoding="utf-8-sig"))
    entries = {entry for group in data["groups"] for entry in group["entries"]}
    assert "agent.placement_provider:register_secret_redaction_value" in entries

    plugin_dir = tmp_path / "sample-placement-plugin"
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text("name: sample-placement\nversion: 0.1.0\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(
        "from agent.placement_provider import register_secret_redaction_value\n",
        encoding="utf-8",
    )
    assert private_import_findings(plugin_dir) == []


def test_resolve_placed_cdp_toctou_fails_closed(monkeypatch):
    """core_1: clearing the task override after check_placed_browser_allowed fails closed."""
    url = "ws://127.0.0.1:41201/devtools/browser/toctou"
    route = _FakeRoute()
    monkeypatch.setattr(ud_binding, "env_route_for_task", lambda _tid: route)
    sub_placement.mark_placed_task("t-c1", enrolled_target_id="device:w1", allow_browser=True, cdp_url=url)
    session_cdp.set_task_cdp_override("t-c1", url)

    orig_check = sub_placement.check_placed_browser_allowed

    def _check_and_clear(tid: Any):
        res = orig_check(tid)
        session_cdp.clear_task_cdp_override("t-c1")
        return res

    monkeypatch.setattr(sub_placement, "check_placed_browser_allowed", _check_and_clear)
    handled, code, reason = bu_cli._resolve_placed_cdp({}, "t-c1")
    assert (handled, code) == (True, "browser_cdp_unavailable")
    assert reason and "refusing to fall back" in reason.lower()

    # require_placed=True also fails closed when the task was already unmarked and cleared.
    sub_placement.unmark_placed_task("t-c1")
    monkeypatch.setattr(sub_placement, "check_placed_browser_allowed", orig_check)
    handled_req, code_req, reason_req = bu_cli._resolve_placed_cdp({}, "t-c1", require_placed=True)
    assert (handled_req, code_req) == (True, "browser_cdp_unavailable")
    assert reason_req

    # _route_backend and _resolve_backend_cdp with require_placed=True never fall back to host/local.
    fallback_hits: list[str] = []
    monkeypatch.setattr(bu_cli, "_resolve_real_profile_cdp", lambda *_a, **_kw: fallback_hits.append("real") or None)
    monkeypatch.setattr(bu_cli, "_resolve_local_cdp", lambda *_a, **_kw: fallback_hits.append("local") or None)
    assert bu_cli._route_backend({}, "", "t-c1", True, require_placed=True) is not None
    assert bu_cli._resolve_backend_cdp({}, "t-c1", require_placed=True) is not None
    assert fallback_hits == []

    # Non-placed task with require_placed=False keeps normal fallthrough.
    assert bu_cli._resolve_placed_cdp({}, "local-unplaced") == (False, None, None)


def test_browser_exec_release_during_approval_or_dispatch_fails_closed(monkeypatch):
    """core_2: releasing/revoking a placed workspace mid-call never falls back to host/cloud."""
    url = "ws://127.0.0.1:41202/devtools/browser/approval"
    route = _FakeRoute()
    permitted = [True]
    monkeypatch.setattr(ud_binding, "env_route_for_task", lambda tid: route if tid == "t-c2" else None)

    captured: list[dict[str, Any]] = []
    attached: list[tuple[str, str]] = []
    _stub_browser_exec_runtime(monkeypatch, captured, attached=attached)

    fallback_hits: list[str] = []
    monkeypatch.setattr(bu_cli, "_resolve_real_profile_cdp", lambda *_a, **_kw: fallback_hits.append("real") or None)
    monkeypatch.setattr(bu_cli, "_resolve_backend_cdp", lambda *_a, **_kw: fallback_hits.append("backend") or None)
    monkeypatch.setattr(bu_cli, "_resolve_local_cdp", lambda *_a, **_kw: fallback_hits.append("local") or None)
    monkeypatch.setattr(bu_cli, "_real_profile_consented", lambda: False)

    def _arm() -> None:
        permitted[0] = True
        sub_placement.mark_placed_task(
            "t-c2",
            enrolled_target_id="device:w1",
            allow_browser=True,
            allow_browser_check=lambda: permitted[0],
            cdp_url=url,
        )
        session_cdp.set_task_cdp_override("t-c2", url)

    def _release_mid_flight() -> None:
        session_cdp.clear_task_cdp_override("t-c2")
        sub_placement.unmark_placed_task("t-c2")

    # (a) Release during interactive approval (both local=True and local=False).
    for local_flag in (True, False):
        _arm()
        fallback_hits.clear()
        captured.clear()
        monkeypatch.setattr(
            bu_cli,
            "check_execute_code_guard",
            lambda *_a, **_kw: (_release_mid_flight(), {"approved": True})[1],
        )
        res = json.loads(bu_cli.browser_exec("print(1)", task_id="t-c2", local=local_flag))
        assert res.get("code") == "browser_cdp_unavailable", res
        assert fallback_hits == []
        assert captured == []

    # (b) Release during DNS / URL verdict resolution.
    _arm()
    fallback_hits.clear()
    captured.clear()
    monkeypatch.setattr(bu_cli, "check_execute_code_guard", lambda *_a, **_kw: {"approved": True})
    orig_verdict = bu_cli._code_url_verdict

    def _verdict_then_release(code: str):
        v = orig_verdict(code)
        _release_mid_flight()
        return v

    monkeypatch.setattr(bu_cli, "_code_url_verdict", _verdict_then_release)
    res_dns = json.loads(bu_cli.browser_exec("print(1)", task_id="t-c2"))
    assert res_dns.get("code") == "browser_cdp_unavailable", res_dns
    assert fallback_hits == []
    assert captured == []
    monkeypatch.setattr(bu_cli, "_code_url_verdict", orig_verdict)

    # (c) Revocation and release right before CLI spawn (during harness_lease.acquire).
    _arm()
    captured.clear()
    monkeypatch.setattr(harness_lease, "acquire", lambda _p: (permitted.__setitem__(0, False), object())[1])
    res_rev = json.loads(bu_cli.browser_exec("print(1)", task_id="t-c2"))
    assert res_rev.get("code") == "browser_revoked", res_rev
    assert captured == []

    _arm()
    captured.clear()
    monkeypatch.setattr(harness_lease, "acquire", lambda _p: (_release_mid_flight(), object())[1])
    res_rel_spawn = json.loads(bu_cli.browser_exec("print(1)", task_id="t-c2"))
    assert res_rel_spawn.get("code") == "browser_cdp_unavailable", res_rel_spawn
    assert captured == []
    monkeypatch.setattr(harness_lease, "acquire", lambda _p: object())

    # (d) Revocation between routing and dispatch skips supervisor attach and CLI spawn.
    _arm()
    captured.clear()
    attached.clear()
    monkeypatch.setattr(bu_cli, "_workspace_dir", lambda _tid: (permitted.__setitem__(0, False), None)[1])
    res_pre_dispatch = json.loads(bu_cli.browser_exec("print(1)", task_id="t-c2"))
    assert res_pre_dispatch.get("code") == "browser_revoked", res_pre_dispatch
    assert attached == []
    assert captured == []
    monkeypatch.setattr(bu_cli, "_workspace_dir", lambda _tid: None)

    # (e) Non-placed call does not pass require_placed kwarg (preserves *args-only test doubles).
    captured.clear()
    monkeypatch.setattr(
        bu_cli,
        "_route_exec_current",
        lambda env, *a: ({**env, "BU_CDP_WS": "ws://127.0.0.1:9222/devtools/browser/h"}, None, False, 0),
    )
    res_local = json.loads(bu_cli.browser_exec("print(1)", task_id="not-placed"))
    assert res_local["success"] is True


def test_browser_dialog_cdp_and_session_cdp_contextvar_and_revocation(monkeypatch):
    """core_3: sibling tools honor ContextVar task binding and refuse/fail closed on revocation."""
    from tools import browser_cdp_tool, browser_dialog_tool

    host_url = "ws://127.0.0.1:9222/devtools/browser/host"
    task_url = "ws://127.0.0.1:41234/devtools/browser/abc"
    monkeypatch.setattr(bu_cli, "browser_exec_available", lambda: True)
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    monkeypatch.setattr("browser.session_cloud.browser_cfg", lambda *_a, **_kw: "")

    # Unplaced host with no host CDP override keeps _browser_cdp_check False.
    assert browser_cdp_tool._browser_cdp_check() is False

    session_cdp.set_live_cdp_override(host_url)
    route = _FakeRoute()
    permitted = [True]
    monkeypatch.setattr(ud_binding, "env_route_for_task", lambda tid: route if tid == "t3" else None)
    sub_placement.mark_placed_task(
        "t3",
        enrolled_target_id="device:w1",
        allow_browser=True,
        allow_browser_check=lambda: permitted[0],
        cdp_url=task_url,
    )
    session_cdp.set_task_cdp_override("t3", task_url)

    lookup_keys: list[str] = []
    started_sups: list[tuple[str, str]] = []
    cdp_calls: list[str] = []

    class _FakeSupervisor:
        def __init__(self, key: str) -> None:
            self.key = key

        def respond_to_dialog(self, **kw: Any) -> dict[str, Any]:
            return {"ok": True, "dialog": {"key": self.key, **kw}}

    def _fake_get(key: str):
        lookup_keys.append(key)
        if key == "default":
            raise AssertionError("placed task must never look up host 'default' supervisor")
        return _FakeSupervisor(key) if key == "t3" else None

    def _fake_get_or_start(task_id: str, cdp_url: str, **_kw: Any):
        started_sups.append((task_id, cdp_url))
        return SimpleNamespace(cdp_url=cdp_url)

    async def _fake_cdp_call(ws_url: str, *_a: Any, **_kw: Any):
        cdp_calls.append(ws_url)
        return {"targetInfos": []}

    monkeypatch.setattr(SUPERVISOR_REGISTRY, "get", _fake_get)
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "get_or_start", _fake_get_or_start)
    monkeypatch.setattr(browser_cdp_tool, "_browser_cdp_private_guard", lambda **_kw: None)
    monkeypatch.setattr(browser_cdp_tool, "_cdp_call", _fake_cdp_call)

    # Allowed + ContextVar bound: uses 't3', never 'default' or host_url.
    with sub_placement.bind_placed_task("t3"):
        assert session_cdp.get_cdp_override_raw() == task_url
        assert browser_cdp_tool._browser_cdp_check() is True

        dlg_ok = json.loads(browser_dialog_tool.browser_dialog(action="accept"))
        assert dlg_ok["success"] is True and dlg_ok["dialog"]["key"] == "t3"

        session_cdp.ensure_cdp_supervisor("t3")
        session_cdp.ensure_cdp_supervisor("default")
        assert started_sups == [("t3", task_url)]

        cdp_ok = json.loads(browser_cdp_tool.browser_cdp(method="Target.getTargets"))
        assert cdp_ok["success"] is True and cdp_calls == [task_url]

    # Unmarked ContextVar-bound task 't4' also resolves to 't4', not 'default'.
    lookup_keys.clear()
    with sub_placement.bind_placed_task("t4"):
        dlg_t4 = json.loads(browser_dialog_tool.browser_dialog(action="dismiss"))
        assert dlg_t4["success"] is False
        cdp_t4 = json.loads(browser_cdp_tool.browser_cdp(method="Runtime.evaluate", frame_id="f1"))
        assert "t4" in cdp_t4["error"]
    assert lookup_keys == ["t4", "t4"]

    # Explicit task_id='t3' without ContextVar still binds to task_url (not host_url).
    cdp_calls.clear()
    cdp_explicit = json.loads(browser_cdp_tool.browser_cdp(method="Target.getTargets", task_id="t3"))
    assert cdp_explicit["success"] is True and cdp_calls == [task_url]

    # Revoked: get_cdp_override_raw returns "", ensure_cdp_supervisor no-ops, tools refuse cleanly.
    permitted[0] = False
    lookup_keys.clear()
    started_sups.clear()
    cdp_calls.clear()
    with sub_placement.bind_placed_task("t3"):
        assert session_cdp.get_cdp_override_raw() == ""
        assert browser_cdp_tool._browser_cdp_check() is False
        session_cdp.ensure_cdp_supervisor("t3")
        session_cdp.ensure_cdp_supervisor("default")
        dlg_rev = json.loads(browser_dialog_tool.browser_dialog(action="accept"))
        cdp_rev = json.loads(browser_cdp_tool.browser_cdp(method="Target.getTargets"))
        cdp_frame_rev = json.loads(browser_cdp_tool.browser_cdp(method="Runtime.evaluate", frame_id="f1"))
    assert dlg_rev["success"] is False and dlg_rev["code"] == "browser_revoked"
    assert cdp_rev["code"] == "browser_revoked"
    assert cdp_frame_rev["code"] == "browser_revoked"
    assert lookup_keys == []
    assert started_sups == []
    assert cdp_calls == []

    # Explicit task_id='t3' while revoked also refuses without starting supervisor.
    session_cdp.ensure_cdp_supervisor("t3")
    assert json.loads(browser_cdp_tool.browser_cdp(method="Target.getTargets", task_id="t3"))["code"] == "browser_revoked"
    assert started_sups == []
    assert cdp_calls == []

    # TOCTOU: if t3 is released between _resolve_cdp_task and endpoint lookup, never fall back to host_url.
    permitted[0] = True
    orig_resolve_task = browser_cdp_tool._resolve_cdp_task

    def _resolve_then_release(tid: Optional[str]):
        out = orig_resolve_task(tid)
        session_cdp.clear_task_cdp_override("t3")
        sub_placement.unmark_placed_task("t3")
        return out

    monkeypatch.setattr(browser_cdp_tool, "_resolve_cdp_task", _resolve_then_release)
    cdp_toctou = json.loads(browser_cdp_tool.browser_cdp(method="Target.getTargets", task_id="t3"))
    assert "error" in cdp_toctou and "No CDP endpoint" in cdp_toctou["error"]
    assert cdp_calls == []
