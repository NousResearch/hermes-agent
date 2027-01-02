"""Screen discovery and lifetime are scoped to one profile and browser."""
from __future__ import annotations

import os

import pytest

from browser import launcher, session, session_cdp, session_cloud, session_lifecycle
from browser.screen import activity, targets as screen
from browser.supervisor import SUPERVISOR_REGISTRY, CDPSupervisor
from hermes_constants import hermes_home_key
from tools import browser_use_cli


@pytest.fixture
def home(monkeypatch):
    for attr in ("_active_sessions", "_session_last_activity", "_session_owner_homes"):
        monkeypatch.setattr(session, attr, {})
    for attr in ("_by_task", "_home_by_task", "_idle_tabs"):
        monkeypatch.setattr(SUPERVISOR_REGISTRY, attr, {})
    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: "")
    return hermes_home_key()


def test_discovery_limits_override_and_session_records_to_profile(home, tmp_path, monkeypatch):
    url = "ws://127.0.0.1:1234/devtools/browser/watched"
    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: url)
    session._active_sessions["chat"] = {"home_key": home, "features": {"local": True}, "cdp_url": url}
    assert screen.discover_profile_endpoints(str(tmp_path / "elsewhere")) == []
    endpoint, = screen.discover_profile_endpoints()
    assert endpoint.backend == "local"
    assert not endpoint.resizable


@pytest.mark.parametrize("ephemeral", [True, False])
def test_discovery_checks_profile_and_current_chromium_launch(home, tmp_path, monkeypatch, ephemeral):
    profile = launcher._ephemeral_root(home) / "temp" if ephemeral else tmp_path / "persistent"
    profile.mkdir(parents=True)
    monkeypatch.setattr(launcher, "_shared_profiles_root", lambda: tmp_path / "launches")
    monkeypatch.setattr(launcher, "_cmdline_names_dir", lambda pid, udd: udd == str(profile))
    monkeypatch.setattr(launcher, "_start_time", lambda pid: 12345)
    monkeypatch.setattr(session_cloud, "user_data_dir", lambda: "" if ephemeral else str(profile))
    browser = launcher._make_browser(
        "profile", 19876, "/devtools/browser/one", pid=os.getpid(), start_time=12345,
        user_data_dir=str(profile), owned=True, ephemeral=ephemeral, home_key=home,
    )
    launcher._write_record(browser)
    port_file = profile / "DevToolsActivePort"
    port_file.write_text("19876\n/devtools/browser/one\n")
    endpoint, = screen.discover_profile_endpoints()
    assert endpoint.cdp_url == browser.cdp_url
    assert endpoint.backend == "local"
    port_file.write_text("19876\n/devtools/browser/replacement\n")
    assert screen.discover_profile_endpoints() == []
    port_file.write_text("19876\n/devtools/browser/one\n")
    if ephemeral:
        monkeypatch.setattr(launcher, "_start_time", lambda pid: 67890)
    else:
        browser.home_key = str(tmp_path / "other")
        launcher._write_record(browser)
    assert screen.discover_profile_endpoints() == []


def test_watching_one_browser_does_not_keep_another_named_daemon_alive(home, monkeypatch):
    watched = "ws://127.0.0.1:1234/devtools/browser/watched"
    other = "ws://127.0.0.1:1235/devtools/browser/other"
    for task, url in (("chat", watched), ("bu-named-unused", other)):
        session._active_sessions[task] = {"cdp_url": url, "home_key": home}
        session._session_last_activity[task] = 0
        session._session_owner_homes[task] = home
    SUPERVISOR_REGISTRY._by_task["standalone"] = CDPSupervisor(task_id="standalone", cdp_url=watched)
    SUPERVISOR_REGISTRY._home_by_task["standalone"] = home
    session._session_last_activity["standalone"] = 0
    session._session_owner_homes["standalone"] = home
    stopped = []
    daemon = ("harness", "unused")
    monkeypatch.setattr(browser_use_cli, "stop_released_daemons", stopped.extend)
    browser_use_cli.register_driven_daemon(daemon, "default")
    browser_use_cli.release_driven_daemon(daemon)
    stream = activity.register_viewer(home, cdp_url=watched)
    try:
        assert session_lifecycle.defer_browser_cleanup("chat", headed=False)
        assert not session_lifecycle.defer_browser_cleanup("bu-named-unused", headed=False)
        session_lifecycle.cleanup_inactive_sessions()
        assert set(session._session_last_activity) == {"chat", "standalone"}
        assert stopped == [daemon]
    finally:
        activity.unregister_viewer(home, stream)
        browser_use_cli.forget_driven_daemons([daemon])


def test_cleanup_respects_the_same_task_in_another_profile(home, tmp_path):
    other_home = str(tmp_path / "other")
    session._active_sessions["chat@primary"] = {"home_key": home, "cdp_url": "ws://localhost:9222"}
    session._active_sessions["chat@other"] = {"home_key": other_home, "cdp_url": "ws://localhost:9223"}
    session._session_owner_homes["chat"] = other_home
    SUPERVISOR_REGISTRY._by_task["chat"] = CDPSupervisor(task_id="chat", cdp_url="ws://localhost:9223")
    SUPERVISOR_REGISTRY._home_by_task["chat"] = other_home
    session_lifecycle.cleanup_browser("chat")
    assert set(session._active_sessions) == {"chat@other"}
    assert SUPERVISOR_REGISTRY.get("chat") is not None


@pytest.mark.parametrize("source", ["viewer", "browser", "desktop"])
def test_agent_close_preserves_observed_session_until_handback(home, monkeypatch, source):
    from agent import client_lifecycle
    from bots.desktop import lease as desktop
    from browser.screen import lease
    from tools.computer_use import tool as computer_use

    monkeypatch.setattr(client_lifecycle, "cleanup_vm", lambda task: None)
    monkeypatch.setattr(computer_use, "release_computer_use_session", lambda task: None)
    url = "ws://localhost:9222/devtools/browser/watched"
    key = "chat@profile"
    session._active_sessions[key] = {"cdp_url": url, "home_key": home, "features": {"local": True}}
    session._active_sessions[key + "::local"] = {"cdp_url": "ws://localhost:9123/other", "home_key": home}
    for tracked in (key, "chat"):
        session._session_last_activity[tracked] = 0
        session._session_owner_homes[tracked] = home
    SUPERVISOR_REGISTRY._by_task["chat"] = CDPSupervisor(task_id="chat", cdp_url=url)
    SUPERVISOR_REGISTRY._home_by_task["chat"] = home
    if source == "desktop":
        desktop.acquire("holder")
    elif source == "browser":
        lease.acquire("holder", endpoint_id=activity.endpoint_id(url))
    else:
        stream = activity.register_viewer(home, cdp_url=url)
    try:
        client_lifecycle.ClientLifecycleMixin()._close_task_resources("chat")
        assert list(session._active_sessions) == [key]
        assert SUPERVISOR_REGISTRY.get("chat") is not None
    finally:
        if source == "desktop":
            desktop.release("holder")
        elif source == "browser":
            lease.release("holder")
        else:
            activity.unregister_viewer(home, stream)
    session_lifecycle.cleanup_inactive_sessions()
    assert not session._active_sessions
    assert SUPERVISOR_REGISTRY.get("chat") is None


def test_input_reuses_only_recent_matching_http_override_and_rechecks_owner(home, monkeypatch):
    from types import SimpleNamespace

    clock = [10.0]
    raw = ["http://localhost:9222"]
    watched = "ws://localhost:9222/devtools/browser/watched"
    resolved = [watched]
    requests = []

    def resolve(url):
        requests.append(url)
        return resolved[0]

    monkeypatch.setattr(screen, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: raw[0])
    monkeypatch.setattr(session_cdp, "resolve_cdp_override", resolve)
    assert screen.lookup_endpoint(watched, "T1", None)
    assert screen.lookup_endpoint(watched, "T1", None)
    assert len(requests) == 1
    session._active_sessions["chat"] = {"home_key": home, "cdp_url": watched, "target_ids": ["T1"]}
    assert screen.lookup_endpoint(watched, "T1", None) is None
    assert screen.lookup_endpoint(watched, "T1", "chat")
    session._active_sessions.clear()
    session_cdp.set_live_cdp_override(None)
    assert screen.lookup_endpoint(watched, "T1", None)
    assert len(requests) == 2
    raw[0] += "/json/version"
    assert screen.lookup_endpoint(watched, "T1", None)
    assert len(requests) == 3
    clock[0] += 5.0
    resolved[0] = raw[0]
    assert screen.lookup_endpoint(watched, "T1", None) is None
    resolved[0] = watched
    assert screen.lookup_endpoint(watched, "T1", None)
    assert len(requests) == 5

    # A provider may return a different authority. Never reuse that answer for later input.
    remote = "ws://localhost:9333/devtools/browser/remote"
    resolved[0] = remote
    assert screen.lookup_endpoint(remote, "T1", None)
    resolved[0] = watched
    assert screen.lookup_endpoint(remote, "T1", None) is None
