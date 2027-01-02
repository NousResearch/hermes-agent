"""Tests for cross-platform browser control lease and fencing (``browser/screen/lease.py``)."""

from __future__ import annotations

import hashlib
import time

import pytest

from browser.screen import activity as browser_screen, lease as screen_lease
from browser.session import human_holds_shared_browser, run_fenced
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


def test_acquire_touch_release_and_public_view(tmp_path):
    token = set_hermes_home_override(tmp_path)
    try:
        initial = screen_lease.get()
        assert initial.holder == screen_lease.AGENT
        assert not screen_lease.human_holds()

        held = screen_lease.acquire("viewer-secret-1", target_id="T1", reason="login")
        assert held.holder == screen_lease.HUMAN
        assert held.viewer_id == "viewer-secret-1"
        assert held.target_id == "T1"
        assert held.epoch == 1
        assert screen_lease.human_holds()
        assert screen_lease.viewer_may_send_input("viewer-secret-1")
        assert not screen_lease.viewer_may_send_input("viewer-other")

        pub = screen_lease.public_view(held)
        assert pub["viewer_id"] is None
        assert pub["viewer_hash"] == hashlib.sha256(b"viewer-secret-1").hexdigest()[:12]
        assert pub["holder"] == screen_lease.HUMAN

        # Touch refreshes last_activity without bumping epoch.
        touched = screen_lease.touch("viewer-secret-1")
        assert touched.epoch == held.epoch
        assert touched.last_activity >= held.last_activity

        # Non-holder cannot release.
        ignored = screen_lease.release("viewer-other")
        assert ignored.holder == screen_lease.HUMAN

        # Holder releases back to agent.
        released = screen_lease.release("viewer-secret-1")
        assert released.holder == screen_lease.AGENT
        assert released.epoch == 2
        assert not screen_lease.human_holds()
    finally:
        reset_hermes_home_override(token)


def test_expired_lease_lapses_back_to_agent(tmp_path):
    token = set_hermes_home_override(tmp_path)
    try:
        held = screen_lease.acquire("viewer-1", idle_timeout_s=10.0)
        assert screen_lease.get(now=held.last_activity + 5.0).holder == screen_lease.HUMAN
        lapsed = screen_lease.get(now=held.last_activity + 15.0)
        assert lapsed.holder == screen_lease.AGENT
        assert lapsed.viewer_id is None
    finally:
        reset_hermes_home_override(token)


def test_corrupt_lease_fails_closed(tmp_path):
    token = set_hermes_home_override(tmp_path)
    try:
        path = tmp_path / "cache" / "browser" / "control-lease.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        previous = screen_lease.acquire("viewer", target_id="T1")
        path.write_text("{not-json", encoding="utf-8")
        assert screen_lease.human_holds()
        with pytest.raises(screen_lease.HumanHasControl):
            screen_lease.assert_agent_may_act()
        recovered = screen_lease.acquire("viewer", target_id="T1")
        assert recovered.epoch > previous.epoch
        assert screen_lease.release("viewer", epoch=previous.epoch).holder == screen_lease.HUMAN
        assert screen_lease.release("viewer", epoch=recovered.epoch).holder == screen_lease.AGENT
    finally:
        reset_hermes_home_override(token)


def test_run_fenced_excludes_mid_flight_takeover_for_any_browser_backend(tmp_path):
    token = set_hermes_home_override(tmp_path)
    try:
        # Cloud / non-local session (no Bot Desktop DISPLAY): fenced by browser screen lease.
        cloud_session = {"features": {"local": False}}
        ran = []
        ok = run_fenced(cloud_session, lambda: ran.append(1) or {"success": True, "output": "ok"})
        assert ok["success"] is True
        assert ran == [1]

        screen_lease.acquire("viewer-1")
        blocked = run_fenced(cloud_session, lambda: ran.append(2) or {"success": True})
        assert blocked["success"] is False
        assert blocked["code"] == "human_has_control"
        assert ran == [1], "tool body must not execute while a human holds control"

        screen_lease.release("viewer-1")

        def _during_execution():
            with pytest.raises(screen_lease.BrowserBusy):
                screen_lease.acquire("viewer-2")
            return {"success": True}

        assert run_fenced(cloud_session, _during_execution)["success"]
        assert screen_lease.acquire("viewer-2").holder == screen_lease.HUMAN
    finally:
        reset_hermes_home_override(token)


def test_lease_and_viewers_are_profile_isolated_and_protect_from_cleanup(tmp_path, monkeypatch):
    from browser import session, session_lifecycle

    home_a = tmp_path / "profile_a"
    home_b = tmp_path / "profile_b"
    home_a.mkdir()
    home_b.mkdir()
    watched = {"cdp_url": "ws://127.0.0.1:1234/devtools/browser/watched"}
    other = {"cdp_url": "ws://127.0.0.1:1234/devtools/browser/replacement"}
    monkeypatch.setattr(session, "_active_sessions", {"chat": watched, "unused": other})

    tok_a = set_hermes_home_override(home_a)
    try:
        screen_lease.acquire("viewer-a", endpoint_id=browser_screen.endpoint_id(watched["cdp_url"]))
        assert human_holds_shared_browser(watched)
        assert not human_holds_shared_browser(other)
        assert session_lifecycle.defer_browser_cleanup("chat", headed=False)
        assert not session_lifecycle.defer_browser_cleanup("unused", headed=False)
    finally:
        reset_hermes_home_override(tok_a)

    tok_b = set_hermes_home_override(home_b)
    try:
        assert not screen_lease.human_holds()
        assert not human_holds_shared_browser(watched)
        home = str(home_b.resolve())
        stream_1 = browser_screen.register_viewer(home, cdp_url=watched["cdp_url"])
        stream_2 = browser_screen.register_viewer(home, cdp_url=watched["cdp_url"])
        try:
            browser_screen.unregister_viewer(home, stream_1)
            assert human_holds_shared_browser(watched)
            browser_screen.heartbeat_viewer(home, stream_2)
            # A second process can see only the heartbeat file.
            with monkeypatch.context() as remote:
                remote.setattr(browser_screen, "_active_viewers", set())
                assert human_holds_shared_browser(watched)
                assert not human_holds_shared_browser(other)
        finally:
            browser_screen.unregister_viewer(home, stream_2)
        assert not human_holds_shared_browser(watched)
    finally:
        reset_hermes_home_override(tok_b)


@pytest.mark.parametrize("interest", [{"session_id": "chat"}, {"cdp_url": "ws://localhost:1234"}])
def test_connecting_observer_defers_only_its_turn_without_pinning_idle_browsers(interest, monkeypatch):
    from types import SimpleNamespace
    from agent import chat_completion_helpers as helpers
    from browser import session
    from hermes_constants import hermes_home_key

    home = hermes_home_key()
    watched = {"cdp_url": "ws://localhost:1234"}
    other = {"cdp_url": "ws://localhost:1235"}
    monkeypatch.setattr(session, "_active_sessions", {"chat@profile": watched, "other": other})
    monkeypatch.setattr("browser.session_cloud.is_headed_mode", lambda: False)
    monkeypatch.setattr(helpers, "is_persistent_env", lambda task: True)
    closed = []
    monkeypatch.setattr(helpers, "cleanup_browser", closed.append)
    browser_screen.note_observer_interest(home, **interest)
    agent = SimpleNamespace(verbose_logging=False)
    helpers.cleanup_task_resources(agent, "chat")
    helpers.cleanup_task_resources(agent, "other")
    assert closed == ["other"]
    assert not human_holds_shared_browser(watched)
    assert not browser_screen.has_pending_observer(home, now=time.time() + 120.0, **interest)


def test_same_holder_reacquire_persists_without_bumping_epoch(tmp_path):
    token = set_hermes_home_override(tmp_path)
    try:
        first = screen_lease.acquire("viewer-1", target_id="T1")
        with pytest.raises(screen_lease.BrowserBusy):
            screen_lease.acquire("viewer-1", target_id="T2")
        refreshed = screen_lease.acquire("viewer-1", target_id="T1")
        assert refreshed.epoch == first.epoch
        reloaded = screen_lease.get()
        assert reloaded.target_id == "T1"
        assert reloaded.epoch == first.epoch
        assert reloaded.last_activity >= first.last_activity
    finally:
        reset_hermes_home_override(token)


@pytest.mark.parametrize(
    "payload",
    [
        b"\xff\xfe\xfd",
        b'{"holder":"agent","epoch":"bad"}',
        b'{"holder":"human","idle_timeout_s":true}',
        b'{"holder":"human","since":null}',
        b'{"holder":"human","viewer_id":123}',
    ],
)
def test_corrupt_or_non_utf8_lease_fails_closed(tmp_path, payload):
    token = set_hermes_home_override(tmp_path)
    try:
        lease_path = tmp_path / "cache" / "browser" / "control-lease.json"
        lease_path.parent.mkdir(parents=True, exist_ok=True)
        lease_path.write_bytes(payload)
        assert screen_lease.human_holds()
        with pytest.raises(screen_lease.HumanHasControl):
            screen_lease.assert_agent_may_act()
    finally:
        reset_hermes_home_override(token)


def test_browser_cdp_dialog_and_computer_use_respect_human_control_fence(tmp_path):
    import json

    from tools.browser_cdp_tool import browser_cdp
    from tools.browser_dialog_tool import browser_dialog
    from tools.computer_use.tool import handle_computer_use

    token = set_hermes_home_override(tmp_path)
    try:
        screen_lease.acquire("viewer-fence")
        cdp_res = json.loads(browser_cdp(method="Target.getTargets"))
        assert cdp_res["code"] == "human_has_control"
        dialog_res = json.loads(browser_dialog(action="accept"))
        assert dialog_res["code"] == "human_has_control"
        cua_res = json.loads(handle_computer_use({"action": "screenshot"}))
        assert cua_res["code"] == "human_has_control"
    finally:
        screen_lease.release("viewer-fence")
        reset_hermes_home_override(token)


def test_screen_input_drains_dialog_close_and_does_not_retry_after_send(tmp_path):
    from browser.screen import input as screen_input

    class _FakeWS:
        def __init__(self):
            self.sent: list[dict] = []
            self.queued = [
                '{"method":"Page.javascriptDialogClosed","sessionId":"sid-1","params":{"result":true}}'
            ]
            self.fail_recv_timeout = False

        def send(self, wire: str) -> None:
            import json

            self.sent.append(json.loads(wire))

        def recv(self, timeout=None):
            if self.fail_recv_timeout:
                raise TimeoutError("timed out after send")
            if self.queued:
                return self.queued.pop(0)
            if timeout == 0.0:
                raise TimeoutError()
            import json

            last_id = self.sent[-1]["id"]
            return json.dumps({"id": last_id, "result": {}})

        def close(self) -> None:
            return

    sess = screen_input._TargetCDPSession("ws://127.0.0.1:9999/browser", "T1")
    fake = _FakeWS()
    sess._ws = fake
    sess._session_id = "sid-1"
    sess.dialog_open = True

    with sess.lock:
        sess.drain_events_locked()
        assert sess.dialog_open is False

    # A timeout AFTER send() must close the socket and never resend non-idempotent input.
    fake.fail_recv_timeout = True
    with pytest.raises(TimeoutError):
        sess.call("Input.insertText", {"text": "once-only"})
    assert len(fake.sent) == 1
    assert sess._ws is None


def test_incomplete_human_lease_fails_closed_instead_of_expiring(tmp_path):
    tok = set_hermes_home_override(tmp_path)
    try:
        path = tmp_path / "cache" / "browser" / "control-lease.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"holder": "human"}', encoding="utf-8")
        lease = screen_lease.get()
        assert lease.holder == screen_lease.HUMAN
        assert lease.viewer_id == "unreadable-lease"
    finally:
        reset_hermes_home_override(tok)


def test_vault_write_fence_refuses_while_browser_screen_lease_held(tmp_path):
    from tools import browser_vault_tool

    tok = set_hermes_home_override(tmp_path)
    try:
        assert browser_vault_tool._human_lease_refusal("task-local") is None
        screen_lease.acquire("human-v1")
        refusal = browser_vault_tool._human_lease_refusal("task-local")
        assert refusal is not None and refusal["error_type"] == "human_has_control"
        screen_lease.release("human-v1")
        assert browser_vault_tool._human_lease_refusal("task-local") is None
    finally:
        reset_hermes_home_override(tok)


def test_mid_click_and_mid_reload_control_loss_and_no_send_retry(tmp_path):
    import json

    from browser.screen import input as screen_input

    class _FakeWS:
        def __init__(self):
            self.sent: list[dict] = []
            self.fail_on_send = False

        def send(self, wire: str) -> None:
            self.sent.append(json.loads(wire))
            if self.fail_on_send:
                raise OSError("broken pipe during send")

        def recv(self, timeout=None):
            if timeout == 0.0:
                raise TimeoutError()
            last = self.sent[-1]
            if last["method"] == "Target.getTargetInfo":
                return json.dumps({"id": last["id"], "result": {"targetInfo": {"url": "https://example.com/"}}})
            return json.dumps({"id": last["id"], "result": {}})

        def close(self) -> None:
            return

    # 1. Ambiguous ws.send() failure must NEVER retry non-idempotent insertText.
    sess = screen_input._TargetCDPSession("ws://127.0.0.1:9998/browser", "T1")
    ws_err = _FakeWS()
    ws_err.fail_on_send = True
    sess._ws = ws_err
    sess._session_id = "sid-1"
    with pytest.raises(OSError):
        sess.call("Input.insertText", {"text": "do-not-duplicate"})
    assert len(ws_err.sent) == 1
    assert sess._ws is None

    # 2. Control lost between mouseMoved and mousePressed stops the click before mousePressed sends.
    ws_click = _FakeWS()
    sess._ws = ws_click
    sess._session_id = "sid-1"
    checks = [True, True, True, True, False]  # focus emulation, mouseMoved, refuse mousePressed

    def _drop_mid_click() -> bool:
        return checks.pop(0) if checks else False

    with pytest.raises(screen_input.ControlLostError):
        screen_input._dispatch_click(sess, {"x": 10, "y": 20}, {"check_still_holder": _drop_mid_click})
    assert [m["params"]["type"] for m in ws_click.sent if m["method"].startswith("Input.")] == ["mouseMoved"]
    assert ws_click.sent[-1]["params"] == {"enabled": False}

    # 3. Control lost between Target.getTargetInfo and Page.reload prevents Page.reload from sending.
    ws_reload = _FakeWS()
    sess._ws = ws_reload
    sess._session_id = "sid-1"
    reload_checks = [True, True, False]

    def _drop_mid_reload() -> bool:
        return reload_checks.pop(0) if reload_checks else False

    with pytest.raises(screen_input.ControlLostError):
        screen_input._action_reload(
            sess,
            {},
            home_key=str(tmp_path),
            lease_epoch=1,
            resizable=True,
            check_still_holder=_drop_mid_reload,
        )
    assert [m["method"] for m in ws_reload.sent] == ["Target.getTargetInfo"]


def test_resize_registers_before_cdp_and_cleans_up_if_control_lost_in_flight(tmp_path, monkeypatch):
    import json

    from browser.screen import input as screen_input

    class _FakeWS:
        def __init__(self):
            self.sent: list[dict] = []

        def send(self, wire: str) -> None:
            self.sent.append(json.loads(wire))

        def recv(self, timeout=None):
            if timeout == 0.0:
                raise TimeoutError()
            return json.dumps({"id": self.sent[-1]["id"], "result": {}})

        def close(self) -> None:
            return

    sess = screen_input._TargetCDPSession("ws://127.0.0.1:9997/browser", "T-resize")
    fake = _FakeWS()
    sess._ws = fake
    sess._session_id = "sid-r"
    monkeypatch.setattr(screen_input, "_get_session", lambda cdp, tid: sess)

    # Control stays valid through send, then is lost right as Emulation.setDeviceMetricsOverride returns.
    checks = [True, True, False]

    def _lose_during_resize() -> bool:
        return checks.pop(0) if checks else False

    with pytest.raises(screen_input.ControlLostError):
        screen_input._action_resize(
            sess,
            {"width": 500, "height": 400},
            home_key=str(tmp_path),
            lease_epoch=4,
            resizable=True,
            check_still_holder=_lose_during_resize,
        )
    assert [m["method"] for m in fake.sent] == [
        "Emulation.setDeviceMetricsOverride",
        "Emulation.clearDeviceMetricsOverride",
    ]


def test_lightpanda_http_vs_ws_excluded_and_unassigned_local_tabs_stay_unowned(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from browser import session as bs
    from browser.screen import targets as screen
    from browser.supervisor import SUPERVISOR_REGISTRY
    from hermes_constants import hermes_home_key

    tok = set_hermes_home_override(tmp_path)
    home_key = hermes_home_key(tmp_path)
    orig_sessions = dict(bs._active_sessions)
    orig_homes = dict(bs._session_owner_homes)
    orig_sup = dict(SUPERVISOR_REGISTRY._by_task)
    orig_sup_homes = dict(SUPERVISOR_REGISTRY._home_by_task)
    try:
        bs._active_sessions.clear()
        bs._session_owner_homes.clear()
        SUPERVISOR_REGISTRY._by_task.clear()
        SUPERVISOR_REGISTRY._home_by_task.clear()
        bs._active_sessions["lp-task"] = {
            "cdp_url": "http://127.0.0.1:19222",
            "features": {"lightpanda": True},
            "home_key": home_key,
            "owner_task_id": "lp-task",
        }
        SUPERVISOR_REGISTRY._by_task["lp-task"] = SimpleNamespace(
            cdp_url="ws://127.0.0.1:19222/devtools/browser/abc",
            _driven_target_id="LP1",
        )
        SUPERVISOR_REGISTRY._home_by_task["lp-task"] = home_key
        monkeypatch.setattr(screen, "_disk_chromium_endpoints", lambda h: [])
        assert screen.discover_profile_endpoints(home_key) == []

        # Sole local owner must NOT inherit unassigned pre-existing tabs.
        ep = screen.BrowserEndpoint(
            cdp_url="ws://127.0.0.1:19223/devtools/browser/shared",
            backend="local",
            resizable=True,
            driven_target_ids=frozenset(),
            session_by_target={},
        )
        assert screen._target_session_owner(ep, "PREEXISTING") is None

        # Lightpanda in profile A must NOT suppress a legitimate Chromium supervisor with the same task_id in profile B.
        home_b = tmp_path / "other-profile"
        home_b.mkdir()
        home_b_key = hermes_home_key(home_b)
        SUPERVISOR_REGISTRY._by_task["lp-task"] = SimpleNamespace(
            cdp_url="ws://127.0.0.1:19229/devtools/browser/chrome-b",
            screen_targets=lambda: (set(), "CH1"),
        )
        SUPERVISOR_REGISTRY._home_by_task["lp-task"] = home_b_key
        eps_b = screen.discover_profile_endpoints(home_b_key)
        assert [e.cdp_url for e in eps_b] == ["ws://127.0.0.1:19229/devtools/browser/chrome-b"]
    finally:
        bs._active_sessions.clear()
        bs._active_sessions.update(orig_sessions)
        bs._session_owner_homes.clear()
        bs._session_owner_homes.update(orig_homes)
        SUPERVISOR_REGISTRY._by_task.clear()
        SUPERVISOR_REGISTRY._by_task.update(orig_sup)
        SUPERVISOR_REGISTRY._home_by_task.clear()
        SUPERVISOR_REGISTRY._home_by_task.update(orig_sup_homes)
        reset_hermes_home_override(tok)


def test_noop_release_still_publishes_cross_process_handback(tmp_path):
    import json

    tok = set_hermes_home_override(tmp_path)
    changes: list[tuple[str, str]] = []
    ended: list[int] = []
    unsub_c = screen_lease.on_change(lambda k, l: changes.append((l.holder, str(l.epoch))))
    unsub_e = screen_lease.on_epoch_end(lambda k, ep: ended.append(ep))
    try:
        lease = screen_lease.acquire("v-local")
        changes.clear()
        ended.clear()
        # Simulate another process releasing directly on disk without calling local listeners.
        path = tmp_path / "cache" / "browser" / "control-lease.json"
        path.write_text(
            json.dumps(
                {
                    "holder": "agent",
                    "viewer_id": None,
                    "last_holder_viewer_id": "v-local",
                    "target_id": None,
                    "since": 1_800_000_010.0,
                    "last_activity": 1_800_000_010.0,
                    "idle_timeout_s": 300.0,
                    "reason": "",
                    "epoch": lease.epoch + 1,
                }
            ),
            encoding="utf-8",
        )
        # Local no-op release must still detect the remote change and publish both notifications.
        screen_lease.release("v-local")
        assert changes == [("agent", str(lease.epoch + 1))]
        assert lease.epoch in ended
    finally:
        unsub_c()
        unsub_e()
        reset_hermes_home_override(tok)


def test_write_and_read_retry_transient_permission_error(tmp_path, monkeypatch):
    """Windows MoveFileEx / concurrent reader sharing violations raise transient PermissionError;
    both _write and _read_raw retry briefly before failing closed or surfacing an error."""
    import os
    from pathlib import Path

    tok = set_hermes_home_override(tmp_path)
    monkeypatch.setattr(screen_lease, "_REPLACE_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(screen_lease, "_READ_RETRY_DELAY_S", 0.0)
    real_replace = os.replace
    real_read_text = Path.read_text
    replace_calls = {"n": 0}
    read_calls = {"n": 0}

    def _flaky_replace(src, dst):
        replace_calls["n"] += 1
        if replace_calls["n"] == 1:
            raise PermissionError("sharing violation")
        return real_replace(src, dst)

    def _flaky_read_text(self, *args, **kwargs):
        if self.name == "control-lease.json":
            read_calls["n"] += 1
            if read_calls["n"] == 1:
                raise PermissionError("sharing violation")
        return real_read_text(self, *args, **kwargs)

    try:
        monkeypatch.setattr(os, "replace", _flaky_replace)
        held = screen_lease.acquire("viewer-win")
        assert held.holder == screen_lease.HUMAN
        assert replace_calls["n"] >= 2

        monkeypatch.setattr(Path, "read_text", _flaky_read_text)
        loaded = screen_lease.get()
        assert loaded.holder == screen_lease.HUMAN
        assert loaded.viewer_id == "viewer-win"
        assert read_calls["n"] >= 2
    finally:
        reset_hermes_home_override(tok)


def test_expired_lease_notifies_epoch_end_once(tmp_path):
    import json

    tok = set_hermes_home_override(tmp_path)
    ended: list[int] = []
    unsub = screen_lease.on_epoch_end(lambda _k, ep: ended.append(ep))
    try:
        path = tmp_path / "cache" / "browser" / "control-lease.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "holder": "human",
                    "viewer_id": "v-expired",
                    "last_holder_viewer_id": "v-expired",
                    "target_id": "T1",
                    "since": 1.0,
                    "last_activity": 1.0,
                    "idle_timeout_s": 5.0,
                    "reason": "",
                    "epoch": 4,
                }
            ),
            encoding="utf-8",
        )
        for _ in range(3):
            eff = screen_lease.get()
            assert eff.holder == screen_lease.AGENT
        assert ended == [4]
    finally:
        unsub()
        reset_hermes_home_override(tok)


def test_idle_cdp_sweeper_preserves_session_with_active_viewport_override(tmp_path):
    from browser.screen import input as screen_input

    cdp_url = f"ws://127.0.0.1:9222/sweep-{tmp_path.name}"
    target_id = "T-override"
    key = (cdp_url, target_id)
    home_key = str(tmp_path.resolve())
    closed: list[bool] = []

    fake = screen_input._TargetCDPSession(cdp_url, target_id)
    fake.last_used = 0.0
    fake.close = lambda: closed.append(True)
    with screen_input._pool_lock:
        screen_input._sessions[key] = fake
        screen_input._epoch_overrides[(home_key, 1)] = {key}
    try:
        screen_input._sweep_idle_sessions()
        assert not closed
        with screen_input._pool_lock:
            assert key in screen_input._sessions
            screen_input._epoch_overrides.pop((home_key, 1), None)
        screen_input._sweep_idle_sessions()
        assert closed == [True]
        with screen_input._pool_lock:
            assert key not in screen_input._sessions
    finally:
        with screen_input._pool_lock:
            screen_input._sessions.pop(key, None)
            screen_input._epoch_overrides.pop((home_key, 1), None)


def test_prompt_allows_takeover_but_not_a_deferred_write(tmp_path):
    token = set_hermes_home_override(tmp_path)
    try:
        def prompt():
            screen_lease.acquire("viewer", target_id="T1")
            with screen_lease.agent_command():
                pytest.fail("the deferred write ran after a takeover")

        assert run_fenced({}, prompt, prompts=True)["code"] == "human_has_control"
    finally:
        reset_hermes_home_override(token)


def test_stale_read_cannot_end_a_newer_lease(tmp_path):
    key = str(tmp_path)
    ended = []
    off = screen_lease.on_epoch_end(lambda home, epoch: ended.append(epoch) if home == key else None)
    try:
        screen_lease.acquire("v1", profile_key=key)
        old = screen_lease.release("v1", profile_key=key)
        current = screen_lease.acquire("v2", profile_key=key)
        screen_lease._reconcile_observed(key, old)
        assert current.epoch not in ended
        screen_lease.release("v2", profile_key=key)
        assert ended.count(current.epoch) == 1
    finally:
        off()


@pytest.mark.asyncio
async def test_watchdog_leaves_a_dialog_pending_during_control(tmp_path):
    from browser.supervisor import CDPSupervisor

    token = set_hermes_home_override(tmp_path)
    try:
        sup = CDPSupervisor("task", "ws://localhost:9222")
        sup._admit_dialog(type="confirm", message="Continue?", default_prompt="", session_id="s", frame_id=None)
        dialog = next(iter(sup._pending_dialogs))
        screen_lease.acquire("viewer", target_id="T1")
        await sup._dialog_timeout_expired(dialog)
        assert dialog in sup._pending_dialogs and not sup._recent_dialogs
        from tests.waiting import async_wait_until
        from unittest.mock import AsyncMock

        sup._respond = AsyncMock()
        screen_lease.release("viewer")
        await async_wait_until(lambda: dialog not in sup._pending_dialogs, timeout=5)
        sup._respond.assert_awaited_once()
        assert sup._respond.await_args.kwargs["accept"] is False
    finally:
        reset_hermes_home_override(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", ["already_held", "between", "none"])
async def test_auto_accept_never_crosses_a_handoff(tmp_path, handoff):
    import asyncio
    from unittest.mock import AsyncMock
    from browser.supervisor import CDPSupervisor

    token = set_hermes_home_override(tmp_path)
    try:
        sup = CDPSupervisor("task", "ws://localhost:9222", dialog_policy="auto_accept")
        sup._respond = AsyncMock()
        if handoff == "already_held":
            screen_lease.acquire("viewer")
        sup._admit_dialog(type="confirm", message="Continue?", default_prompt="", session_id="s", frame_id=None)
        # No yield before handback. The scheduled reply hasn't run yet.
        if handoff == "between":
            screen_lease.acquire("viewer")
        if handoff != "none":
            screen_lease.release("viewer")
        await asyncio.gather(*sup._dialog_responses)
        sup._respond.assert_awaited_once()
        assert sup._respond.await_args.kwargs["accept"] is (handoff == "none")
    finally:
        reset_hermes_home_override(token)
