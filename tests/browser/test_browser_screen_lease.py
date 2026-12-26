"""Tests for cross-platform browser control lease and fencing (``browser/screen_lease.py``)."""

from __future__ import annotations

import hashlib
import time

import pytest

from browser import screen as browser_screen, screen_lease
from browser.session import human_holds_shared_browser, run_fenced, should_skip_per_turn_browser_cleanup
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
        path.write_text("{not-json", encoding="utf-8")
        assert screen_lease.human_holds()
        assert screen_lease.get().holder == screen_lease.HUMAN
    finally:
        reset_hermes_home_override(token)


def test_run_fenced_blocks_and_voids_mid_flight_for_any_browser_backend(tmp_path):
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

        # Mid-flight takeover voids the result.
        def _mid_takeover():
            screen_lease.acquire("viewer-2")
            return {"success": True, "output": "sensitive"}

        voided = run_fenced(cloud_session, _mid_takeover)
        assert voided["success"] is False
        assert voided["code"] == "human_has_control"
        assert "sensitive" not in str(voided)
    finally:
        reset_hermes_home_override(token)


def test_lease_and_viewers_are_profile_isolated_and_protect_from_cleanup(tmp_path):
    home_a = tmp_path / "profile_a"
    home_b = tmp_path / "profile_b"
    home_a.mkdir()
    home_b.mkdir()

    tok_a = set_hermes_home_override(home_a)
    try:
        screen_lease.acquire("viewer-a")
        assert human_holds_shared_browser({"features": {"local": True}})
        assert should_skip_per_turn_browser_cleanup()
    finally:
        reset_hermes_home_override(tok_a)

    tok_b = set_hermes_home_override(home_b)
    try:
        assert not screen_lease.human_holds()
        assert not should_skip_per_turn_browser_cleanup()
        stream_1 = browser_screen.register_viewer(str(home_b.resolve()))
        stream_2 = browser_screen.register_viewer(str(home_b.resolve()))
        try:
            assert should_skip_per_turn_browser_cleanup()
            assert human_holds_shared_browser({"features": {"local": True}})
            # Closing one overlapping stream keeps protection alive for the second stream.
            browser_screen.unregister_viewer(str(home_b.resolve()), stream_1)
            assert browser_screen.has_active_viewer(str(home_b.resolve()))
            assert should_skip_per_turn_browser_cleanup()
        finally:
            browser_screen.unregister_viewer(str(home_b.resolve()), stream_2)
        assert not should_skip_per_turn_browser_cleanup()
        # A recent browser.tabs / browser.observe handshake defers per-turn cleanup so a fast
        # turn does not kill Chromium before /api/browser/ws finishes upgrading, without changing
        # default cleanup for turns where nobody is watching or keeping idle sessions past janitor TTL.
        from types import SimpleNamespace
        from unittest.mock import patch
        from agent.chat_completion_helpers import cleanup_task_resources

        agent = SimpleNamespace(verbose_logging=False)
        with (
            patch("browser.session_cloud.is_headed_mode", return_value=False),
            patch("run_agent.cleanup_vm"),
            patch("run_agent.cleanup_browser") as mock_cb,
            patch("agent.chat_completion_helpers.is_persistent_env", return_value=False),
        ):
            # Default headless turn with no viewer or observer still cleans up immediately.
            cleanup_task_resources(agent, "task-unwatched")
            mock_cb.assert_called_once_with("task-unwatched")
            mock_cb.reset_mock()

            # Observer interest defers per-turn teardown (including cross-process via deadline file),
            # but does NOT hold the inactivity janitor open indefinitely.
            browser_screen.note_observer_interest(str(home_b.resolve()), ttl_s=30.0)
            assert browser_screen.has_pending_observer(str(home_b.resolve()))
            assert should_skip_per_turn_browser_cleanup()
            assert not human_holds_shared_browser({"features": {"local": True}})
            cleanup_task_resources(agent, "task-connecting")
            mock_cb.assert_not_called()

            # Cross-process check: clear in-memory cache and confirm the disk deadline still applies
            # until expiry, then clears cleanly once expired.
            with browser_screen._viewers_lock:
                browser_screen._observer_until.clear()
            assert browser_screen.has_pending_observer(str(home_b.resolve()))
            assert not browser_screen.has_pending_observer(str(home_b.resolve()), now=time.time() + 120.0)
            browser_screen.clear_observer_interest(str(home_b.resolve()))
            assert not should_skip_per_turn_browser_cleanup()
            cleanup_task_resources(agent, "task-after-expiry")
            mock_cb.assert_called_once_with("task-after-expiry")
    finally:
        reset_hermes_home_override(tok_b)


def test_same_holder_reacquire_persists_without_bumping_epoch(tmp_path):
    token = set_hermes_home_override(tmp_path)
    try:
        first = screen_lease.acquire("viewer-1", target_id="T1")
        refreshed = screen_lease.acquire("viewer-1", target_id="T2")
        assert refreshed.epoch == first.epoch
        reloaded = screen_lease.get()
        assert reloaded.target_id == "T2"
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
    from browser import screen_input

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

    from browser import screen_input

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
    checks = [True, True, False]  # before call1, after connect/before send1, before call2

    def _drop_mid_click() -> bool:
        return checks.pop(0) if checks else False

    with pytest.raises(screen_input.ControlLostError):
        screen_input._dispatch_click(sess, {"x": 10, "y": 20}, {"check_still_holder": _drop_mid_click})
    assert [m["params"]["type"] for m in ws_click.sent] == ["mouseMoved"]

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

    from browser import screen_input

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

    from browser import screen, session as bs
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
            owner_task_ids=frozenset({"sess-only"}),
            owned_target_ids=frozenset(),
            driven_target_ids=frozenset(),
            session_by_target={},
            fallback_session_id="sess-only",
        )
        assert screen._target_session_owner(ep, "PREEXISTING") is None

        # Lightpanda in profile A must NOT suppress a legitimate Chromium supervisor with the same task_id in profile B.
        home_b = tmp_path / "other-profile"
        home_b.mkdir()
        home_b_key = hermes_home_key(home_b)
        SUPERVISOR_REGISTRY._by_task["lp-task"] = SimpleNamespace(
            cdp_url="ws://127.0.0.1:19229/devtools/browser/chrome-b",
            _driven_target_id="CH1",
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

    from agent import control_lease

    tok = set_hermes_home_override(tmp_path)
    monkeypatch.setattr(control_lease, "_REPLACE_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(control_lease, "_READ_RETRY_DELAY_S", 0.0)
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
    from browser import screen_input

    cdp_url = f"ws://127.0.0.1:9222/sweep-{tmp_path.name}"
    target_id = "T-override"
    key = (cdp_url, target_id)
    home_key = str(tmp_path.resolve())
    closed: list[bool] = []

    class _FakeSession:
        def __init__(self) -> None:
            self.last_used = 0.0

        def close(self) -> None:
            closed.append(True)

    fake = _FakeSession()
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


def test_remote_cdp_and_dialog_not_fenced_by_bot_desktop_lease_without_local_session(tmp_path):
    """Regression guard: when no local browser_exec session is tracked, browser_cdp and
    browser_dialog must not invent features.local=True and trip the Bot Desktop fence."""
    import json

    from bots.desktop import lease as desktop_lease
    from tools.browser_cdp_tool import browser_cdp
    from tools.browser_dialog_tool import browser_dialog

    tok = set_hermes_home_override(tmp_path)
    try:
        desktop_lease.acquire("desktop-holder", profile_key=str(tmp_path))
        cdp_res = json.loads(browser_cdp("", task_id="remote-only-task"))
        dlg_res = json.loads(browser_dialog("accept", task_id="remote-only-task"))
        assert cdp_res.get("code") != "human_has_control"
        assert dlg_res.get("code") != "human_has_control"
    finally:
        desktop_lease.release("desktop-holder", profile_key=str(tmp_path))
        reset_hermes_home_override(tok)


def test_run_fenced_discards_result_when_lease_corrupts_mid_flight(tmp_path):
    """Corrupting control-lease.json mid-flight keeps epoch=0 on _corrupt_lease; run_fenced
    must still fail closed by checking holder == HUMAN as well as epoch change."""
    from browser.session import run_fenced

    tok = set_hermes_home_override(tmp_path)
    try:
        def _corrupting_action():
            p = screen_lease._path(None)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{corrupt", encoding="utf-8")
            return {"success": True, "payload": "should-be-discarded"}

        res = run_fenced({}, _corrupting_action)
        assert res["success"] is False
        assert res["code"] == "human_has_control"
    finally:
        screen_lease.release()
        reset_hermes_home_override(tok)


def test_stop_idle_named_daemons_skips_while_browser_viewer_active(tmp_path, monkeypatch):
    """Main's _stop_idle_named_daemons janitor must not reap a profile's named harness daemon
    while a browser-screen viewer is attached."""
    from browser import screen as browser_screen, session_lifecycle
    from hermes_constants import hermes_home_key
    from tools import browser_use_cli

    tok = set_hermes_home_override(tmp_path)
    home_key = hermes_home_key(tmp_path)
    expired_calls: list[tuple] = []
    monkeypatch.setattr(
        browser_use_cli,
        "idle_named_daemon_candidates",
        lambda keep=frozenset(): [(("named-1",), home_key, 9999.0)],
    )
    monkeypatch.setattr(
        browser_use_cli,
        "expire_idle_daemon",
        lambda daemon, timeout: expired_calls.append((daemon, timeout)),
    )
    stream_tok = browser_screen.register_viewer(home_key)
    try:
        session_lifecycle._stop_idle_named_daemons()
        assert expired_calls == []
    finally:
        browser_screen.unregister_viewer(home_key, stream_tok)
        reset_hermes_home_override(tok)


def test_disk_chromium_endpoints_ignores_foreign_home_key(tmp_path):
    """A launcher record copied from another profile (e.g. --clone-all) must never be discovered
    as belonging to the cloned profile."""
    import json
    import os

    from browser import launcher, screen as browser_screen
    from hermes_constants import hermes_home_key

    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    udd = alpha / "udd"
    udd.mkdir(parents=True)
    (udd / "DevToolsActivePort").write_text("12345\n/devtools/browser/abc\n", encoding="utf-8")

    records = launcher._records_dir(str(beta))
    records.mkdir(parents=True, exist_ok=True)
    os.chmod(records, 0o700)
    (records / "rec.json").write_text(
        json.dumps({
            "home_key": hermes_home_key(alpha),
            "pid": os.getpid(),
            "owner_pid": os.getpid(),
            "user_data_dir": str(udd),
        }),
        encoding="utf-8",
    )
    assert browser_screen._disk_chromium_endpoints(str(beta)) == []


def test_parse_key_spec_space_plus_and_chords():
    """Literal space, plus, and chords ending in space/plus must not be dropped."""
    from browser import screen_input

    assert screen_input._parse_key_spec(" ") == (" ", "Space", 32, " ", 0)
    assert screen_input._parse_key_spec("+") == ("+", "", 0, "+", 0)
    key, _code, _vk, text, mods = screen_input._parse_key_spec("Ctrl++")
    assert (key, text, mods) == ("+", "", 2)
    key2, code2, vk2, text2, mods2 = screen_input._parse_key_spec("Shift+ ")
    assert (key2, code2, vk2, text2, mods2) == (" ", "Space", 32, " ", 8)


def test_dispatch_input_stops_when_drain_observes_navigation(monkeypatch):
    """A navigation event queued after a click must stop the next page-directed event before send."""
    import json

    from browser import screen_input

    sent_methods: list[str] = []

    class _FakeWS:
        def __init__(self):
            self.state = type("S", (), {"name": "OPEN"})()
            self._queue: list[str] = []

        def send(self, raw: str) -> None:
            msg = json.loads(raw)
            method = msg["method"]
            sent_methods.append(method)
            self._queue.append(json.dumps({"id": msg["id"], "result": {}}))
            if method == "Input.dispatchMouseEvent" and msg.get("params", {}).get("type") == "mouseReleased":
                # Navigation arrives right after click reply, sitting in socket buffer until next call's drain.
                self._queue.append(json.dumps({"method": "Page.frameNavigated", "sessionId": "S-1", "params": {"frame": {}}}))

        def recv(self, timeout=None):
            if self._queue:
                return self._queue.pop(0)
            raise TimeoutError()

        def close(self):
            pass

    sess = screen_input._TargetCDPSession("ws://127.0.0.1:9222/browser", "T-nav")
    sess._ws = _FakeWS()
    sess._session_id = "S-1"
    monkeypatch.setattr(screen_input, "_get_session", lambda _url, _tid: sess)

    res = screen_input.dispatch_input(
        "ws://127.0.0.1:9222/browser",
        "T-nav",
        [{"kind": "click", "x": 10, "y": 10}, {"kind": "text", "text": "secret"}],
    )
    assert res["sent"] == 1
    assert res["navigated"] is True
    assert "Input.insertText" not in sent_methods


def test_disk_chromium_endpoints_finds_persistent_shared_profile_for_home(tmp_path, monkeypatch):
    """Persistent Chromium launch records under _shared_profiles_root are discovered for matching home_key."""
    import json
    import os

    from browser import launcher, screen as browser_screen
    from hermes_constants import hermes_home_key

    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    udd_a = tmp_path / "udd_a"
    udd_b = tmp_path / "udd_b"
    udd_a.mkdir()
    udd_b.mkdir()
    (udd_a / "DevToolsActivePort").write_text("12346\n/devtools/browser/aaa\n", encoding="utf-8")
    (udd_b / "DevToolsActivePort").write_text("12347\n/devtools/browser/bbb\n", encoding="utf-8")

    shared_root = tmp_path / "shared_profiles"
    state_a = shared_root / "prof_a"
    state_b = shared_root / "prof_b"
    state_a.mkdir(parents=True)
    state_b.mkdir(parents=True)
    for d in (shared_root, state_a, state_b):
        os.chmod(d, 0o700)
    (state_a / "rec.json").write_text(
        json.dumps({"home_key": hermes_home_key(alpha), "pid": os.getpid(), "owner_pid": os.getpid(), "user_data_dir": str(udd_a)}),
        encoding="utf-8",
    )
    (state_b / "rec.json").write_text(
        json.dumps({"home_key": hermes_home_key(beta), "pid": os.getpid(), "owner_pid": os.getpid(), "user_data_dir": str(udd_b)}),
        encoding="utf-8",
    )
    monkeypatch.setattr(launcher, "_shared_profiles_root", lambda: shared_root)
    assert browser_screen._disk_chromium_endpoints(str(alpha)) == ["ws://127.0.0.1:12346/devtools/browser/aaa"]


def test_stale_lease_read_does_not_end_newer_epoch(tmp_path):
    """A delayed read of an older epoch must not rewind observed state or fire epoch-end for a newer lease."""
    from browser import screen_lease
    from hermes_constants import hermes_home_key

    key = hermes_home_key(tmp_path)
    ended: list[int] = []
    unsub = screen_lease.on_epoch_end(lambda k, ep: ended.append(ep) if k == key else None)
    try:
        screen_lease.acquire("v1", profile_key=str(tmp_path), target_id="T1")
        screen_lease.release("v1", profile_key=str(tmp_path))
        cur = screen_lease.acquire("v2", profile_key=str(tmp_path), target_id="T1")
        assert cur.epoch == 3
        ended.clear()
        stale = screen_lease.BrowserLease(holder=screen_lease.AGENT, epoch=2, last_holder_viewer_id="v1")
        changed, ended_ep = screen_lease._record_observed(key, stale)
        assert changed is False
        assert ended_ep is None
        assert ended == []
    finally:
        unsub()
        screen_lease.release("v2", profile_key=str(tmp_path))


def test_input_opening_js_dialog_returns_early_and_dialog_action_dismisses(monkeypatch):
    """When Input.dispatchMouseEvent opens a native JS dialog and Chromium withholds the reply,
    _send_locked returns immediately without closing the socket, skips mouseReleased, and
    browser.action('dialog') dismisses it via Page.handleJavaScriptDialog."""
    import json

    from browser import screen_input

    sent_calls: list[tuple[str, dict]] = []

    class _DialogWS:
        def __init__(self):
            self.state = type("S", (), {"name": "OPEN"})()
            self._queue: list[str] = []
            self.closed = False

        def send(self, raw: str) -> None:
            msg = json.loads(raw)
            method = msg["method"]
            params = msg.get("params") or {}
            sent_calls.append((method, params))
            if method == "Input.dispatchMouseEvent" and params.get("type") == "mousePressed":
                # Emit dialog opening and withhold the command reply (Chromium behavior).
                self._queue.append(json.dumps({
                    "method": "Page.javascriptDialogOpening",
                    "sessionId": "S-1",
                    "params": {"message": "Delete?"},
                }))
                return
            self._queue.append(json.dumps({"id": msg["id"], "result": {}}))

        def recv(self, timeout=None):
            if self._queue:
                return self._queue.pop(0)
            raise TimeoutError()

        def close(self):
            self.closed = True

    ws = _DialogWS()
    sess = screen_input._TargetCDPSession("ws://127.0.0.1:9222/browser", "T-dlg")
    sess._ws = ws
    sess._session_id = "S-1"
    monkeypatch.setattr(screen_input, "_get_session", lambda _url, _tid: sess)

    res = screen_input.dispatch_input(
        "ws://127.0.0.1:9222/browser",
        "T-dlg",
        [{"kind": "click", "x": 10, "y": 10}, {"kind": "text", "text": "after"}],
    )
    assert res["blocked_by_dialog"] is True
    assert ws.closed is False
    assert sess._ws is ws
    assert [p.get("type") for m, p in sent_calls if m == "Input.dispatchMouseEvent"] == ["mouseMoved", "mousePressed"]
    assert all(m != "Input.insertText" for m, _ in sent_calls)

    ans = screen_input.run_action(
        "ws://127.0.0.1:9222/browser",
        "T-dlg",
        "dialog",
        {"accept": False, "prompt_text": "no"},
        home_key="h",
    )
    assert ans == {"ok": True}
    assert sess.dialog_open is False
    assert ("Page.handleJavaScriptDialog", {"accept": False, "promptText": "no"}) in sent_calls


def test_mouse_hover_sends_buttons_zero_and_drag_tracks_held_button(monkeypatch):
    """Plain hover (missing button or button='none') sends buttons=0, while down -> move -> up
    tracks the held button across separate dispatch_input batches."""
    import json

    from browser import screen_input

    mouse_events: list[dict] = []

    class _MouseWS:
        def __init__(self):
            self.state = type("S", (), {"name": "OPEN"})()
            self._queue: list[str] = []

        def send(self, raw: str) -> None:
            msg = json.loads(raw)
            if msg["method"] == "Input.dispatchMouseEvent":
                mouse_events.append(msg.get("params") or {})
            self._queue.append(json.dumps({"id": msg["id"], "result": {}}))

        def recv(self, timeout=None):
            if self._queue:
                return self._queue.pop(0)
            raise TimeoutError()

        def close(self):
            pass

    sess = screen_input._TargetCDPSession("ws://127.0.0.1:9222/browser", "T-hover")
    sess._ws = _MouseWS()
    sess._session_id = "S-1"
    monkeypatch.setattr(screen_input, "_get_session", lambda _url, _tid: sess)

    screen_input.dispatch_input(
        "ws://127.0.0.1:9222/browser",
        "T-hover",
        [
            {"kind": "mouse", "action": "move", "x": 10, "y": 20},
            {"kind": "mouse", "action": "move", "button": "none", "x": 30, "y": 40},
        ],
    )
    assert mouse_events[0]["buttons"] == 0
    assert mouse_events[1]["buttons"] == 0

    mouse_events.clear()
    screen_input.dispatch_input(
        "ws://127.0.0.1:9222/browser",
        "T-hover",
        [{"kind": "mouse", "action": "down", "button": "left", "x": 5, "y": 5}],
    )
    screen_input.dispatch_input(
        "ws://127.0.0.1:9222/browser",
        "T-hover",
        [
            {"kind": "mouse", "action": "move", "x": 50, "y": 60},
            {"kind": "mouse", "action": "up", "x": 50, "y": 60},
        ],
    )
    drag_move = next(e for e in mouse_events if e["type"] == "mouseMoved" and e["x"] == 50.0)
    assert drag_move["buttons"] == 1
    assert drag_move["button"] == "left"
    assert sess.held_button is None
