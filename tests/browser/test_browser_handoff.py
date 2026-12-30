"""Comprehensive tests for browser human handoff (lease, CDP takeover, blind secret fill, HTTP routes, Telegram card)."""
from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from agent.redact_vault_values import clear_vault_redaction_values, redact_registered_vault_values
from browser.handoff import (
    HANDOFF_REGISTRY,
    HandoffRegistry,
    inject_blind_secrets_into_supervisor,
)
from hermes_cli.web_routers.browser_handoff import router as handoff_router
from plugins.platforms.telegram.telegram_browser_handoff import (
    HANDOFF_DONE_PREFIX,
    TelegramBrowserHandoffMixin,
)
from tools.browser_handoff_tool import (
    browser_handoff,
    set_handoff_prompt_callback,
)


class _FakeSupervisor:
    def __init__(self, url: str = "https://github.com/org/repo/settings/hooks", title: str = "Webhooks"):
        self.url = url
        self.title = title
        self.mouse_events: list[dict] = []
        self.key_events: list[dict] = []
        self.text_events: list[str] = []
        self.nav_events: list[str] = []
        self.nav_seen = threading.Event()
        self.eval_calls: list[str] = []
        self.filled_response = ["identifier", "password"]

    def get_page_state(self, *, timeout: float = 5.0):
        return {"ok": True, "url": self.url, "title": self.title, "width": 1280, "height": 720, "dpr": 1.0}

    def capture_handoff_frame(self, *, quality: int = 68, timeout: float = 6.0):
        tiny_jpg = b"\xff\xd8\xff\xd9"
        return {
            "ok": True,
            "jpeg_b64": base64.b64encode(tiny_jpg).decode("ascii"),
            "jpeg_bytes": tiny_jpg,
            "url": self.url,
            "title": self.title,
            "width": 1280,
            "height": 720,
        }

    def dispatch_handoff_mouse(self, event_type, x, y, **kw):
        self.mouse_events.append({"event_type": event_type, "x": x, "y": y, **kw})
        return {"ok": True}

    def dispatch_handoff_key(self, event_type, **kw):
        self.key_events.append({"event_type": event_type, **kw})
        return {"ok": True}

    def dispatch_handoff_text(self, text, **kw):
        self.text_events.append(text)
        return {"ok": True}

    def dispatch_handoff_nav(self, action, **kw):
        self.nav_events.append(action)
        self.nav_seen.set()
        return {"ok": True}

    def evaluate_runtime(self, js, return_by_value=True, timeout=6.0):
        self.eval_calls.append(js)
        return {"ok": True, "result": {"filled": list(self.filled_response)}}


@pytest.fixture(autouse=True)
def _clean_registry():
    HANDOFF_REGISTRY.clear_all()
    clear_vault_redaction_values()
    set_handoff_prompt_callback(None)
    yield
    HANDOFF_REGISTRY.clear_all()
    clear_vault_redaction_values()
    set_handoff_prompt_callback(None)


def test_registry_hashes_token_enforces_single_holder_and_revokes_on_complete():
    reg = HandoffRegistry()
    s1, tok1 = reg.create(task_id="task-1", reason="Confirm GitHub 2FA", site="github.com")
    assert tok1 not in repr(s1)
    assert tok1 not in json.dumps(s1.public_summary())
    assert reg.verify_token(tok1) is s1
    assert reg.verify_token(tok1 + "x") is None
    assert reg.active_for_task("task-1") is s1

    # Creating a second handoff for the same task supersedes the first cleanly.
    s2, tok2 = reg.create(task_id="task-1", reason="Finish checkout", site="shop.example")
    assert s1.status == "cancelled"
    assert reg.verify_token(tok1, require_active=True) is None
    assert reg.active_for_task("task-1") is s2

    # Completing releases the task lock and revokes active token access.
    assert s2.complete(completed_by="human") is True
    assert s2.complete(completed_by="human") is False
    assert reg.active_for_task("task-1") is None
    assert reg.verify_token(tok2, require_active=True) is None
    assert reg.verify_token(tok2, require_active=False) is s2


def test_browser_exec_fails_closed_while_human_handoff_active():
    from tools.browser_use_cli import browser_exec

    sess, _tok = HANDOFF_REGISTRY.create(task_id="task-lock", reason="Sign in", site="github.com")
    res = json.loads(browser_exec("print(1)", task_id="task-lock"))
    assert "error" in res
    assert "browser_handoff" in res["error"]

    sess.complete()
    assert HANDOFF_REGISTRY.active_for_task("task-lock") is None


def test_blind_secret_injection_registers_exact_redaction_and_never_echoes_secret():
    sup = _FakeSupervisor()
    secret_pw = "Tr0ub4dor&3_SuperSecretPass!"
    secret_cvc = "8472"
    res = inject_blind_secrets_into_supervisor(
        sup,
        identifier="andrew@example.com",
        password=secret_pw,
        card_cvc=secret_cvc,
        save_to_vault=False,
    )
    assert res["ok"] is True
    assert res["filled_fields"] == ["identifier", "password"]
    assert secret_pw not in json.dumps(res)
    assert secret_cvc not in json.dumps(res)

    # Downstream model-facing browser reads must redact exact secret values.
    redacted = redact_registered_vault_values(f"page echoed {secret_pw} and cvc {secret_cvc}")
    assert secret_pw not in redacted
    assert secret_cvc not in redacted


def test_fastapi_handoff_routes_live_input_blind_secret_and_done_revocation(monkeypatch):
    app = FastAPI()
    app.include_router(handoff_router)
    client = TestClient(app)

    sup = _FakeSupervisor()
    sess, raw_tok = HANDOFF_REGISTRY.create(
        task_id="task-http",
        reason="Confirm GitHub access via authenticator or email code",
        site="github.com",
    )
    monkeypatch.setattr("hermes_cli.web_routers.browser_handoff._get_supervisor_for", lambda _s: sup)

    # Unknown token -> 403 fail closed.
    assert client.get("/api/browser-handoff/not-a-valid-token-at-all").status_code == 403

    # Valid token -> self-contained takeover + blind secret page with no-store headers.
    page = client.get(f"/api/browser-handoff/{raw_tok}")
    assert page.status_code == 200
    assert "no-store" in page.headers.get("cache-control", "")
    assert "I'm done" in page.text
    assert "Secret fill (blind)" in page.text

    # Frame, mouse, phone-keyboard text, and blind secret injection work while active.
    fr = client.get(f"/api/browser-handoff/{raw_tok}/frame")
    assert fr.status_code == 200
    assert fr.json()["url"] == sup.url

    inp_m = client.post(
        f"/api/browser-handoff/{raw_tok}/input",
        json={"type": "mouse", "event_type": "mousePressed", "x": 120, "y": 240, "button": "left"},
    )
    assert inp_m.status_code == 200
    assert len(sup.mouse_events) == 1

    inp_t = client.post(f"/api/browser-handoff/{raw_tok}/input", json={"type": "text", "text": "hello"})
    assert inp_t.status_code == 200
    assert sup.text_events == ["hello"]

    sec = client.post(
        f"/api/browser-handoff/{raw_tok}/secret",
        json={"identifier": "user@example.com", "password": "MySecretPassword99!"},
    )
    assert sec.status_code == 200
    assert sec.json()["ok"] is True
    assert "MySecretPassword99!" not in sec.text
    assert "password" in sess.fields_filled

    # "I'm done" settles the handoff; subsequent write/secret calls fail closed with 410,
    # while GET returns the read-only "Computer · Done" view.
    done = client.post(f"/api/browser-handoff/{raw_tok}/done")
    assert done.status_code == 200
    assert sess.status == "completed"
    assert client.post(f"/api/browser-handoff/{raw_tok}/input", json={"type": "text", "text": "late"}).status_code == 410
    assert client.post(f"/api/browser-handoff/{raw_tok}/secret", json={"code": "123456"}).status_code == 410
    done_page = client.get(f"/api/browser-handoff/{raw_tok}")
    assert done_page.status_code == 200
    assert "Done (read-only)" in done_page.text


def test_browser_handoff_tool_pauses_and_resumes_with_updated_page_without_leaking_token(monkeypatch):
    sup = _FakeSupervisor(url="https://github.com/login", title="Sign in")
    monkeypatch.setattr("tools.browser_handoff_tool._ensure_browser_supervisor", lambda _tid: sup)
    captured_urls: list[str] = []

    def _fake_surface_callback(sess, raw_token, takeover_url, is_https):
        captured_urls.append(takeover_url)
        # Simulate user logging in, blindly filling password, and clicking "I'm done".
        sess.record_blind_fill(["identifier", "password"], saved_to_vault=True)
        sup.url = "https://github.com/org/repo/settings/hooks"
        sup.title = "Webhooks · org/repo"
        sess.complete(completed_by="telegram_mini_app")
        return sess.status

    set_handoff_prompt_callback(_fake_surface_callback)
    raw_out = browser_handoff(reason="Confirm GitHub access", site="github.com", task_id="task-tool")
    out = json.loads(raw_out)

    assert out["success"] is True
    assert out["status"] == "completed"
    assert out["url"] == "https://github.com/org/repo/settings/hooks"
    assert out["title"] == "Webhooks · org/repo"
    assert out["fields_filled"] == ["identifier", "password"]
    assert out["saved_to_vault"] is True
    # Capability token must NEVER leak into the model-facing tool output.
    tok = captured_urls[0].rsplit("/", 1)[-1]
    assert tok not in raw_out
    assert HANDOFF_REGISTRY.active_for_task("task-tool") is None


def test_telegram_3_state_handoff_card_uses_mini_app_button_and_enforces_author_only_done():
    class _FakeTelegramAdapter(TelegramBrowserHandoffMixin):
        def __init__(self):
            self.name = "Telegram"
            self._bot = SimpleNamespace(edit_message_text=AsyncMock())
            self.sent: list[tuple] = []

        def _metadata_thread_id(self, _metadata):
            return None

        async def _send_prompt(self, _kind, chat_id, _metadata, build, **_kw):
            text, markup, remember = build()
            self.sent.append((chat_id, text, markup))
            remember(SimpleNamespace(message_id=777, chat_id=int(chat_id)))
            return SimpleNamespace(success=True, message_id="777")

    async def _run():
        adapter = _FakeTelegramAdapter()
        sess, _tok = HANDOFF_REGISTRY.create(
            task_id="task-tg",
            target_id="TG_TAB_1",
            reason="Confirm GitHub access via authenticator",
            site="github.com",
            owner_user_id="42",
        )
        res = await adapter.send_browser_handoff_prompt(
            "42",
            handoff_session=sess,
            takeover_url="https://hermes.example.ts.net/api/browser-handoff/tok123",
            is_https=True,
            user_id="42",
            timeout_s=300,
        )
        assert res.success is True
        _, sent_text, sent_markup = adapter.sent[0]
        assert "Computer — Action needed" in sent_text
        assert "new-device alert" in sent_text
        buttons = sent_markup.inline_keyboard[0]
        assert buttons[0].text == "Take over"
        assert buttons[0].web_app is not None
        assert buttons[0].web_app.url == "https://hermes.example.ts.net/api/browser-handoff/tok123"
        assert buttons[1].text == "I'm done"
        assert buttons[1].callback_data == f"{HANDOFF_DONE_PREFIX}{sess.handoff_id}"

        # Group/channel chats must fail closed so other members cannot tap Take over.
        grp_res = await adapter.send_browser_handoff_prompt(
            "-100999",
            handoff_session=sess,
            takeover_url="https://hermes.example.ts.net/api/browser-handoff/tok123",
            is_https=True,
            user_id="42",
            timeout_s=300,
        )
        assert grp_res.success is False

        # HTTP-only fallback must NEVER paste the raw capability token into Telegram history.
        sess_http, _ = HANDOFF_REGISTRY.create(
            task_id="task-tg-http",
            target_id="TG_TAB_2",
            reason="Sign in",
            site="github.com",
        )
        http_res = await adapter.send_browser_handoff_prompt(
            "42",
            handoff_session=sess_http,
            takeover_url="http://127.0.0.1:9120/api/browser-handoff/SECRET_RAW_TOK",
            is_https=False,
            user_id="42",
            timeout_s=300,
        )
        assert http_res.success is True
        assert "SECRET_RAW_TOK" not in adapter.sent[-1][1]

        # Another user tapping "I'm done" is refused.
        other_query = SimpleNamespace(
            data=f"{HANDOFF_DONE_PREFIX}{sess.handoff_id}",
            from_user=SimpleNamespace(id=999),
            answer=AsyncMock(),
        )
        assert await adapter.handle_browser_handoff_callback(other_query) is True
        assert sess.is_active() is True
        other_query.answer.assert_awaited()

        # The turn's author tapping "I'm done" settles the handoff and edits the card to "Computer · Done".
        owner_query = SimpleNamespace(
            data=f"{HANDOFF_DONE_PREFIX}{sess.handoff_id}",
            from_user=SimpleNamespace(id=42),
            answer=AsyncMock(),
        )
        assert await adapter.handle_browser_handoff_callback(owner_query) is True
        assert sess.status == "completed"
        for _ in range(5):
            if adapter._bot.edit_message_text.await_count:
                break
            await asyncio.sleep(0)
        adapter._bot.edit_message_text.assert_awaited_once()
        edit_kwargs = adapter._bot.edit_message_text.await_args.kwargs
        assert "Computer · Done" in edit_kwargs["text"]
        assert edit_kwargs["reply_markup"].inline_keyboard[0][0].text == "Open computer"

    asyncio.run(_run())


def test_websocket_handoff_streams_frames_and_forwards_inputs(monkeypatch):
    app = FastAPI()
    app.include_router(handoff_router)
    client = TestClient(app)

    sup = _FakeSupervisor(url="https://github.com/org/repo/settings/hooks", title="Webhooks")
    sess, raw_tok = HANDOFF_REGISTRY.create(task_id="task-ws", reason="Confirm access", site="github.com")
    monkeypatch.setattr("hermes_cli.web_routers.browser_handoff._get_supervisor_for", lambda _s: sup)

    with client.websocket_connect(f"/api/browser-handoff/{raw_tok}/ws") as ws:
        frame = ws.receive_json()
        assert frame["type"] == "frame"
        assert frame["url"] == sup.url
        ws.send_json({"type": "text", "text": "654321"})
        ws.send_json({"type": "nav", "action": "reload"})
        assert sup.nav_seen.wait(timeout=3.0)
        sess.complete(completed_by="test")
        # Drain until ended notice or clean socket close.
        try:
            for _ in range(5):
                msg = ws.receive_json()
                if msg.get("type") == "ended":
                    assert msg["status"] == "completed"
                    break
        except WebSocketDisconnect:
            pass

    assert "654321" in sup.text_events
    assert "reload" in sup.nav_events


def test_handoff_supervision_mixin_rejects_invalid_events():
    from browser.supervisor_handoff import HandoffSupervisionMixin

    class _Dummy(HandoffSupervisionMixin):
        _loop = None

        def current_page_session(self):
            return None

    d = _Dummy()
    assert d.dispatch_handoff_mouse("bogus", 0, 0)["error"] == "invalid_mouse_event"
    assert d.dispatch_handoff_mouse("mousePressed", float("nan"), 0)["error"] == "invalid_mouse_coords"
    assert d.dispatch_handoff_key("bogus")["error"] == "invalid_key_event"
    assert d.dispatch_handoff_nav("rm -rf")["error"] == "invalid_nav_action"
    assert d.dispatch_handoff_text("")["error"] == "empty_text"
    assert d.get_page_state()["error"] == "no_active_page"


def test_sibling_browser_tools_fail_closed_during_active_handoff():
    from tools.browser_cdp_tool import browser_cdp
    from tools.browser_dialog_tool import browser_dialog
    from tools.browser_vault_tool import _handle_vault

    sess, _tok = HANDOFF_REGISTRY.create(task_id="task-sib", reason="Sign in", site="github.com")
    cdp_res = json.loads(browser_cdp("Runtime.evaluate", {"expression": "1"}, task_id="task-sib"))
    dlg_res = json.loads(browser_dialog("accept", task_id="task-sib"))
    vlt_res = json.loads(_handle_vault({"action": "fill", "handle": "h1"}, task_id="task-sib"))
    assert "browser_handoff" in cdp_res["error"]
    assert "browser_handoff" in dlg_res["error"]
    assert "browser_handoff" in vlt_res["error"]
    sess.complete()


def test_save_to_vault_succeeds_under_profile_scope(tmp_path):
    from agent.vault_store import VaultStore
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    profile_dir = tmp_path / "profile-a"
    profile_dir.mkdir()
    sup = _FakeSupervisor(url="https://github.com/login", title="Sign in")

    res = inject_blind_secrets_into_supervisor(
        sup,
        identifier="andrew@example.com",
        password="VaultSavedPassword!42",
        save_to_vault=True,
        profile_home=str(profile_dir),
    )
    assert res["ok"] is True
    assert res["saved_to_vault"] is True
    assert res["save_error"] == ""

    tok = set_hermes_home_override(profile_dir)
    try:
        items = VaultStore().list_items()
        assert len(items) == 1
        assert items[0].origin == "https://github.com"
        assert items[0].identifier == "andrew@example.com"
        assert items[0].identifier_type == "email"
    finally:
        reset_hermes_home_override(tok)


def test_completed_handoff_serves_frozen_snapshot_with_ttl_and_csp_and_rejects_bad_input(monkeypatch):
    app = FastAPI()
    app.include_router(handoff_router)
    client = TestClient(app)

    sup = _FakeSupervisor(url="https://github.com/org/repo/settings/hooks", title="Webhooks")
    sess, raw_tok = HANDOFF_REGISTRY.create(task_id="task-freeze", reason="Confirm 2FA", site="github.com")
    monkeypatch.setattr("hermes_cli.web_routers.browser_handoff._get_supervisor_for", lambda _s: sup)

    # Active page carries strict CSP + frame-ancestors headers.
    active_page = client.get(f"/api/browser-handoff/{raw_tok}")
    assert active_page.status_code == 200
    assert "frame-ancestors" in active_page.headers.get("content-security-policy", "")

    # Non-numeric /input returns clean 400 (never unhandled 500).
    bad = client.post(
        f"/api/browser-handoff/{raw_tok}/input",
        json={"type": "mouse", "event_type": "mousePressed", "x": "not-a-number", "y": 10},
    )
    assert bad.status_code == 400
    assert bad.json()["error"] == "invalid_numeric_field"

    # Complete captures ONE frozen snapshot; subsequent live navigation must NOT appear on reopen.
    assert client.post(f"/api/browser-handoff/{raw_tok}/done").status_code == 200
    sup.url = "https://private-admin.internal/secrets"
    done_page = client.get(f"/api/browser-handoff/{raw_tok}")
    assert done_page.status_code == 200
    assert "github.com/org/repo/settings/hooks" in done_page.text
    assert "private-admin.internal" not in done_page.text

    # Once completed-view TTL expires, GET returns 410 Gone.
    sess.completed_view_expires_at = time.monotonic() - 1.0
    assert client.get(f"/api/browser-handoff/{raw_tok}").status_code == 410


def test_local_viewer_handoff_scope_fails_fast_when_no_viewer_accepts(monkeypatch):
    from gateway.session_browser_handoff import _local_viewer_handoff_scope
    from tools.browser_handoff_tool import HandoffPromptUnavailable, get_handoff_prompt_callback

    monkeypatch.setattr("gateway.session_server_requests.ask_viewer_result", lambda *a, **kw: None)
    fake_live = SimpleNamespace(event_stream=object())
    fake_auth = SimpleNamespace(sessions={"sid-1": fake_live})
    fake_turn = SimpleNamespace(
        _approval_owner=(fake_auth, "sid-1", 1),
        _ctx=SimpleNamespace(session_key="sk-1"),
    )
    fake_agent = SimpleNamespace(_interrupt_requested=False)

    sess, raw_tok = HANDOFF_REGISTRY.create(task_id="task-noviewer", reason="Login", site="github.com")
    with _local_viewer_handoff_scope(fake_turn, fake_agent):
        cb = get_handoff_prompt_callback()
        assert cb is not None
        with pytest.raises(HandoffPromptUnavailable):
            cb(sess, raw_tok, "http://127.0.0.1:9120/api/browser-handoff/x", False)
    assert sess.status == "cancelled"


class _FakeScreenLeaseModule:
    """In-memory test double matching #173122 ``browser.screen_lease`` public contract."""

    def __init__(self) -> None:
        self.holder = "agent"
        self.viewer_id = None
        self.target_id = None
        self.epoch = 0
        self.touches = 0

    def get(self, profile_key=None, *, now=None):
        return SimpleNamespace(
            holder=self.holder,
            viewer_id=self.viewer_id,
            target_id=self.target_id,
            epoch=self.epoch,
        )

    def acquire(self, viewer_id, *, profile_key=None, target_id=None, reason="", idle_timeout_s=300.0):
        self.epoch += 1
        self.holder = "human"
        self.viewer_id = viewer_id
        self.target_id = target_id
        return self.get()

    def touch(self, viewer_id, *, profile_key=None, epoch=None):
        if self.holder == "human" and self.viewer_id == viewer_id and (epoch is None or epoch == self.epoch):
            self.touches += 1
        return self.get()

    def release(self, viewer_id=None, *, profile_key=None, unless_human=False, epoch=None):
        if epoch is not None and epoch != self.epoch:
            return self.get()
        if viewer_id is not None and self.viewer_id != viewer_id:
            return self.get()
        self.epoch += 1
        self.holder = "agent"
        self.viewer_id = None
        self.target_id = None
        return self.get()

    def assert_agent_may_act(self, profile_key=None):
        if self.holder == "human":
            raise RuntimeError("HumanHasControl")
        return self.get()


def test_screen_lease_composition_both_orders_stale_done_and_unrelated_browser(monkeypatch):
    import sys
    from browser.handoff import (
        HandoffConflictError,
        active_handoff_refusal,
        is_secret_entry_streaming_blocked,
    )

    fake_sl = _FakeScreenLeaseModule()
    monkeypatch.setitem(sys.modules, "browser.screen_lease", fake_sl)

    # Order 1: browser_handoff acquires first -> screen_lease.assert_agent_may_act() blocks agent,
    # non-holder streaming is blocked during secret entry, and unrelated browser remains usable.
    s1, _tok1 = HANDOFF_REGISTRY.create(task_id="task-a", target_id="target-T1", reason="Login", site="github.com")
    assert s1.generation >= 1
    assert s1.screen_lease_epoch == 1
    with pytest.raises(RuntimeError, match="HumanHasControl"):
        fake_sl.assert_agent_may_act()
    assert active_handoff_refusal("task-a", target_id="target-T1") is not None
    assert active_handoff_refusal("task-unrelated", target_id="target-T2") is None
    assert is_secret_entry_streaming_blocked("other-screen-viewer", target_id="target-T1") is True
    assert is_secret_entry_streaming_blocked(s1.handoff_id, target_id="target-T1") is False

    # Touch refreshes bridged screen_lease; superseding on task-a bumps generation & epoch.
    s1.touch()
    assert fake_sl.touches == 1
    s2, _tok2 = HANDOFF_REGISTRY.create(task_id="task-a", target_id="target-T1", reason="2FA", site="github.com")
    assert s2.generation > s1.generation
    assert s1.status == "cancelled"

    # Stale Done on superseded s1 is a no-op and MUST NOT release s2 or its screen_lease!
    assert s1.complete(completed_by="stale_click") is False
    assert s2.is_active() is True
    assert fake_sl.holder == "human"
    assert fake_sl.viewer_id == s2.handoff_id

    # Settling s2 releases BOTH registries cleanly.
    assert s2.complete(completed_by="webapp") is True
    assert fake_sl.holder == "agent"
    assert fake_sl.assert_agent_may_act().holder == "agent"
    assert active_handoff_refusal("task-a", target_id="target-T1") is None

    # Order 2: Browser Screen (#173122) acquires first on target-T1 -> browser_handoff refuses dual
    # control on target-T1 while an unrelated browser (target-T2) remains usable.
    fake_sl.acquire("desktop-viewer-99", target_id="target-T1", reason="manual takeover")
    assert active_handoff_refusal("task-a", target_id="target-T1") is not None
    assert active_handoff_refusal("task-b", target_id="target-T2") is None
    with pytest.raises(HandoffConflictError):
        HANDOFF_REGISTRY.create(task_id="task-a", target_id="target-T1", reason="Login", site="github.com")

    # Once Browser Screen releases target-T1, browser_handoff can cleanly acquire it.
    fake_sl.release("desktop-viewer-99")
    s3, _tok3 = HANDOFF_REGISTRY.create(task_id="task-a", target_id="target-T1", reason="Login", site="github.com")
    assert s3.is_active() is True
    assert fake_sl.viewer_id == s3.handoff_id
    s3.complete()
    assert fake_sl.holder == "agent"


def test_expired_peer_no_deadlock_unrelated_target_preserves_screen_lease_and_concurrent_create(monkeypatch):
    import sys
    from browser.handoff import HandoffConflictError

    fake_sl = _FakeScreenLeaseModule()
    monkeypatch.setitem(sys.modules, "browser.screen_lease", fake_sl)

    # 1. Expired peer on same target must NOT self-deadlock on create().
    expired_s, _ = HANDOFF_REGISTRY.create(task_id="task-exp-1", target_id="target-EX", reason="Old", site="github.com")
    expired_s.expires_at = time.monotonic() - 1.0
    fresh_s, _ = HANDOFF_REGISTRY.create(task_id="task-exp-2", target_id="target-EX", reason="New", site="github.com")
    assert expired_s.status == "expired"
    assert fresh_s.is_active() is True
    fresh_s.complete()
    assert fake_sl.holder == "agent"

    # 2. Unrelated target-T2 handoff must NOT overwrite or release another human's screen_lease on target-T1.
    fake_sl.acquire("desktop-viewer-T1", target_id="target-T1", reason="manual T1")
    ep_before = fake_sl.epoch
    t2_sess, _ = HANDOFF_REGISTRY.create(task_id="task-t2", target_id="target-T2", reason="Login T2", site="stripe.com")
    assert t2_sess.owns_screen_lease is False
    assert fake_sl.holder == "human"
    assert fake_sl.viewer_id == "desktop-viewer-T1"
    assert fake_sl.target_id == "target-T1"
    assert fake_sl.epoch == ep_before
    t2_sess.touch()
    t2_sess.complete()
    assert fake_sl.holder == "human"
    assert fake_sl.viewer_id == "desktop-viewer-T1"
    assert fake_sl.epoch == ep_before
    fake_sl.release("desktop-viewer-T1")

    # 3. Concurrent cross-task same-target create() allows strictly one winner; concurrent same-task
    # create() never leaves screen_lease released while a handoff stays active.
    winners, conflicts = [], []
    barrier = threading.Barrier(2)

    def _worker(task_name: str):
        barrier.wait()
        try:
            s, _ = HANDOFF_REGISTRY.create(task_id=task_name, target_id="target-RACE", reason="Race", site="github.com")
            winners.append(s)
        except HandoffConflictError:
            conflicts.append(task_name)

    t1 = threading.Thread(target=_worker, args=("race-a",))
    t2 = threading.Thread(target=_worker, args=("race-b",))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert len(winners) == 1
    assert len(conflicts) == 1
    assert fake_sl.holder == "human"
    assert fake_sl.viewer_id == winners[0].handoff_id
    winners[0].complete()
    assert fake_sl.holder == "agent"

    # Same-task concurrent supersede must keep HANDOFF_REGISTRY and screen_lease in exact sync.
    same_sessions = []
    barrier2 = threading.Barrier(2)

    def _same_worker(reason_str: str):
        barrier2.wait()
        s, _ = HANDOFF_REGISTRY.create(task_id="same-task", target_id="target-SAME", reason=reason_str, site="github.com")
        same_sessions.append(s)

    t3 = threading.Thread(target=_same_worker, args=("r1",))
    t4 = threading.Thread(target=_same_worker, args=("r2",))
    t3.start(); t4.start(); t3.join(); t4.join()
    active = HANDOFF_REGISTRY.active_for_task("same-task")
    assert active is not None
    assert fake_sl.holder == "human"
    assert fake_sl.viewer_id == active.handoff_id
    active.complete()
    assert fake_sl.holder == "agent"


def test_audit_regressions_tab_binding_origin_security_telegram_channel_and_snapshot(monkeypatch, tmp_path):
    """Regression suite covering all 7 audit findings from @s8ncc on PR #180056."""
    from agent.redact_vault_values import clear_vault_redaction_values, redact_registered_vault_values
    from browser.handoff import (
        HandoffConflictError,
        active_handoff_refusal,
        complete_handoff_with_snapshot,
        inject_blind_secrets_into_supervisor,
    )
    from browser.session_lifecycle import _human_holds_browser_handoff
    from browser.supervisor import CDPSupervisor
    from gateway import run_api
    from gateway.session_prompt_hooks import _redacted
    from plugins.platforms.telegram.telegram_browser_handoff import TelegramBrowserHandoffMixin
    from tools.browser_handoff_tool import resolve_handoff_base_url

    # 1. Supervisor prefers _driven_target_id (Tab 1) over initial _page_target_id (Tab 0).
    sup_obj = CDPSupervisor(task_id="t-driven", cdp_url="ws://127.0.0.1:1/devtools/browser/x")
    sup_obj._active = True
    sup_obj._page_target_id = "TAB_0_BLANK"
    sup_obj._driven_target_id = "TAB_1_GITHUB"
    assert sup_obj.current_page_target_id() == "TAB_1_GITHUB"

    # 2. resolve_handoff_base_url uses live gateway origin, root home for secondary profiles, and brackets IPv6.
    monkeypatch.setattr(run_api, "_ACTIVE_API_ORIGIN", "http://127.0.0.1:54321")
    monkeypatch.setattr(run_api, "_ACTIVE_PUBLIC_URL", None)
    assert resolve_handoff_base_url() == ("http://127.0.0.1:54321", False)
    monkeypatch.setattr(run_api, "_ACTIVE_API_ORIGIN", None)
    root_home = tmp_path / ".hermes"
    sec_home = root_home / "profiles" / "secondary"
    sec_home.mkdir(parents=True)
    (root_home / "config.yaml").write_text("webapp:\n  host: '::1'\n  port: 9125\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(sec_home))
    base_ipv6, is_https = resolve_handoff_base_url()
    assert base_ipv6 == "http://[::1]:9125"
    assert is_https is False

    # 3. on_session_prompt _redacted scrubs takeover_url and /api/browser-handoff/<token>.
    scrubbed = _redacted({
        "takeover_url": "https://example.com/api/browser-handoff/SECRET_CAPABILITY_TOKEN_123456",
        "note": "open https://example.com/api/browser-handoff/SECRET_CAPABILITY_TOKEN_123456 now",
    })
    assert "SECRET_CAPABILITY_TOKEN_123456" not in json.dumps(scrubbed)
    assert scrubbed["takeover_url"] == "[REDACTED]"

    # 4. Cross-profile isolation + unscoped peer conflict + browser_cdp target_id lock.
    prof_a = str(tmp_path / "prof_a")
    prof_b = str(tmp_path / "prof_b")
    sa, _ = HANDOFF_REGISTRY.create(task_id="default", target_id="", profile_home=prof_a, reason="A", site="a.com")
    # Another profile using same task_id="default" does NOT cancel prof_a's active handoff.
    sb, _ = HANDOFF_REGISTRY.create(task_id="default", target_id="T_B", profile_home=prof_b, reason="B", site="b.com")
    assert sa.is_active() is True
    assert sb.is_active() is True
    # Unscoped active peer in prof_a blocks another task in prof_a even with explicit target_id.
    with pytest.raises(HandoffConflictError):
        HANDOFF_REGISTRY.create(task_id="task-2", target_id="T_X", profile_home=prof_a, reason="X", site="x.com")
    # Another task passing target_id="T_B" under prof_b is blocked by active_handoff_refusal.
    monkeypatch.setenv("HERMES_HOME", prof_b)
    assert active_handoff_refusal("other-task", target_id="T_B") is not None
    # Active handoff protects profile from browser inactivity janitor.
    assert _human_holds_browser_handoff() is True
    sa.cancel()
    sb.cancel()
    assert _human_holds_browser_handoff() is False

    # 4b. HTTP POST rejects non-JSON Content-Type (415) & Origin: null (403); WS rejects Origin: null;
    #     live typed keyboard text is registered for exact vault redaction.
    clear_vault_redaction_values()
    sup = _FakeSupervisor()
    monkeypatch.setattr("browser.supervisor.SUPERVISOR_REGISTRY.get", lambda _tid: sup)
    sess, raw_tok = HANDOFF_REGISTRY.create(task_id="t-sec", reason="Login", site="github.com")
    app = FastAPI()
    app.include_router(handoff_router)
    client = TestClient(app)

    assert client.post(
        f"/api/browser-handoff/{raw_tok}/input",
        content=json.dumps({"type": "text", "text": "x"}),
        headers={"content-type": "text/plain"},
    ).status_code == 415
    assert client.post(
        f"/api/browser-handoff/{raw_tok}/input",
        json={"type": "text", "text": "x"},
        headers={"origin": "null"},
    ).status_code == 403

    r_txt = client.post(
        f"/api/browser-handoff/{raw_tok}/input",
        json={"type": "text", "text": "LiveTypedSecret!88"},
    )
    assert r_txt.status_code == 200
    assert "LiveTypedSecret!88" not in redact_registered_vault_values("echo LiveTypedSecret!88")

    # 4c. save_to_vault=True does NOT save when filled == [] (no matching password field).
    class _EmptyFillSup(_FakeSupervisor):
        def evaluate_runtime(self, js, return_by_value=True, timeout=6.0):
            return {"ok": True, "result": {"filled": []}}

    empty_res = inject_blind_secrets_into_supervisor(
        _EmptyFillSup(),
        identifier="u@example.com",
        password="NeverSaveOnZeroFill!99",
        save_to_vault=True,
        profile_home=str(tmp_path / "vault-empty"),
    )
    assert empty_res["ok"] is False
    assert empty_res["saved_to_vault"] is False

    # 6. complete_handoff_with_snapshot populates frozen snapshot even when completed via Desktop/Telegram card.
    assert complete_handoff_with_snapshot(sess, completed_by="desktop_card") is True
    assert sess.completed_snapshot is not None
    assert sess.completed_snapshot.get("jpeg_b64")

    # 5. Telegram rejects channels where chat_id == user_id == "-100..." (negative ID).
    class _DummyTG(TelegramBrowserHandoffMixin):
        name = "Telegram"

        def _metadata_thread_id(self, metadata):
            return None

        async def _send_prompt(self, *a, **kw):
            raise AssertionError("channel send must be blocked before _send_prompt")

    tg = _DummyTG()
    chan_sess, _ = HANDOFF_REGISTRY.create(task_id="t-chan", reason="Login", site="github.com")
    res_chan = asyncio.run(
        tg.send_browser_handoff_prompt(
            "-1001234567890",
            handoff_session=chan_sess,
            takeover_url="https://example.com/api/browser-handoff/tok",
            is_https=True,
            user_id="-1001234567890",
            timeout_s=60,
        )
    )
    assert res_chan.success is False
    chan_sess.cancel()





