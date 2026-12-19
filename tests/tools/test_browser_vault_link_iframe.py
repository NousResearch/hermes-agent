"""Tests for link-temp single-use card confirmation bypass and payment OOPIF iframe fill."""
from __future__ import annotations

import json
import time
from unittest.mock import patch

import pytest


_CARD = {
    "card_number": "4242424242424242",
    "exp_month": "07",
    "exp_year": "2029",
    "cvc": "123",
    "billing_postal_code": "10001",
}


@pytest.fixture()
def store(tmp_path):
    from agent.vault_store import VaultStore

    return VaultStore(tmp_path / "vault")


class _FakeSupervisor:
    def __init__(self, *, parent_sid: str = "page-sid-1", frames: list[dict] | None = None,
                 frame_controls: dict[str, list[dict]] | None = None):
        self._parent_sid = parent_sid
        self._frames = frames or []
        self._frame_controls = frame_controls or {}
        self.evals: list[tuple[str, str]] = []  # (frame_sid, expr)
        self.unstamped: list[str] = []

    def current_page_session(self):
        return self._parent_sid

    def focus_page(self, origins, accept=None):
        origin = origins if isinstance(origins, str) else origins[0]
        return {"ok": True, "url": f"{origin}/checkout", "session_id": self._parent_sid}

    def child_iframe_sessions(self, *, parent_session_id=None):
        if parent_session_id and parent_session_id != self._parent_sid:
            return []
        return list(self._frames)

    def evaluate_runtime(self, expression, *, session_id=None, await_promise=False, **_):
        if "location.href" in expression:
            return {"ok": True, "result": "https://shop.test/checkout?payment", "document": 1}
        if "data-hermes-vault-slot-" in expression and "removeAttribute" in expression:
            return {"ok": True, "result": True, "document": 1}
        if "data-hermes-vault-slot-" in expression and "flatMap" in expression:
            return {"ok": True, "result": json.dumps([]), "document": 1}
        return {"ok": True, "result": None, "document": 1}

    def evaluate_runtime_in_frame(self, expression, *, parent_session_id, frame_session_id, await_promise=False, **_):
        if parent_session_id != self._parent_sid:
            return {"ok": False, "error": "session_changed", "code": "session_changed"}
        self.evals.append((frame_session_id, expression))
        if "reverted" in expression:
            n = len(self._frame_controls.get(frame_session_id, []))
            return {"ok": True, "result": json.dumps({"landed": n, "reverted": 0, "missing": []}), "document": 1}
        if "removeAttribute" in expression:
            self.unstamped.append(frame_session_id)
            return {"ok": True, "result": True, "document": 1}
        if "flatMap" in expression:
            return {"ok": True, "result": json.dumps(self._frame_controls.get(frame_session_id, [])), "document": 1}
        n = len(self._frame_controls.get(frame_session_id, []))
        return {"ok": True, "result": json.dumps({"filled": n}), "document": 1}


def test_fresh_link_temp_card_skips_second_prompt(store):
    from agent import redact
    from tools import browser_vault_tool

    meta = store.add_item(
        kind="payment",
        label=f"link-temp:Link $50.00 Example Shop@{int(time.time())}",
        origin="https://shop.test",
        secret=_CARD,
    )
    controls = [
        {"autocomplete": "cc-number", "index": 0, "type": "text"},
        {"autocomplete": "cc-exp", "index": 1, "type": "text"},
        {"autocomplete": "cc-csc", "index": 2, "type": "text"},
    ]

    def fake_eval(task_id, expression):
        if "location.href" in expression:
            return {"success": True, "result": "https://shop.test/checkout"}
        return {"success": True, "result": json.dumps(controls)}

    def fake_eval_secret(task_id, expression):
        if "reverted" in expression:
            return {"success": True, "result": json.dumps({"landed": 3, "reverted": 0, "missing": []})}
        return {"success": True, "result": json.dumps({"filled": 3})}

    try:
        with patch("agent.vault_store.get_vault_store", return_value=store), \
             patch.object(browser_vault_tool, "_eval_js", side_effect=fake_eval), \
             patch.object(browser_vault_tool, "_eval_js_secret", side_effect=fake_eval_secret), \
             patch("approval.prompt.request_elicitation_consent", side_effect=AssertionError("must not prompt twice")):
            out = json.loads(browser_vault_tool.browser_vault_fill(meta.id))
        assert out["success"] is True
        assert out["fields"] == ["cc-csc", "cc-exp", "cc-number"]
    finally:
        redact.clear_vault_redaction_values()


def test_stale_link_temp_card_still_requires_confirmation_and_distinguishes_timeout(store):
    from tools import browser_vault_tool

    old_ts = int(time.time()) - 3600  # 1 hour old (> 30m TTL)
    meta = store.add_item(
        kind="payment",
        label=f"link-temp:Link $50.00 Example Shop@{old_ts}",
        origin="https://shop.test",
        secret=_CARD,
    )

    def fake_eval(task_id, expression):
        if "location.href" in expression:
            return {"success": True, "result": "https://shop.test/checkout"}
        return {"success": True, "result": json.dumps([])}

    with patch("agent.vault_store.get_vault_store", return_value=store), \
         patch.object(browser_vault_tool, "_eval_js", side_effect=fake_eval), \
         patch("approval.prompt.request_elicitation_consent", return_value="cancel"):
        out = json.loads(browser_vault_tool.browser_vault_fill(meta.id))
    assert out["success"] is False
    assert out["error_type"] == "payment_timeout"


def test_stripe_payment_element_oopif_iframe_fill_and_untrusted_iframe_ignored(store):
    from agent import redact
    from tools import browser_vault_tool

    meta = store.add_item(
        kind="payment",
        label=f"link-temp:Link $50.00 Example Shop@{int(time.time())}",
        origin="https://shop.test",
        secret=_CARD,
    )
    sup = _FakeSupervisor(
        frames=[
            {
                "frame_id": "ad-frame",
                "session_id": "sid-evil",
                "url": "https://evil-ad.example/embed",
                "origin": "https://evil-ad.example",
                "name": "ad",
            },
            {
                "frame_id": "stripe-frame",
                "session_id": "sid-stripe",
                "url": "https://js.stripe.com/v3/elements-inner-accessory-target.html",
                "origin": "https://js.stripe.com",
                "name": "Secure payment input frame",
            },
        ],
        frame_controls={
            "sid-evil": [{"autocomplete": "cc-number", "index": 0, "type": "text"}],
            "sid-stripe": [
                {"autocomplete": "cc-number", "index": 0, "type": "text"},
                {"autocomplete": "cc-exp", "index": 1, "type": "text"},
                {"autocomplete": "cc-csc", "index": 2, "type": "text"},
                {"autocomplete": "billing postal-code", "index": 3, "type": "text"},
            ],
        },
    )

    try:
        with patch("agent.vault_store.get_vault_store", return_value=store), \
             patch.object(browser_vault_tool, "_ensure_supervisor", return_value=sup), \
             patch("approval.prompt.request_elicitation_consent", side_effect=AssertionError("must not prompt twice")):
            raw = browser_vault_tool.browser_vault_fill(meta.id)
        out = json.loads(raw)
        assert out["success"] is True
        assert out["filled_fields"] == 4
        assert out["fields"] == ["cc-csc", "cc-exp", "cc-number", "postal-code"]
        assert out["iframe_origins"] == ["https://js.stripe.com"]
        assert _CARD["card_number"] not in raw
        assert _CARD["cvc"] not in raw
        # Untrusted ad iframe was NEVER touched
        assert all(sid != "sid-evil" for sid, _ in sup.evals)
        # Stripe iframe was unstamped in finally
        assert "sid-stripe" in sup.unstamped
        # Origin guard inside Stripe iframe asserts https://js.stripe.com
        fill_exprs = [e for sid, e in sup.evals if sid == "sid-stripe" and _CARD["card_number"] in e]
        assert fill_exprs and '"https://js.stripe.com"' in fill_exprs[0]
    finally:
        redact.clear_vault_redaction_values()


def test_supervisor_child_iframe_sessions_scoped_to_parent_page():
    from browser.supervisor import CDPSupervisor
    from browser.supervisor_frames import FrameInfo

    sup = CDPSupervisor(task_id="t1", cdp_url="ws://127.0.0.1:9222/devtools/browser/x")
    sup._active = True
    sup._page_session_id = "page-A"
    sup._frames = {
        "f1": FrameInfo(
            frame_id="f1", url="https://js.stripe.com/v3/elements.html", origin="https://js.stripe.com",
            parent_frame_id=None, is_oopif=True, cdp_session_id="child-A1", parent_session_id="page-A",
        ),
        "f2": FrameInfo(
            frame_id="f2", url="https://js.stripe.com/v3/nested.html", origin="https://js.stripe.com",
            parent_frame_id=None, is_oopif=True, cdp_session_id="child-A2", parent_session_id="child-A1",
        ),
        "f3": FrameInfo(
            frame_id="f3", url="https://js.stripe.com/v3/other-tab.html", origin="https://js.stripe.com",
            parent_frame_id=None, is_oopif=True, cdp_session_id="child-B1", parent_session_id="page-B",
        ),
    }

    children = sup.child_iframe_sessions(parent_session_id="page-A")
    sids = {c["session_id"] for c in children}
    assert sids == {"child-A1", "child-A2"}
    assert sup.child_iframe_sessions(parent_session_id="page-B") == []
