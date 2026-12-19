"""A vault payment stays in its approved checkout frames."""

import json
from unittest.mock import Mock

import pytest

from agent.redact import clear_vault_redaction_values
from agent.vault_store import VaultStore
from browser.supervisor_frames import FrameContext
from tools import browser_vault_tool as vault

SHOP = "https://shop.example"
GATEWAY = "https://payment.example"
CARD = {"card_number": "4111111111111111", "exp_month": "07", "exp_year": "2029", "cvc": "987"}
TOP = FrameContext("root", "page-session", 1, True)
NUMBER = FrameContext("gateway-number", "gateway-number-session", 2, False)
EXPIRY = FrameContext("gateway-expiry", "gateway-expiry-session", 3, False)


@pytest.mark.parametrize("decision, expected", [("decline", "payment_declined"), ("navigate", "origin_changed"),
                                                ("accept", None)])
def test_universal_payment_routes_each_field_to_its_approved_frame(tmp_path, monkeypatch, decision, expected):
    store = VaultStore(base_dir=tmp_path / "vault")
    card = store.add_item("payment", "Test card", CARD)
    resolve = Mock(wraps=store.resolve_secret)
    monkeypatch.setattr(store, "resolve_secret", resolve)
    monkeypatch.setattr("agent.vault_store.get_vault_store", lambda: store)
    monkeypatch.setattr(vault, "_page_backend", lambda _: None)
    monkeypatch.setattr(vault, "_FILL_VERIFY_STABLE_S", 0)

    supervisor = Mock()
    supervisor.current_page_session.return_value = TOP.session_id
    supervisor.focus_page.return_value = {"ok": True, "url": SHOP + "/checkout", "session_id": TOP.session_id}
    supervisor.page_frame_contexts.return_value = [TOP, NUMBER, EXPIRY]
    monkeypatch.setattr(vault, "_ensure_supervisor", lambda _: supervisor)
    controls = {
        TOP: [{"index": 0, "autocomplete": "cc-number", "type": "text"}],
        NUMBER: [{"index": 0, "name": "creditCard[number]", "type": "text"},
                 {"index": 1, "name": "creditCard[securityCode]", "type": "text"}],
        EXPIRY: [{"index": 0, "autocomplete": "cc-exp-month", "type": "text"},
                 {"index": 1, "autocomplete": "cc-exp-year", "type": "text", "maxLength": 2}],
    }
    prompted = False
    writes = []

    def evaluate(expression, *, frame, session_id, secret, await_promise):
        assert session_id == TOP.session_id and not await_promise
        if secret:
            assert prompted and decision == "accept" and frame != TOP
            if "let filled" in expression:
                writes.append(frame.frame_id)
                values = (CARD["card_number"], CARD["cvc"]) if frame == NUMBER else ("07", "29")
                assert all(json.dumps({"value": value})[1:-1] in expression for value in values)
                return {"ok": True, "result": {"filled": 2}}
            return {"ok": True, "result": {"landed": 2, "reverted": 0}}
        if "ancestorOrigins" in expression and decision == "navigate" and prompted:
            return {"ok": True, "result": {"refused": "origin_changed"}}
        if "setAttribute" in expression:
            return {"ok": True, "result": [SHOP if frame.is_top else GATEWAY, json.dumps(controls[frame])]}
        return {"ok": True, "result": {"ok": True}}

    def prompt(message, description, **kwargs):
        nonlocal prompted
        assert all(text in message for text in ("Test card", SHOP, GATEWAY))
        assert kwargs["surface"] == "vault-payment"
        resolve.assert_not_called()
        assert not writes
        prompted = True
        return "decline" if decision == "decline" else "accept"

    supervisor.evaluate_runtime.side_effect = evaluate
    monkeypatch.setattr("approval.prompt.request_elicitation_consent", prompt)
    try:
        raw = vault._handle_vault({"action": "fill", "handle": card.id}, task_id="test-payment")
        result = json.loads(raw)
        assert prompted
        supervisor.page_frame_contexts.assert_called_once_with(TOP.session_id)
        if expected:
            assert result["error_type"] == expected and not result["success"]
            resolve.assert_not_called()
            assert not writes
        else:
            assert result["success"] and result["filled_fields"] == 4
            assert writes == [NUMBER.frame_id, EXPIRY.frame_id]
            assert all(value not in raw for value in (CARD["card_number"], CARD["exp_year"], CARD["cvc"]))
    finally:
        clear_vault_redaction_values()
