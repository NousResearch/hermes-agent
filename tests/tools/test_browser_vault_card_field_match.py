"""A saved card is written only into fields that are the payment card's own.

Checkout pages put gift-card, coupon and loyalty boxes next to the payment form, and their labels use
the same words ("card number", "security code"). When the real card fields sit in a payment provider's
frame, those boxes are the only inputs the fill can see. The fill must report that it found no card
field rather than write the card number or its security code into one of them.

The page is a stand-in for the CDP supervisor (current URL + inspected controls; it records every
fill script as a write). The card is a dummy value in a temporary local vault.
"""

from __future__ import annotations

import json
import re
from unittest.mock import patch

import pytest

from agent.vault_backends.local import LocalLoginBackend
from agent.vault_store import VaultStore, normalize_origin

_SHOP = "https://shop.example"
_CARD = {"card_number": "4111111111111111", "cardholder_name": "Test User", "exp_month": "07",
         "exp_year": "2029", "cvc": "123", "billing_postal_code": "94107"}


def _box(index: int, label: str, name: str = "") -> dict:
    return {"autocomplete": "", "formIndex": 0, "index": index, "label": label, "name": name, "type": "text"}


class _CheckoutPage:
    """One open tab on the shop: answers origin reads and input inspection, records each fill script's
    targets, and reports every targeted field as kept on the read-back."""

    def __init__(self, controls: list[dict]):
        self.href, self.controls, self.writes = f"{_SHOP}/checkout", controls, []

    def focus_page(self, origin: str, accept=None) -> dict:
        return {"ok": normalize_origin(self.href) == origin, "url": self.href, "session_id": "S1"}

    def current_page_session(self) -> str:
        return "S1"

    def evaluate_runtime(self, expression: str, *, session_id=None, **kwargs) -> dict:
        if expression.strip() == "window.location.href":
            return {"ok": True, "result": self.href}
        if "let filled = 0" in expression:  # the fill script (build_fill_js)
            fills = json.loads(re.search(r'\[\{"index": .*?\}\]', expression).group(0))
            self.writes.append({f["index"]: f["value"] for f in fills})
            return {"ok": True, "result": json.dumps({"filled": len(fills)})}
        if "let landed = 0" in expression:  # the read-back (build_fill_verify_js)
            return {"ok": True, "result": json.dumps({"landed": len(self.writes[-1]), "reverted": 0, "missing": []})}
        return {"ok": True, "result": json.dumps(self.controls)}  # input inspection


class _RecordingBackend(LocalLoginBackend):
    def __init__(self):
        self.resolved = 0

    def resolve_secret(self, handle):
        self.resolved += 1
        return super().resolve_secret(handle)


@pytest.fixture()
def fill_card(tmp_path):
    """Fill the saved card on a checkout page with the given inputs, the user confirming the payment;
    returns ``(tool result, page, backend)``."""
    from agent import redact
    from tools import browser_vault_tool

    store = VaultStore(base_dir=tmp_path / "vault")
    meta = store.add_item(kind="payment", label="Card", origin=_SHOP, secret=_CARD)
    backend = _RecordingBackend()

    def run(controls: list[dict]):
        page = _CheckoutPage(controls)
        with patch("agent.vault_store.get_vault_store", return_value=store), \
             patch("agent.vault_backends.backend_for_handle", return_value=backend), \
             patch.object(browser_vault_tool, "_ensure_supervisor", return_value=page), \
             patch("approval.prompt.request_elicitation_consent", return_value="accept"):
            return json.loads(browser_vault_tool.browser_vault_fill(meta.id, task_id="t")), page, backend

    try:
        yield run
    finally:
        redact.clear_vault_redaction_values()


@pytest.mark.parametrize("label, name", [
    ("Gift card number or promo code", "coupon-v-0"),
    ("Gift card number", ""),
    ("Loyalty card number", "loyalty"),
    ("Rewards card number", ""),
    ("Voucher card number", ""),
    ("Giftcard security code", ""),
    ("Gift card expiry date", ""),
    ("Discount card code", ""),
])
def test_a_box_for_another_kind_of_card_or_code_gets_no_card_value(fill_card, label, name):
    """The only visible input is a gift-card / coupon / loyalty box (the payment fields are in a frame
    the fill cannot see): the fill fails, the card is never read from the vault, nothing is written."""
    out, page, backend = fill_card([_box(0, label, name)])
    assert out["success"] is False
    assert "payment" in out["error"]
    assert backend.resolved == 0
    assert page.writes == []


def test_card_fields_fill_while_the_gift_card_boxes_beside_them_stay_empty(fill_card):
    """A checkout with both a card form and a gift-card form: number, expiry and security code go to the
    card form; the gift-card boxes, listed first, are not targets."""
    out, page, _ = fill_card([
        _box(0, "Gift card number"), _box(1, "Gift card security code"),
        _box(2, "Card number"), _box(3, "Expiry (MM/YY)"), _box(4, "Security code"),
    ])
    assert out["success"] is True and out["fields"] == ["cc-csc", "cc-exp", "cc-number"], out
    assert page.writes == [{2: _CARD["card_number"], 3: "07/29", 4: _CARD["cvc"]}]


def test_a_combined_credit_or_gift_card_field_still_takes_the_card_number(fill_card):
    """A field whose own text names a payment card accepts one, whatever else it accepts."""
    out, page, _ = fill_card([_box(0, "Credit or gift card number")])
    assert out["success"] is True and out["fields"] == ["cc-number"], out
    assert page.writes == [{0: _CARD["card_number"]}]


def test_the_card_form_of_a_gift_card_order_fills(fill_card):
    """Buying a gift card: the shop's ids name the order ("gift") on every field of the real card form.
    That describes the page, not the field, so number, expiry and security code are all filled."""
    out, page, _ = fill_card([
        _box(0, "Card number", "giftPaymentCardNumber"), _box(1, "Expiry (MM/YY)", "gift-order-expiry"),
        _box(2, "CVV", "gift-order-cvv"), _box(3, "Card number", "gift-order-card-number-confirm"),
    ])
    assert out["success"] is True and out["fields"] == ["cc-csc", "cc-exp", "cc-number"], out
    assert page.writes == [{0: _CARD["card_number"], 1: "07/29", 2: _CARD["cvc"]}]


def test_the_postal_code_of_a_gift_card_form_is_still_an_address_field(fill_card):
    """Only card values are held back: the billing postal code is not a card credential."""
    out, page, _ = fill_card([_box(0, "Gift card number"), _box(1, "Gift card ZIP code")])
    assert out["success"] is True and out["fields"] == ["postal-code"], out
    assert page.writes == [{1: _CARD["billing_postal_code"]}]
