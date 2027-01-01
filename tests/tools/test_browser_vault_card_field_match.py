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
import time
from unittest.mock import patch

import pytest

from agent.vault_backends.local import LocalLoginBackend
from agent.vault_login_classifier import LoginControl, classify_checkout_control
from agent.vault_store import VaultStore, normalize_origin

_SHOP = "https://shop.example"
_CARD = {"card_number": "4111111111111111", "cardholder_name": "Test User", "exp_month": "07",
         "exp_year": "2029", "cvc": "123", "billing_postal_code": "94107"}


def _box(index: int, label: str, name: str = "") -> dict:
    return {"autocomplete": "", "formIndex": 0, "index": index, "label": label, "name": name, "type": "text"}


def _input(index: int, *, name: str = "", id: str = "", label: str = "", placeholder: str = "") -> dict:
    """An input as the page inspection reports it: name and label text joined, plus each attribute's own."""
    return {**_box(index, " ".join([label, "", "", placeholder, ""]), " ".join([name, id])),
            "texts": [t for t in (name, id, label, placeholder) if t]}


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


def test_monetico_card_fields_fill_number_holder_expiry_and_the_verification_code(fill_card):
    """Monetico payment forms name their fields Ecom_Payment_Card_* with no autocomplete attribute:
    number, holder, separate expiry month/year and the security code ("Card verification") all fill."""
    out, page, _ = fill_card([
        _box(0, "Numéro de carte", "Ecom_Payment_Card_Number"),
        _box(1, "Titulaire", "Ecom_Payment_Card_Name"),
        _box(2, "Mois d'expiration", "Ecom_Payment_Card_ExpDate_Month"),
        _box(3, "Année d'expiration", "Ecom_Payment_Card_ExpDate_Year"),
        _box(4, "Code de vérification", "Ecom_Payment_Card_Verification"),
    ])
    assert out["success"] is True
    assert out["fields"] == ["cc-csc", "cc-exp-month", "cc-exp-year", "cc-name", "cc-number"], out
    assert page.writes == [{0: _CARD["card_number"], 1: _CARD["cardholder_name"],
                            2: "07", 3: "2029", 4: _CARD["cvc"]}]


@pytest.mark.parametrize("wording, token", [
    ("Card verification code", "cc-csc"),
    ("Card verification value", "cc-csc"),
    ("Cryptogramme", "cc-csc"),
    ("CVV2", "cc-csc"),
    ("Email verification code", None),       # a code box is not the CVV
    ("Gift card verification code", None),   # nor does another card's code take it
])
def test_verification_wording_is_the_cvv_only_when_it_names_the_card(wording, token):
    control = LoginControl.from_dict({**_box(0, wording), "texts": [wording]})
    classified = classify_checkout_control(control)
    assert (classified.token if classified else None) == token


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
    out, page, _ = fill_card([_input(0, name="gift_card", label="ZIP code")])
    assert out["success"] is True and out["fields"] == ["postal-code"], out
    assert page.writes == [{0: _CARD["billing_postal_code"]}]


@pytest.mark.parametrize("attributes", [
    {"name": "card_number", "label": "Gift card number"},
    {"name": "gift_card_number", "label": "Card number"},
    {"name": "gift_card_cvv", "label": "CVV"},
    {"label": "Gift card security code (CVV)"},
    {"label": "Gift card security code", "placeholder": "CVV"},
    {"label": "Gift card expiry MM/YY"},
    {"label": "Gift card CVC / security code"},
    {"label": "Gift card PIN or security code"},
    {"label": "Gift card PIN / security code"},
    {"label": "Loyalty PIN or security code"},
    {"label": "Loyalty security code (CVV)"},
])
def test_a_gift_card_box_that_words_the_card_value_twice_gets_no_card_value(fill_card, attributes):
    """A gift-card box often carries a second, plain wording for the same value (a generic field name,
    a "CVV" hint). One wording that says gift card is enough: the box is not a target."""
    out, page, backend = fill_card([_input(0, **attributes)])
    assert out["success"] is False, out
    assert backend.resolved == 0
    assert page.writes == []


@pytest.mark.parametrize("attributes", [
    {"name": "payment[gift_card]", "id": "payment[gift_card]", "label": "Gift card number"},
    {"id": "payment_giftcard_number", "label": "Gift card number"},
    {"id": "checkout-payment-gift-card", "label": "Gift card number"},
    {"id": "cc_gift_card", "label": "Gift card number"},
    {"id": "payment_loyalty_number", "label": "Loyalty card number"},
    {"name": "payment[gift_card_number]"},
    {"label": "Gift card or store credit security code"},
    {"label": "Gift or store credit security code"},
    {"label": "Store credit / gift card number"},
])
def test_a_gift_card_box_in_the_payment_step_gets_no_card_value(fill_card, attributes):
    """A shop that prefixes the ids of its payment step with "payment", or offers store credit beside
    the gift card, has not named a payment card: the gift-card box stays a gift-card box."""
    out, page, backend = fill_card([_input(0, **attributes)])
    assert out["success"] is False, out
    assert backend.resolved == 0
    assert page.writes == []


@pytest.mark.parametrize("label", [
    "Credit card or gift card number", "Debit card or gift card number", "Credit / debit / gift card number",
    "Payment card or gift card number", "Gift card or credit card number",
    "Credit card and/or gift card number", "Visa or gift card number",
])
def test_a_field_that_takes_a_payment_card_or_a_gift_card_takes_the_card_number(fill_card, label):
    out, page, _ = fill_card([_input(0, label=label)])
    assert out["success"] is True and out["fields"] == ["cc-number"], out
    assert page.writes == [{0: _CARD["card_number"]}]


def test_a_word_that_ends_one_attribute_does_not_qualify_the_next(fill_card):
    """An id ending in "gift" or "promo", or a label ending in "gift", sits next to the field's wording
    only because the page inspection lists the attributes one after another. The card form fills."""
    out, page, _ = fill_card([
        _input(0, id="purchase-gift", label="Card number"),
        _input(1, label="Send as a gift", placeholder="MM/YY"),
        _input(2, id="promo", label="CVV"),
    ])
    assert out["success"] is True and out["fields"] == ["cc-csc", "cc-exp", "cc-number"], out
    assert page.writes == [{0: _CARD["card_number"], 1: "07/29", 2: _CARD["cvc"]}]


def test_card_wording_split_over_two_attributes_is_read_from_the_joined_text(fill_card):
    """"Card" in the label and "Number" in the placeholder: no single attribute holds the wording, so
    the joined text is read, as before. The same split under "Gift card" is still a gift-card box."""
    out, page, _ = fill_card([_input(0, label="Gift card", placeholder="Number"),
                              _input(1, id="purchase-gift", label="Card", placeholder="Number")])
    assert out["success"] is True and out["fields"] == ["cc-number"], out
    assert page.writes == [{1: _CARD["card_number"]}]


def test_an_inspection_answer_without_usable_attribute_texts_is_read_from_name_and_label(fill_card):
    out, page, _ = fill_card([{**_box(0, "Gift card number"), "texts": "Card number"}, {**_box(1, "CVV"), "texts": 1}])
    assert out["success"] is True and out["fields"] == ["cc-csc"], out
    assert page.writes == [{1: _CARD["cvc"]}]


@pytest.mark.parametrize("attributes", [
    {"label": "Gift card", "placeholder": "Card number"},
    {"label": "Loyalty card", "placeholder": "Card number"},
    {"label": "Gift card or store credit", "placeholder": "Card number"},
    {"name": "gift_card", "label": "CVV"},
    {"id": "checkout-payment-gift-card", "label": "Card number"},
    {"name": "giftCardNumber", "label": "Card number"},
    {"name": "giftcard_number", "label": "Card number"},
    {"name": "giftCardCvv", "label": "CVV"},
    {"name": "giftCardExpiry", "label": "MM/YY"},
    {"name": "gift_card_pin", "label": "Security code"},
    {"name": "gift_card_number", "label": "Card code"},
])
def test_a_box_one_attribute_names_a_gift_card_gets_no_card_value_at_all(fill_card, attributes):
    """The name of the box may sit in one attribute and plain card wording in another, for the same value
    or for a different one: a gift-card number box labelled "Card code" must not get the security code."""
    out, page, backend = fill_card([_input(0, **attributes)])
    assert out["success"] is False, out
    assert backend.resolved == 0
    assert page.writes == []


@pytest.mark.parametrize("attributes", [
    {"id": "gift-card-order-card-number", "label": "Card number"},
    {"name": "giftcard_purchase[card_number]", "label": "Card number"},
    {"label": "Credit card or gift card", "placeholder": "Card number"},
    {"label": "Gift card or credit card", "placeholder": "Card number"},
])
def test_an_id_naming_the_gift_card_page_or_a_label_offering_both_cards_still_fills(fill_card, attributes):
    out, page, _ = fill_card([_input(0, **attributes)])
    assert out["success"] is True and out["fields"] == ["cc-number"], out
    assert page.writes == [{0: _CARD["card_number"]}]


@pytest.mark.parametrize("attributes", [
    {"name": "giftCardNumber", "label": "Credit card or gift card number"},
    {"id": "gift_card", "label": "Credit card or gift card number"},
    {"id": "txtGiftCardNumber", "label": "Credit card / gift card number"},
    {"name": "gift-card-number", "label": "Gift card or credit card number"},
    {"name": "gift_card", "label": "Visa or gift card", "placeholder": "Card number"},
    {"label": "Credit card number or gift card number"},
    {"label": "Debit card no. / gift card number"},
    {"label": "Gift card number or credit card number"},
    {"name": "giftCardNumber", "label": "Gift card number / debit card number"},
    {"label": "MasterCard or gift card number"},
    {"label": "AmEx / gift card number"},
    {"label": "Gift card number or MasterCard"},
    {"label": "Credit/Debit/Gift Card Number"},
    {"label": "MasterCard number / gift card number"},
    {"label": "Gift card number or credit/debit card number"},
    {"label": "Credit, debit & gift card number"},
    {"label": "Credit card or eGift card number"},
    {"label": "Credit card or MyRewards card number"},
    {"name": "giftCardNumber", "label": "MasterCard or eGift card", "placeholder": "Card number"},
    {"name": "credit_card_or_gift_card", "id": "gift_card", "label": "Card number"},
])
def test_a_label_that_offers_a_payment_card_outranks_a_gift_card_name_or_id(fill_card, attributes):
    """One box for both kinds of card: the shop's own name for it may mention only the gift card."""
    out, page, _ = fill_card([_input(0, **attributes)])
    assert out["success"] is True and out["fields"] == ["cc-number"], out
    assert page.writes == [{0: _CARD["card_number"]}]


@pytest.mark.parametrize("attributes", [
    {"name": "gift_card", "label": "Credit card or gift card", "placeholder": "CVV"},
    {"name": "giftCardNumber", "label": "Store credit or gift card", "placeholder": "Card number"},
    {"name": "giftCardNumber", "label": "Apply credit or gift card", "placeholder": "Card number"},
    {"name": "giftCardNumber", "label": "Visa gift card", "placeholder": "Card number"},
    {"label": "Pay by credit card or gift card", "placeholder": "Gift card number"},
    {"label": "Gift card no. or credit card", "placeholder": "CVV"},
    {"label": "Gift card number or store credit"},
    {"label": "Gift card number (Visa or Mastercard)"},
    {"label": "Gift card number (Visa card)"},
    {"label": "Visa gift card number"},
    {"label": "MasterCard Gift Card", "placeholder": "Card number"},
    {"label": "AmEx eGift Card", "placeholder": "CVV"},
])
def test_an_offer_of_a_payment_card_lifts_only_the_name_and_only_for_the_card_number(fill_card, attributes):
    """The security code stays out of a box named a gift card, a shop credit or a branded gift card is no
    payment card, and visible wording that asks for the gift card's number still decides."""
    out, page, backend = fill_card([_input(0, **attributes)])
    assert out["success"] is False, out
    assert backend.resolved == 0
    assert page.writes == []


@pytest.mark.parametrize("placeholder", ["Card number", "CVV"])
@pytest.mark.parametrize("attributes", [
    {"id": "applyGiftCardNumber"}, {"id": "txtGiftCardNumber"}, {"id": "eGiftCardNumber"},
    {"id": "egiftcard_number"}, {"id": "inpLoyaltyCardNumber"}, {"id": "giftCardInput"},
    {"id": "gift-card-field"}, {"id": "giftCardBox"}, {"id": "giftCardEntry"}, {"id": "gift_card_id"},
    {"id": "gift_card_1"}, {"id": "giftCard1"},
    {"label": "Gift card or voucher"}, {"label": "Gift card / promo code"}, {"label": "Gift card (optional)"},
    {"label": "Gift card (optional), if you have one"}, {"label": "Gift card(s)"}, {"label": "Gift card details"},
    {"label": "Gift certificate or gift card #1"}, {"label": "Gift card & loyalty card"},
])
def test_a_gift_card_name_is_read_inside_an_id_and_with_ordinary_words_after_it(fill_card, attributes, placeholder):
    out, page, backend = fill_card([_input(0, **attributes, placeholder=placeholder)])
    assert out["success"] is False, out
    assert backend.resolved == 0
    assert page.writes == []


@pytest.mark.parametrize("label", [
    "eGift card number", "eGift card security code", "MyRewards card number", "Gift card(s) security code",
    "Gift card (optional) security code", "Gift (optional) security code", "Gift card #1 card number",
    "Gift ccNumber", "Gift / CVV", "Gift (optional), security code", "Gift card MM/YY", "Gift card - MM / YYYY",
])
def test_a_single_gift_card_label_is_recognised_in_its_usual_spellings(fill_card, label):
    out, page, backend = fill_card([_input(0, label=label)])
    assert out["success"] is False, out
    assert backend.resolved == 0
    assert page.writes == []


def test_ids_that_name_the_gift_card_order_page_in_camel_case_still_fill(fill_card):
    out, page, _ = fill_card([
        _input(0, id="gift-card-details-card-number", label="Card number"),
        _input(1, id="giftCardOrderExpiry", label="Expiry (MM/YY)"),
        _input(2, id="giftCardOrderCvv", label="CVV"),
    ])
    assert out["success"] is True and out["fields"] == ["cc-csc", "cc-exp", "cc-number"], out
    assert page.writes == [{0: _CARD["card_number"], 1: "07/29", 2: _CARD["cvc"]}]


def test_ids_that_name_the_gift_card_details_page_still_fill(fill_card):
    out, page, _ = fill_card([
        _input(0, id="gift-card-details-number", label="Card number"),
        _input(1, id="gift-card-details-expiry", label="Expiry (MM/YY)"),
        _input(2, id="gift-card-details-cvv", label="CVV"),
    ])
    assert out["success"] is True and out["fields"] == ["cc-csc", "cc-exp", "cc-number"], out
    assert page.writes == [{0: _CARD["card_number"], 1: "07/29", 2: _CARD["cvc"]}]


@pytest.mark.parametrize("wording", ["Card number ", "Credit or gift card number "])
def test_a_very_long_label_is_classified_without_rescanning_it_for_every_match(wording):
    """The page chooses the text. Eight times the text may not cost anything near 64 times the time."""
    def seconds(repeats):
        control = LoginControl.from_dict({"type": "text", "texts": [wording * repeats]})
        start = time.process_time()
        assert classify_checkout_control(control).token == "cc-number"
        return time.process_time() - start

    assert min(seconds(4000) for _ in range(3)) < 24 * min(seconds(500) for _ in range(3))
