"""Vault-fill redaction must scrub real secrets without corrupting ordinary tool output.

Regression: a 1Password card expiring in February resolved ``exp_month == "2"``; the payment fill
registered every card field, so the one-character value "2" was str.replace'd out of every later tool
result ("December 21" became "December «redacted-vault-secret»1").
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from agent import redact
from agent.redact import (
    clear_vault_redaction_values,
    redact_registered_vault_values,
    register_vault_redaction_value,
)
from agent.vault_store import VaultStore

MARK = "«redacted-vault-secret»"
ORDINARY = "Delivery December 21, 2026. Order 1234-5678, qty 2, total $123.45, CVC field 7 of 12."


@pytest.fixture(autouse=True)
def _clean_registry():
    clear_vault_redaction_values()
    yield
    clear_vault_redaction_values()


@pytest.fixture()
def store(tmp_path):
    return VaultStore(base_dir=tmp_path / "vault")


# ---------------------------------------------------------------------------
# Registry floor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["2", "7", "a", "12", "29", " 2 ", "\n2\n", "", "  "])
def test_too_short_values_are_never_registered(value):
    register_vault_redaction_value(value)
    assert redact_registered_vault_values(ORDINARY) == ORDINARY


def test_six_digit_otp_and_long_secrets_still_scrub_as_substrings():
    register_vault_redaction_value("482913")
    register_vault_redaction_value("correct horse battery")
    out = redact_registered_vault_values("code 482913 / token=x482913y / pw correct horse battery")
    assert "482913" not in out and "correct horse battery" not in out
    assert out.count(MARK) == 3


def test_short_numeric_secret_scrubs_only_as_a_standalone_number():
    """A 3-4 digit CVC/CID is scrubbed where it stands alone, never out of a longer number."""
    register_vault_redaction_value("202")
    out = redact_registered_vault_values("cvc=202; year 2026; order 12020; 202")
    assert out == f"cvc={MARK}; year 2026; order 12020; {MARK}"


def test_short_alnum_secret_scrubs_only_as_a_standalone_token():
    register_vault_redaction_value("ab1")
    assert redact_registered_vault_values("ab1 tab1e ab12 (ab1)") == f"{MARK} tab1e ab12 ({MARK})"


# ---------------------------------------------------------------------------
# Payment fill registers the card secrets only
# ---------------------------------------------------------------------------

_FEB_CARD = {"card_number": "4111111111111111", "cardholder_name": "Ann Lee", "exp_month": "2",
             "exp_year": "2029", "cvc": "321", "billing_postal_code": "94110"}
_CONTROLS = [
    {"autocomplete": "cc-number", "index": 0, "type": "text"},
    {"autocomplete": "cc-exp-month", "index": 1, "type": "text"},
    {"autocomplete": "cc-exp-year", "index": 2, "type": "text"},
    {"autocomplete": "cc-csc", "index": 3, "type": "text"},
    {"autocomplete": "cc-name", "index": 4, "type": "text"},
    {"autocomplete": "postal-code", "index": 5, "type": "text"},
]


def _fill_card(store, card):
    from tools import browser_vault_tool

    meta = store.add_item(kind="payment", label="Citi Biz", origin="https://shop.test", secret=card)

    def fake_eval(task_id, expression):
        if "location.href" in expression:
            return {"success": True, "result": "https://shop.test/checkout"}
        return {"success": True, "result": json.dumps(_CONTROLS)}

    def fake_eval_secret(task_id, expression):
        if "reverted" in expression:
            return {"success": True, "result": json.dumps({"landed": 6, "reverted": 0, "missing": []})}
        return {"success": True, "result": json.dumps({"filled": 6})}

    with patch("agent.vault_store.get_vault_store", return_value=store), \
         patch.object(browser_vault_tool, "_eval_js", side_effect=fake_eval), \
         patch.object(browser_vault_tool, "_eval_js_secret", side_effect=fake_eval_secret), \
         patch("approval.prompt.request_elicitation_consent", return_value="accept"):
        out = json.loads(browser_vault_tool.browser_vault_fill(meta.id))
    assert out["success"] is True, out


def test_payment_fill_with_month_2_leaves_ordinary_output_alone(store):
    _fill_card(store, _FEB_CARD)
    assert redact_registered_vault_values(ORDINARY) == ORDINARY
    assert redact.redact_sensitive_text("Arrives December 21") == "Arrives December 21"
    for non_secret in ("Ann Lee", "94110", "2029"):
        assert non_secret in redact_registered_vault_values(f"page shows {non_secret}")


def test_payment_fill_still_scrubs_card_number_and_cvc(store):
    _fill_card(store, _FEB_CARD)
    page = "number 4111111111111111 / 4111 1111 1111 1111 / 4111-1111-1111-1111, cvc 321"
    out = redact_registered_vault_values(page)
    assert "4111" not in out and "321" not in out, out
    assert "4111111111111111" not in redact.redact_sensitive_text(f"dom says {_FEB_CARD['card_number']}")


def test_payment_fill_scrubs_a_spaced_stored_pan_in_every_layout(store):
    _fill_card(store, {**_FEB_CARD, "card_number": "4111 1111 1111 1111"})
    out = redact_registered_vault_values("4111111111111111 | 4111 1111 1111 1111 | 4111-1111-1111-1111")
    assert "4111" not in out, out


def test_payment_fill_scrubs_amex_grouping(store):
    _fill_card(store, {**_FEB_CARD, "card_number": "378282246310005", "cvc": "8402"})
    out = redact_registered_vault_values("378282246310005 / 3782 822463 10005 / cid 8402")
    assert "3782" not in out and "8402" not in out, out


# ---------------------------------------------------------------------------
# Login password and OTP registration are unchanged
# ---------------------------------------------------------------------------

def test_login_fill_still_registers_the_password(store):
    from tools import browser_vault_tool

    password = "pw-Example-91"
    meta = store.add_item(kind="login", label="Example", origin="https://example.com",
                          secret={"identifier_type": "email", "identifier": "u@example.com",
                                  "password": password, "origin": "https://example.com"})
    controls = [{"autocomplete": "current-password", "formIndex": 0, "index": 0, "type": "password"}]

    def fake_eval(task_id, expression):
        if "location.href" in expression:
            return {"success": True, "result": "https://example.com/login"}
        return {"success": True, "result": json.dumps(controls)}

    def fake_eval_secret(task_id, expression):
        if "reverted" in expression:
            return {"success": True, "result": json.dumps({"landed": 1, "reverted": 0, "missing": []})}
        return {"success": True, "result": json.dumps({"filled": 1})}

    with patch("agent.vault_store.get_vault_store", return_value=store), \
         patch.object(browser_vault_tool, "_eval_js", side_effect=fake_eval), \
         patch.object(browser_vault_tool, "_eval_js_secret", side_effect=fake_eval_secret):
        assert json.loads(browser_vault_tool.browser_vault_fill(meta.id))["success"] is True
    assert password not in redact_registered_vault_values(f"value={password}")


@pytest.mark.parametrize("code", ["482913", "73920154", "4821"])
def test_otp_codes_still_register(code):
    register_vault_redaction_value(code)
    assert redact_registered_vault_values(f"Your code is {code}.") == f"Your code is {MARK}."
