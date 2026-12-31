"""A card fill bound to a stated cart is a visibly bounded, one-off purchase permission."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from agent.vault_store import VaultStore

_CARD = {"cardholder": "Ada Lovelace", "card_number": "4111111111111111", "exp_month": "07",
         "exp_year": "2029", "cvc": "123"}
_CONTROLS = [{"autocomplete": "cc-number", "index": 0, "type": "text"},
             {"label": "Expiry (MM/YY)", "index": 1, "type": "text"},
             {"label": "CVC", "index": 2, "type": "text"}]
_MUG = {"items": ["1x Blue mug"], "currency": "usd", "total": "18.50"}


@pytest.fixture()
def shop(tmp_path):
    from agent import redact
    from tools import browser_vault_tool

    store = VaultStore(base_dir=tmp_path / "vault")
    card = store.add_item(kind="payment", label="Visa", origin="https://shop.test", secret=_CARD)
    page = {"url": "https://shop.test/checkout"}
    prompts, fills = [], []

    def fake_eval(task_id, expression):
        if "location.href" in expression:
            return {"success": True, "result": page["url"]}
        return {"success": True, "result": json.dumps(_CONTROLS)}

    def fake_eval_secret(task_id, expression):
        if "reverted" in expression:
            return {"success": True, "result": json.dumps({"landed": 3, "reverted": 0, "missing": []})}
        fills.append(expression)
        return {"success": True, "result": json.dumps({"filled": 3})}

    answer = {"value": "accept"}

    def consent(message, detail, **kw):
        prompts.append((message, detail))
        return answer["value"]

    def fill(cart=None, task="t-cart"):
        return json.loads(browser_vault_tool.browser_vault_fill(card.id, task_id=task, cart=cart))

    with patch("agent.vault_store.get_vault_store", return_value=store), \
         patch.object(browser_vault_tool, "_eval_js", side_effect=fake_eval), \
         patch.object(browser_vault_tool, "_eval_js_secret", side_effect=fake_eval_secret), \
         patch("approval.prompt.request_elicitation_consent", side_effect=consent):
        try:
            yield fill, prompts, fills, page, answer
        finally:
            redact.clear_vault_redaction_values()


def test_the_card_prompt_shows_the_bound_and_a_changed_or_repeated_cart_asks_again(shop):
    fill, prompts, fills, page, _ = shop

    assert fill(_MUG)["success"] is True
    message, detail = prompts[-1]
    assert "USD 18.50" in message and "https://shop.test" in message
    assert "1x Blue mug" in detail and "One-off" in detail and "until" in detail

    # the same cart again: asked again, and warned it can be a duplicate order
    assert fill(_MUG)["success"] is True and len(prompts) == 2
    assert "duplicate order" in prompts[-1][1]

    # a higher total or other items: a new purchase, the change is named, the old approval does not apply
    fill({**_MUG, "total": "25"})
    assert "total USD 18.50 → 25.00" in prompts[-1][1] and "no longer applies" in prompts[-1][1]
    fill({**_MUG, "items": ["2x Blue mug"]})
    assert "items changed" in prompts[-1][1]
    assert len(prompts) == 4 and len(fills) == 4

    # no cart stated: the plain card prompt, as before
    page["url"] = "https://shop.test/checkout"
    assert fill(None, task="t-plain")["success"] is True
    assert prompts[-1][0] == "Fill payment card 'Visa' on https://shop.test"


def test_a_cancelled_or_lapsed_permission_fills_nothing(shop):
    from tools import browser_vault_tool

    fill, prompts, fills, _, answer = shop
    assert fill(_MUG)["success"] is True
    cancelled = json.loads(browser_vault_tool._handle_vault({"action": "cancel_cart"}, task_id="t-cart"))
    assert cancelled["success"] is True and "USD 18.50" in cancelled["cancelled"]

    out = fill(_MUG)
    assert out["error_type"] == "cart_cancelled" and len(prompts) == 1 and len(fills) == 1

    # an approval that arrives after the permission window closed writes nothing
    with patch("tools.browser_vault_cart.time.time", side_effect=[1000.0, 1000.0 + 16 * 60, 1000.0 + 16 * 60]):
        late = fill(_MUG, task="t-late")
    assert late["error_type"] == "cart_expired" and len(fills) == 1

    bad = fill({"items": [], "currency": "USD", "total": "1"})
    assert bad["error_type"] == "invalid_cart" and len(fills) == 1
    answer["value"] = "decline"
    assert fill({**_MUG, "total": "5"}, task="t-other")["error_type"] == "payment_declined"
