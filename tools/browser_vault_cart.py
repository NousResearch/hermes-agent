"""The bounded, one-off purchase permission behind a saved-card fill.

A card fill may name the cart it pays for: the merchant is the page origin the fill is bound to, the
agent states the items, the currency and the highest total. The card prompt then shows that bound and
when it lapses, so approving is a one-off permission for exactly that purchase, never a standing one.

Hermes remembers every cart approved in a session (in memory, per task):

- a fill for a changed payee, different items, another currency or a higher total is a NEW purchase:
  the earlier approval does not carry over, and the prompt says what changed;
- a second fill for a cart that was already filled asks again and warns it can place a duplicate order,
  even after the permission lapsed (the record of the fill outlives the permission);
- an approval answered after the permission's window closed fills nothing;
- a cancelled cart (``cancel_cart``) is refused without asking until a different cart is stated.

The total is what the agent states, not a figure Hermes reads off the page: the user confirms it
against the checkout before approving, and the merchant's own final step still decides the charge.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

PERMISSION_TTL_S = 15 * 60
_MAX_ITEMS = 20

_lock = threading.Lock()
_carts: dict[str, list[_Record]] = {}


@dataclass(frozen=True)
class Cart:
    origin: str
    handle: str
    items: tuple[str, ...]
    currency: str
    total: Decimal

    def describe(self) -> str:
        return f"{self.currency} {self.total:.2f} at {self.origin} for {'; '.join(self.items)}"


@dataclass
class _Record:
    cart: Cart
    approved_at: float
    filled_at: Optional[float] = None
    cancelled: bool = False


def parse_cart(raw: Any, origin: str, handle: str) -> Cart | dict:
    """The stated cart, or a refusal the agent can correct. ``None`` → no cart (the plain card prompt)."""
    def bad(msg: str) -> dict:
        return {"success": False, "error_type": "invalid_cart", "error": msg}

    if not isinstance(raw, dict):
        return bad("cart must be an object: {items: [..], currency: 'USD', total: '42.00'}.")
    items = raw.get("items")
    if isinstance(items, str):
        items = [items]
    if not isinstance(items, list) or not items or len(items) > _MAX_ITEMS:
        return bad(f"cart.items: 1-{_MAX_ITEMS} short item descriptions (e.g. '1x Blue mug').")
    names = tuple(" ".join(str(i).split())[:120] for i in items)
    if not all(names):
        return bad("cart.items: an item description is empty.")
    currency = str(raw.get("currency") or "").strip().upper()
    if len(currency) != 3 or not currency.isalpha():
        return bad("cart.currency: a 3-letter currency code such as USD or EUR.")
    try:
        total = Decimal(str(raw.get("total")).strip())
    except (InvalidOperation, ValueError):
        return bad("cart.total: the most the order may cost, as a number such as '42.00'.")
    if not total.is_finite() or total <= 0:
        return bad("cart.total: the most the order may cost, as a number above zero.")
    return Cart(origin=origin, handle=handle, items=names, currency=currency, total=total.quantize(Decimal("0.01")))


def _changes(prev: Cart, cart: Cart) -> list[str]:
    out = []
    if prev.origin != cart.origin:
        out.append(f"payee {prev.origin} → {cart.origin}")
    if prev.items != cart.items:
        out.append("items changed")
    if prev.currency != cart.currency:
        out.append(f"currency {prev.currency} → {cart.currency}")
    elif cart.total > prev.total:
        out.append(f"total {prev.currency} {prev.total:.2f} → {cart.total:.2f}")
    return out


def _same(prev: Cart, cart: Cart) -> bool:
    return not _changes(prev, cart) and prev.handle == cart.handle


def prompt_text(task_id: str, label: str, cart: Cart, now: Optional[float] = None) -> tuple[str, str]:
    """The card prompt's message and detail for a fill bound to ``cart``."""
    now = time.time() if now is None else now
    with _lock:
        records = list(_carts.get(task_id, ()))
    lapse = time.strftime("%H:%M", time.localtime(now + PERMISSION_TTL_S))
    lines = [f"Pay at most {cart.currency} {cart.total:.2f} to {cart.origin}",
             f"Items: {'; '.join(cart.items)}",
             f"Card: {label}. One-off: this approval covers one fill of this cart until {lapse}."]
    done = next((r for r in reversed(records) if r.filled_at and _same(r.cart, cart)), None)
    if done is not None:
        lines.append(f"This cart was already filled at {time.strftime('%H:%M', time.localtime(done.filled_at))}. "
                     "Filling it again can place a duplicate order.")
    elif records and not _same(records[-1].cart, cart):
        changed = _changes(records[-1].cart, cart)
        if changed:
            lines.append("Changed since your last approval: " + ", ".join(changed) + ". That approval no longer applies.")
    lines.append("Check these against the checkout page before approving. The card number and CVC never enter "
                 "the conversation.")
    return f"Pay {cart.currency} {cart.total:.2f} at {cart.origin} with '{label}'?", "\n".join(lines)


def cancelled_refusal(task_id: str, cart: Cart) -> Optional[dict]:
    with _lock:
        records = _carts.get(task_id, ())
        last = records[-1] if records else None
    if last is not None and last.cancelled and _same(last.cart, cart):
        return {"success": False, "error_type": "cart_cancelled",
                "error": "This purchase was cancelled. Do not fill the card again for it; ask the user first."}
    return None


def approve(task_id: str, cart: Cart, asked_at: float, now: Optional[float] = None) -> Optional[dict]:
    """Record the approved cart; an approval answered after its window closed fills nothing."""
    now = time.time() if now is None else now
    if now - asked_at > PERMISSION_TTL_S:
        return {"success": False, "error_type": "cart_expired",
                "error": "The approval arrived after this purchase permission lapsed; nothing was filled. "
                         "Ask the user before trying again."}
    with _lock:
        _carts.setdefault(task_id, []).append(_Record(cart=cart, approved_at=now))
    return None


def confirm(task_id: str, label: str, cart: Cart, ask) -> Optional[dict]:
    """Ask the user about this bounded purchase; ``None`` = approved and recorded, else the refusal."""
    refusal = cancelled_refusal(task_id, cart)
    if refusal is not None:
        return refusal
    asked_at = time.time()
    message, detail = prompt_text(task_id, label, cart, now=asked_at)
    if not ask(message, detail):
        return {"success": False, "error_type": "payment_declined",
                "error": "The user did not approve this purchase. Do not retry; ask them instead."}
    return approve(task_id, cart, asked_at)


def mark_filled(task_id: str, cart: Cart, now: Optional[float] = None) -> None:
    with _lock:
        for rec in reversed(_carts.get(task_id, ())):
            if rec.cart == cart and rec.filled_at is None:
                rec.filled_at = time.time() if now is None else now
                return


def cancel(task_id: str) -> dict:
    """Revoke the session's latest card permission (the user changed their mind about the purchase)."""
    with _lock:
        records = _carts.get(task_id, ())
        last = records[-1] if records else None
        if last is None:
            return {"success": True, "cancelled": None, "message": "No purchase was approved in this session."}
        last.cancelled = True
    return {"success": True, "cancelled": last.cart.describe(),
            "message": "Cancelled. A fill for this cart is now refused; if it was already filled, tell the user "
                       "and do not submit the order."}
