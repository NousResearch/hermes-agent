"""Completion settle window for GatewayRunner (#166435).

A ``delegate_task`` result or a finished background process starts its wake turn as soon as it arrives. When it
lands right after a final reply the two turns run back-to-back, which can hide the earlier reply in Desktop.
``display.completion_settle_seconds`` (0 = off) holds such a completion until that many seconds have passed since
the session's last delivered reply (recorded by ``base_delivery_ledger.send_ledgered_final``);
``display.completion_settle_cap_seconds`` bounds how long one completion can be held while replies keep coming.
Bound onto ``GatewayRunner`` through ``GatewayNotificationOwnershipMixin`` (both gate delivery preflight).
"""

from __future__ import annotations

import time
from typing import Any, cast


class GatewayCompletionSettleMixin:
    async def _settled_completion_preflight(self, evt: dict, claim):
        """``_preflight_completion_delivery`` behind the settle window: while it holds, ``claim`` is deferred
        (the watcher re-polls; no durable claim, no delivery attempt spent)."""
        if evt.get("type") in ("async_delegation", "completion") and self._completion_settle_pending(evt):
            claim.proceed, claim.early_result, claim.defer = False, False, True
            return claim
        return await cast(Any, self)._preflight_completion_delivery(evt, claim)

    @staticmethod
    def _completion_settle_settings() -> tuple[float, float]:
        """``display.completion_settle_seconds`` and ``display.completion_settle_cap_seconds``."""
        from gateway.run import _load_gateway_config
        display = (_load_gateway_config() or {}).get("display") or {}
        try:
            settle = max(0.0, float(display.get("completion_settle_seconds", 0)))
            cap = max(0.0, float(display.get("completion_settle_cap_seconds", 120)))
        except (TypeError, ValueError, OverflowError):
            return 0.0, 120.0
        return settle, cap

    def _completion_settle_pending(self, evt: dict) -> bool:
        """True while the event's session got a final reply less than ``settle`` seconds ago, bounded by
        ``cap`` seconds from the first deferral of this completion."""
        from gateway.platforms.base_delivery_ledger import last_final_reply_at
        session_key = str(evt.get("session_key") or "").strip()
        sent_at = last_final_reply_at(session_key) if session_key else None
        if sent_at is None:
            return False
        settle, cap = self._completion_settle_settings()
        if settle <= 0:
            return False
        now = getattr(self, "_completion_clock", time.monotonic)()
        identity = cast(Any, self)._completion_delivery_identity(evt) or (
            str(evt.get("type") or ""), session_key, str(evt.get("delegation_id") or evt.get("session_id") or ""))
        held = self.__dict__.setdefault("_completion_settle_since", {})
        if now - sent_at >= settle:
            held.pop(identity, None)
            return False
        first = held.setdefault(identity, now)
        if now - first >= cap:
            held.pop(identity, None)
            return False
        return True
