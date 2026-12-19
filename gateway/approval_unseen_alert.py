"""One opt-in alert for a local chat's approval that no open Hermes app has put on screen.

A Desktop window reports each approval card it shows (``approval.received`` →
``approval.gate.ack_gateway_approval``), apart from any answer. When ``approvals.unseen_alert_after``
is a positive number of seconds and no client has reported the card by then (the window is closed,
asleep, or the live frame was lost), the owning profile's home channels get ONE plain notice before
the prompt expires. The notice carries no command and no buttons: it only says a prompt is waiting.
The answer still needs an authenticated Hermes client, and an expired prompt stays expired (its queue
entry is gone, so a late tap resolves nothing).

Best-effort: a failed send is logged and the approval keeps waiting exactly as before.
"""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


def _positive_seconds(value) -> float | None:
    """*value* as a positive number of seconds, else None (missing, malformed, zero or negative)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if seconds > 0 else None


def alert_delay(timeout_s) -> float | None:
    """Seconds after the prompt opens to check for a screen receipt, or None when the alert is off.

    Read in the owning profile's scope (the agent thread raising the prompt). A delay at or past the
    timeout fires at half the timeout instead, so the alert always lands while the prompt can still
    be answered."""
    from approval.context import _get_approval_config
    after = _positive_seconds(_get_approval_config().get("unseen_alert_after"))
    timeout = _positive_seconds(timeout_s)
    if after is None or timeout is None:
        return None
    return after if after < timeout else timeout / 2


def arm(turn_runner, approval_data: dict) -> None:
    """Called once per local-chat approval right after it is registered for the chat's viewers."""
    request_id = approval_data.get("request_id")
    session_key = turn_runner._ctx.session_key or ""
    owner = turn_runner._approval_owner
    timeout_s = _positive_seconds(approval_data.get("timeout_s"))
    if not request_id or not session_key or owner is None or timeout_s is None:
        return
    delay = alert_delay(timeout_s)
    if delay is None:
        return
    from gateway.session_authorities import served_profile_name
    profile = served_profile_name(owner[0].profile_id)
    turn_runner._schedule(
        _alert_if_unseen(turn_runner._runner, profile, session_key, request_id, delay, timeout_s),
        "Unseen approval alert failed to schedule")


async def _alert_if_unseen(runner, profile: str, session_key: str, request_id: str,
                           delay: float, timeout_s: float) -> bool:
    await asyncio.sleep(delay)
    from approval.gate import unpresented_gateway_approval
    if not unpresented_gateway_approval(session_key, request_id):
        return False  # answered, withdrawn, expired, or a client showed it
    from gateway.platforms.base_exec_approval import format_approval_window
    from agent.i18n import t
    message = t("gateway.exec_approval.unseen_alert",
                window=format_approval_window(max(int(timeout_s - delay), 1)))
    # Only the owning profile's own homes: a secondary profile never borrows the launch profile's bot
    # (the launch profile's homes are listed under ``None``).
    owner = profile if profile in (getattr(runner, "_profile_configs", None) or {}) else None
    sent = False
    for target_profile, platform, _cfg, home, transport in runner._served_home_channel_transports():
        if target_profile != owner:
            continue
        sent = await runner._send_home_channel_message(
            platform, home, transport, message, "Unseen approval alert to %s:%s failed: %s") or sent
    if not sent:
        logger.info("Unseen approval alert had no home channel to reach (request_id=%s)", request_id)
    return sent
