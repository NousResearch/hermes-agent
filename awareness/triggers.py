"""The app triggers Hermes sets up for watched accounts, so that a change is heard of at once.

Polling works without them: no Portal login, no flag, no trigger for the app or a refusal only means that the
account is read every few minutes. Hermes finds its own triggers by their text (``WHAT``) and by the ids it
kept, and never touches another one.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from awareness import store
from tools.connectors.app_triggers import ensure_trigger, remove_trigger
from tools.connectors.portal.client import PortalConnectorClient
from tools.gateway_skills import token_flags

if TYPE_CHECKING:
    from awareness.consent import Account

logger = logging.getLogger(__name__)

WHAT = "Hermes watches this account (set up by Hermes, not by a request in chat)"
_FLAG = "connector-events"
_TRY_AGAIN_SECONDS = 3600.0
SAFETY_NET_SECONDS = 3600.0
_EARLY_SECONDS = 60.0  # the job runs every 5 minutes, give or take a tick


@dataclass(frozen=True)
class _Type:
    name: str
    covers: bool  # reports everything the account's feed would find, so polling can slow down


TYPES: Mapping[str, _Type] = {
    "gmail": _Type("GMAIL_NEW_GMAIL_MESSAGE", True),
    "googlecalendar": _Type("GOOGLECALENDAR_GOOGLE_CALENDAR_EVENT_SYNC_TRIGGER", True),
    "slack": _Type("SLACK_DIRECT_MESSAGE_RECEIVED", False),  # a mention in a channel has no trigger of its own
}


def _account_name(account: Account) -> str | None:
    """What the trigger tool calls the account: it takes a name, not the connection id."""
    row = next((row for row in PortalConnectorClient().list_accounts() if row["connectionId"] == account.connection_id), {})
    return str(row.get("alias") or row.get("label") or "") or None


def _set_up(account: Account) -> str:
    """The id of the account's trigger. Asking again for the same words gives the one that is there."""
    return ensure_trigger(TYPES[account.app or ""].name, WHAT, account=_account_name(account)).id


def sync(accounts: Iterable[Account]) -> None:
    """Every watched account that can have a trigger has one, and none is left of an account no longer watched."""
    if _FLAG not in token_flags():
        return
    drop_unwanted()
    have = {row["account"] for row in store.triggers() if row["wanted"]}
    for account in accounts:
        tried = store.push_row(account.key).get("tried_at") or 0
        if account.app not in TYPES or account.key in have or time.time() - tried < _TRY_AGAIN_SECONDS:
            continue
        store.note_trigger_try(account.key)
        try:
            store.save_trigger(_set_up(account), account.key)
        except Exception as exc:  # health: allow BLE001 -- without a trigger the account is polled as before
            logger.info("Watched accounts: no trigger for %s, checking it every few minutes (%s)", account.label, exc)


def drop_unwanted() -> None:
    """Delete the triggers of accounts no longer watched. One that could not be deleted is tried again at the
    next event or check; until then its events are dropped."""
    for row in store.triggers():
        if row["wanted"]:
            continue
        try:
            remove_trigger(row["id"])
        except Exception as exc:  # health: allow BLE001 -- turning an account off already succeeded
            logger.info("Watched accounts: a trigger could not be removed yet (%s)", exc)
            continue
        store.drop_trigger(row["id"])


def wants_read(account: Account, row: Mapping[str, Any]) -> bool:
    """Whether this check reads the account: always, unless its events are known to arrive and none did."""
    push = store.push_row(account.key)
    if push.get("due_at") or not push.get("event_at") or row.get("failures") or _FLAG not in token_flags():
        return True
    if not any(t["account"] == account.key and t["wanted"] for t in store.triggers()) or not TYPES[account.app or ""].covers:
        return True
    return time.time() - (row.get("last_check_at") or 0) >= SAFETY_NET_SECONDS - _EARLY_SECONDS
