"""A hosted watched account's stable identity: its Portal connection id, and its current name.

Consent, cursor, queue rows and the watcher job are keyed by the connection id, so a rename in the
Portal keeps the account watched. Reads still address the account by its current name (the read
path takes an alias), so each tick resolves the id to that name first.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from awareness.consent import WatchAccount
from tools.connectors.read_request import Failure

__all__ = ["REPLACES_FIELD", "AccountGone", "active_connection_ids", "resolve_for_tick"]

logger = logging.getLogger(__name__)


class AccountGone(Exception):
    """The watched connection cannot be read: removed, retired, or not addressable."""

    def __init__(self, failure: Failure, message: str) -> None:
        super().__init__(message)
        self.failure = failure


def _portal_accounts(app: str, *, retired: bool = False) -> list[dict[str, Any]]:
    """The app's accounts; with ``retired``, also those the Portal retired (``disabled``) after an
    alias-specific reconnect."""
    from tools.connectors.gateway.errors import GatewayAuthError, ToolGatewayError
    from tools.connectors.portal.client import PortalConnectorClient

    try:
        rows = PortalConnectorClient().list_accounts()
    except GatewayAuthError as exc:
        raise AccountGone(Failure.not_signed_in, "Sign in to Nous Portal again (hermes auth upgrade).") from exc
    except ToolGatewayError as exc:
        raise AccountGone(Failure.failed, f"Nous Portal did not list the accounts: {exc}") from exc
    return [r for r in rows if str(r.get("connector", "")).lower() == app and (retired or not r.get("disabled"))]


def _name(row: dict[str, Any]) -> Optional[str]:
    return str(row.get("alias") or "") or None


def active_connection_ids(app: str) -> set[str]:
    return {str(r["connectionId"]) for r in _portal_accounts(app)}


def addressed_connection(app: str, name: Optional[str]) -> Optional[str]:
    """The connection id a hosted read of ``app`` named ``name`` reaches now (unnamed: the app's only
    account), or None when no single account answers to it."""
    rows = _portal_accounts(app)
    named = [r for r in rows if _name(r) == name] if name is not None else rows
    return str(named[0]["connectionId"]) if len(named) == 1 else None


# The Portal's link from a reconnected account to the connection it replaced (proposed contract
# field; until a Portal sends it, a reconnect needs the user's new consent).
REPLACES_FIELD = "replacesConnectionId"


def _reconnected(account: WatchAccount, active: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The account the Portal says replaced the watched connection (its ``replacesConnectionId``),
    or None. Never a name match: a new connection under the same alias may be another mailbox, so
    without that stable link the watch stays where the user put it and asks them to choose again."""
    same = [r for r in active if str(r.get(REPLACES_FIELD) or "") == account.connection_id]
    if len(same) != 1:
        return None
    logger.info("awareness: %s was reconnected as %s; the watch follows it", account.key, same[0].get("connectionId"))
    return same[0]


def resolve_for_tick(account: WatchAccount) -> tuple[WatchAccount, Optional[WatchAccount]]:
    """``(account to read, entry to store)``: the account keyed by its connection id and named as the
    Portal names it now. The second item is the consent entry to write when it differs (a legacy
    name-keyed entry gaining its id, or a rename), else None. MCP accounts pass through."""
    if account.app is None:
        return account, None
    every = _portal_accounts(account.app, retired=True)
    rows = [r for r in every if not r.get("disabled")]
    if account.connection_id:
        row = next((r for r in rows if str(r.get("connectionId")) == account.connection_id), None)
        if row is None:
            row = _reconnected(account, rows)
        if row is None and any(str(r.get("connectionId")) == account.connection_id for r in every):
            raise AccountGone(Failure.not_signed_in, f"This {account.app} account was reconnected as a new connection. "
                                                     f"Hermes does not move watching to it by name; turn watching on for "
                                                     f"it again: hermes connectors watch {account.label} on")
        if row is None:
            raise AccountGone(Failure.not_signed_in, f"This {account.app} account is no longer connected. "
                                                     f"Connect it again: hermes connectors connect {account.app}")
    else:
        named = [r for r in rows if _name(r) == account.account] if account.account else rows
        if len(named) != 1:
            # Not resolvable yet (renamed before it had an id, or several unnamed accounts): read by name.
            return account, None
        row = named[0]
    resolved = account.with_connection(str(row["connectionId"]), _name(row))
    if resolved.account is None and len(rows) > 1:
        raise AccountGone(Failure.refused, f"Name this {account.app} account so its watcher can address it: "
                                           f"hermes connectors rename {account.app} <name> --to <new-name>")
    return resolved, (resolved if resolved.entry != account.entry else None)
