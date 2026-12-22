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

__all__ = ["AccountGone", "active_connection_ids", "confirm_addressed", "readable", "resolve_for_tick"]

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


def _off_for_agent(app: str) -> Optional[AccountGone]:
    from tools.connectors.gateway import config as gateway_config

    if gateway_config.connector_allowed(app):
        return None
    return AccountGone(Failure.refused, f"The {app} app is turned off for this agent (hermes connectors enable {app}).")


def resolve_for_tick(account: WatchAccount) -> tuple[WatchAccount, Optional[WatchAccount]]:
    """``(account to read, entry to store)``: the account keyed by its connection id and named as the
    Portal names it now. The second item is the consent entry to write when it differs (a legacy
    name-keyed entry gaining its id, or a rename), else None. MCP accounts pass through.

    Every read of a watched account goes through here (:func:`readable`), so the same rules hold for
    all of them: the app is on for this agent; a hosted account is its connection, never its name (a
    reconnect under the same name is not it); and the name the read is addressed by (the read path
    takes an alias) reaches exactly that connection now. A name-only entry is bound to its connection
    only when exactly one active account carries the name; otherwise nothing is read."""
    if account.app is None:
        return account, None
    if (off := _off_for_agent(account.app)) is not None:
        raise off
    every = _portal_accounts(account.app, retired=True)
    rows = [r for r in every if not r.get("disabled")]
    if account.connection_id:
        row = next((r for r in rows if str(r.get("connectionId")) == account.connection_id), None)
        # A reconnect retires the connection and ends its watch at the Portal: the new connection, even
        # under the same name, is watched only on the user's own new consent.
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
            raise AccountGone(Failure.refused, f"No single {account.app} account is named {account.account!r} now, so "
                                               f"Hermes cannot tell which one you agreed to watch; turn watching on "
                                               f"for the one you mean: hermes connectors watch {account.app}/<name> on")
        row = named[0]
    resolved = account.with_connection(str(row["connectionId"]), _name(row))
    same_name = [r for r in rows if _name(r) == resolved.account] if resolved.account is not None else rows
    if len(same_name) != 1:
        # The read is addressed by name: it must reach this connection and no other.
        if resolved.account is None:
            raise AccountGone(Failure.refused, f"Name this {account.app} account so its watcher can address it: "
                                               f"hermes connectors rename {account.app} <name> --to <new-name>")
        raise AccountGone(Failure.refused, f"Several {account.app} accounts are named {resolved.account!r}; rename "
                                           f"one so Hermes reads only the one you agreed to watch.")
    return resolved, (resolved if resolved.entry != account.entry else None)


def confirm_addressed(account: WatchAccount) -> None:
    """After a read: raise :class:`AccountGone` unless the name the read was addressed by still reaches
    ``account``'s connection. The gateway takes only a name, so a reconnect that moved the name to a
    new connection while a watcher was paging (or between two reads of one rebuild) would otherwise
    hand back the new account's data as the watched one's. A connection never gets its name back once
    retired, so the name reaching it after the read means the read reached it too. MCP accounts and
    accounts not bound to a connection pass (nothing to confirm)."""
    if account.app is None or not account.connection_id:
        return
    if addressed_connection(account.app, account.account) != account.connection_id:
        raise AccountGone(Failure.not_signed_in, f"{account.label} no longer reaches the connection you agreed to "
                                                 f"watch; nothing read from it was kept.")


def readable(account: WatchAccount) -> WatchAccount:
    """The watched account as a read must address it now (:func:`resolve_for_tick`'s rules), without
    changing what is stored: a name-only entry is bound by its watcher's own tick, never here.
    Raises :class:`AccountGone` when it cannot be read as the account the user agreed to."""
    if account.app is not None and not account.connection_id:
        raise AccountGone(Failure.refused, f"{account.label} is not bound to a connection yet; its watcher binds it on "
                                           f"its next check.")
    return resolve_for_tick(account)[0]
