"""Per-account watch consent: ``tools.connectors.watch`` in the profile's config.yaml.

A list of account identifiers, empty by default (nothing is watched until the user says so):
``<app>`` (the app's only hosted account), ``<app>/<account name>`` (one of several), or
``mcp:<server>`` (an MCP server configured in this profile). Profiles never share it: it is read
from whichever profile's config the caller's scope binds.

A hosted entry carries the account's stable Portal connection id once Hermes knows it
(``<app>[/<name>]@<connection id>``). Its key, which names the account's queue rows, cursor and
watcher job, is then ``<app>@<connection id>``, so renaming the account keeps it watched; the name
part is only a label, refreshed by the watcher. An entry without the id is keyed by its name until
the watcher resolves it (:func:`rekey`).
"""

from __future__ import annotations

import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional

__all__ = ["WatchAccount", "account_labels", "rekey", "set_watching", "watched_accounts"]

_MCP_PREFIX = "mcp:"
_PART = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SERVER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_CONNECTION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


@dataclass(frozen=True)
class WatchAccount:
    """One watched account. ``app`` is the hosted connector slug; for MCP it is resolved per tick
    from the tools the server exposes, so it is None here."""

    key: str
    app: Optional[str]
    account: Optional[str] = None
    mcp_server: Optional[str] = None
    connection_id: Optional[str] = None

    @property
    def label(self) -> str:
        """How the user names it: ``<app>/<name>``, ``<app>`` or ``mcp:<server>`` (never the id)."""
        if self.app is None:
            return self.key
        return f"{self.app}/{self.account}" if self.account else self.app

    @property
    def entry(self) -> str:
        """The config entry that stores this account."""
        return f"{self.label}@{self.connection_id}" if self.connection_id else self.label

    def with_connection(self, connection_id: str, name: Optional[str]) -> WatchAccount:
        """This account keyed by its stable connection id, labelled with its current name."""
        return WatchAccount(key=f"{self.app}@{connection_id}", app=self.app, account=name or None,
                            connection_id=connection_id)

    @classmethod
    def parse(cls, raw: str) -> WatchAccount:
        text = str(raw or "").strip()
        if text.lower().startswith(_MCP_PREFIX):
            server = text[len(_MCP_PREFIX):]
            if not _SERVER.match(server):
                raise ValueError(f"{text!r} is not an MCP server name (expected mcp:<server>).")
            return cls(key=f"{_MCP_PREFIX}{server}", app=None, mcp_server=server)
        named, _, connection = text.partition("@")
        app, _, account = named.lower().partition("/")
        if not _PART.match(app) or (account and not _PART.match(account)) or (
                connection and not _CONNECTION.match(connection)):
            raise ValueError(f"{text!r} is not an account. Use <app>, <app>/<account name> or mcp:<server>.")
        if connection:
            return cls(key=f"{app}@{connection}", app=app, account=account or None, connection_id=connection)
        return cls(key=f"{app}/{account}" if account else app, app=app, account=account or None)


def _watch_list(cfg: dict) -> list:
    tools = cfg.get("tools")
    connectors = tools.get("connectors") if isinstance(tools, dict) else None
    value = connectors.get("watch") if isinstance(connectors, dict) else None
    return list(value) if isinstance(value, list) else []


def _key_of(raw: str) -> Optional[str]:
    try:
        return WatchAccount.parse(raw).key
    except ValueError:
        return None


def watched_accounts() -> list[WatchAccount]:
    """The accounts this profile agreed to have watched; unparseable entries are skipped."""
    from hermes_cli.config import load_config_readonly

    accounts: list[WatchAccount] = []
    for raw in _watch_list(load_config_readonly() or {}):
        try:
            account = WatchAccount.parse(raw)
        except ValueError:
            continue
        if account.key not in {a.key for a in accounts}:
            accounts.append(account)
    return accounts


def account_labels() -> dict[str, str]:
    """Key -> the user's name for it (``gmail@conn_1`` -> ``gmail/work``), read once per operation
    that shows queue rows or events; a key no longer watched shows as itself."""
    return {a.key: a.label for a in watched_accounts()}


_WATCH_LIST_HOLDER = threading.local()


@contextmanager
def _watch_list_update() -> Iterator[None]:
    """Hold the profile's watch-list lock across one read-change-save, so a watcher renaming its
    entry and the user adding another (two processes, or two threads) never save over each other."""
    from hermes_cli.auth import _file_lock
    from hermes_cli.config import get_config_path

    path = get_config_path()
    with _file_lock(path.with_name(path.name + ".watch.lock"), _WATCH_LIST_HOLDER, 15.0,
                    f"Timed out waiting for the watch list lock ({path})"):
        yield


def set_watching(account: WatchAccount, on: bool) -> bool:
    """Add or remove ``account`` from the watch list; True when the list changed. Turning off also
    matches an entry by its label, so ``gmail/work off`` stops an id-keyed ``gmail/work@...``."""
    from hermes_cli.config import read_raw_config

    with _watch_list_update():
        cfg = read_raw_config()
        current = [str(item) for item in _watch_list(cfg)]
        # Compare parsed keys, so every spelling watched_accounts() accepts (case, spaces) can be turned off.
        matches = [item for item in current if _key_of(item) == account.key
                   or (not on and _label_of(item) == account.label and account.app is not None)]
        if bool(matches) == on:
            return False
        _save_watch_list(cfg, current + [account.entry] if on else [item for item in current if item not in matches])
    return True


def rekey(old: WatchAccount, new: WatchAccount) -> bool:
    """Replace ``old``'s entry with ``new``'s (a resolved connection id, or a renamed label);
    True when it changed. A no-op when ``old`` is no longer watched (consent withdrawn meanwhile)."""
    from hermes_cli.config import read_raw_config

    with _watch_list_update():
        cfg = read_raw_config()
        current = [str(item) for item in _watch_list(cfg)]
        if not any(_key_of(item) == old.key for item in current):
            return False
        updated = [new.entry if _key_of(item) == old.key else item for item in current]
        if updated == current:
            return False
        _save_watch_list(cfg, list(dict.fromkeys(updated)))
    return True


def _label_of(raw: str) -> Optional[str]:
    try:
        return WatchAccount.parse(raw).label
    except ValueError:
        return None


def _save_watch_list(cfg: dict, updated: list[str]) -> None:
    from hermes_cli.config import save_config

    raw_tools = cfg.get("tools")
    tools: dict[str, Any] = raw_tools if isinstance(raw_tools, dict) else {}
    raw_connectors = tools.get("connectors")
    # ``tools.connectors: false`` is the bool short form of ``enabled``; keep its meaning.
    connectors: dict[str, Any] = (raw_connectors if isinstance(raw_connectors, dict)
                                  else {} if raw_connectors is None else {"enabled": bool(raw_connectors)})
    connectors["watch"] = updated
    tools["connectors"] = connectors
    cfg["tools"] = tools
    save_config(cfg)
