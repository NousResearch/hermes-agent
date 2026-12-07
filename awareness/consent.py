"""Per-account watch consent: ``tools.connectors.watch`` in the profile's config.yaml.

A list of account identifiers, empty by default (nothing is watched until the user says so):
``<app>`` (the app's only hosted account), ``<app>/<account name>`` (one of several), or
``mcp:<server>`` (an MCP server configured in this profile). Profiles never share it: it is read
from whichever profile's config the caller's scope binds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

__all__ = ["WatchAccount", "set_watching", "watched_accounts"]

_MCP_PREFIX = "mcp:"
_PART = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SERVER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


@dataclass(frozen=True)
class WatchAccount:
    """One watched account. ``app`` is the hosted connector slug; for MCP it is resolved per tick
    from the tools the server exposes, so it is None here."""

    key: str
    app: Optional[str]
    account: Optional[str] = None
    mcp_server: Optional[str] = None

    @classmethod
    def parse(cls, raw: str) -> WatchAccount:
        text = str(raw or "").strip()
        if text.lower().startswith(_MCP_PREFIX):
            server = text[len(_MCP_PREFIX):]
            if not _SERVER.match(server):
                raise ValueError(f"{text!r} is not an MCP server name (expected mcp:<server>).")
            return cls(key=f"{_MCP_PREFIX}{server}", app=None, mcp_server=server)
        app, _, account = text.lower().partition("/")
        if not _PART.match(app) or (account and not _PART.match(account)):
            raise ValueError(f"{text!r} is not an account. Use <app>, <app>/<account name> or mcp:<server>.")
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


def set_watching(account: WatchAccount, on: bool) -> bool:
    """Add or remove ``account`` from the watch list; True when the list changed."""
    from hermes_cli.config import read_raw_config, save_config

    cfg = read_raw_config()
    current = [str(item) for item in _watch_list(cfg)]
    # Compare parsed keys, so every spelling watched_accounts() accepts (case, spaces) can be turned off.
    matches = [item for item in current if _key_of(item) == account.key]
    if bool(matches) == on:
        return False
    updated = current + [account.key] if on else [item for item in current if item not in matches]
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
    return True
