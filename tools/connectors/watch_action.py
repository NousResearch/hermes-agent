"""``manage_connections`` action ``watch``: the user asked Hermes to keep an eye on an app.

Each target goes through ``awareness.watch_setup``: the built-in watcher or one Hermes writes with
read-only tools, an approval card in plain words (the existing approval prompt every surface renders;
no surface that can show it, no watch), and only on approve the watch itself. A hosted account is
keyed by its connection id first, as ``hermes connectors watch`` does.
"""

from __future__ import annotations

import json
from typing import Any

from awareness.accounts import AccountGone, addressed_connection
from awareness.consent import WatchAccount, main_profile_refusal
from awareness.watch_setup import Card, setup_from_chat
from tools.connectors.targets import HostedTarget
from tools.registry import tool_error

__all__ = ["run_watch_action"]


def _ask(card: Card) -> bool:
    from approval.prompt import request_elicitation_consent

    return request_elicitation_consent(card.message, card.description, surface="awareness-watch",
                                       title=card.title) == "accept"


def _account(target: HostedTarget | str) -> WatchAccount:
    if isinstance(target, str):
        return WatchAccount.parse(f"mcp:{target}")
    account = WatchAccount.parse(f"{target.name}/{target.alias}" if target.alias else target.name)
    connection = addressed_connection(target.name, account.account)
    return account.with_connection(connection, account.account) if connection else account


def run_watch_action(managed: list[HostedTarget], mcp: list[str]) -> str:
    if refusal := main_profile_refusal():
        return tool_error(refusal)
    results = []
    for target in [*managed, *mcp]:
        try:
            account = _account(target)
        except (ValueError, AccountGone) as exc:
            results.append({"watch": str(getattr(target, "name", target)), "status": "not_set_up", "reason": str(exc)})
            continue
        results.append(setup_from_chat(account, _ask))
    return json.dumps({"results": results}, ensure_ascii=False)
