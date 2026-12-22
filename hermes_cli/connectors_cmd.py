"""``hermes connectors``: list, connect, rename and remove hosted connector accounts, and turn apps on or
off for one profile (agent)."""

from __future__ import annotations

import re
import sys
import time
from typing import Any, Callable, NoReturn

_POLL_SECONDS = 2.0
_DONE_STATES = frozenset({"connected", "skipped", "failed", "expired", "not_connected"})
_SIGN_IN = "Run `hermes auth upgrade` to sign in."


class _CommandError(Exception):
    """A user-facing failure: the message is printed and the command exits 1."""


def _fail(message: str) -> NoReturn:
    raise _CommandError(message)


def _valid_alias(alias: str) -> str:
    from tools.connectors.targets import ALIAS_PATTERN

    if not re.match(ALIAS_PATTERN, alias):
        _fail(f"Invalid name {alias!r}. Use 1 to 32 lowercase letters, digits or hyphens, "
              "starting with a letter or digit.")
    return alias


def _account_name(row: dict[str, Any]) -> str:
    return str(row.get("alias") or row.get("label") or row.get("connectionId") or "")


def _display_name(row: dict[str, Any]) -> str:
    return row["alias"] if row.get("alias") else f"{row.get('label') or row.get('connectionId')} (unnamed)"


def _app_accounts(app: str) -> list[dict[str, Any]]:
    from tools.connectors.portal.client import PortalConnectorClient

    return [r for r in PortalConnectorClient().list_accounts() if str(r.get("connector", "")).lower() == app]


def _names_hint(app: str, rows: list[dict[str, Any]]) -> str:
    names = sorted({_account_name(r) for r in rows})
    return f"Its accounts are: {', '.join(names)}." if names else f"You have no {app} account."


def _match_named(app: str, rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    matches = [r for r in rows if r.get("alias") == name] or [
        r for r in rows if not r.get("alias") and r.get("label") == name]
    if len(matches) != 1:
        what = "No" if not matches else "More than one"
        _fail(f"{what} {app} account is called {name!r}. {_names_hint(app, rows)}")
    return matches[0]


def _list(args) -> int:
    from tools.connectors.managed import managed_client

    rows = managed_client(creates_guest=True).list_connectors()
    if not rows:
        print("No connectors are available.")
        return 0
    width = max(len(str(r.get("connector", ""))) for r in rows)
    for row in sorted(rows, key=lambda r: str(r.get("connector", ""))):
        state = "connected" if row.get("connected") else "not connected"
        if row.get("enabled") is False:
            state += ", off for this agent"
        print(f"{str(row.get('connector', '')).ljust(width)}  {state}")
    return 0


def _accounts(args) -> int:
    from tools.connectors.portal.client import PortalConnectorClient

    app = (args.app or "").strip().lower()
    rows = [r for r in PortalConnectorClient().list_accounts()
            if not app or str(r.get("connector", "")).lower() == app]
    retired = [r for r in rows if r.get("disabled")]
    shown = rows if args.all else [r for r in rows if not r.get("disabled")]
    if not shown and not retired:
        print(f"You have no {app} account." if app else "You have no connected accounts.")
        return 0
    table = [(str(r.get("connector", "")), _display_name(r), str(r.get("status", "")) + (" (retired)" if r.get("disabled") else ""))
             for r in sorted(shown, key=lambda r: (str(r.get("connector", "")), _account_name(r)))]
    if table:
        app_width = max(len(row[0]) for row in table)
        name_width = max(len(row[1]) for row in table)
        for connector, name, status in table:
            print(f"{connector.ljust(app_width)}  {name.ljust(name_width)}  {status}")
    if retired and not args.all:
        print(f"{len(retired)} retired (use --all to list)")
    return 0


def _wait_for_link(start, app: str) -> dict[str, Any]:
    """Poll the operation until its one target settles; returns the last target snapshot."""
    printed_url = False
    while True:
        snapshot = start.operation.snapshot()
        target = snapshot["targets"][0]
        url = target.get("connect_url")
        if url and not printed_url:
            print(url, flush=True)
            print("Open this link in your browser to finish.", flush=True)
            printed_url = True
        if target.get("state") in _DONE_STATES or snapshot.get("settled_at") is not None:
            return target
        if time.time() >= start.operation.deadline_at:
            return target
        time.sleep(_POLL_SECONDS)


def _report_connect(app: str, alias: str | None, target: dict[str, Any]) -> int:
    from tools.tool_labels import app_title

    state = target.get("state")
    if state == "connected":
        if alias:
            print(f"{app_title(app)} account {alias} is connected. "
                  f"Rename it anytime: hermes connectors rename {app} {alias} --to <new-name>")
        else:
            print(f"{app_title(app)} is connected.")
        return 0
    if state == "skipped":
        print(f"Skipped connecting {app_title(app)}.")
        return 0
    detail = target.get("detail") or f"{app_title(app)} did not finish connecting."
    print(detail, file=sys.stderr)
    return 1


def _connect(args) -> int:
    from tools.connectors import account, live
    from tools.connectors.contract import SettleReason

    app = args.app.strip().lower()
    if args.reconnect:
        # A repair is addressed by the account's id, which also reaches an unnamed account.
        row = _pick_account(app, args.alias)
        alias, name = None, _account_name(row)
        if row.get("status") == "active" and not args.force:
            # A repair of a working account would only replace its sign-in.
            print(f"{app} account {name} is connected. Nothing to repair; pass --force to sign in again.")
            return 0
        start = account.find_or_start_operation([app], action="reconnect", profile_home=None,
                                                repair_id=row["connectionId"])
    else:
        alias = _valid_alias(args.alias) if args.alias else None
        name = alias
        start = account.find_or_start_operation([app], action="connect", profile_home=None, alias=alias)
    try:
        account.wait_for_prepare(start)
        if start.failed:
            _fail(f"Could not start connecting {app}. Try again in a moment.")
        target = _wait_for_link(start, app)
    except KeyboardInterrupt:
        # The operation would otherwise stay open and block the next connect of this app.
        start.operation.settle(SettleReason.continue_)
        live.close(start.operation)
        print("\nStopped waiting.")
        return 130
    return _report_connect(app, name, target)


def _rename(args) -> int:
    from tools.connectors.gateway.errors import GatewayUnavailable, IdempotencyConflict, ToolGatewayError
    from tools.connectors.portal.client import PortalConnectorClient

    app = args.app.strip().lower()
    new = _valid_alias(args.to)
    row = _match_named(app, _app_accounts(app), args.name)
    try:
        PortalConnectorClient().rename_account(row["connectionId"], new)
    except IdempotencyConflict:
        _fail(f"The name {new} is already used by another {app} account.")
    except GatewayUnavailable as exc:
        if exc.code == "connection_not_found":
            _fail("That account no longer exists.")
        _fail("This Nous Portal cannot rename connector accounts yet.")
    except ToolGatewayError as exc:
        if exc.status == 405:
            _fail("This Nous Portal cannot rename connector accounts yet.")
        raise
    print(f"Renamed {app} account {args.name} to {new}.")
    return 0


def _pick_account(app: str, alias: str | None, *, retired: bool = False) -> dict[str, Any]:
    """``retired``: a retired account may be picked by name (removal); a repair never targets one."""
    rows = _app_accounts(app)
    if alias:
        return _match_named(app, [r for r in rows if retired or not r.get("disabled")], alias)
    live_rows = [r for r in rows if not r.get("disabled")]
    if len(live_rows) == 1:
        return live_rows[0]
    if not live_rows:
        _fail(f"You have no {app} account.")
    _fail(f"You have more than one {app} account. Pass --alias to pick one. {_names_hint(app, live_rows)}")


def _disconnect(args) -> int:
    from tools.connectors.portal.client import PortalConnectorClient

    app = args.app.strip().lower()
    row = _pick_account(app, args.alias, retired=True)
    name = _account_name(row)
    if not args.yes:
        if not sys.stdin.isatty():
            _fail("Refusing to remove an account without confirmation. Pass --yes to confirm.")
        answer = input(f"Remove {app} account {name}? This signs Hermes out of it. [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print("Nothing removed.")
            return 0
    PortalConnectorClient().delete_account(row["connectionId"])
    print(f"Removed {app} account {name}.")
    return 0


def _set_allowed(args, allowed: bool) -> int:
    from tools.connectors.gateway.config import set_connector_allowed
    from tools.connectors.portal.client import validate_slug
    from tools.connectors.portal.errors import InvalidConnectorSlug

    app = args.app.strip().lower()
    try:
        validate_slug(app)
    except InvalidConnectorSlug:
        _fail(f"Invalid app name {args.app!r}.")
    set_connector_allowed(app, allowed)
    print(f"{app} is now {'on' if allowed else 'off'} for this agent. Other agents are unchanged.")
    return 0


_BROKEN = frozenset({"failed", "expired", "revoked"})
_LAYER_NAMES = {"org": "Organization policy", "role": "Role policy", "member": "Your own policy"}


def _read(fetch: Callable[[], Any]) -> Any:
    """One read for ``explain``; a failed read is None (shown as unknown), a missing sign-in still raises."""
    from tools.connectors.gateway.errors import GatewayAuthError, ToolGatewayError

    try:
        return fetch()
    except GatewayAuthError:
        raise
    except ToolGatewayError:
        return None


def _explain_policy(app: str, tool: str, hints: list[str] | None, policy: Any) -> str:
    """Print each layer that blocks or cannot be judged; returns "org" (a non-member layer blocks), "member",
    "unknown" or "allows"."""
    from tools.connectors.portal.policy import explain_layers

    if policy is None:
        print("  Policy:   unknown (the policy could not be read)")
        return "unknown"
    verdicts = explain_layers(policy.layers, app, tool, hints)
    for kind, layer_id, verdict, reason in verdicts:
        if verdict != "allows":
            name = _LAYER_NAMES[kind] + (f" {layer_id}" if layer_id else "")
            print(f"  Policy:   {'blocked' if verdict == 'blocks' else 'unknown'}: {name}: {reason}")
    blockers = {kind for kind, _id, verdict, _reason in verdicts if verdict == "blocks"}
    if blockers:
        return "member" if blockers == {"member"} else "org"
    if any(row[2] == "unknown" for row in verdicts):
        return "unknown"
    print("  Policy:   allowed")
    return "allows"


def _explain_account(app: str, alias: str | None) -> set[str] | None:
    from agent.redact import redact_sensitive_text
    from tools.connectors.portal.client import PortalConnectorClient

    rows = _read(PortalConnectorClient().list_accounts)
    if rows is None:
        print("  Account:  unknown (accounts could not be read)")
        return None
    rows = [r for r in rows if str(r.get("connector", "")).lower() == app and not r.get("disabled")]
    if alias:
        rows = [_match_named(app, rows, alias)]
    if not rows:
        print("  Account:  not connected")
        return {"not_connected"}
    for row in rows:
        reason = redact_sensitive_text(str(row.get("statusReason") or ""), force=True)
        print(f"  Account:  {_account_name(row)}: {row.get('status', 'unknown')}" + (f" ({reason})" if reason else ""))
    return {str(row.get("status")) for row in rows}


def _explain(args) -> int:
    """Why one named action can or cannot run: policy, account and provider grant, each on its own line.
    Read-only: nothing on the portal or the provider changes, and no token is shown."""
    from tools.connectors.gateway.config import connector_allowed
    from tools.connectors.portal.client import PortalConnectorClient
    from tools.tool_labels import app_title

    app, tool = args.app.strip().lower(), args.action.strip()
    client = PortalConnectorClient()
    listing = _read(lambda: client.tools(app))
    found = next((t for t in listing.tools if t.slug == tool), None) if listing is not None else None
    if listing is not None and found is None:
        names = ", ".join(sorted(t.slug for t in listing.tools)[:8])
        _fail(f"{app_title(app)} has no action called {tool!r}." + (f" Some of its actions: {names}." if names else ""))
    print(f"{app_title(app)} {tool}")
    if not connector_allowed(app):
        print("  Agent:    off for this agent (hermes connectors enable " + app + ")")
    policy = _explain_policy(app, tool, list(found.hints) if found else None, _read(client.policy))
    statuses = _explain_account(app, args.alias)
    needs = f"{found.facet} access" if found and found.facet != "unclassified" else "unknown access"
    print(f"  Provider: unknown: Hermes cannot see which permissions {app_title(app)} granted (this action needs {needs})")
    if policy == "org":
        print("Next: ask your organization admin. Reconnecting the account will not lift a policy block.")
    elif policy == "member":
        print("Next: your own policy turns this off; turn it back on in Desktop under Connectors.")
    elif statuses and statuses & (_BROKEN | {"not_connected"}):
        verb = "connect " + app if statuses == {"not_connected"} else f"connect {app} --reconnect"
        print(f"Next: the account needs signing in again: hermes connectors {verb}")
    elif policy == "unknown" or statuses is None:
        print("Next: some answers are unknown; try again when the portal is reachable.")
    return 0


# Local profile settings: no sign-in needed.
_LOCAL_ACTIONS: dict[str, Callable[[Any], int]] = {
    "enable": lambda args: _set_allowed(args, True),
    "disable": lambda args: _set_allowed(args, False),
}


_ACTIONS: dict[str, Callable[[Any], int]] = {
    "list": _list,
    "ls": _list,
    "accounts": _accounts,
    "connect": _connect,
    "rename": _rename,
    "disconnect": _disconnect,
    "explain": _explain,
}


def cmd_connectors(args) -> int:
    from tools.connectors import connectors_available
    from tools.connectors.gateway.errors import GatewayAuthError, ToolGatewayError

    action = getattr(args, "connectors_action", None) or "list"
    handler = _ACTIONS.get(action) or _LOCAL_ACTIONS.get(action)
    if handler is None:
        print(f"Unknown connectors action: {args.connectors_action}", file=sys.stderr)
        return 2
    if action not in _LOCAL_ACTIONS and not connectors_available():
        print(f"Connectors are not available. {_SIGN_IN}", file=sys.stderr)
        return 1
    try:
        return handler(args)
    except _CommandError as exc:
        print(str(exc), file=sys.stderr)
    except GatewayAuthError:
        print(_SIGN_IN, file=sys.stderr)
    except ToolGatewayError as exc:
        print(str(exc), file=sys.stderr)
    return 1
