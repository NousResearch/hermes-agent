"""``hermes connectors``: list, connect, rename and remove hosted connector accounts, turn apps on or
off for one profile (agent); ``call`` runs one read-only app tool for a check script and prints its
JSON result; ``watch`` turns an account's change watcher on or off."""

from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass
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
    watched = _watched_keys()
    width = max(len(str(r.get("connector", ""))) for r in rows)
    for row in sorted(rows, key=lambda r: str(r.get("connector", ""))):
        app = str(row.get("connector", ""))
        state = "connected" if row.get("connected") else "not connected"
        if row.get("enabled") is False:
            state += ", off for this agent"
        watching = _watched_labels(app)
        print(f"{app.ljust(width)}  {state.ljust(13)}  {'watching ' + ', '.join(watching) if watching else ''}".rstrip())
    for key in sorted(k for k in watched if k.startswith("mcp:")):
        print(f"{key.ljust(width)}  {'mcp server'.ljust(13)}  watching")
    return 0


def _watched_keys() -> list[str]:
    """Keys of the watched accounts: ``gmail@conn_1`` (by connection id), ``gmail/work`` or ``gmail``
    (saved by name), ``mcp:mail``."""
    from awareness.consent import watched_accounts

    return [account.key for account in watched_accounts()]


def _watched_labels(app: str) -> list[str]:
    """The app's watched accounts as the list says "watching": never a legacy grant an exact stop
    disqualified (it reads nothing until the user watches again)."""
    from awareness.consent import watched_accounts
    from awareness.watch_jobs import stands_aside

    return sorted({a.label for a in watched_accounts() if a.app == app and not stands_aside(a.key)})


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
    watched = set(_watched_keys())
    table = [(str(r.get("connector", "")), _display_name(r), str(r.get("status", "")) + (" (retired)" if r.get("disabled") else ""),
              "watching" if _is_watched(r, watched) else "")
             for r in sorted(shown, key=lambda r: (str(r.get("connector", "")), _account_name(r)))]
    if table:
        app_width = max(len(row[0]) for row in table)
        name_width = max(len(row[1]) for row in table)
        status_width = max(len(row[2]) for row in table)
        for connector, name, status, watching in table:
            print(f"{connector.ljust(app_width)}  {name.ljust(name_width)}  {status.ljust(status_width)}  {watching}".rstrip())
    if retired and not args.all:
        print(f"{len(retired)} retired (use --all to list)")
    return 0


def _is_watched(row: dict[str, Any], watched: set[str]) -> bool:
    """An entry with a connection id matches only that connection (a new account reusing a removed
    one's name is not watched); a name-keyed entry matches by name as watching saves it (lowercase),
    unless an exact stop disqualified it (it reads nothing until the user watches again)."""
    from awareness.watch_jobs import stands_aside

    app = str(row.get("connector", "")).lower()
    if row.get("connectionId") and f"{app}@{row['connectionId']}" in watched:
        return True
    named = [app, f"{app}/{str(row['alias']).lower()}" if row.get("alias") else ""]
    return any(key in watched and not stands_aside(key) for key in named if key)


_NOT_SIGNED_IN_WATCH = ("Not signed in to Nous Portal: the watcher will report itself broken until you sign in "
                        "(hermes auth upgrade) and connect the account.")


class WatchRefused(Exception):
    """A watch the user asked for that Hermes will not set; the message says why. ``usage`` marks a
    malformed request (the CLI's exit status 2) rather than one the account state refused (1)."""

    def __init__(self, message: str, *, usage: bool = False) -> None:
        super().__init__(message)
        self.usage = usage


@dataclass(frozen=True)
class WatchChange:
    """What :func:`set_account_watch` did: the account as stored, whether consent changed, the
    watcher job (on), and a warning the caller shows (consent saved before signing in)."""

    account: Any
    on: bool
    changed: bool
    job_id: str | None = None
    warning: str | None = None
    # Nous Portal set up change notifications for this account (how it delivers them), when it did.
    push: str | None = None
    # Off only: what the Portal answered the unwatch (awareness.push WITHDRAWN | CLEANUP_PENDING | UNCONFIRMED).
    portal: str | None = None


def _hosted_watch_check(app: str, name: str | None, connection_id: str | None = None) -> dict[str, Any] | None:
    """A signed-in profile may only watch an account it has, addressed the way reads address it.
    Returns its Portal row (None when not signed in), whose connection id keys the watch."""
    from tools.connectors import connectors_available
    from tools.connectors.gateway.errors import GatewayAuthError

    try:
        rows = [r for r in _app_accounts(app) if not r.get("disabled")] if connectors_available() else None
    except GatewayAuthError:
        rows = None
    if rows is None:
        # Consent is the user's to give before signing in; the watcher reports itself broken until then.
        return None
    if connection_id:
        row = next((r for r in rows if str(r.get("connectionId")) == connection_id), None)
        if row is None:
            _fail(f"This {app} account is not connected. Connect it again: hermes connectors connect {app}")
        if len(rows) > 1 and not row.get("alias"):
            _fail(f"Name this account first, so its watcher can address it: "
                  f"hermes connectors rename {app} {_account_name(row)} --to <new-name>")
        return row
    if name:
        row = _match_named(app, rows, name)
        if not row.get("alias"):
            _fail(f"Name this account first, so its watcher can address it: "
                  f"hermes connectors rename {app} {name} --to <new-name>")
        return row
    if not rows:
        _fail(f"You have no {app} account. Connect one: hermes connectors connect {app}")
    if len(rows) > 1:
        _fail(f"You have more than one {app} account. Watch one by name, for example "
              f"{app}/{_account_name(rows[0])}. {_names_hint(app, rows)}")
    return rows[0]


def _with_connection(account, row: dict[str, Any] | None):
    """``account`` keyed by the Portal row's stable connection id, when there is one."""
    if row is None or not row.get("connectionId"):
        return account
    return account.with_connection(str(row["connectionId"]), str(row.get("alias") or "") or None)


def _cadence(account, job_id: object) -> str:
    """How often Hermes actually looks at ``account``: its change feed on the watcher's schedule, or,
    for an account with none (an app without a built-in watcher, an MCP server exposing no feed tool),
    the check-in's own limits. An MCP server is asked which it is (connecting it, as its watcher would);
    one that cannot be reached yet is described both ways."""
    from awareness.checkin import MAX_PER_DAY, SPACING
    from awareness.pull import NoFeed, WatcherBroken, definition_for
    from awareness.watch_jobs import WATCH_SCHEDULE

    feed = f"checks it {WATCH_SCHEDULE} (scheduled job {job_id})"
    checkin = (f"checks in on it at most {MAX_PER_DAY} times a day, at least {int(SPACING.total_seconds() // 3600)} "
               f"hours apart, outside your quiet hours")
    try:
        definition_for(account)
    except NoFeed:
        return checkin
    except WatcherBroken:
        return f"{feed} once it can read its change feed; if it has none, Hermes {checkin}"
    return feed


def set_account_watch(text: str, on: bool, *, exact: bool = False) -> WatchChange:
    """Turn watching of one account on or off: the one consent path the CLI and the Desktop's
    ``awareness.watch.set`` both run. ``text`` is ``<app>``, ``<app>/<name>``, ``<app>@<connection
    id>`` or ``mcp:<server>``. ``exact`` (off only): remove just the stored grant spelled ``text``.
    Raises :class:`WatchRefused` with the user-facing reason."""
    from awareness.consent import WatchAccount, main_profile_refusal, watched_accounts
    from awareness.watch_jobs import start_watching, stop_watching
    from awareness.watchers import DEFINITIONS
    from tools.connectors.gateway.errors import ToolGatewayError
    from tools.connectors.read_allowlist import READ_ALLOWLIST

    try:
        account = WatchAccount.parse(text)
    except ValueError as exc:
        raise WatchRefused(str(exc), usage=True) from exc
    if not on:
        changed, portal = stop_watching(account, report=True, exact=exact)
        return WatchChange(account=account, on=False, changed=changed, portal=portal)
    if refusal := main_profile_refusal():
        raise WatchRefused(refusal)
    warning = None
    if account.app is not None:
        if account.app not in DEFINITIONS and account.app not in READ_ALLOWLIST:
            raise WatchRefused(f"Hermes cannot read {account.app} yet, so it cannot watch it. Watchable apps: "
                               f"{', '.join(sorted({*DEFINITIONS, *READ_ALLOWLIST}))}, and MCP servers "
                               f"(mcp:<server>).", usage=True)
        try:
            row = _hosted_watch_check(account.app, account.account, account.connection_id)
        except (_CommandError, ToolGatewayError) as exc:
            raise WatchRefused(str(exc)) from exc
        warning = _NOT_SIGNED_IN_WATCH if row is None else None
        account = _with_connection(account, row)
    before = {a.key for a in watched_accounts()}
    job, push = start_watching(account)
    return WatchChange(account=account, on=True, changed=account.key not in before, job_id=str(job["id"]),
                       warning=warning, push=push or None)


def _print_watching(account, job_id: object, push: object = None) -> None:
    from awareness.watch_jobs import WATCH_SCHEDULE

    how = _cadence(account, job_id)
    print(f"Watching {account.label}: Hermes {how}, reads only, and "
          f"wakes the agent only for what needs you (hermes awareness status). "
          f"Stop: hermes connectors watch {account.label} off")
    if push:
        # Registered, not yet proven: only a delivered change shows push works (hermes awareness status).
        print(f"Nous Portal also set up change notifications for it ({push}); Hermes keeps checking "
              f"{WATCH_SCHEDULE} either way.")


def _watch(args) -> int:
    from awareness.push import CLEANUP_PENDING, UNCONFIRMED

    on = args.state == "on"
    try:
        change = set_account_watch(args.account, on)
    except WatchRefused as exc:
        print(str(exc), file=sys.stderr)
        return 2 if exc.usage else 1
    label = change.account.label
    if change.warning:
        print(change.warning, file=sys.stderr)
    if on:
        _print_watching(change.account, change.job_id, change.push)
        return 0
    print(f"Stopped watching {label}." if change.changed else f"{label} was not watched.")
    if change.portal == CLEANUP_PENDING:
        print("Nous Portal stopped watching it; it is still removing the app's change notifications and "
              "finishes on its own.")
    elif change.portal == UNCONFIRMED:
        print("Nous Portal has not confirmed it stopped watching yet; Hermes keeps asking until it does.")
    return 0


def _offer_watch(app: str, alias: str | None, choice: bool | None) -> None:
    """After a connect: watch only on an explicit yes (asked on a terminal, default no); never offered
    in a named profile (only main Hermes watches)."""
    from awareness.consent import main_profile_refusal
    from awareness.watchers import DEFINITIONS

    from tools.connectors.read_allowlist import READ_ALLOWLIST

    if (app not in DEFINITIONS and app not in READ_ALLOWLIST) or choice is False or main_profile_refusal():
        return
    if choice is None:
        if not sys.stdin.isatty():
            return
        answer = input("Let Hermes watch this account? It checks it for changes, reads only, "
                       "and wakes the agent only for what needs you. [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print(f"Not watching. Turn it on anytime: hermes connectors watch {app}{'/' + alias if alias else ''} on")
            return
    from awareness.consent import WatchAccount
    from awareness.watch_jobs import start_watching

    account = WatchAccount.parse(f"{app}/{alias}" if alias else app)
    try:
        row = _hosted_watch_check(app, alias)
    except _CommandError:
        row = None  # the watcher resolves its connection id on its first tick
    else:
        if row is None:
            print(_NOT_SIGNED_IN_WATCH, file=sys.stderr)
    account = _with_connection(account, row)
    job, push = start_watching(account)
    _print_watching(account, job["id"], push)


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
    status = _report_connect(app, name, target)
    if status == 0 and target.get("state") == "connected" and not args.reconnect:
        _offer_watch(app, alias, args.watch)
    return status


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


def _call(args) -> int:
    """Exit statuses are the script contract: 0 ok, 3 not signed in, 2 refused, 1 any other failure."""
    import json

    from tools.connectors import ConnectorReadError, ReadRequest, connector_read

    try:
        arguments = json.loads(args.call_args)
    except ValueError as exc:
        print(f"--args is not valid JSON: {exc}", file=sys.stderr)
        return 2
    if not isinstance(arguments, dict):
        print("--args must be a JSON object, for example '{\"limit\": 5}'.", file=sys.stderr)
        return 2
    try:
        request = ReadRequest.parse({"app": args.app, "tool": args.tool, "account": args.account,
                                     "arguments": arguments, "mcp": args.mcp})
        result = connector_read(request, connect_mcp=True)
    except ConnectorReadError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_status
    finally:
        if args.mcp:
            from tools.mcp.runtime import shutdown_mcp_servers

            shutdown_mcp_servers()
    print(json.dumps(result, ensure_ascii=False, default=str))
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
}


def cmd_connectors(args) -> int:
    from tools.connectors import connectors_available
    from tools.connectors.gateway.errors import GatewayAuthError, ToolGatewayError

    action = getattr(args, "connectors_action", None) or "list"
    if action == "call":
        # Its own gate: an MCP server needs no Portal sign-in, and a missing sign-in is exit 3.
        return _call(args)
    if action == "watch":
        # Consent is local config: an MCP server or a not-yet-signed-in profile can still choose it.
        return _watch(args)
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
