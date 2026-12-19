"""``hermes plugins managed``: the packages your team makes available or assigns to you by default.

Read-only by design. The team feed (``GET /api/v1/managed-packages``) is fetched only when this
command runs; nothing is installed, enabled or removed, and no connector grant changes. A default
assignment is shown next to this machine's install state so the member decides; installing still goes
through ``hermes plugins install`` and its normal local admission checks. A connector the team does not
allow stays not allowed whatever is installed here, and is reported as such.
"""

from __future__ import annotations

import json
from typing import Any

_SIGN_IN = "Run `hermes auth upgrade` to sign in to Nous Portal."
_ASSIGNMENT_LABEL = {"default": "default for you", "available": "available"}


def _pc():
    from hermes_cli import plugins_cmd
    return plugins_cmd


def _local_status(package_id: str, enabled: set, disabled: set, active: set) -> str:
    """This machine's state for *package_id*, through the same resolver every plugins verb uses."""
    entry = _pc()._find_plugin_entry(package_id)
    if entry is None:
        return "not installed"
    name, _version, _description, source, dir_path, key = entry
    status = _pc()._plugin_status(name, enabled, disabled, key=key, source=source, dir_path=dir_path, active=active)
    return f"installed, {status}"


def _connector_text(package: Any) -> str:
    if not package.connectors:
        return "-"
    return ", ".join(c.slug if c.allowed else f"{c.slug} (not allowed for you)" for c in package.connectors)


def _rows(feed: Any) -> list[dict[str, Any]]:
    enabled, disabled = _pc()._get_enabled_set(), _pc()._get_disabled_set()
    active = _pc()._category_active_names()
    return [{
        "package": package.package_id,
        "assignment": package.assignment,
        "connectors": [{"slug": c.slug, "allowed": c.allowed} for c in package.connectors],
        "connectors_allowed": package.connectors_allowed,
        "local_status": _local_status(package.package_id, enabled, disabled, active),
        "_connector_text": _connector_text(package),
    } for package in sorted(feed.data, key=lambda p: (p.assignment != "default", p.package_id))]


def _fetch_feed():
    """The member's feed, or a user-facing message string when it cannot be read."""
    from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, ToolGatewayError
    from tools.connectors.portal.client import PortalConnectorClient

    try:
        return PortalConnectorClient().managed_packages()
    except GatewayAuthError as exc:
        if exc.status == 403:
            return ("This sign-in cannot read your team's managed packages. Desktop and mobile app sign-ins are "
                    f"not supported yet. {_SIGN_IN}")
        return f"Not signed in. {_SIGN_IN}"
    except GatewayUnavailable:
        return "Nous Portal does not offer managed packages for this team yet."
    except ToolGatewayError as exc:
        return f"Could not read managed packages: {exc}"


def cmd_managed(args: Any | None = None) -> None:
    console = _pc()._console()
    feed = _fetch_feed()
    if isinstance(feed, str):
        _pc()._fail(console, f"[red]Error:[/red] {feed}")
    rows = _rows(feed)
    if getattr(args, "json", False):
        print(json.dumps([{k: v for k, v in row.items() if not k.startswith("_")} for row in rows], indent=2))
        return
    if not rows:
        console.print("[dim]Your team has no managed packages for you.[/dim]")
        return
    table = _pc()._table((("Package", "bold"), ("Team assignment", "cyan"), ("Connectors", ""),
                          ("On this machine", "")))
    for row in rows:
        table.add_row(row["package"], _ASSIGNMENT_LABEL[row["assignment"]], row["_connector_text"], row["local_status"])
    console.print(table)
    for row in rows:
        denied = [c["slug"] for c in row["connectors"] if not c["allowed"]]
        if denied:
            console.print(f"[yellow]{row['package']}[/yellow] needs {', '.join(denied)}, which your team does not "
                          "allow you. Installing the package does not change that.")
    pending = [row["package"] for row in rows if row["assignment"] == "default" and row["local_status"] == "not installed"]
    console.print("[dim]Nothing was installed or changed. Install a package with "
                  "`hermes plugins install <package>`.[/dim]")
    if pending:
        console.print(f"[dim]Assigned to you by default, not installed here: {', '.join(pending)}[/dim]")
