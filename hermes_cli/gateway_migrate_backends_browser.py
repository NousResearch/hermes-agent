"""Browser access and Nous sign-in for a backend move.

After a move the old backend's address is served by the gateway's Webapp (the browser version of Hermes
Desktop), so the Web Dashboard's own pages are not served there. On a loopback address that asks for no
sign-in the Webapp opens only through the one-use link ``hermes webapp`` hands the browser. Each line says
only what the plan's fields make certain for this plan.
"""

from __future__ import annotations

from pathlib import Path

from hermes_cli import webapp_access

REGISTRATION = webapp_access._REGISTRATION_PATH.as_posix()
_CLIENT = "HERMES_DASHBOARD_OAUTH_CLIENT_ID"

#: The Web Dashboard's main pages, named as its navigation labels them (``web/src/App.tsx``).
DASHBOARD_PAGES = ("Sessions", "Analytics", "Logs", "Cron", "Skills", "Plugins", "MCP", "Channels",
                   "Pairing", "Config", "Keys", "System")


def launch_link_only(plan) -> bool:
    """Whether the address the Webapp takes will open only through ``hermes webapp``: that bind (with the
    public URL the move copies, if any) leaves the gateway's sign-in gate off. Decided from the address
    the Webapp will serve, never from the old backend's sign-in state. False without an address."""
    from hermes_cli.web_server_boundary import public_hosts_engage_gate, public_url_hosts, should_require_auth
    if plan.new_host is None:
        return False
    return not (should_require_auth(plan.new_host) or public_hosts_engage_gate(public_url_hosts(plan.public_url or "")))


def _way_in(plan, hermes: str) -> list[str]:
    """How a browser gets in afterwards, or nothing where the plan cannot tell (no address)."""
    if plan.new_host is None:
        return []
    if launch_link_only(plan):
        return [f"No sign-in is set up on this loopback address, so typing or reloading it does not open the "
                f"Webapp: run `{hermes} webapp` on this computer, which opens it through a one-use link."]
    return ["Each browser signs in once more (new cookies)."]


def after_move_lines(plan, hermes: str, old: str) -> list[str]:
    """The plan text's closing lines: what a browser gets at the address afterwards, what is not served
    there, how to get in, and how to keep the Web Dashboard. *hermes* is the command typed for this home,
    *old* the address the Webapp takes. The restore command is named only for a
    move this command carries out and records, never beside steps to follow by hand."""
    pages = f"the Web Dashboard's pages ({', '.join(DASHBOARD_PAGES)} and its other pages)"
    first = (f"{old} serves the Webapp (the browser version of Hermes Desktop); {pages} are not served at "
             f"that address.")
    if plan.unsupported:
        keep = "To keep the Web Dashboard at this address, do not carry out the move."
    else:
        keep = (f"To keep the Web Dashboard at this address, do not move it. After a finished move, "
                f"`{hermes} gateway migrate --backends --restore` puts the old backend back on its address.")
    return ["  After a move, in the browser:",
            *[f"    • {line}" for line in (first, *_way_in(plan, hermes))],
            "    • Old-protocol WebSocket clients and loopback page-token clients stop working.", f"    • {keep}"]


def _dashboard_client(host, carry: dict) -> str:
    """Only a setting that will reach the service, never the migration shell's environment."""
    client = host.managed_env().get(_CLIENT, carry.get(_CLIENT, host.dotenv().get(_CLIENT, "")))
    if "${" in client:
        from hermes_cli.dotenv_parser import resolve_dotenv_assignments
        from hermes_cli.env_loader import resolve_home_dotenv_layers

        # Read the service environment only for templates. Resolve in file order, not from
        # host.dotenv()'s last value per key. Apply appends carried keys before the managed layer.
        gateway, _ = host.gateway_environment()
        own, managed = resolve_home_dotenv_layers(host.home, lookup_env={**gateway, **carry})
        carried = resolve_dotenv_assignments(list(carry.items()), {**gateway, **own})
        client = managed.get(_CLIENT, carried.get(_CLIENT, own.get(_CLIENT)))
    if not client or not client.strip():
        dashboard = host.effective_config().get("dashboard") or {}
        oauth = dashboard.get("oauth") if isinstance(dashboard, dict) else None
        client = oauth.get("client_id") if isinstance(oauth, dict) else None
    return client.strip() if isinstance(client, str) and client.strip().startswith("agent:") else ""


def plan_sign_in(plan, host) -> None:
    """Plan locally. Never register a client or fetch a token during preview."""
    from hermes_cli.gateway_migrate_backends_plan import format_address
    if not plan.new_host or plan.no_service:
        return
    record = webapp_access._registration(host.home)
    active = "nous" in ((plan.auth_before or {}).get("providers") or [])
    dashboard_client = _dashboard_client(host, plan.carry)
    if not active and record.get("own_client") is not True and not dashboard_client:
        return
    bind = plan.new_host
    if not plan.public_url and bind in ("0.0.0.0", "::"):
        bind = webapp_access.lan_address() or plan.old_probe_host
    origin = plan.public_url or f"http://{format_address(bind, plan.new_port)}"
    plan.nous_callback = f"{origin}/auth/callback"
    if record.get("own_client") is not True or record.get("callback") == plan.nous_callback:
        return
    if dashboard_client:
        plan.registration_action = "inherit"
        plan.notices.append("Set aside the Webapp's old Nous registration and reuse the dashboard client. "
                            "Rollback and --restore put the registration back.")
    elif active or webapp_access._registration_client(record):
        plan.registration_action = "register"
        plan.notices.append("If Nous sign-in is active, update its callback with Portal after verification.")


def verify_sign_in(host, manifest: dict, dial: str, port: int) -> str | None:
    """Compare the running listener's redirect and effective client, without following it to Portal."""
    callback = manifest.get("nous_callback")
    if not callback:
        return "the Nous sign-in callback is unknown"
    redirect, client = host.nous_redirect(dial, port, callback)
    if redirect != callback:
        return "the gateway's Nous OAuth callback does not match the migrated browser address"
    own = webapp_access.sign_in_client(host.home)
    expected = own[0] if own else _dashboard_client(host, {})
    if not client or (expected and client != expected):
        return "the gateway is not using the expected Nous sign-in client"
    if own and manifest.get("registration_action") != "register":
        if webapp_access._registration(host.home).get("callback") != callback:
            return "the saved Nous sign-in callback does not match the migrated browser address"
    return None


def register_sign_in(home: Path, callback: str) -> str:
    """After local verification only. A Portal outage must also be visible to detached callers."""
    warning = ("Warning: the Nous sign-in callback could not be confirmed. Sign in to Nous and run "
               "`hermes webapp register` when online, then restart the gateway.")
    previous = webapp_access.sign_in_client(home)
    try:
        result = webapp_access._register_nous_sign_in(callback, target_home=home)
    except (RuntimeError, OSError, ValueError, KeyError, TypeError):
        return warning  # provider exception text may include credentials
    if not result or result.get("callback") != callback or webapp_access._registration(home).get("callback") != callback:
        return warning
    if previous != webapp_access.sign_in_client(home):
        return "Warning: Nous issued a new sign-in client. Restart the gateway to use it."
    return ""
