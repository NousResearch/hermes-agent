"""``hermes dashboard`` / ``hermes serve`` subcommand parsers.

``dashboard`` is the browser web UI; ``serve`` is the same gateway, headless —
what the desktop app and remote backends run. ``serve`` also skips the web UI
build (``headless_backend=True``): pure JSON-RPC/WS clients never load the SPA.
Both share one handler (``cmd_dashboard`` → ``start_server``).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from typing import Callable

#: Deprecation notices, printed once the server is ready (on a terminal's stderr, never for a backend an app
#: starts for itself) and in --help. The one place to change their wording; the docs and the dashboard's banner
#: say the same.
DASHBOARD_DEPRECATION = (
    "`hermes dashboard` is deprecated: the gateway's Webapp (`hermes webapp`) and Hermes Desktop replace it. "
    "See what a move would do with `hermes gateway migrate --backends`.")
SERVE_DEPRECATION = (
    "`hermes serve` is deprecated as a way to host chats: the gateway is the supported backend for Hermes "
    "Desktop, the Webapp and the mobile apps.")


def print_deprecation_notice(*, headless: bool, isolated: bool) -> None:
    """One line on a terminal's stderr, called once the ready sentinel is out (so a program reading the merged
    output still sees the sentinel first, and a refusal prints nothing new). A backend an app starts for itself
    (``--isolated``, ``HERMES_DESKTOP`` set) gets no line. Never raises."""
    with contextlib.suppress(Exception):
        if not isolated and not os.environ.get("HERMES_DESKTOP") and sys.stderr.isatty():
            print(f"⚠ {SERVE_DEPRECATION if headless else DASHBOARD_DEPRECATION}", file=sys.stderr, flush=True)


def _add_server_runtime_args(parser) -> None:
    """Runtime flags shared by ``dashboard`` and ``serve`` (same ``web_server.start_server``)."""
    parser.add_argument(
        "--port", type=int, default=9119, help="Port (default 9119, 0 for auto-assign by OS)")
    parser.add_argument("--host", default="127.0.0.1", help="Host (default 127.0.0.1)")
    parser.add_argument(
        "--insecure", action="store_true",
        help="DEPRECATED / NO-OP. Formerly bypassed auth on a non-loopback "
            "bind. As of the June 2026 hardening it no longer disables "
            "authentication — a public bind always requires an auth provider "
            "(password or OAuth). Bind 127.0.0.1 + tunnel to keep it local.")
    parser.add_argument(
        "--skip-build", action="store_true",
        help="Skip the web UI build step and serve the existing dist directly. "
            "Useful for non-interactive contexts (Windows Scheduled Tasks, CI) "
            "where pnpm may not be available. Pre-build with: pnpm --dir web run build")
    parser.add_argument(
        "--isolated", action="store_true",
        help="When launched from a named profile, run a dedicated server scoped "
            "to that profile instead of routing to the machine-level server. "
            "Default behavior is unified: profile launches attach to (or start) "
            "ONE machine-level server and preselect the profile.")
    # Internal: set by the unified-launch re-exec to preselect the launching profile.
    parser.add_argument("--open-profile", dest="open_profile", default="", help=argparse.SUPPRESS)
    # Lifecycle flags win over the start-a-server flags (they exit first). No service
    # manager / PID file: they scan the process table for `hermes dashboard|serve`
    # cmdlines and SIGTERM them — the same path `hermes update` uses.
    parser.add_argument(
        "--stop", action="store_true", help="Stop all running Hermes web server processes and exit")
    parser.add_argument(
        "--status", action="store_true", help="List running Hermes web server processes and exit")


def _configure_serve_parser(parser, *, cmd_dashboard: Callable) -> None:
    """Canonical ``serve`` arguments; shared by the full tree and Desktop's lean hot-path parser."""
    _add_server_runtime_args(parser)
    # Redundant (serve is always headless) but accepted so legacy callers don't error.
    parser.add_argument("--no-open", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--ssh-session-token-file", dest="ssh_session_token_file", metavar="PATH", default=None,
        help="Read a one-shot Desktop SSH session token from PATH")
    parser.add_argument(
        "--ssh-owner-nonce", dest="ssh_owner_nonce", metavar="NONCE", default=None,
        help="Identify a Desktop-owned SSH backend process")
    parser.set_defaults(func=cmd_dashboard, no_open=True, headless_backend=True, command="serve")


def _cmd_webauthn_setup(args):
    from hermes_cli.dashboard_webauthn import cmd_webauthn_setup
    return cmd_webauthn_setup(args)


def build_serve_parser(
    *, cmd_dashboard: Callable, add_help: bool = True, exit_on_error: bool = True,
) -> argparse.ArgumentParser:
    """Build the standalone parser used by the lean ``serve`` dispatch path."""
    parser = argparse.ArgumentParser(
        prog="hermes serve",
        description="Run the Hermes backend server - the JSON-RPC/WebSocket gateway the "
            "desktop app and remote clients connect to. Headless: it never opens "
            "a browser UI.",
        epilog=SERVE_DEPRECATION, add_help=add_help, exit_on_error=exit_on_error)
    _configure_serve_parser(parser, cmd_dashboard=cmd_dashboard)
    return parser


def _cmd_dashboard_password(args):
    import sys

    from hermes_cli.dashboard_password import cmd_dashboard_password
    sys.exit(cmd_dashboard_password(args))


def _cmd_webauthn_enrol(args):
    from hermes_cli.dashboard_webauthn import cmd_webauthn_enrol
    return cmd_webauthn_enrol(args)


def _cmd_webauthn_forget(args):
    from hermes_cli.dashboard_webauthn import cmd_webauthn_forget
    return cmd_webauthn_forget(args)


def build_dashboard_parser(
    subparsers, *, cmd_dashboard: Callable, cmd_dashboard_register: Callable) -> None:
    """Attach ``dashboard`` (browser UI) and ``serve`` (headless backend the desktop spawns)."""
    dashboard_parser = subparsers.add_parser(
        "dashboard", help="Start the web UI dashboard (deprecated)",
        description="Launch the Hermes Agent web dashboard for managing config, API keys, and sessions",
        epilog=DASHBOARD_DEPRECATION,
    )
    _add_server_runtime_args(dashboard_parser)
    dashboard_parser.add_argument(
        "--no-open", action="store_true", help="Don't open browser automatically")
    # Set by a supervisor that restarts the dashboard when it exits (the container's s6 run script):
    # the dashboard may then retire itself, between sessions, to load a newer dependency generation.
    dashboard_parser.add_argument("--external-supervisor", action="store_true", help=argparse.SUPPRESS)
    # Compat shim: desktop shells <= 0.15.x spawn `hermes dashboard --no-open --tui ...`;
    # `--tui` was removed (embedded chat always on). Accept + ignore so an old app with a
    # new CLI doesn't die on "unrecognized arguments". Drop once the app floor is > 0.16.0.
    dashboard_parser.add_argument("--tui", action="store_true", help=argparse.SUPPRESS)
    dashboard_parser.set_defaults(func=cmd_dashboard)

    # `serve`: same gateway as `dashboard`, never opens a browser. Exists so the desktop
    # app / remote backends launch a backend WITHOUT invoking `dashboard` — independent
    # surfaces that merely share this server.
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the Hermes backend server (headless; powers the desktop app and remote backends)",
        description="Run the Hermes backend server — the JSON-RPC/WebSocket gateway the "
            "desktop app and remote clients connect to. Headless: it never opens "
            "a browser UI.",
        epilog=SERVE_DEPRECATION)
    _configure_serve_parser(serve_parser, cmd_dashboard=cmd_dashboard)

    # `register` is nested so bare `hermes dashboard` keeps launching the server.
    dashboard_subparsers = dashboard_parser.add_subparsers(dest="dashboard_subcommand")
    dashboard_register_parser = dashboard_subparsers.add_parser(
        "register",
        help="Register a self-hosted dashboard with Nous Portal (writes the OAuth client ID to .env)",
        description="Register this install as a self-hosted dashboard with your Nous "
            "Portal account. Creates an OAuth client, writes "
            "HERMES_DASHBOARD_OAUTH_CLIENT_ID into ~/.hermes/.env, and prints "
            "how to engage the login gate. Requires being logged in (hermes setup).")
    dashboard_register_parser.add_argument(
        "--name", default=None,
        help="Human-readable label for the dashboard (default: an auto-generated name)")
    dashboard_register_parser.add_argument(
        "--redirect-uri", dest="redirect_uri", default=None,
        help="Optional public HTTPS OAuth redirect URI for the dashboard, e.g. "
            "https://hermes.example.com/auth/callback. Omit for localhost-only use.")
    dashboard_register_parser.add_argument(
        "--portal-url", dest="portal_url", default=None,
        help="Override the Nous Portal base URL for registration (default: the "
            "portal you logged into). The access token must be valid at this "
            "portal. Also settable via HERMES_DASHBOARD_PORTAL_URL. Mainly for "
            "testing against a staging/preview portal.")
    dashboard_register_parser.set_defaults(func=cmd_dashboard_register)

    dashboard_password_parser = dashboard_subparsers.add_parser(
        "password",
        help="Set or change the dashboard username and password (also the gateway Webapp's sign-in)",
        description="Set or change the username and password the dashboard sign-in asks for, on "
            "hermes dashboard / hermes serve and on the gateway's Webapp. Stores only a password hash "
            "(config.yaml, dashboard.basic_auth) and creates the signing secret when missing. Reads the "
            "password from a hidden prompt, or from standard input with --password-stdin; never from "
            "the command line. A running gateway or backend must be restarted to use it.")
    dashboard_password_parser.add_argument(
        "--username", default=None,
        help="Username to sign in with (default: the configured one, else 'admin')")
    dashboard_password_parser.add_argument(
        "--password-stdin", dest="password_stdin", action="store_true",
        help="Read the password from the first line of standard input (for scripts and UIs)")
    dashboard_password_parser.set_defaults(func=_cmd_dashboard_password)

    # `webauthn` is nested like `register` so bare `hermes dashboard` keeps
    # launching the server: enrol/forget manage passkey credentials (first
    # credential for a headless box / removal of lost ones).
    dashboard_webauthn_parser = dashboard_subparsers.add_parser(
        "webauthn", help="Manage dashboard passkey (WebAuthn) credentials",
        description="Enrol or forget dashboard passkeys. Passkeys only work on "
            "a WebAuthn-capable origin (https://… behind a TLS proxy or the "
            "http://localhost SSH-tunnel path) — see the web-dashboard docs.")
    webauthn_subparsers = dashboard_webauthn_parser.add_subparsers(dest="webauthn_subcommand")
    webauthn_enrol_parser = webauthn_subparsers.add_parser(
        "enrol",
        help="Print a one-shot enrolment URL for the dashboard's passkey store",
        description="Writes a single-use, 10-minute enrolment token into the "
            "credential store and prints the URL to open in a browser on a "
            "configured origin.")
    webauthn_enrol_parser.add_argument(
        "--label", default="",
        help="Human-readable label stored with the credential (e.g. 'laptop touchid')")
    webauthn_enrol_parser.add_argument(
        "--origin", default="",
        help="Which configured origin the enrolment URL should use when several "
            "are set (default: the only one)")
    webauthn_enrol_parser.set_defaults(func=_cmd_webauthn_enrol)
    webauthn_forget_parser = webauthn_subparsers.add_parser(
        "forget",
        help="Remove enrolled passkey credentials",
        description="Deregister lost or suspicious passkeys. --all clears every "
            "credential; --label / --credential-id target specific ones.")
    webauthn_forget_parser.add_argument("--all", dest="all_credentials", action="store_true",
        help="Forget every enrolled credential")
    webauthn_forget_parser.add_argument("--label", default="",
        help="Forget the credential stored with this label")
    webauthn_forget_parser.add_argument("--credential-id", dest="credential_id", default="",
        help="Forget the credential with this base64url rawId")
    webauthn_forget_parser.set_defaults(func=_cmd_webauthn_forget)
    # `setup` = the pre-enrolment wizard for the three values that must be
    # decided before the first credential (rp_id binds forever). Works
    # non-interactively with flags so scripts/provisioning can drive it.
    webauthn_setup_parser = webauthn_subparsers.add_parser(
        "setup",
        help="Configure dashboard.webauthn (rp_id/rp_name/origins) before enrolling",
        description="Writes the dashboard.webauthn block to config.yaml: rp_id "
            "(registrable domain — passkeys bind to it FOREVER), rp_name (the "
            "label the browser's passkey UI shows) and the exact origins the "
            "browser will present. Interactive when run without flags; flags "
            "make it scriptable.")
    webauthn_setup_parser.add_argument(
        "--rp-id", dest="rp_id", default="",
        help="Registrable domain of every origin (e.g. dash.example.com, or "
            "'localhost' for the SSH-tunnel-only setup). A pasted URL is reduced "
            "to its host. A change that strands enrolled credentials needs "
            "--force (or a typed YES interactively)")
    webauthn_setup_parser.add_argument(
        "--rp-name", dest="rp_name", default="",
        help="Label shown in the browser's passkey UI (default: the rp_id)")
    webauthn_setup_parser.add_argument(
        "--origin", action="append", default=None,
        help="Exact origin the browser presents (scheme://host[:port]); "
            "repeat for several")
    webauthn_setup_parser.add_argument(
        "--force", action="store_true",
        help="Allow switching rp_id even though the credential store is not empty")
    webauthn_setup_parser.add_argument(
        "--skip-preflight", action="store_true",
        help="Stage the dashboard.webauthn block without the fido2/config "
            "preflight (for writing a config for a different box)")
    webauthn_setup_parser.add_argument(
        "--trusted-proxy", default="", metavar="IP",
        help="Write this reverse-proxy address into dashboard.trusted_proxies "
            "(skips the interactive ask; the dashboard launch still needs "
            "--host 0.0.0.0)")
    webauthn_setup_parser.set_defaults(func=_cmd_webauthn_setup)
