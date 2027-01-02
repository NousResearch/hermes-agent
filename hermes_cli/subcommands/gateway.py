"""``hermes gateway`` and ``hermes proxy`` subcommand parsers."""

from __future__ import annotations

import argparse
from typing import Callable

from hermes_cli.subcommands._shared import add_accept_hooks_flag


# `start`/`restart` on a named profile refuse while the default multiplexer serves it (a second gateway
# would double-bind its platforms); `gateway run` carries its own broader --force text.
_FORCE_SERVED_PROFILE_HELP = (
    "Start a separate gateway for this profile even when the default multiplexer already serves it "
    "(not recommended: two pollers on one bot token, port conflicts)")

# `stop`/`restart` ask before interrupting live turns, cron jobs or background delegations.
_INTERRUPT_HELP = (
    "{verb} without asking even while sessions are live (turns, cron jobs, background delegations): "
    "they are interrupted. Without it the command names the live work and asks y/N (refuses when "
    "there is no terminal). --interrupt is the same flag")


class _GatewayCommandParser(argparse.ArgumentParser):
    """``ensure``'s and ``attach``'s parser errors share their machine-readable command boundary."""

    def __init__(self, *args, json_verb=None, **kwargs):
        self.json_verb = json_verb
        super().__init__(*args, **kwargs)

    def parse_known_args(self, args=None, namespace=None):
        parsed, unknown = super().parse_known_args(args, namespace)
        if self.json_verb and unknown:
            self.error("unknown arguments")
        return parsed, unknown

    def error(self, message):
        if not self.json_verb:
            return super().error(message)
        print('{"endpoint":null,"reason_code":"invalid_invocation","state":"inaccessible"}')
        self.exit(2, f"gateway {self.json_verb}: invalid invocation\n")


def _flag(parser, *names, help, **kw):
    parser.add_argument(*names, action="store_true", help=help, **kw)


def _add_compat_platform_flag(parser: argparse.ArgumentParser) -> None:
    """Accept stale `gateway <verb> --platform X` docs without advertising it.

    Lifecycle commands operate on the gateway process, not one adapter; Photon briefly
    printed a per-platform start command during setup, so keep it parseable.
    """
    parser.add_argument("--platform", dest="platform", help=argparse.SUPPRESS)


def _add_system_flag(parser: argparse.ArgumentParser) -> None:
    _flag(parser, "--system", help="Target the Linux system-level gateway service")


def _add_gateway_run_parser(gateway_subparsers) -> None:
    """Attach the ``gateway run`` foreground subcommand parser."""
    gateway_run = gateway_subparsers.add_parser(
        "run", help="Run gateway in foreground (recommended for WSL and Docker)"
    )
    gateway_run.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase stderr log verbosity (-v=INFO, -vv=DEBUG)",
    )
    gateway_run.add_argument(
        "-q", "--quiet", action="store_true", help="Suppress all stderr log output"
    )
    gateway_run.add_argument(
        "--listen",
        default=None,
        metavar="HOST:PORT",
        help=(
            "Bind the gateway HTTP/WS listener to HOST:PORT for this run "
            "(e.g. 127.0.0.1:9119, 0.0.0.0:9119, [::1]:9119) without modifying "
            "config.yaml. Overrides webapp.host/webapp.port."
        ),
    )
    gateway_run.add_argument(
        "--replace",
        action="store_true",
        help="Replace any existing gateway instance (useful for systemd)",
    )
    gateway_run.add_argument(
        "--force",
        action="store_true",
        help=(
            "Start a foreground gateway even when a systemd/launchd/s6 service "
            "already supervises this profile. Without --force, the command "
            "refuses because a second dispatcher escapes the service and can "
            "corrupt shared gateway state."
        ),
    )
    gateway_run.add_argument(
        "--no-supervise",
        action="store_true",
        help=(
            "Inside the s6-overlay Docker image, normally `gateway run` is "
            "automatically redirected to the supervised s6 service (so the "
            "gateway gets auto-restart on crash, plus a supervised dashboard "
            "if HERMES_DASHBOARD is set). Pass --no-supervise to opt out and "
            "get the historical pre-s6 foreground behavior: the gateway is "
            "the container's main process and the container exits with the "
            "gateway's exit code. No effect outside an s6 container."),
    )
    _flag(gateway_run, "--external-supervisor",
        help="Declare that an external process manager owns this foreground "
            "gateway. In-chat restarts and updates exit back to that manager "
            "instead of spawning a detached replacement. Use this when a "
            "launchd/systemd wrapper strips its native environment markers.")
    # Internal: set only by a client that auto-starts its own gateway (chat, TUI, cron/kanban
    # clients). Never in service units, Desktop's `gateway ensure` start or a hand-run gateway.
    _flag(gateway_run, "--idle-exit", help=argparse.SUPPRESS)
    # Internal: the dashboard's session relay starts its on-demand gateway with this, so a user who
    # never started a gateway does not wake messaging bots or the cron ticker (gateway.run_sessions_only).
    _flag(gateway_run, "--sessions-only", help=argparse.SUPPRESS)
    add_accept_hooks_flag(gateway_run)


def build_gateway_parser(
    subparsers, *, cmd_gateway: Callable, cmd_proxy: Callable, cmd_gateway_enroll: Callable
) -> None:
    """Attach the ``gateway`` and ``proxy`` subcommands to ``subparsers``."""
    gateway_parser = subparsers.add_parser("gateway", help="Messaging gateway management",
        description="Manage the messaging gateway (Telegram, Discord, WhatsApp, Weixin, and more)")
    gateway_subparsers = gateway_parser.add_subparsers(
        dest="gateway_command", parser_class=_GatewayCommandParser)

    _add_gateway_run_parser(gateway_subparsers)
    add_accept_hooks_flag(gateway_parser)

    from hermes_cli.gateway_runtime_cli import cmd_gateway_attach, cmd_gateway_ensure
    gateway_ensure = gateway_subparsers.add_parser(
        "ensure", json_verb="ensure",
        help="Ensure a local runtime without installing or replacing a service",
        epilog="Exit codes: 0 ready; 2 invalid invocation; 3 incompatible; "
               "4 authorization/profile mismatch; 5 deadline; 6 draining/update-paused; "
               "7 inaccessible/conflicting supervisor. Pending startup is not readiness.")
    _flag(gateway_ensure, "--json", help="Emit one credential-free JSON result (default)")
    _flag(gateway_ensure, "--no-replace", help="Start a missing gateway but never replace a running owner")
    gateway_ensure.add_argument("--timeout", default="60",
                                help="Total startup deadline in seconds (default: 60)")
    gateway_ensure.set_defaults(func=cmd_gateway_ensure)

    gateway_attach = gateway_subparsers.add_parser(
        "attach", json_verb="attach",
        help="Attach a local client: the gateway's WebSocket URL and a single-use session ticket",
        description="Print the WebSocket URL of the gateway serving this profile and one single-use "
                    "session ticket for it, for a local client that dials /api/ws itself. The ticket "
                    "is a credential: it is printed for the calling process only, never logged, and "
                    "expires 30 seconds after it is minted.",
        epilog="Exit codes: 0 attached; 2 invalid invocation; otherwise the exit code "
               "`hermes gateway ensure` gives the same verdict.")
    _flag(gateway_attach, "--json", help="Emit one JSON result (default)")
    attach_mode = gateway_attach.add_mutually_exclusive_group()
    _flag(attach_mode, "--start", help="Start the gateway when none serves this profile")
    _flag(attach_mode, "--recover",
        help="Discover first; start (or replace an older Hermes's) gateway only when it is not ready")
    gateway_attach.add_argument("--timeout", default="60",
                                help="Start deadline in seconds for --start/--recover (default: 60)")
    gateway_attach.set_defaults(func=cmd_gateway_attach)

    from hermes_cli.gateway_runtime_cli import cmd_gateway_service_status
    gateway_service_status = gateway_subparsers.add_parser(
        "service-status", help="Report the login gateway service as one JSON line (read-only)",
        description="Print whether this host can run the gateway as a login service, whether it is "
                    "installed, and the saved install choice. Never starts or installs anything.")
    _flag(gateway_service_status, "--json", help="Emit one JSON result (default)")
    gateway_service_status.set_defaults(func=cmd_gateway_service_status)

    from hermes_cli.gateway_runtime_tickets import cmd_gateway_tickets
    gateway_tickets = gateway_subparsers.add_parser(
        "tickets",
        help="Mint single-use HTTP and WebSocket tickets for a client that reaches the gateway over SSH",
        description="For a client that forwards the gateway's loopback port (for example over SSH) and "
                    "calls its HTTP API. --probe prints what this host can mint and touches no gateway. "
                    "--serve prints a hello line with the running gateway's endpoint, then answers each "
                    'stdin line {"id": ..., "purpose": "native-http"} with one stdout line holding a '
                    'single-use ticket, until stdin closes. A line may add "profile": "<name>" for '
                    'another profile the same gateway serves. Purpose "interactive" is the WebSocket\'s '
                    "ticket for every profile that gateway serves. It never starts a gateway: use "
                    "`hermes gateway attach --start` for that. Tickets are credentials: they are printed "
                    "for the calling process only and never logged.",
        epilog="Exit codes: 0 probe printed, or --serve ended at stdin EOF; 2 invalid invocation; "
               "otherwise (--serve with no gateway to use) the exit code `hermes gateway ensure` "
               "gives the same verdict.")
    _flag(gateway_tickets, "--json", help="Emit JSON lines (default)")
    tickets_mode = gateway_tickets.add_mutually_exclusive_group(required=True)
    _flag(tickets_mode, "--probe", help="Print the protocol version and the ticket purposes; start nothing")
    _flag(tickets_mode, "--serve", help="Answer ticket requests on stdin until it closes")
    gateway_tickets.set_defaults(func=cmd_gateway_tickets)

    gateway_start = gateway_subparsers.add_parser(
        "start", help="Start the installed systemd/launchd background service")
    _add_system_flag(gateway_start)
    _flag(gateway_start, "--all",
        help="Kill ALL stale gateway processes across all profiles before starting")
    _flag(gateway_start, "--force", help=_FORCE_SERVED_PROFILE_HELP)
    _add_compat_platform_flag(gateway_start)

    gateway_stop = gateway_subparsers.add_parser("stop", help="Stop gateway service")
    _add_system_flag(gateway_stop)
    _flag(gateway_stop, "--all", help="Stop ALL gateway processes across all profiles")
    _flag(gateway_stop, "-y", "--yes", "--interrupt", dest="interrupt", help=_INTERRUPT_HELP.format(verb="stop"))

    from hermes_cli.gateway_windows_startup import cmd_relaunch_decision
    relaunch_decision = gateway_subparsers.add_parser(
        "relaunch-decision", help="(internal) the Windows login item asks whether to launch the gateway")
    relaunch_decision.add_argument("script", help="the gateway launcher the login item chains")
    relaunch_decision.add_argument("generation", help="g + the stop generation the login item started with")
    relaunch_decision.add_argument("phase", help="logon, wait:<lowest generation read> or relaunch")
    relaunch_decision.set_defaults(func=cmd_relaunch_decision)

    gateway_restart = gateway_subparsers.add_parser("restart", help="Restart gateway service")
    _add_system_flag(gateway_restart)
    _flag(gateway_restart, "--listener-only", help=(
        "Replace only the isolated Linux Webapp acceptor. Keep sessions, jobs and loaded code running."))
    _flag(gateway_restart, "--all",
        help="Kill ALL gateway processes across all profiles before restarting")
    _flag(gateway_restart, "--force", help=_FORCE_SERVED_PROFILE_HELP)
    _flag(gateway_restart, "-y", "--yes", "--interrupt", dest="interrupt", help=_INTERRUPT_HELP.format(verb="restart"))
    _flag(gateway_restart, "--when-idle", help=(
        "If the gateway is running live work, let it finish: the gateway keeps serving and restarts once it "
        "is idle, instead of asking or refusing (not available on Windows)"))
    _flag(gateway_restart, "--detach", help=(
        "Without an installed service, start the replacement in the background (as `gateway ensure` "
        "does) instead of in this terminal; used by apps that run the restart as a short-lived client"))
    _add_compat_platform_flag(gateway_restart)

    gateway_status = gateway_subparsers.add_parser("status", help="Show gateway status")
    _flag(gateway_status, "--deep", help="Deep status check")
    _flag(gateway_status, "-l", "--full",
        help="Show full, untruncated service/log output where supported")
    _add_system_flag(gateway_status)
    _add_compat_platform_flag(gateway_status)

    # gateway install
    gateway_install = gateway_subparsers.add_parser(
        "install", help="Install gateway as a systemd/launchd background service")
    _flag(gateway_install, "--force",
        help="Force reinstall, and install even when the default multiplexer already serves this profile")
    _flag(gateway_install, "--system",
        help="Install as a Linux system-level service (starts at boot)")
    gateway_install.add_argument("--run-as-user", dest="run_as_user",
        help="User account the Linux system service should run as")
    _flag(gateway_install, "--start-now", dest="start_now", default=None,
        help="Start the gateway service immediately after installing")
    gateway_install.add_argument("--no-start-now", dest="start_now", action="store_false",
        help="Do not start the gateway service after installing")
    _flag(gateway_install, "--start-on-login", dest="start_on_login", default=None,
        help="Enable the service to start automatically on login/boot")
    gateway_install.add_argument("--no-start-on-login", dest="start_on_login", action="store_false",
        help="Do not enable the service to start on login/boot")
    _flag(gateway_install, "--if-missing", dest="if_missing",
        help="Do nothing when a gateway service is already installed")
    _flag(gateway_install, "--force-unit-path", dest="force_unit_path",
        help="Repoint a service definition that pins another HERMES_HOME at this one")
    _flag(gateway_install, "--elevated-handoff", dest="elevated_handoff", help=argparse.SUPPRESS)
    _flag(gateway_install, "--decline",
        help="Record that you do not want the gateway service; installs nothing")

    gateway_uninstall = gateway_subparsers.add_parser("uninstall", help="Uninstall gateway service")
    _add_system_flag(gateway_uninstall)
    _flag(gateway_uninstall, "--decline",
        help="After uninstalling, record that you do not want the gateway service")
    _flag(gateway_uninstall, "--keep-running", dest="keep_running",
        help="Only turn off start at login; leave a running gateway running")
    from hermes_cli.gateway_setup_service import with_service_choice
    for service_parser in (gateway_install, gateway_uninstall):
        service_parser.set_defaults(func=with_service_choice(cmd_gateway))

    gateway_subparsers.add_parser("list", help="List all profiles and their gateway status")

    gateway_subparsers.add_parser("setup", help="Configure messaging platforms")

    gateway_migrate_legacy = gateway_subparsers.add_parser(
        "migrate-legacy", help="Remove legacy hermes.service units from pre-rename installs",
        description="Stop, disable, and remove legacy Hermes gateway unit files "
            "(e.g. hermes.service) left over from older installs. Profile "
            "units (hermes-gateway-<profile>.service) and unrelated "
            "third-party services are never touched.")
    _flag(gateway_migrate_legacy, "--dry-run", dest="dry_run",
        help="List what would be removed without doing it")
    _flag(gateway_migrate_legacy, "-y", "--yes", dest="yes", help="Skip the confirmation prompt")

    gateway_migrate = gateway_subparsers.add_parser(
        "migrate", help="Consolidate profile gateways or preview a backend migration",
        description="By default, consolidate per-profile gateways onto the default gateway for this host. "
            "This removes secondary gateway services and has no rollback. With --backends, instead preview "
            "moving this profile's dashboard or serve backend to the gateway's Webapp. Add --apply to move it.")
    _flag(gateway_migrate, "--multiplex", help=argparse.SUPPRESS)
    _flag(gateway_migrate, "--dry-run", dest="dry_run", help="Print the plan and blockers without changing anything")
    _flag(gateway_migrate, "-y", "--yes", dest="yes", help="Apply without confirmation")
    _flag(gateway_migrate, "--backends", dest="backends",
        help="List serve/dashboard services and preview this profile's move without changing anything")
    _flag(gateway_migrate, "--json", help=argparse.SUPPRESS)
    _flag(gateway_migrate, "--apply", dest="apply",
        help="With --backends: move this home from the old dashboard/serve backend to the gateway's Webapp "
        "on the same address (with --dry-run: print the plan and blockers only)")
    _flag(gateway_migrate, "--restore", dest="restore",
        help="With --backends: undo a finished backend migration from its manifest")
    _flag(gateway_migrate, "--status", dest="status",
        help="With --backends: state of the last or ongoing backend migration")
    _flag(gateway_migrate, "--force-interrupt", help=argparse.SUPPRESS)
    gateway_migrate.add_argument("--expect", metavar="TOKEN", help=argparse.SUPPRESS)
    _flag(gateway_migrate, "--detach", help=argparse.SUPPRESS)
    _flag(gateway_migrate, "--detached-run", dest="detached_run", help=argparse.SUPPRESS)
    gateway_migrate.add_argument("--detached-ack", dest="detached_ack", help=argparse.SUPPRESS)

    # enroll: redeem a single-use connector token for the per-gateway secret + per-tenant
    # delivery key, written to .env. See apps/docs/content/en/developer-guide/relay-connector-contract.md. EXPERIMENTAL.
    gateway_enroll = gateway_subparsers.add_parser("enroll",
        help="Enroll this gateway with a relay connector (writes relay auth creds to .env)",
        description="Redeem a single-use enrollment token with a relay connector. "
            "Authenticates as your Nous Portal account (the connector derives the "
            "authoritative tenant from it), mints this gateway's per-gateway secret "
            "and per-tenant delivery key, and writes GATEWAY_RELAY_ID / "
            "GATEWAY_RELAY_SECRET / GATEWAY_RELAY_DELIVERY_KEY into ~/.hermes/.env. "
            "Requires being logged in (hermes setup). Not available in managed installs.")
    gateway_enroll.add_argument("--token", default=None,
        help="The single-use enrollment token from the connector (delivered with "
            "your gateway config). Also settable via GATEWAY_RELAY_ENROLL_TOKEN.")
    gateway_enroll.add_argument("--connector-url", dest="connector_url", default=None,
        help="The connector base/relay URL, e.g. wss://connector.example.com/relay "
            "or https://connector.example.com. Also settable via GATEWAY_RELAY_URL "
            "/ gateway.relay_url in config.yaml.")
    gateway_enroll.add_argument("--gateway-id", dest="gateway_id", default=None,
        help="A stable id for this gateway instance (kill-switch granularity). "
            "Defaults to gw-<hostname>.")
    gateway_enroll.add_argument("--wake-url", dest="wake_url", default=None,
        help="Phase 5 §5.2 wake URL: a reachable URL the connector pokes "
            "(payload-free GET) to wake this gateway when buffered work arrives "
            "while it's idle/suspended, so it reconnects and drains. Persisted as "
            "GATEWAY_RELAY_WAKE_URL in ~/.hermes/.env and forwarded at provision. "
            "Optional — without it the gateway still drains whenever it next "
            "reconnects on its own.")
    gateway_enroll.set_defaults(func=cmd_gateway_enroll)

    # Top-level start/stop/restart aliases (#68247). Same cmd_gateway handler and
    # flag surface as `hermes gateway start|stop|restart` (--system, --all, and
    # --force on start/restart). Hidden --platform stays start/restart only.
    def _add_gateway_lifecycle_root_alias(
        name: str, *, help_text: str, all_help: str, compat_platform: bool, force: bool,
    ) -> None:
        alias = subparsers.add_parser(name, help=help_text)
        _add_system_flag(alias)
        _flag(alias, "--all", help=all_help)
        if force:
            _flag(alias, "--force", help=_FORCE_SERVED_PROFILE_HELP)
        if compat_platform:
            _add_compat_platform_flag(alias)
        alias.set_defaults(func=cmd_gateway, gateway_command=name)

    _add_gateway_lifecycle_root_alias(
        "start",
        help_text="Alias for 'hermes gateway start' — start the messaging gateway service",
        all_help="Kill ALL stale gateway processes across all profiles before starting",
        compat_platform=True,
        force=True,
    )
    _add_gateway_lifecycle_root_alias(
        "stop",
        help_text="Alias for 'hermes gateway stop' — stop the messaging gateway service",
        all_help="Stop ALL gateway processes across all profiles",
        compat_platform=False,
        force=False,
    )
    _add_gateway_lifecycle_root_alias(
        "restart",
        help_text="Alias for 'hermes gateway restart' — restart the messaging gateway service",
        all_help="Kill ALL gateway processes across all profiles before restarting",
        compat_platform=True,
        force=True,
    )

    # proxy: local OpenAI-compatible proxy attaching the user's OAuth provider credentials,
    # so external apps (Open WebUI, Karakeep, ...) ride a logged-in subscription.
    proxy_parser = subparsers.add_parser(
        "proxy", help="Local OpenAI-compatible proxy to OAuth providers",
        description="Run a local HTTP server that forwards OpenAI-compatible requests "
            "to an OAuth-authenticated provider (e.g. Nous Portal). External "
            "apps send the API key in <HERMES_HOME>/proxy_token (`hermes proxy start` "
            "also shows it on a terminal); the proxy attaches your real credentials.")
    proxy_subparsers = proxy_parser.add_subparsers(dest="proxy_command")

    proxy_start = proxy_subparsers.add_parser("start", help="Run the proxy in the foreground")
    proxy_start.add_argument("--provider", default="nous",
        help="Upstream provider: nous or xai (default: nous). See `hermes proxy providers`.")
    proxy_start.add_argument("--host", default=None,
        help="Bind address (default: 127.0.0.1). Use 0.0.0.0 to expose on LAN.")
    proxy_start.add_argument("--port", type=int, default=None, help="Bind port (default: 8645)")

    proxy_subparsers.add_parser("status", help="Show which proxy upstreams are ready")
    proxy_subparsers.add_parser("providers", help="List available proxy upstream providers")
    proxy_parser.set_defaults(func=cmd_proxy)
    gateway_parser.set_defaults(func=cmd_gateway)
