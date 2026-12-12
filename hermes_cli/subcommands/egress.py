"""``hermes egress`` subcommand parser.

The handlers live in ``hermes_cli.proxy_cli``, bound by name and imported on first call: building
this parser (every whole-tree parse) loads neither that CLI nor ``rich``.
"""

from __future__ import annotations

from agent.proxy_sources.iron_proxy import _DEFAULT_TUNNEL_PORT
from hermes_cli._parser import lazy_handler


def _egress(name: str):
    return lazy_handler("hermes_cli.proxy_cli", name)


def _register_egress(parent_parser) -> None:
    """Attach the egress subcommand tree to a parent parser."""
    # dest='egress_command' keeps this tree disjoint from the inbound OAuth ``hermes proxy``
    # subparser (dest='proxy_command') so a grep-and-refactor on one never hits the other.
    sub = parent_parser.add_subparsers(dest="egress_command")
    # (name, help, handler, [(flag, add_argument kwargs), ...]) — declaration order is the
    # ``--help`` order, so keep it stable.
    commands = [
        ("install", "Install the PM-pinned iron-proxy binary", _egress("cmd_install"), [
            ("--force", dict(action="store_true", help="Verify and repair the managed copy")),
        ]),
        ("setup", "Interactive wizard: install + CA + mint tokens + write config", _egress("cmd_setup"), [
            ("--tunnel-port", dict(type=int, default=None,
                                   help=f"Override the tunnel port (default {_DEFAULT_TUNNEL_PORT})")),
            ("--from-bitwarden", dict(action="store_true", help=(
                "Treat secrets as managed by Bitwarden — discover provider keys "
                "from secrets.bitwarden config instead of the current env.  Fails "
                "loudly if BW is unreachable rather than silently falling back."))),
            ("--no-bitwarden", dict(action="store_true", help=(
                "Explicitly switch credential_source back to env on re-setup "
                "(only meaningful when the previous setup used --from-bitwarden)."))),
            ("--rotate-tokens", dict(action="store_true", help=(
                "Mint fresh proxy tokens for every provider (default is to "
                "preserve tokens for providers that already had one — avoids "
                "401-ing already-running sandboxes on re-setup)."))),
            ("--restart", dict(dest="restart", action="store_true", default=None, help=(
                "If a daemon is already running, restart it automatically after "
                "writing the new config/tokens (non-interactive default on a tty is to ask)."))),
            ("--no-restart", dict(dest="restart", action="store_false", help=(
                "Do not restart a running daemon after setup; you'll need to run "
                "`hermes egress restart` yourself for changes to take effect."))),
        ]),
        ("start", "Start the managed iron-proxy", _egress("cmd_start"), []),
        ("stop", "Stop the managed iron-proxy", _egress("cmd_stop"), []),
        ("restart", "Restart the managed iron-proxy (stop if running, then start)", _egress("cmd_restart"), []),
        ("reload", "Hot-reload the running daemon's ruleset from proxy.yaml "
                   "(management API — no restart, no dropped connections)", _egress("cmd_reload"), []),
        ("status", "Show proxy state and mappings", _egress("cmd_status"), [
            ("--show-tokens", dict(action="store_true", help=(
                "Print the proxy tokens (default: redacted prefix only). "
                "Beware: tokens may persist in your shell history."))),
        ]),
        ("disable", "Turn off the proxy integration", _egress("cmd_disable"), []),
        ("config", "Print the generated proxy.yaml path", _egress("cmd_config"), []),
    ]
    for name, help_text, func, arguments in commands:
        parser = sub.add_parser(name, help=help_text)
        for flag, kwargs in arguments:
            parser.add_argument(flag, **kwargs)
        parser.set_defaults(func=func)



def build_egress_parser(subparsers) -> None:
    """Attach the ``egress`` subcommand to ``subparsers``."""
    # OUTBOUND egress firewall (iron-proxy); `hermes proxy` is the separate INBOUND
    # OAuth-aggregator reverse proxy.
    egress_parser = subparsers.add_parser(
        "egress", help="Manage the iron-proxy egress credential-injection firewall",
        description="Manage iron-proxy, the optional TLS-intercepting egress firewall "
            "that swaps proxy tokens for real API credentials before outbound "
            "requests leave a sandbox.  Disabled by default.  See: "
            "https://hermes-agent.nousresearch.com/docs/user-guide/egress/iron-proxy")

    _register_egress(egress_parser)

    def _dispatch_egress(args):
        # dest='egress_command' stays disjoint from ``hermes proxy`` (dest='proxy_command').
        sub = getattr(args, "egress_command", None)
        if sub is not None and hasattr(args, "func") and args.func is not _dispatch_egress:
            return args.func(args)
        egress_parser.print_help()
        return 0

    egress_parser.set_defaults(func=_dispatch_egress)
