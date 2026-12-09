"""``hermes webapp``: open the Desktop workspace in a browser, served by the gateway."""

from __future__ import annotations

from typing import Callable


def _cmd_webapp_register(args):
    from hermes_cli.webapp_access import cmd_webapp_register

    return cmd_webapp_register(args)


def _cmd_webapp_password(args):
    from hermes_cli.dashboard_password import cmd_webapp_password

    return cmd_webapp_password(args)


def _cmd_webapp_totp(args):
    from hermes_cli.dashboard_totp import cmd_dashboard_totp

    return cmd_dashboard_totp(args)


def build_webapp_parser(
    subparsers,
    *,
    cmd_webapp: Callable,
    cmd_webapp_register: Callable | None = None,
    cmd_webapp_password: Callable | None = None,
) -> None:
    parser = subparsers.add_parser(
        "webapp",
        help="Open the Hermes Desktop workspace in a browser",
        description=(
            "Open the Hermes Desktop workspace in a browser. The gateway serves it when "
            "webapp.enabled is true in config.yaml; this command turns that on when it is off, builds "
            "the bundle when needed, starts the gateway (restarting it once when it runs from before the "
            "change) and opens a one-use sign-in link."
        ),
    )
    parser.add_argument("--host", default=None,
                        help="Address the gateway serves the Webapp on, saved as webapp.host (default 127.0.0.1; "
                             "an address beyond this machine needs sign-in)")
    parser.add_argument("--port", type=int, default=None,
                        help="Port the gateway serves the Webapp on, saved as webapp.port (default 9120)")
    parser.add_argument("--no-open", action="store_true", help="Print the one-use link instead of opening a browser")
    parser.add_argument("--force-build", action="store_true",
                        help="Rebuild the Webapp bundle even when its build receipt is current")
    parser.add_argument("--skip-build", action="store_true", help="Use the existing Webapp bundle as is")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--build-only", action="store_true", help="Build the Webapp bundle and stop")
    action.add_argument("--status", action="store_true", help="Show whether the gateway is serving the Webapp")
    action.add_argument("--sign-out", action="store_true",
                        help="Sign out every Webapp tab (each needs a new link from hermes webapp)")
    parser.set_defaults(func=cmd_webapp)

    webapp_subparsers = parser.add_subparsers()

    register_parser = webapp_subparsers.add_parser(
        "register",
        help="Register the gateway Webapp with Nous Portal for OAuth sign-in",
        description=(
            "Register a Nous Portal OAuth client for the gateway-served Webapp and save its "
            "registration under the gateway home (webapp/sign-in-registration.json). Never overwrites "
            "HERMES_DASHBOARD_OAUTH_CLIENT_ID in .env. Requires being logged into Nous Portal "
            "(hermes setup or hermes auth add nous)."
        ),
    )
    target_group = register_parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--lan",
        action="store_true",
        help="Register for LAN/Tailscale access (http://<ip>:<port>/auth/callback), set webapp.enabled: true "
             "and webapp.host (0.0.0.0 or existing specific IP), and clear webapp.public_url",
    )
    target_group.add_argument(
        "--public-url",
        dest="public_url",
        default=None,
        metavar="URL",
        help="Register <URL>/auth/callback and save webapp.enabled: true and webapp.public_url in config.yaml",
    )
    target_group.add_argument(
        "--redirect-uri",
        dest="redirect_uri",
        default=None,
        metavar="URI",
        help="Register an explicit OAuth callback URI (http(s)://.../auth/callback)",
    )
    register_parser.add_argument(
        "--name",
        default=None,
        help="Human-readable label for the Webapp client (default: auto-generated webapp_<adj>_<noun>)",
    )
    register_parser.add_argument(
        "--portal-url",
        dest="portal_url",
        default=None,
        metavar="URL",
        help="Override the Nous Portal base URL (default: the portal you logged into or HERMES_DASHBOARD_PORTAL_URL)",
    )
    register_parser.set_defaults(func=cmd_webapp_register or _cmd_webapp_register)

    password_parser = webapp_subparsers.add_parser(
        "password",
        help="Set or change the Webapp username and password",
        description=(
            "Set or change the username and password for the gateway Webapp sign-in gate. Stores only "
            "an scrypt password hash (config.yaml, dashboard.basic_auth) and creates a signing secret "
            "when missing. Reads the password from a hidden prompt, or from standard input with "
            "--password-stdin; never from the command line. Restart the gateway to apply changes."
        ),
    )
    password_parser.add_argument(
        "--username",
        default=None,
        help="Username to sign in with (default: the configured one, else 'admin')",
    )
    password_parser.add_argument(
        "--password-stdin",
        dest="password_stdin",
        action="store_true",
        help="Read the password from the first line of standard input (for scripts and UIs)",
    )
    password_parser.set_defaults(func=cmd_webapp_password or _cmd_webapp_password)

    from hermes_cli.dashboard_totp import TOTP_DESCRIPTION, add_totp_arguments

    totp_parser = webapp_subparsers.add_parser(
        "totp",
        help="Set up 6-digit authenticator-code (TOTP) sign-in for the Webapp",
        description=TOTP_DESCRIPTION,
    )
    add_totp_arguments(totp_parser)
    totp_parser.set_defaults(func=_cmd_webapp_totp)
