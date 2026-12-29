"""``hermes webapp``: open the Desktop workspace in a browser, served by the gateway."""

from __future__ import annotations

from typing import Callable


def _cmd_webapp_register(args):
    from hermes_cli.webapp_access import cmd_webapp_register

    return cmd_webapp_register(args)


def _cmd_webapp_password(args):
    from hermes_cli.dashboard_password import cmd_webapp_password

    return cmd_webapp_password(args)


def _passkey_handler(name: str):
    def handler(args):
        from hermes_cli import webapp_passkey
        return getattr(webapp_passkey, f"cmd_passkey_{name}")(args)
    return handler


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
    parser.add_argument("--all-devices", dest="all_devices", action="store_true",
                        help="With --sign-out: also end every password session, Hermes Desktop and the mobile "
                             "app included, by replacing dashboard.basic_auth.secret (takes effect when the "
                             "gateway restarts)")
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

    _build_passkey_parser(webapp_subparsers)


def _build_passkey_parser(webapp_subparsers) -> None:
    passkey_parser = webapp_subparsers.add_parser(
        "passkey",
        help="Require a passkey (WebAuthn security key) after the Webapp password",
        description=(
            "Manage the passkey second factor of Webapp sign-in: once set up, every sign-in asks for the "
            "password and then a passkey, and the password alone never signs in. Passkeys need an "
            "https:// origin (a TLS reverse proxy) or http://localhost."
        ),
    )
    passkey_subparsers = passkey_parser.add_subparsers(dest="passkey_command", required=True)
    setup = passkey_subparsers.add_parser(
        "setup", help="Configure the passkey origin and require the passkey after the password",
        description=(
            "Write dashboard.webauthn (rp_id: the domain passkeys bind to forever, rp_name, the exact "
            "origins the browser presents) and dashboard.basic_auth.second_factor: webauthn. "
            "Interactive without flags; the flags make it scriptable."
        ))
    setup.add_argument("--rp-id", dest="rp_id", default="",
                       help="Domain every passkey binds to (e.g. hermes.example.com); a pasted URL is reduced "
                            "to its host. Switching it strands enrolled passkeys and needs --force")
    setup.add_argument("--rp-name", dest="rp_name", default="",
                       help="Label the browser's passkey prompt shows (default: the rp_id)")
    setup.add_argument("--origin", action="append", default=None,
                       help="Exact origin the browser presents (scheme://host[:port]); repeat for several")
    setup.add_argument("--force", action="store_true",
                       help="Allow switching rp_id although passkeys are enrolled")
    setup.add_argument("--skip-preflight", action="store_true",
                       help="Write the config without checking fido2 and config.yaml (for another host)")
    setup.add_argument("--trusted-proxy", default="", metavar="IP",
                       help="Reverse-proxy address to write into dashboard.trusted_proxies")
    setup.set_defaults(func=_passkey_handler("setup"))
    add = passkey_subparsers.add_parser(
        "add", help="Print a one-use link that enrols a passkey (also the way back in after losing them)",
        description=(
            "Print a single-use, 10-minute link; open it in a browser at the configured origin and touch "
            "the key. Shell access to this host is what authorises it."
        ))
    add.add_argument("--label", default="", help="Name stored with the passkey (e.g. 'primary key')")
    add.add_argument("--origin", default="",
                     help="Which configured origin the link uses when there are several")
    add.set_defaults(func=_passkey_handler("add"))
    list_parser = passkey_subparsers.add_parser("list", help="Show the enrolled passkeys")
    list_parser.set_defaults(func=_passkey_handler("list"))
    remove = passkey_subparsers.add_parser(
        "remove", help="Remove enrolled passkeys (a lost or replaced key)",
        description="Remove passkeys by label, credential id, or all of them, then offer to sign out every device.")
    target = remove.add_mutually_exclusive_group(required=True)
    target.add_argument("--all", dest="all_credentials", action="store_true", help="Remove every passkey")
    target.add_argument("--label", default="", help="Remove the passkey stored with this label")
    target.add_argument("--credential-id", dest="credential_id", default="",
                        help="Remove the passkey with this base64url credential id")
    remove.add_argument("--sign-out-everywhere", dest="sign_out_everywhere", action="store_true",
                        help="Also end every password session without asking (see --sign-out --all-devices)")
    remove.set_defaults(func=_passkey_handler("remove"))
