"""``hermes webapp totp``: provision, show or disable TOTP (6-digit authenticator code)
sign-in (``hermes dashboard totp`` is the compatibility alias).

Writes ``dashboard.totp.{secret,signing_secret,idle_timeout_seconds,issuer,account}`` in this
home's ``config.yaml`` (via the same ``load_config``/``save_config`` path as
``hermes webapp password``) and prints the ``otpauth://`` provisioning URI plus the
base32 seed for manual entry. The seed is printed once at provisioning; ``--show`` reprints
the URI for the CURRENT seed. A running gateway or ``hermes dashboard`` / ``hermes serve``
backend must be restarted to pick up a change.

The bundled TOTP provider (``plugins/dashboard_auth/totp``) activates when
``dashboard.totp.secret`` is set. Username/password sign-in keeps working if
``dashboard.basic_auth`` is also configured — remove that section (or never set it) for a
code-only login page.
"""

from __future__ import annotations

import base64
import secrets
import sys
from urllib.parse import quote

DEFAULT_IDLE_MINUTES = 30
DEFAULT_ISSUER = "Hermes"
DEFAULT_ACCOUNT = "dashboard"

TOTP_DESCRIPTION = (
    "Set up 6-digit authenticator-code (TOTP) sign-in for the gateway Webapp and for "
    "hermes dashboard / hermes serve: generates a base32 seed, writes dashboard.totp in "
    "config.yaml and prints the otpauth:// provisioning URI plus the manual-entry key for "
    "your authenticator app. The login page then asks only for the current 6-digit code, "
    "and an idle web session (no keyboard/mouse input for --idle-minutes) must "
    "re-authenticate. A browser that signs in repeatedly is remembered longer (per "
    "browser: 2 sign-ins in a day -> 3 days, 3 in 5 days -> a week, 5 in a month -> "
    "3 months, each from its last sign-in; dashboard.totp.trust_tiers to change, "
    "trust_enabled: false to turn off). A running listener must be restarted to use it.")


class DashboardTotpError(Exception):
    """The TOTP configuration could not be changed; ``str()`` says why (never the seed)."""


def add_totp_arguments(parser) -> None:
    """The ``totp`` flags, shared by ``hermes webapp totp`` and ``hermes dashboard totp``."""
    parser.add_argument(
        "--show", action="store_true",
        help="Print the provisioning URI and manual-entry key for the current seed and exit")
    parser.add_argument(
        "--disable", action="store_true",
        help="Remove dashboard.totp from config.yaml (other providers keep working)")
    parser.add_argument(
        "--force", action="store_true",
        help="Regenerate the seed even when one is configured (invalidates enrolled apps)")
    parser.add_argument(
        "--idle-minutes", dest="idle_minutes", type=int, default=None, metavar="N",
        help="Minutes without user input after which the web session must re-authenticate "
            "(default: 30)")
    parser.add_argument(
        "--issuer", default=None,
        help="Authenticator-app issuer label (default: the configured one, else 'Hermes')")
    parser.add_argument(
        "--account", default=None,
        help="Authenticator-app account label (default: the configured one, else 'dashboard')")


def _load_section() -> dict:
    from hermes_cli.config import load_config_readonly

    section = (load_config_readonly().get("dashboard") or {}).get("totp") or {}
    return dict(section) if isinstance(section, dict) else {}


def _save_section(mutate) -> None:
    from hermes_cli.config import load_config, save_config

    cfg = load_config()
    totp = cfg.setdefault("dashboard", {}).setdefault("totp", {})
    if not isinstance(totp, dict):
        totp = {}
        cfg["dashboard"]["totp"] = totp
    try:
        mutate(totp)
        save_config(cfg)
    except Exception as exc:
        raise DashboardTotpError(f"Failed to write config.yaml: {exc}") from exc


def _provisioning_uri(secret: str, *, issuer: str, account: str) -> str:
    label = quote(f"{issuer}:{account}", safe="")
    return (f"otpauth://totp/{label}?secret={secret}&issuer={quote(issuer, safe='')}"
            f"&digits=6&period=30")


def _generate_totp_secret() -> str:
    """A new 160-bit base32 seed (RFC 4648, no padding): the manual-entry key authenticator
    apps take."""
    return base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")


def _trust_summary(section: dict) -> str:
    """The remembered-device ladder as configured: off, custom, or the provider's default."""
    if section.get("trust_enabled") is False or section.get("trust_tiers") in (False, [], ""):
        return "off"
    tiers = section.get("trust_tiers")
    if tiers:
        return f"custom ({tiers!r})"
    return ("default (2 sign-ins in a day -> 3 days, 3 in 5 days -> a week, "
            "5 in a month -> 3 months)")


def _print_enrolment(secret: str, *, issuer: str, account: str, idle_minutes: int) -> None:
    uri = _provisioning_uri(secret, issuer=issuer, account=account)
    print()
    print("  Add this to your authenticator app (1Password, Google Authenticator, Authy, ...):")
    print()
    print(f"    Manual-entry key (base32): {secret}")
    print(f"    Provisioning URI:          {uri}")
    print()
    print("  Generate a QR code from the URI with any tool you trust, e.g.:")
    print(f"    python3 -c \"import qrcode; qrcode.make('{uri}').print_ascii()\"")
    print()
    print(f"  Idle timeout: {idle_minutes} minutes without keyboard/mouse input and the web")
    print("  session asks for a fresh code (server-enforced, survives restarts).")
    print("  Remembered devices: a browser that signs in repeatedly is remembered longer")
    print("  (2 sign-ins in a day -> 3 days, 3 in 5 days -> a week, 5 in a month -> 3 months,")
    print("  each from its last sign-in; per browser, dashboard.totp.trust_tiers to change).")
    print("  Restart any running hermes dashboard / hermes serve / gateway to apply.")


def cmd_dashboard_totp(args) -> int:
    section = _load_section()

    if getattr(args, "disable", False):
        try:
            _save_section(lambda totp: totp.clear())
        except DashboardTotpError as exc:
            print(f"✗ {exc}", file=sys.stderr)
            return 1
        print("✓ TOTP sign-in disabled (dashboard.totp cleared in config.yaml).")
        print("  The login page falls back to whatever other provider is configured "
              "(dashboard.basic_auth or OAuth). Restart running listeners to apply.")
        return 0

    if getattr(args, "show", False):
        secret = str(section.get("secret") or "").strip()
        if not secret:
            print("✗ No TOTP seed configured; run 'hermes webapp totp' first.", file=sys.stderr)
            return 1
        issuer = str(section.get("issuer") or DEFAULT_ISSUER)
        account = str(section.get("account") or DEFAULT_ACCOUNT)
        idle = int(section.get("idle_timeout_seconds") or DEFAULT_IDLE_MINUTES * 60)
        print(f"  Manual-entry key (base32): {secret}")
        print(f"  Provisioning URI:          {_provisioning_uri(secret, issuer=issuer, account=account)}")
        print(f"  Idle timeout:              {idle // 60} minutes")
        print(f"  Remembered devices:        {_trust_summary(section)}")
        return 0

    existing = str(section.get("secret") or "").strip()
    if existing and not getattr(args, "force", False):
        print("✗ A TOTP seed is already configured; regenerating invalidates every enrolled",
              file=sys.stderr)
        print("  authenticator. Re-run with --force to rotate, or --show to reprint the",
              file=sys.stderr)
        print("  current provisioning URI.", file=sys.stderr)
        return 2

    secret = _generate_totp_secret()
    issuer = (getattr(args, "issuer", None) or str(section.get("issuer") or "") or DEFAULT_ISSUER).strip()
    account = (getattr(args, "account", None) or str(section.get("account") or "") or DEFAULT_ACCOUNT).strip()
    idle_minutes = getattr(args, "idle_minutes", None)
    idle_seconds = ((idle_minutes * 60) if idle_minutes is not None
                    else int(section.get("idle_timeout_seconds") or DEFAULT_IDLE_MINUTES * 60))
    if idle_seconds < 60:
        print("✗ --idle-minutes must be at least 1.", file=sys.stderr)
        return 2

    def mutate(totp: dict) -> None:
        totp["secret"] = secret
        totp["issuer"] = issuer
        totp["account"] = account
        totp["idle_timeout_seconds"] = idle_seconds
        if not str(totp.get("signing_secret") or "").strip():
            totp["signing_secret"] = base64.b64encode(secrets.token_bytes(32)).decode()

    try:
        _save_section(mutate)
    except DashboardTotpError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        return 1

    print("✓ TOTP sign-in configured (config.yaml, dashboard.totp).")
    _print_enrolment(secret, issuer=issuer, account=account, idle_minutes=idle_seconds // 60)
    return 0
