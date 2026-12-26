"""``hermes webapp --sign-out --all-devices``: end every password session, native apps included.

``hermes webapp --sign-out`` rotates the browser credential, which ends browser logins only: the
tokens Hermes Desktop and the mobile app hold stay valid. Rotating ``dashboard.basic_auth.secret``
changes the key every password session is signed with, so all of them stop verifying once the
gateway restarts with it (the provider reads the secret when it starts).
"""

from __future__ import annotations

import os
import secrets
import sys

_ENV_SECRET = "HERMES_DASHBOARD_BASIC_AUTH_SECRET"


def sign_out_all_devices() -> int:
    """Rotate the password sessions' signing secret in this home's config.yaml; 1 when it cannot."""
    from hermes_cli.config import is_managed, load_config, managed_error, save_config
    from hermes_cli.dashboard_password import _restart_lines

    if is_managed():
        managed_error("sign out every device")
        return 1
    if os.environ.get(_ENV_SECRET, "").strip():
        print(f"✗ {_ENV_SECRET} is set and wins over config.yaml: replace it there with a new "
              "random value (openssl rand -base64 32) and restart the gateway.", file=sys.stderr)
        return 1
    cfg = load_config()
    basic = (cfg.get("dashboard") or {}).get("basic_auth") or {}
    if not str(basic.get("username") or "").strip():
        print("No password sign-in is configured (dashboard.basic_auth): there are no password "
              "sessions to end.")
        return 0
    cfg.setdefault("dashboard", {}).setdefault("basic_auth", {})["secret"] = secrets.token_urlsafe(32)
    try:
        save_config(cfg)
    except Exception as exc:  # health: allow BLE001 -- the writer's own refusal names the problem
        print(f"✗ config.yaml was not written, nobody was signed out: {exc}", file=sys.stderr)
        return 1
    print("✓ Replaced the password sessions' signing secret (dashboard.basic_auth.secret).")
    print("  Every device signs in again (password and passkey) once the gateway restarts:")
    for line in _restart_lines(command_name="webapp") or ["  Restart the gateway: hermes gateway restart"]:
        print(line)
    return 0
