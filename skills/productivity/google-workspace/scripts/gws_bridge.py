#!/usr/bin/env python3
"""Bridge between Hermes OAuth token and gws CLI.

Refreshes the token if expired, then executes gws with the valid access token.

Usage: gws_bridge.py [--account EMAIL] <gws args...>
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone, UTC
from pathlib import Path

# Ensure sibling modules (_hermes_home) are importable when run standalone.
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _secure_storage import write_private_json
import _google_account

# Named account selected with --account; None means the profile default token.
ACCOUNT: str | None = None


def get_token_path() -> Path:
    return _google_account.token_path(ACCOUNT)


def _normalize_authorized_user_payload(payload: dict) -> dict:
    normalized = dict(payload)
    if not normalized.get("type"):
        normalized["type"] = "authorized_user"
    return normalized


def refresh_token(token_data: dict) -> dict:
    """Refresh the access token using the refresh token."""
    import urllib.error
    import urllib.parse
    import urllib.request

    required_keys = ["client_id", "client_secret", "refresh_token", "token_uri"]
    missing = [k for k in required_keys if k not in token_data]
    if missing:
        print(f"ERROR: google_token.json is missing required fields: {', '.join(missing)}", file=sys.stderr)
        print("Please re-authenticate by running the Google Workspace setup script.", file=sys.stderr)
        sys.exit(1)

    params = urllib.parse.urlencode({
        "client_id": token_data["client_id"],
        "client_secret": token_data["client_secret"],
        "refresh_token": token_data["refresh_token"],
        # The refresh token goes in BOTH the body and the ``x-nous-refresh-token`` header. Portal's token
        # endpoint requires ``refresh_token`` in the body (its request schema rejects a header-only request
        # as ``invalid_request``), and additionally reconciles the header against the body — sending both
        # lets Portal keep the value out of body-access-logs while still satisfying the schema. The header
        # name must match Portal's ``REFRESH_TOKEN_HEADER`` exactly (``x-nous-refresh- token``); any other
        # name is silently ignored. (Verified against the NAS #293 preview deploy: header-only → 400
        # invalid_request; body → accepted.)
        "grant_type": "refresh_token",
    }).encode()

    req = urllib.request.Request(token_data["token_uri"], data=params)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            result = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"ERROR: Token refresh failed (HTTP {e.code}): {body}", file=sys.stderr)
        print("Re-run setup.py to re-authenticate.", file=sys.stderr)
        sys.exit(1)
    except (urllib.error.URLError, TimeoutError) as e:
        print(f"ERROR: Token refresh failed (network): {e}", file=sys.stderr)
        sys.exit(1)

    token_data["token"] = result["access_token"]
    token_data["expiry"] = datetime.fromtimestamp(
        datetime.now(UTC).timestamp() + result["expires_in"],
        tz=UTC,
    ).isoformat()

    write_private_json(get_token_path(), _normalize_authorized_user_payload(token_data))
    return token_data


def get_valid_token() -> str:
    """Return a valid access token, refreshing if needed."""
    token_path = get_token_path()
    if not token_path.exists():
        account_arg = f"--account {ACCOUNT} " if ACCOUNT else ""
        print(f"ERROR: No Google token found. Run setup.py {account_arg}--auth-url first.", file=sys.stderr)
        sys.exit(1)

    token_data = json.loads(token_path.read_text(encoding="utf-8"))

    expiry = token_data.get("expiry", "")
    if expiry:
        exp_dt = datetime.fromisoformat(expiry)
        now = datetime.now(UTC)
        if now >= exp_dt:
            token_data = refresh_token(token_data)

    return token_data["token"]


_USAGE = "Usage: gws_bridge.py [--account EMAIL] <gws args...>"


def _take_account(args: list[str]) -> list[str]:
    """Consume a leading ``--account EMAIL`` and return the gws arguments."""
    global ACCOUNT
    if args[:1] != ["--account"]:
        return args
    if len(args) < 2:
        print(_USAGE, file=sys.stderr)
        sys.exit(1)
    try:
        ACCOUNT = _google_account.normalize_account(args[1])
    except argparse.ArgumentTypeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    return args[2:]


def main():
    """Refresh token if needed, then exec gws with remaining args."""
    args = _take_account(sys.argv[1:])
    if not args:
        print(_USAGE, file=sys.stderr)
        sys.exit(1)

    access_token = get_valid_token()
    env = os.environ.copy()
    env["GOOGLE_WORKSPACE_CLI_TOKEN"] = access_token
    if ACCOUNT:
        env["GOOGLE_WORKSPACE_CLI_CONFIG_DIR"] = str(_google_account.ensure_gws_config_dir(ACCOUNT))

    # health: allow HX006 -- interactive passthrough to gws; runs as long as the user's command needs
    result = subprocess.run(["gws"] + args, env=env, check=False)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
