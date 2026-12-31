#!/usr/bin/env python3
"""Google Workspace OAuth2 setup for Hermes Agent.

Fully non-interactive — designed to be driven by the agent via terminal commands.
The agent mediates between this script and the user (works on CLI, Telegram, Discord, etc.)

Commands:
  setup.py --check                          # Is auth valid? Exit 0 = yes, 1 = no
  setup.py --client-secret /path/to.json    # Store OAuth client credentials
  setup.py --auth-url                       # Print the OAuth URL for user to visit
  setup.py --auth-code CODE                 # Exchange auth code for token
  setup.py --revoke                         # Revoke and delete stored token
  setup.py --install-deps                   # Install Python dependencies only

  --services email,calendar   with --auth-url: ask for these only; with --check: require them
  --mode read-only            request only .readonly scopes for those services
  --mode drafts               allow Gmail draft creation, but not send/modify
  --format json               one JSON document on stdout, whatever the outcome

Agent workflow:
  1. Run --check. If exit 0, auth is good — skip setup.
  2. Ask user for client_secret.json path. Run --client-secret PATH.
  3. Run --auth-url. Send the printed URL to the user.
  4. User opens URL, authorizes, gets redirected to a page with a code.
  5. User pastes the code. Agent runs --auth-code CODE.
  6. Run --check to verify. Done.
"""

from __future__ import annotations  # allow PEP 604 `X | None` on Python 3.9+

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

try:
    import pm
except ImportError:
    # A copied skill must not install into an unrelated Python environment.
    pm = None

# Ensure sibling modules (_hermes_home) are importable when run standalone.
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _hermes_home import display_hermes_home, get_hermes_home
from _secure_storage import write_private_json

HERMES_HOME = get_hermes_home()
TOKEN_PATH = HERMES_HOME / "google_token.json"
CLIENT_SECRET_PATH = HERMES_HOME / "google_client_secret.json"
PENDING_AUTH_PATH = HERMES_HOME / "google_oauth_pending.json"
LAST_AUTH_URL_PATH = HERMES_HOME / "google_oauth_last_url.txt"

_SCOPE = "https://www.googleapis.com/auth/"
SERVICE_SCOPES = {
    "gmail": [_SCOPE + "gmail.readonly", _SCOPE + "gmail.send", _SCOPE + "gmail.modify"],
    "calendar": [_SCOPE + "calendar"],
    "drive": [_SCOPE + "drive"],
    "contacts": [_SCOPE + "contacts.readonly"],
    "sheets": [_SCOPE + "spreadsheets"],
    "docs": [_SCOPE + "documents"],
}
SERVICE_SCOPES["email"] = SERVICE_SCOPES["gmail"]
SCOPES = list(dict.fromkeys(scope for scopes in SERVICE_SCOPES.values() for scope in scopes))
SERVICE_SCOPES["all"] = SCOPES
FULL_SCOPES = list(SCOPES)

# Read-only variants for every service.  Keeping these as a separate map lets
# --mode compose with --services instead of replacing the service selection.
READ_ONLY_SERVICE_SCOPES = {
    "gmail": [_SCOPE + "gmail.readonly"],
    "calendar": [_SCOPE + "calendar.readonly"],
    "drive": [_SCOPE + "drive.readonly"],
    "contacts": [_SCOPE + "contacts.readonly"],
    "sheets": [_SCOPE + "spreadsheets.readonly"],
    "docs": [_SCOPE + "documents.readonly"],
}
READ_ONLY_SERVICE_SCOPES["email"] = READ_ONLY_SERVICE_SCOPES["gmail"]
READ_ONLY_SERVICE_SCOPES["all"] = list(
    dict.fromkeys(scope for scopes in READ_ONLY_SERVICE_SCOPES.values() for scope in scopes)
)
READ_ONLY_SCOPES = list(READ_ONLY_SERVICE_SCOPES["all"])

# Draft mode keeps every non-Gmail service read-only and adds only the
# draft-creation capability to Gmail.  It deliberately excludes compose,
# modify, send, and the broader drafts scope.
DRAFTS_SERVICE_SCOPES = {
    "gmail": [_SCOPE + "gmail.readonly", _SCOPE + "gmail.drafts.create"],
    "calendar": [_SCOPE + "calendar.readonly"],
    "drive": [_SCOPE + "drive.readonly"],
    "contacts": [_SCOPE + "contacts.readonly"],
    "sheets": [_SCOPE + "spreadsheets.readonly"],
    "docs": [_SCOPE + "documents.readonly"],
}
DRAFTS_SERVICE_SCOPES["email"] = DRAFTS_SERVICE_SCOPES["gmail"]
DRAFTS_SERVICE_SCOPES["all"] = list(
    dict.fromkeys(scope for scopes in DRAFTS_SERVICE_SCOPES.values() for scope in scopes)
)
DRAFTS_SCOPES = list(DRAFTS_SERVICE_SCOPES["all"])
MODE_SCOPES = {
    "full": FULL_SCOPES,
    "read-only": READ_ONLY_SCOPES,
    "drafts": DRAFTS_SCOPES,
}
MODE_SERVICE_SCOPES = {
    "full": SERVICE_SCOPES,
    "read-only": READ_ONLY_SERVICE_SCOPES,
    "drafts": DRAFTS_SERVICE_SCOPES,
}

# Fields --format json adds to its status and message.
_JSON_FIELDS: dict = {}

# OAuth redirect for "out of band" manual code copy flow.
# Google deprecated OOB, so we use a localhost redirect and tell the user to
# copy the code from the browser's URL bar (or the page body).
REDIRECT_URI = "http://localhost:1"


def _normalize_authorized_user_payload(payload: dict) -> dict:
    normalized = dict(payload)
    if not normalized.get("type"):
        normalized["type"] = "authorized_user"
    return normalized


def _preserve_token_metadata(existing: dict, refreshed: dict) -> dict:
    """Keep setup metadata that google-auth does not serialize on refresh."""
    merged = dict(refreshed)
    for key in ("mode", "services", "requested_scopes"):
        if key in existing and key not in merged:
            merged[key] = existing[key]
    return merged


def _load_token_payload(path: Path = TOKEN_PATH) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _service_scopes(services: str, mode: str = "full") -> list[str]:
    """Scopes of a comma-separated ``--services`` list in the selected mode."""
    if mode not in MODE_SERVICE_SCOPES:
        raise ValueError(f"Unknown scope mode: {mode}")
    scope_map = MODE_SERVICE_SCOPES[mode]
    names = [name.strip().lower() for name in services.split(",") if name.strip()]
    if not names or any(name not in scope_map for name in names):
        print(f"ERROR: --services {services!r}: choose from {', '.join(scope_map)}")
        sys.exit(2)
    return list(dict.fromkeys(scope for name in names for scope in scope_map[name]))


def _payload_scopes(payload: dict) -> list[str]:
    raw = payload.get("scopes") or payload.get("scope") or []
    return [s.strip() for s in (raw.split() if isinstance(raw, str) else raw) if s.strip()]


def _missing_scopes_from_payload(payload: dict, required: list[str] | None = None) -> list[str]:
    """Scopes the token lacks. One that records none has nothing to compare, unless some are *required*."""
    granted = _payload_scopes(payload)
    if not granted and not required:
        return []
    return sorted(scope for scope in required or SCOPES if scope not in granted)


def _format_missing_scopes(missing_scopes: list[str]) -> str:
    bullets = "\n".join(f"  - {scope}" for scope in missing_scopes)
    return (
        "Token is valid but missing required Google Workspace scopes:\n"
        f"{bullets}\n"
        "Run the Google Workspace setup again from this same Hermes profile to refresh consent."
    )


def install_deps():
    """Sync Hermes' declared Google extra, ready for the next process."""
    if pm is None:
        print("ERROR: Run this script in the Hermes environment; use hermes setup first.")
        return False
    try:
        pm.sync_venv(["google"], explicit=True)
    except Exception as exc:
        print(f"ERROR: Failed to install Google dependencies: {exc}")
        return False
    print("Google dependencies synced. Restart Hermes, then rerun setup to continue OAuth.")
    return True


def _ensure_deps():
    """Let PM check imports and stop if activation needs a new process."""
    if pm is None:
        print("ERROR: Run this script in the Hermes environment; use hermes setup first.")
        sys.exit(1)
    try:
        pm.ensure_import("google")
    except Exception as exc:
        print(f"ERROR: Google dependencies unavailable: {exc}")
        sys.exit(1)


def check_auth_live(required: list[str] | None = None, mode: str = "full"):
    """Check auth and probe a service that the token actually grants."""
    # quiet=True suppresses the "AUTHENTICATED" print from check_auth so the
    # final status line reflects the live-call outcome (OK or FAILED).
    if not check_auth(quiet=True, required=required, mode=mode):
        return False
    granted = set(_payload_scopes(_load_token_payload(TOKEN_PATH)))
    gmail_read_scopes = {
        _SCOPE + "gmail.readonly",
        _SCOPE + "gmail.metadata",
        _SCOPE + "gmail.messages.readonly",
        _SCOPE + "gmail.modify",
        _SCOPE + "gmail.compose",
        "https://mail.google.com/",
    }
    if not granted:
        # Legacy tokens may not record scopes; retain the old Calendar probe.
        probe = "calendar"
    elif granted & gmail_read_scopes:
        probe = "gmail"
    elif granted & {_SCOPE + "calendar", _SCOPE + "calendar.readonly"}:
        probe = "calendar"
    elif granted & {_SCOPE + "drive", _SCOPE + "drive.readonly"}:
        probe = "drive"
    elif granted & {_SCOPE + "contacts", _SCOPE + "contacts.readonly"}:
        probe = "contacts"
    else:
        print("LIVE_CHECK_FAILED: no supported read probe for the granted services. Use --check.")
        return False
    try:
        from googleapiclient.discovery import build
        from google.oauth2.credentials import Credentials
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH))
        if probe == "gmail":
            service = build("gmail", "v1", credentials=creds)
            service.users().labels().list(userId="me").execute()
        elif probe == "calendar":
            service = build("calendar", "v3", credentials=creds)
            service.calendarList().list(maxResults=1).execute()
        elif probe == "drive":
            service = build("drive", "v3", credentials=creds)
            service.files().list(pageSize=1).execute()
        else:
            service = build("people", "v1", credentials=creds)
            service.people().connections().list(resourceName="people/me", pageSize=1).execute()
        print(f"LIVE_CHECK_OK: Real {probe} API call succeeded.")
        return True
    except Exception as e:
        err_str = str(e).lower()
        if "disabled_client" in err_str or "invalid_client" in err_str:
            print(f"LIVE_CHECK_FAILED: OAuth client or account disabled: {e}")
            print("  1. Check Google Cloud Console for disabled OAuth client")
            print("  2. Check myaccount.google.com for account status")
            print("  3. Do NOT retry with a disabled account")
        else:
            print(f"LIVE_CHECK_FAILED: {e}")
        return False


def _report_ungranted(missing_scopes: list[str]) -> bool:
    print("NOT_GRANTED: signed in, but this login does not include:")
    for s in missing_scopes:
        print(f"  - {s}")
    return False


def check_auth(quiet: bool = False, required: list[str] | None = None, mode: str = "full"):
    """Check if stored credentials are valid, and hold every *required* scope. Prints status, exits 0 or 1."""
    if mode not in MODE_SCOPES:
        raise ValueError(f"Unknown scope mode: {mode}")
    if not TOKEN_PATH.exists():
        print(f"NOT_AUTHENTICATED: No token at {TOKEN_PATH}")
        return False

    _ensure_deps()
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request

    try:
        # Don't pass scopes — user may have authorized only a subset.
        # Passing scopes forces google-auth to validate them on refresh,
        # which fails with invalid_scope if the token has fewer scopes
        # than requested.
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH))
    except Exception as e:
        print(f"TOKEN_CORRUPT: {e}")
        return False

    payload = _load_token_payload(TOKEN_PATH)
    if required is None and mode in {"read-only", "drafts"}:
        recorded = payload.get("requested_scopes")
        required = recorded if isinstance(recorded, list) and recorded else _service_scopes("all", mode=mode)
    if creds.valid:
        missing_scopes = _missing_scopes_from_payload(payload, required)
        if required and missing_scopes:
            return _report_ungranted(missing_scopes)
        if missing_scopes:
            print(f"AUTHENTICATED (partial): Token valid but missing {len(missing_scopes)} scopes:")
            for s in missing_scopes:
                print(f"  - {s}")
        if not quiet:
            print(f"AUTHENTICATED: Token valid at {TOKEN_PATH}")
        return True

    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            refreshed_payload = _normalize_authorized_user_payload(json.loads(creds.to_json()))
            write_private_json(
                TOKEN_PATH,
                _preserve_token_metadata(payload, refreshed_payload),
            )
            missing_scopes = _missing_scopes_from_payload(_load_token_payload(TOKEN_PATH), required)
            if required and missing_scopes:
                return _report_ungranted(missing_scopes)
            if missing_scopes:
                print(f"AUTHENTICATED (partial): Token refreshed but missing {len(missing_scopes)} scopes:")
                for s in missing_scopes:
                    print(f"  - {s}")
            if not quiet:
                print(f"AUTHENTICATED: Token refreshed at {TOKEN_PATH}")
            return True
        except Exception as e:
            err_str = str(e).lower()
            if "disabled_client" in err_str or "invalid_client" in err_str:
                print(f"OAUTH_CLIENT_DISABLED: {e}")
                print("  The OAuth client or Google account has been disabled.")
                print("  Steps to resolve:")
                print("    1. Check your Google Cloud Console — verify the OAuth client is not disabled")
                print("    2. Check if your Google account itself has been disabled at myaccount.google.com")
                print("    3. If the account is disabled, you can appeal at accounts.google.com/signin/recovery")
                print("    4. Do NOT retry API calls with a disabled account — this may worsen the situation")
                print("    5. If the OAuth client is disabled, create a new one in Google Cloud Console")
            elif "token_revoked" in err_str or "invalid_grant" in err_str:
                print(f"TOKEN_REVOKED: {e}")
                print("  Re-run setup to re-authenticate.")
            else:
                print(f"REFRESH_FAILED: {e}")
            return False

    print("TOKEN_INVALID: Re-run setup.")
    return False


def store_client_secret(path: str):
    """Copy and validate client_secret.json to Hermes home."""
    src = Path(path).expanduser().resolve()
    if not src.exists():
        print(f"ERROR: File not found: {src}")
        sys.exit(1)

    try:
        data = json.loads(src.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        print("ERROR: File is not valid JSON.")
        sys.exit(1)

    if "installed" not in data and "web" not in data:
        print("ERROR: Not a Google OAuth client secret file (missing 'installed' key).")
        print("Download the correct file from: https://console.cloud.google.com/apis/credentials")
        sys.exit(1)

    write_private_json(CLIENT_SECRET_PATH, data)
    print(f"OK: Client secret saved to {CLIENT_SECRET_PATH}")


def _save_pending_auth(
    *,
    state: str,
    code_verifier: str,
    scopes: list[str] | None = None,
    mode: str = "full",
    services: str | None = None,
):
    """Persist the OAuth session bits needed for a later token exchange."""
    write_private_json(
        PENDING_AUTH_PATH,
        {
            "state": state,
            "code_verifier": code_verifier,
            "redirect_uri": REDIRECT_URI,
            "scopes": scopes,
            "mode": mode,
            "services": services,
        },
    )


def _load_pending_auth() -> dict:
    """Load the pending OAuth session created by get_auth_url()."""
    if not PENDING_AUTH_PATH.exists():
        print("ERROR: No pending OAuth session found. Run --auth-url first.")
        sys.exit(1)

    try:
        data = json.loads(PENDING_AUTH_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"ERROR: Could not read pending OAuth session: {e}")
        print("Run --auth-url again to start a fresh OAuth session.")
        sys.exit(1)

    if not data.get("state") or not data.get("code_verifier"):
        print("ERROR: Pending OAuth session is missing PKCE data.")
        print("Run --auth-url again to start a fresh OAuth session.")
        sys.exit(1)

    return data


def _extract_code_and_state(code_or_url: str) -> tuple[str, str | None]:
    """Accept either a raw auth code or the full redirect URL pasted by the user."""
    if not code_or_url.startswith("http"):
        return code_or_url, None

    from urllib.parse import parse_qs, urlparse

    parsed = urlparse(code_or_url)
    params = parse_qs(parsed.query)
    if "code" not in params:
        reason = f" Google answered: {params['error'][0]}." if "error" in params else ""
        print(f"ERROR: No 'code' parameter found in URL.{reason}")
        sys.exit(1)

    state = params.get("state", [None])[0]
    return params["code"][0], state


def _saved_scopes() -> list[str]:
    """Scopes of the saved login: every one when it records none (it was asked for them all)."""
    payload = _load_token_payload(TOKEN_PATH)
    return (_payload_scopes(payload) or SCOPES) if payload else []


def get_auth_url(
    scopes: list[str] | None = None,
    mode: str = "full",
    *,
    _merge_saved: bool = True,
    services: str | None = None,
):
    """Print the OAuth authorization URL for the selected service/mode set.

    Full mode retains the existing behavior of asking for saved scopes too.
    Read-only and drafts modes never inherit a broader saved grant: a
    downgrade requires ``--revoke`` first, or a separate token/profile.
    """
    if mode not in MODE_SCOPES:
        raise ValueError(f"Unknown scope mode: {mode}")
    if not CLIENT_SECRET_PATH.exists():
        print("ERROR: No client secret stored. Run --client-secret first.")
        sys.exit(1)

    _ensure_deps()
    from google_auth_oauthlib.flow import Flow

    requested = list(scopes) if scopes else _service_scopes("all", mode=mode)
    if mode != "full":
        allowed_scopes = MODE_SCOPES[mode]
        unsafe_requested = [scope for scope in requested if scope not in allowed_scopes]
        if unsafe_requested:
            print(f"ERROR: {mode} mode cannot request scopes outside that mode. Use --services with --mode {mode}.")
            sys.exit(2)
    if _merge_saved:
        saved = _saved_scopes()
        if mode != "full":
            unsafe_saved = [scope for scope in saved if scope not in MODE_SCOPES[mode]]
            if unsafe_saved:
                print(
                    f"ERROR: The saved login includes scopes outside {mode} mode. "
                    "Run --revoke first, then retry; otherwise the new consent could retain broader access."
                )
                sys.exit(2)
        requested = list(dict.fromkeys([*requested, *saved]))

    flow = Flow.from_client_secrets_file(
        str(CLIENT_SECRET_PATH),
        scopes=requested,
        redirect_uri=REDIRECT_URI,
        autogenerate_code_verifier=True,
    )
    auth_url, state = flow.authorization_url(
        access_type="offline",
        prompt="consent",
    )
    _save_pending_auth(
        state=state,
        code_verifier=flow.code_verifier,
        scopes=requested,
        mode=mode,
        services=services,
    )
    LAST_AUTH_URL_PATH.write_text(auth_url + "\n", encoding="utf-8")
    _JSON_FIELDS["auth_url"] = auth_url
    # Print just the URL so the agent can extract it cleanly
    print(auth_url)


def _refuse_with_fresh_url(pending_auth: dict, reason: str):
    """This code can never work: offer a new link for the same request, so one retry is enough."""
    print(f"ERROR: {reason} Send the user this new link:")
    get_auth_url(
        pending_auth.get("scopes"),
        mode=pending_auth.get("mode", "full"),
        _merge_saved=False,
        services=pending_auth.get("services"),
    )
    _JSON_FIELDS["fresh_auth_url"] = _JSON_FIELDS.pop("auth_url")
    sys.exit(1)


def exchange_auth_code(code: str, mode: str | None = None):
    """Exchange the authorization code for a token and save it."""
    if not CLIENT_SECRET_PATH.exists():
        print("ERROR: No client secret stored. Run --client-secret first.")
        sys.exit(1)

    pending_auth = _load_pending_auth()
    pending_mode = pending_auth.get("mode") or "full"
    if mode is not None and mode != pending_mode:
        print(f"ERROR: --mode {mode} does not match the pending {pending_mode} authorization.")
        sys.exit(2)
    mode = pending_mode
    raw_callback = code
    code, returned_state = _extract_code_and_state(code)
    if returned_state and returned_state != pending_auth["state"]:
        _refuse_with_fresh_url(pending_auth, "OAuth state mismatch: that redirect came from an older link.")

    _ensure_deps()
    from google_auth_oauthlib.flow import Flow
    from urllib.parse import parse_qs, urlparse

    # Extract granted scopes from the callback URL if the user pasted the full redirect URL.
    requested = pending_auth.get("scopes") or _service_scopes("all", mode=mode)
    granted_scopes = list(requested)
    if isinstance(raw_callback, str) and raw_callback.startswith("http"):
        params = parse_qs(urlparse(raw_callback).query)
        scope_val = (params.get("scope") or [""])[0].strip()
        if scope_val:
            granted_scopes = scope_val.split()

    flow = Flow.from_client_secrets_file(
        str(CLIENT_SECRET_PATH),
        scopes=granted_scopes,
        redirect_uri=pending_auth.get("redirect_uri", REDIRECT_URI),
        state=pending_auth["state"],
        code_verifier=pending_auth["code_verifier"],
    )

    try:
        # Accept partial scopes — user may deselect some permissions in the consent screen
        os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"
        flow.fetch_token(code=code)
    except Exception as e:
        from oauthlib.oauth2 import InvalidClientError, InvalidGrantError
        if isinstance(e, InvalidGrantError):
            _refuse_with_fresh_url(pending_auth, f"Token exchange failed: {e}. The code expired or was already used.")
        print(f"ERROR: Token exchange failed: {e}")
        print("Google rejected the stored client secret. Store a valid one with --client-secret, then try the same "
              "code again." if isinstance(e, InvalidClientError) else "Try the same code again in a moment.")
        sys.exit(1)

    creds = flow.credentials
    token_payload = _normalize_authorized_user_payload(json.loads(creds.to_json()))

    # Store only the scopes actually granted by the user, not what was requested.
    # creds.to_json() writes the requested scopes, which causes refresh to fail
    # with invalid_scope if the user only authorized a subset.
    actually_granted = list(creds.granted_scopes or []) if hasattr(creds, "granted_scopes") and creds.granted_scopes else []
    if actually_granted:
        token_payload["scopes"] = actually_granted
    elif granted_scopes != requested:
        # granted_scopes was extracted from the callback URL
        token_payload["scopes"] = granted_scopes

    if mode in {"read-only", "drafts"}:
        allowed_scopes = MODE_SCOPES[mode]
        unsafe_granted = [
            scope for scope in _payload_scopes(token_payload) if scope not in allowed_scopes
        ]
        if unsafe_granted:
            print(
                f"ERROR: Google returned scopes outside {mode} mode. "
                "The existing token was not replaced; run --revoke and retry with a clean authorization."
            )
            sys.exit(1)

    token_payload["mode"] = mode
    token_payload["requested_scopes"] = list(requested)
    if pending_auth.get("services") is not None:
        token_payload["services"] = pending_auth["services"]

    missing_scopes = _missing_scopes_from_payload(token_payload, requested)
    if missing_scopes:
        print(f"WARNING: Token missing some Google Workspace scopes: {', '.join(missing_scopes)}")
        print("Some services may not be available.")

    write_private_json(TOKEN_PATH, token_payload)
    PENDING_AUTH_PATH.unlink(missing_ok=True)
    print(f"OK: Authenticated. Token saved to {TOKEN_PATH}")
    print(f"Profile-scoped token location: {display_hermes_home()}/google_token.json")


def revoke():
    """Revoke stored token and delete it."""
    if not TOKEN_PATH.exists():
        print("No token to revoke.")
        return

    _ensure_deps()
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request

    try:
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH))
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())

        import urllib.request
        urllib.request.urlopen(
            urllib.request.Request(
                f"https://oauth2.googleapis.com/revoke?token={creds.token}",
                method="POST",
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            ),
            timeout=15,
        )
        print("Token revoked with Google.")
    except Exception as e:
        print(f"Remote revocation failed (token may already be invalid): {e}")

    TOKEN_PATH.unlink(missing_ok=True)
    PENDING_AUTH_PATH.unlink(missing_ok=True)
    print(f"Deleted {TOKEN_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Google Workspace OAuth setup for Hermes")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Check if auth is valid (exit 0=yes, 1=no)")
    group.add_argument("--check-live", action="store_true", help="Check auth with a real API call (detects disabled_client)")
    group.add_argument("--client-secret", metavar="PATH", help="Store OAuth client_secret.json")
    group.add_argument("--auth-url", action="store_true", help="Print OAuth URL for user to visit")
    group.add_argument("--auth-code", metavar="CODE", help="Exchange auth code for token")
    group.add_argument("--revoke", action="store_true", help="Revoke and delete stored token")
    group.add_argument("--install-deps", action="store_true", help="Install Python dependencies")
    parser.add_argument("--services", metavar="LIST",
                        help=f"With --auth-url, --check, or --check-live: comma-separated from {', '.join(SERVICE_SCOPES)}")
    parser.add_argument("--mode", choices=["full", "read-only", "drafts"], default=None,
                        help="OAuth access mode; drafts allows draft creation without send/modify scopes")
    parser.add_argument("--format", choices=["text", "json"], default="text", help="Output format")
    args = parser.parse_args()
    if args.services is not None and not (args.auth_url or args.check or args.check_live):
        parser.error("--services works with --auth-url, --check, and --check-live only")
    if args.format == "text":
        return _run(args)

    out, code = io.StringIO(), 0
    with contextlib.redirect_stdout(out):
        try:
            _run(args)
        except SystemExit as e:
            code = e.code or 0
    print(json.dumps({"status": "error" if code else "ok", "message": out.getvalue().strip(), **_JSON_FIELDS}))
    sys.exit(code)


def _run(args):
    mode = args.mode or "full"
    scopes = _service_scopes(args.services, mode=mode) if args.services is not None else None
    required = scopes
    if args.check:
        sys.exit(0 if check_auth(required=required, mode=mode) else 1)
    if getattr(args, "check_live", False):
        sys.exit(0 if check_auth_live(required=required, mode=mode) else 1)
    elif args.client_secret:
        store_client_secret(args.client_secret)
    elif args.auth_url:
        get_auth_url(scopes, mode=mode, services=args.services)
    elif args.auth_code:
        exchange_auth_code(args.auth_code, mode=args.mode)
    elif args.revoke:
        revoke()
    elif args.install_deps:
        sys.exit(0 if install_deps() else 1)


if __name__ == "__main__":
    main()
