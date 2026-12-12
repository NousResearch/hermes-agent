"""Kilo UTS public-client OAuth and pooled account lifecycle."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

from hermes_cli.auth_constants import AuthError, httpx
from hermes_cli import auth_device_flow as device
from hermes_cli import auth_oauth_pkce_plugin as pkce

PROVIDER = "kilocode"
ISSUER = "https://uts.kiloapps.io"
CLIENT_ID = f"{ISSUER}/oauth/clients/hermes"
RESOURCE = "https://ai-gateway.kilo.ai"
GATEWAY = f"{RESOURCE}/api/v1"
INFERENCE = "kilo-gateway:inference"
PROFILE = "kilo-gateway:profile.read"
SCOPE = f"{INFERENCE} {PROFILE}"
APPS_URL = f"{ISSUER}/signin/apps"
SOURCE = "manual:kilo_uts"
_SIGN_IN = "hermes auth add kilocode --type oauth"


@dataclass(frozen=True)
class Grant:
    access_token: str
    expires_in: int
    refresh_token: str
    profile_token: str | None

    def token_fields(self) -> dict[str, Any]:
        return {
            "access_token": self.access_token,
            "expires_in": self.expires_in,
            "refresh_token": self.refresh_token,
        }


def _error(message: str, code: str = "oauth_kilo_request_failed") -> AuthError:
    return AuthError(message, provider=PROVIDER, code=code)


def _client() -> httpx.Client:
    from hermes_cli.auth import _default_verify

    return httpx.Client(follow_redirects=False, verify=_default_verify(), timeout=12.0)


def _post_form(client: httpx.Client, path: str, fields: dict[str, str]) -> httpx.Response:
    return client.post(f"{ISSUER}{path}", data={**fields, "client_id": CLIENT_ID},
                       headers={"Accept": "application/json"})


def _post(client: httpx.Client, path: str, fields: dict[str, str]) -> httpx.Response:
    try:
        return _post_form(client, path, fields)
    except httpx.HTTPError as exc:
        raise _error(f"Kilo sign-in endpoint did not respond. Start again with `{_SIGN_IN}`.") from exc


def _json(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            return payload
    except ValueError:
        pass
    raise _error("Kilo returned an invalid response.", "oauth_kilo_invalid_response")


def _positive_seconds(value: Any) -> int:
    if type(value) is not int or not 0 < value <= 2**31 - 1:
        raise _error("Kilo returned an invalid token or device lifetime.", "oauth_kilo_invalid_response")
    return value


def _token(value: Any) -> str:
    if not isinstance(value, str) or not value or not all(32 < ord(c) < 127 for c in value):
        raise _error("Kilo returned invalid credential material.", "oauth_kilo_invalid_response")
    return value


def _issued_for(payload: list, scope: str) -> dict[str, Any] | None:
    matches = [item for item in payload if isinstance(item, dict) and item.get("scope") == scope
               and item.get("audience") == "kilo-gateway"]
    if len(matches) == 1 and matches[0].get("token_type") == "Bearer":
        return matches[0]
    return None


def _grant(payload: dict[str, Any], *, previous_refresh: str | None = None) -> Grant:
    issued = payload.get("issued_tokens")
    if not isinstance(issued, list) or not (inference := _issued_for(issued, INFERENCE)):
        raise _error("Kilo did not return a unique inference bearer.", "oauth_kilo_invalid_response")
    refresh = _token(payload.get("refresh_token"))
    if refresh == previous_refresh:
        raise _error("Kilo returned an unrotated refresh token.", "oauth_kilo_invalid_response")
    _positive_seconds(payload.get("refresh_token_expires_in"))
    inference_token = _token(inference.get("access_token"))
    ttl = _positive_seconds(inference.get("expires_in"))
    profile_token = None
    if profile := _issued_for(issued, PROFILE):
        try:
            _positive_seconds(profile.get("expires_in"))
            candidate = _token(profile.get("access_token"))
            if candidate != inference_token:
                profile_token = candidate
        except AuthError:
            pass  # Profile data is optional; inference remains usable.
    return Grant(inference_token, ttl, refresh, profile_token)


def _grant_error(response: httpx.Response, payload: dict[str, Any]) -> AuthError:
    if response.status_code == 400 and payload.get("error") == "access_denied":
        return pkce.OAuthLoginCancelled("Kilo sign-in canceled.", provider=PROVIDER, code="oauth_access_denied")
    return _error(f"Kilo did not issue credentials (HTTP {response.status_code}). Start again with `{_SIGN_IN}`.")


def _browser_login(client: httpx.Client, args: Any) -> Grant:
    result: Grant | None = None

    def exchange(form: dict[str, str]) -> dict[str, Any]:
        nonlocal result
        response = _post(client, "/token", form)
        payload = _json(response)
        if response.status_code != 200:
            raise _grant_error(response, payload)
        result = _grant(payload)
        return result.token_fields()

    timeout = getattr(args, "timeout", None)
    cfg = pkce.OAuthPKCEConfig(
        client_id=CLIENT_ID, authorize_url=f"{ISSUER}/authorize", token_url=f"{ISSUER}/token",
        scopes=(INFERENCE, PROFILE), extra_authorize_params={"resource": RESOURCE}, label="Kilo",
        expected_issuer=ISSUER, allow_manual_callback_paste=False, token_request=exchange,
        timeout_seconds=timeout if timeout and timeout > 0 else pkce.DEFAULT_OAUTH_TIMEOUT_SECONDS,
    )
    pkce.login(PROVIDER, cfg, force_consent=bool(getattr(args, "force_consent", False)))
    if result is None:
        raise _error("Kilo did not issue credentials.")
    return result


def _device_login(client: httpx.Client, *, timeout: float | None = None) -> Grant:
    response = _post(client, "/device_authorization", {"scope": SCOPE, "resource": RESOURCE})
    payload = _json(response)
    if response.status_code != 200:
        raise _grant_error(response, payload)
    verify_url = f"{ISSUER}/device"
    if payload.get("verification_uri") != verify_url:
        raise _error("Kilo returned an unexpected device verification URL.", "oauth_kilo_invalid_response")
    device_code = _token(payload.get("device_code"))
    user_code = _token(payload.get("user_code"))
    expires_in = _positive_seconds(payload.get("expires_in"))
    interval = _positive_seconds(payload.get("interval", 5))
    print(f"\nOpen {verify_url} and type this code: {user_code}\n"
          "Typing the code works without the link-only passkey step-up.\n"
          "Waiting for approval (Ctrl+C to cancel)…")
    if timeout and timeout > 0:
        expires_in = min(expires_in, timeout)
    result = device._poll_device_token_generic(
        lambda: _post(client, "/token", {"grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                                         "device_code": device_code}),
        expires_in=expires_in, poll_interval=interval, strict_single_use=True,
        validate_success=lambda _: None, on_error=_grant_error,
        on_non_json_error=lambda _: _error("Kilo did not return a valid device token response."),
        on_timeout=lambda: _error(f"The Kilo device code expired. Start again with `{_SIGN_IN}`."),
    )
    return _grant(result)


def _display(value: Any) -> str:
    return " ".join("".join(c for c in value if c.isprintable()).split())[:100] if isinstance(value, str) else ""


def _profile_label(client: httpx.Client, bearer: str | None) -> tuple[str, str | None]:
    if bearer:
        try:
            response = client.get(f"{GATEWAY}/profile", headers={"Authorization": f"Bearer {bearer}"})
            if response.status_code == 200:
                payload = _json(response)
                account = payload.get("account")
                org = payload.get("organization")
                if isinstance(account, dict) and "organization" in payload:
                    account_id = account.get("id")
                    name = _display(account.get("name")) or _display(account.get("email"))
                    org_name = "Personal" if org is None else _display(org.get("name")) if isinstance(org, dict) else ""
                    if name and org_name:
                        return f"{name} ({org_name})", account_id if isinstance(account_id, str) else None
        except (httpx.HTTPError, AuthError):
            pass
    print("Kilo profile details were unavailable; the sign-in still works.")
    return "Kilo account", None


def sign_in(args: Any):
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from agent.credential_pool_plugin import REFRESH_FENCE
    from hermes_cli.auth import mark_provider_active_if_unset

    try:
        with _client() as client:
            if getattr(args, "no_browser", False) or device._is_remote_session() or not device._can_open_graphical_browser():
                grant = _device_login(client, timeout=getattr(args, "timeout", None))
            else:
                try:
                    grant = _browser_login(client, args)
                except AuthError as exc:
                    if exc.code != "oauth_callback_bind_failed":
                        raise
                    grant = _device_login(client, timeout=getattr(args, "timeout", None))
            issued_at = time.time()
            label, sub = _profile_label(client, grant.profile_token)
    except pkce.OAuthLoginCancelled:
        print("Kilo sign-in canceled. Existing credentials were kept unchanged.")
        return None
    except KeyboardInterrupt:
        print("\nKilo sign-in canceled. Existing credentials were kept unchanged.")
        raise SystemExit(130) from None
    entry = load_pool(PROVIDER).add_entry(PooledCredential(
        provider=PROVIDER, id=uuid.uuid4().hex[:12], label=_display(getattr(args, "label", None)) or label,
        auth_type=AUTH_TYPE_OAUTH, priority=0, source=SOURCE, base_url=GATEWAY,
        access_token=grant.access_token, refresh_token=grant.refresh_token,
        expires_at_ms=int((issued_at + grant.expires_in) * 1000),
        extra={REFRESH_FENCE: {"state": "ready", "generation": 0}, "kilo_account_id": sub},
    ))
    mark_provider_active_if_unset(PROVIDER)
    priority = getattr(args, "priority", None)
    if priority is not None:
        load_pool(PROVIDER).move_entry(entry.id, int(priority))
    print(f"Signed in to Kilo as {entry.label} (credential {entry.id}).")
    return entry


def refresh_credential(entry) -> dict[str, Any]:
    from agent.credential_pool_plugin import UnspentRefreshToken
    from agent.retry_utils import parse_retry_after_seconds
    from hermes_cli.auth import _utc_now_z

    previous = _token(entry.refresh_token)
    with _client() as client:
        try:
            response = _post_form(client, "/token", {"grant_type": "refresh_token", "refresh_token": previous})
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise UnspentRefreshToken(5) from exc
        payload = _json(response)
    if response.status_code == 429 and payload.get("error") == "temporarily_unavailable":
        retry_after = parse_retry_after_seconds(response.headers)
        raise UnspentRefreshToken(30 if retry_after is None else retry_after)
    if response.status_code != 200:
        raise _grant_error(response, payload)
    grant = _grant(payload, previous_refresh=previous)
    return {
        "access_token": grant.access_token, "refresh_token": grant.refresh_token,
        "expires_at_ms": int((time.time() + grant.expires_in) * 1000), "last_refresh": _utc_now_z(),
    }


def disconnect_account(*, mode: str = "disconnect", sub: str | None = None) -> dict[str, Any]:
    from hermes_cli import auth

    # The active store only. A named profile can use (and refresh) the root grant,
    # but it never owns its removal or revocation.
    with auth._auth_store_lock(timeout_seconds=20):
        store = auth._load_auth_store()
        pools = auth._store_section(store, "credential_pool")
        rows = pools.get(PROVIDER, [])
        if not isinstance(rows, list):
            rows = []
        matches = [row for row in rows if isinstance(row, dict) and row.get("source") == SOURCE
                   and row.get("auth_type") == "oauth"]
        if sub:
            labels = [row for row in matches if row.get("label") == sub]
            matches = ([row for row in matches if row.get("id") == sub]
                       or [row for row in matches if row.get("kilo_account_id") == sub]
                       or (labels if len(labels) == 1 else []))
        if not matches:
            return {"removed": 0, "revoked": None}
        pools[PROVIDER] = [row for row in rows if row not in matches]
        auth._save_auth_store(store, strict_fsync=True)
    revoked = True
    try:
        with _client() as client:
            for row in matches:
                try:
                    token = _token(row.get("refresh_token") or row.get("revoke_refresh_token"))
                    response = _post(client, "/revoke", {"token": token})
                    revoked &= response.status_code == 200
                except AuthError:
                    revoked = False
    except (httpx.HTTPError, OSError, KeyboardInterrupt):
        revoked = False
    outcome = {"removed": len(matches), "removed_pool_entries": len(matches), "revoked": revoked}
    if not revoked:
        outcome["message"] = f"Local sign-in removed; remote revocation was not confirmed. Manage access at {APPS_URL}."
    return outcome


def classify_api_error(error: Exception, *, status_code: int | None, **_: Any) -> dict[str, Any] | None:
    request = getattr(error, "request", None)
    if status_code == 403 and getattr(request, "extensions", {}).get("hermes_bound_oauth") == PROVIDER:
        return {"reason": "auth_permanent", "retryable": False, "should_rotate_credential": False,
                "should_fallback": False}
    return None


def auth_handler(action: str, args: Any) -> bool:
    if action == "add" and getattr(args, "auth_type", None) == "oauth":
        if getattr(args, "api_key", None):
            args.auth_type = "api-key"
            return False
        sign_in(args)
        return True
    if action in ("logout", "disconnect"):
        sub = (getattr(args, "sub", "") or "").strip()
        result = disconnect_account(sub=sub or None)
        if not result["removed"]:
            if sub:
                raise SystemExit("No owned Kilo OAuth credential matches --sub; nothing was changed.")
            print("No owned Kilo OAuth sign-in to remove. API keys were kept.")
        elif result["revoked"]:
            print(f"Logged out of Kilo ({result['removed']} OAuth credential(s) removed and revoked).")
        else:
            print(result["message"])
        return True
    if action == "status":
        from agent.credential_pool import load_pool
        from agent.credential_pool_plugin import refresh_fence_state

        rows = [row for row in load_pool(PROVIDER).entries() if row.source == SOURCE]
        if not rows:
            return False  # keep existing API-key status
        print("kilocode: OAuth credentials")
        for row in rows:
            state, _, deadline = refresh_fence_state(row)
            if state in ("in_flight", "reconnect_required"):
                note = f"reconnect required (`{_SIGN_IN}`)"
            elif state == "cooldown_until" and deadline > time.time():
                note = f"refresh available in {int(deadline - time.time()) + 1}s"
            else:
                note = "logged in" if (row.expires_at_ms or 0) > time.time() * 1000 else "needs refresh"
            print(f"  {row.label} [{row.id}]: {note}")
        return True
    return False
