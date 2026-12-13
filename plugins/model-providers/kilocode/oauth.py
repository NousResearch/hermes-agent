"""Kilo UTS public-client OAuth and its bound inference transport."""

from __future__ import annotations

import base64
import json
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from typing import TYPE_CHECKING, Any

from hermes_cli import auth_device_flow as device
from hermes_cli import auth_oauth_pkce_plugin as pkce
from hermes_cli.auth_constants import AuthError

if TYPE_CHECKING:
    import httpx

PROVIDER = "kilocode"
ISSUER = "https://uts.kiloapps.io"
CLIENT_ID = f"{ISSUER}/oauth/clients/hermes"
RESOURCE = "https://ai-gateway.kilo.ai"
GATEWAY = f"{RESOURCE}/api/v1"
INFERENCE = "kilo-gateway:inference"
APPS_URL = f"{ISSUER}/signin/apps"
SOURCE = "manual:kilo_uts"
_SIGN_IN = "hermes auth add kilocode --type oauth"


@dataclass(frozen=True)
class Grant:
    access_token: str
    expires_in: int
    refresh_token: str


def _error(message: str, code: str = "oauth_kilo_request_failed") -> AuthError:
    return AuthError(message, provider=PROVIDER, code=code)


def _client() -> httpx.Client:
    import httpx
    from hermes_cli.auth import default_httpx_verify

    return httpx.Client(follow_redirects=False, trust_env=False, verify=default_httpx_verify(), timeout=12.0)


def _post_form(client: httpx.Client, path: str, fields: dict[str, str]) -> httpx.Response:
    return client.post(f"{ISSUER}{path}", data={**fields, "client_id": CLIENT_ID}, headers={"Accept": "application/json"})


def _post(client: httpx.Client, path: str, fields: dict[str, str]) -> httpx.Response:
    import httpx

    try:
        return _post_form(client, path, fields)
    except httpx.HTTPError:
        raise _error(f"Kilo sign-in endpoint did not respond. Start again with `{_SIGN_IN}`.") from None


def _json(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            return payload
    except ValueError:
        pass
    raise _error("Kilo returned an invalid response.", "oauth_kilo_invalid_response")


def _positive_seconds(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 < value <= 2**31 - 1:
        raise _error("Kilo returned an invalid credential lifetime.", "oauth_kilo_invalid_response")
    return value


def _token(value: Any) -> str:
    if not isinstance(value, str) or not value or not all(32 < ord(c) < 127 for c in value):
        raise _error("Kilo returned invalid credential material.", "oauth_kilo_invalid_response")
    return value


def _grant(payload: dict[str, Any], *, previous_refresh: str | None = None) -> Grant:
    issued = payload.get("issued_tokens")
    matches = [item for item in issued if isinstance(item, dict) and item.get("scope") == INFERENCE
               and item.get("audience") == "kilo-gateway"] if isinstance(issued, list) else []
    if len(matches) != 1 or matches[0].get("token_type") != "Bearer":
        raise _error("Kilo did not return a unique inference bearer.", "oauth_kilo_invalid_response")
    refresh = _token(payload.get("refresh_token"))
    if refresh == previous_refresh:
        raise _error("Kilo returned an unrotated refresh token.", "oauth_kilo_invalid_response")
    _positive_seconds(payload.get("refresh_token_expires_in"))
    bearer = matches[0]
    return Grant(_token(bearer.get("access_token")), _positive_seconds(bearer.get("expires_in")), refresh)


def _grant_error(response: httpx.Response, payload: dict[str, Any]) -> AuthError:
    if response.status_code == 400 and payload.get("error") == "access_denied":
        return pkce.OAuthLoginCancelled("Kilo sign-in canceled.", provider=PROVIDER, code="oauth_access_denied")
    return _error(f"Kilo did not issue credentials (HTTP {response.status_code}). Start again with `{_SIGN_IN}`.")


def _browser_login(client: httpx.Client, args: Any) -> Grant:
    exchanged: list[Grant] = []

    def exchange(form: dict[str, str]) -> dict[str, Any]:
        response = _post(client, "/token", form)
        payload = _json(response)
        if response.status_code != 200:
            raise _grant_error(response, payload)
        grant = _grant(payload)
        exchanged[:] = [grant]
        return {"access_token": grant.access_token, "refresh_token": grant.refresh_token, "expires_in": grant.expires_in}

    timeout = getattr(args, "timeout", None)
    cfg = pkce.OAuthPKCEConfig(
        client_id=CLIENT_ID, authorize_url=f"{ISSUER}/authorize", token_url=f"{ISSUER}/token",
        scopes=(INFERENCE,), extra_authorize_params={"resource": RESOURCE}, label="Kilo",
        expected_issuer=ISSUER, allow_manual_callback_paste=False, token_request=exchange,
        timeout_seconds=timeout if timeout and timeout > 0 else pkce.DEFAULT_OAUTH_TIMEOUT_SECONDS,
    )
    fields = pkce.login(PROVIDER, cfg, force_consent=bool(getattr(args, "force_consent", False)))
    if exchanged and exchanged[0].access_token == fields.get("access_token") and exchanged[0].refresh_token == fields.get("refresh_token"):
        return exchanged[0]
    expires_in = fields.get("expires_in")
    if expires_in is None and isinstance(fields.get("expires_at_ms"), (int, float)):
        expires_in = max(1, int((float(fields["expires_at_ms"]) - time.time() * 1000) // 1000))
    return Grant(fields["access_token"], _positive_seconds(expires_in), fields["refresh_token"])


def _device_login(client: httpx.Client, *, timeout: float | None = None) -> Grant:
    response = _post(client, "/device_authorization", {"scope": INFERENCE, "resource": RESOURCE})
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
    print(f"\nOpen {verify_url} and type this code: {user_code}\nWaiting for approval (Ctrl+C to cancel)…")
    deadline = time.monotonic() + (min(expires_in, timeout) if timeout and timeout > 0 else expires_in)
    while (now := time.monotonic()) < deadline:
        time.sleep(min(interval, deadline - now))
        if time.monotonic() >= deadline:
            break
        response = _post(client, "/token", {"grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                                            "device_code": device_code})
        payload = _json(response)
        if response.status_code == 200:
            return _grant(payload)
        if response.status_code != 400 or payload.get("error") not in ("authorization_pending", "slow_down"):
            raise _grant_error(response, payload)
        if payload["error"] == "slow_down":
            interval += 5
    raise _error(f"The Kilo device code expired. Start again with `{_SIGN_IN}`.")


def sign_in(args: Any):
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from agent.credential_pool_plugin import REFRESH_FENCE, owns_oauth_store
    from hermes_cli import auth

    if not owns_oauth_store():
        raise _error("Use a separate auth.json for this profile before signing in to Kilo.")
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
    except pkce.OAuthLoginCancelled:
        print("Kilo sign-in canceled. Existing credentials were kept unchanged.")
        return None
    except KeyboardInterrupt:
        print("\nKilo sign-in canceled. Existing credentials were kept unchanged.")
        raise SystemExit(130) from None
    with auth._auth_store_lock():
        if not owns_oauth_store():
            raise _error("Use a separate auth.json for this profile before signing in to Kilo.")
        pool = load_pool(PROVIDER)
        entry = pool.add_entry(PooledCredential(
            provider=PROVIDER, id=uuid.uuid4().hex[:12], label=getattr(args, "label", None) or "Kilo account",
            auth_type=AUTH_TYPE_OAUTH, priority=0, source=SOURCE, base_url=GATEWAY,
            access_token=grant.access_token, refresh_token=grant.refresh_token,
            expires_at_ms=int((time.time() + grant.expires_in) * 1000),
            extra={REFRESH_FENCE: {"state": "ready", "generation": 0}},
        ))
        auth.mark_provider_active_if_unset(PROVIDER)
        if (priority := getattr(args, "priority", None)) is not None:
            pool.move_entry(entry.id, priority)
    print(f"Signed in to Kilo as {entry.label} (credential {entry.id}).")
    return entry


def refresh_credential(entry) -> dict[str, Any]:
    import httpx
    from agent.credential_pool_plugin import UnspentRefreshToken
    from agent.retry_utils import parse_retry_after_seconds

    previous = _token(entry.refresh_token)
    with _client() as client:
        try:
            response = _post_form(client, "/token", {"grant_type": "refresh_token", "refresh_token": previous})
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise UnspentRefreshToken(5) from exc
        payload = _json(response)
    if response.status_code == 429 and payload.get("error") == "temporarily_unavailable":
        delay = parse_retry_after_seconds(response.headers)
        raise UnspentRefreshToken(max(1, delay) if delay is not None else 30)
    if response.status_code != 200:
        raise _grant_error(response, payload)
    grant = _grant(payload, previous_refresh=previous)
    return {"access_token": grant.access_token, "refresh_token": grant.refresh_token,
            "expires_at_ms": int((time.time() + grant.expires_in) * 1000),
            "last_refresh": datetime.now(UTC).isoformat().replace("+00:00", "Z")}


def disconnect_account(*, mode: str = "disconnect", sub: str | None = None) -> dict[str, Any]:
    import httpx
    from agent.credential_pool_plugin import owns_oauth_store
    from hermes_cli import auth

    with auth._auth_store_lock(timeout_seconds=20):
        if not owns_oauth_store():
            return {"removed": 0, "revoked": None}
        store = auth._load_auth_store()
        pools = auth._store_section(store, "credential_pool")
        rows = pools.get(PROVIDER, [])
        matches = [row for row in rows if isinstance(row, dict) and row.get("source") == SOURCE
                   and row.get("auth_type") == "oauth"] if isinstance(rows, list) else []
        if sub:
            labels = [row for row in matches if row.get("label") == sub]
            matches = ([row for row in matches if row.get("id") == sub]
                       or (labels if mode != "remove" and len(labels) == 1 else []))
        if not matches:
            return {"removed": 0, "revoked": None}
        pools[PROVIDER] = [row for row in rows if row not in matches]
        auth._save_auth_store(store)
    if mode == "sign_out":
        return {"removed": len(matches), "removed_pool_entries": len(matches), "revoked": None}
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


def auth_handler(action: str, args: Any) -> bool:
    if action == "add" and getattr(args, "auth_type", None) == "oauth":
        if getattr(args, "api_key", None):
            args.auth_type = "api-key"
            return False
        sign_in(args)
        return True
    if action in ("remove", "logout", "disconnect"):
        sub = (getattr(args, "sub", "") or "").strip()
        result = disconnect_account(mode=action, sub=sub or None)
        if not result["removed"]:
            if sub:
                raise SystemExit("No matching owned Kilo OAuth credential; nothing was changed.")
            print("No owned Kilo OAuth sign-in to remove. API keys were kept.")
        elif result["revoked"]:
            print(f"Removed {result['removed']} Kilo OAuth credential(s); Kilo acknowledged the revocation request.")
        else:
            print(result["message"])
        return True
    return False


def oauth_bearer_claims(token: str) -> bool:
    """Recognize a stale Kilo JWT only to reject a send; these claims are not verified."""
    parts = token.split(".", 3)
    if len(parts) != 3 or len(parts[1]) > 8192:
        return False
    try:
        payload = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
    except (ValueError, RecursionError):
        return False
    audience = payload.get("aud") if isinstance(payload, dict) and payload.get("iss") == ISSUER else None
    return audience in ("kilo-gateway", RESOURCE) or (
        isinstance(audience, list) and any(value in ("kilo-gateway", RESOURCE) for value in audience)
    )


def classify_api_error(error: Exception, *, status_code: int | None, **_: Any) -> dict[str, Any] | None:
    request = getattr(error, "request", None)
    if status_code == 403 and getattr(request, "extensions", {}).get("hermes_bound_oauth"):
        return {"reason": "auth_permanent", "retryable": False, "should_rotate_credential": False,
                "should_fallback": False}
    return None


def _gateway_http(bearer: str, row_id: str, *, async_mode: bool = False) -> Any:
    import httpx
    from hermes_cli.auth import default_httpx_verify

    target = httpx.URL(GATEWAY)

    def guard(request: httpx.Request) -> None:
        url = request.url
        if (url.scheme, url.host, url.port) != (target.scheme, target.host, target.port) or url.userinfo or not (
            url.path == target.path or url.path.startswith(target.path + "/")
        ) or any(part in (".", "..") for part in url.path.split("/")):
            raise RuntimeError("Refusing to send a Kilo OAuth bearer outside its gateway.")
        request.headers["Host"] = target.host
        request.headers["Authorization"] = f"Bearer {bearer}"
        request.headers.pop("X-KiloCode-OrganizationId", None)
        request.extensions["hermes_bound_oauth"] = row_id

    def refuse_redirect(response: httpx.Response) -> None:
        if response.has_redirect_location:
            raise RuntimeError("Kilo OAuth inference does not follow redirects.")

    async def aguard(request: httpx.Request) -> None:
        guard(request)

    async def arefuse_redirect(response: httpx.Response) -> None:
        refuse_redirect(response)

    kwargs = {"trust_env": False, "follow_redirects": False, "verify": default_httpx_verify()}
    if async_mode:
        return httpx.AsyncClient(**kwargs, event_hooks={"request": [aguard], "response": [arefuse_redirect]})
    return httpx.Client(**kwargs, event_hooks={"request": [guard], "response": [refuse_redirect]})


@cache
def _gateway_client_type():
    from openai import AsyncOpenAI, OpenAI

    class GatewayClient(OpenAI):
        @staticmethod
        def HERMES_ASYNC_CLIENT(sync_client):
            return AsyncOpenAI(
                api_key=sync_client.api_key, base_url=GATEWAY, timeout=sync_client.timeout,
                max_retries=0, default_headers=sync_client.kilo_default_headers,
                http_client=_gateway_http(sync_client.api_key, sync_client.kilo_row_id, async_mode=True),
            )

    return GatewayClient


def create_client(*, api_key: Any = "", base_url: str = "", **kwargs: Any) -> Any:
    from agent.credential_pool_plugin import refresh_fence_state
    from agent.credential_pool import PooledCredential
    from hermes_cli.auth import read_credential_pool

    if not isinstance(api_key, str) or not api_key:
        return None
    row = next((row for row in read_credential_pool(PROVIDER) if isinstance(row, dict) and row.get("source") == SOURCE
                and row.get("auth_type") == "oauth" and row.get("access_token") == api_key), None)
    if row is None:
        if oauth_bearer_claims(api_key):
            raise RuntimeError(f"Stale Kilo OAuth bearer. Resolve the saved sign-in again or run `{_SIGN_IN}`.")
        return None
    credential = PooledCredential.from_dict(PROVIDER, row)
    if base_url.rstrip("/") != GATEWAY or refresh_fence_state(credential)[0] not in ("ready", "cooldown_until") or (
        credential.last_status == "dead" or (credential.expires_at_ms or 0) <= time.time() * 1000
    ):
        raise RuntimeError("Refusing an unavailable or incorrectly routed Kilo OAuth credential.")
    kwargs.pop("http_client", None)
    kwargs["max_retries"] = 0
    client = _gateway_client_type()(api_key=api_key, base_url=GATEWAY, http_client=_gateway_http(api_key, credential.id), **kwargs)
    client.kilo_row_id = credential.id
    client.kilo_default_headers = dict(kwargs.get("default_headers") or {})
    return client
