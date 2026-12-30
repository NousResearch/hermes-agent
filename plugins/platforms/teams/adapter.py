"""Microsoft Teams adapter: microsoft-teams-apps SDK for auth/activity processing, an aiohttp
webhook server for inbound, ``App.send()`` for proactive sends.

Requires the ``teams`` extra (auto-installed by the gateway on first start, or
``<hermes-venv>/bin/pip install microsoft-teams-apps aiohttp``) and credentials via env
(TEAMS_CLIENT_ID / TEAMS_CLIENT_SECRET / TEAMS_TENANT_ID, optional TEAMS_PORT) or
``platforms.teams.extra`` in config.yaml (``client_id`` / ``client_secret`` / ``tenant_id`` / ``port``).
"""

from __future__ import annotations

import asyncio
# microsoft-teams-apps calls ``load_dotenv(find_dotenv(usecwd=True))`` at ``microsoft_teams.apps.app``
# import time. Importing it during plugin discovery / ``TeamsSummaryWriter`` imports would pollute process
# ``os.environ`` from a cwd-discovered ``.env`` (#62935). Detect presence via find_spec only; bind symbols
# in ``check_teams_requirements()`` behind a dotenv no-op.
import importlib.util
import json
import logging
import os
import re
import sys
import stat
import uuid
from collections import deque
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any, Callable, Coroutine, Dict, Iterator, Optional
from urllib.parse import parse_qs, urlparse
from weakref import WeakSet

try:
    from aiohttp import web
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False
    web = None  # type: ignore[assignment]


def _probe_teams_sdk_available() -> bool:
    """True when ``microsoft_teams.apps`` is on sys.path, without importing it: the SDK loads a cwd
    ``.env`` at import, so ``check_teams_requirements()`` binds symbols behind a dotenv no-op.
    Sibling packages share the namespace, so probe the parent first — ``find_spec`` of the child
    raises on 3.11+ if the parent is absent."""
    try:
        find_spec = importlib.util.find_spec
        return find_spec("microsoft_teams") is not None and find_spec("microsoft_teams.apps") is not None
    except (ValueError, ModuleNotFoundError, ImportError):
        return "microsoft_teams.apps" in sys.modules  # test stubs may lack ``__spec__``


TEAMS_SDK_AVAILABLE = _probe_teams_sdk_available()
# SDK symbols stay None until check_teams_requirements() binds them (via _SDK_IMPORTS below).
ClientOptions: Any = None
App: Any = None
ActivityContext: Any = None
MessageActivity: Any = None
ConversationReference: Any = None
TypingActivityInput: Any = None
AdaptiveCardInvokeActivity: Any = None
FileConsentInvokeActivity: Any = None
AdaptiveCardActionCardResponse: Any = None
AdaptiveCardActionMessageResponse: Any = None
AdaptiveCardInvokeResponse: Any = None
InvokeResponse: Any = None
HttpRequest: Any = None
HttpResponse: Any = None
HttpRouteHandler: Any = None
AdaptiveCard: Any = None
ExecuteAction: Any = None
TextBlock: Any = None
HttpMethod = str  # type: ignore[assignment,misc]

from gateway.config import Platform, PlatformConfig
from gateway.platforms.helpers import MessageDeduplicator, authorization_ready
from gateway.platforms.base import (
    gateway_trust_env, BasePlatformAdapter, ExecApprovalPrompt, SendResult, cache_image_from_url, cache_media_bytes_async,
    describe_proxy_error, env_proxy_for_redaction)
from gateway.platforms.base import (
    approval_expired_text, approval_kind, approval_kind_scope, code_fence, ea_header_text, is_prose_kind)
from gateway.platforms.base_exec_approval import approval_timeout_seconds, format_approval_deadline_line
from agent.i18n import t
from gateway.platforms.event import MessageEvent, MessageType
from gateway.platforms._shared import (
    coerce_port, extra_or_secret as _extra_or_secret, get_scoped_secret as _get_scoped_secret,
    request_never_left, seed_extra_from_env as _seed_extra_from_env, send_error
)

logger = logging.getLogger(__name__)

_DEFAULT_PORT = 3978
_MAX_BODY_BYTES = 1_048_576  # Bot Framework activities are JSON well under 1 MiB
# ``None`` host → aiohttp binds IPv4 + IPv6 ("0.0.0.0" was unreachable on IPv6-only
# networks such as Fly.io 6PN). Pin via TEAMS_HOST or extra.host.
_DEFAULT_HOST = None
_WEBHOOK_PATH = "/api/messages"
# Regional/government tenants override via ``TEAMS_SERVICE_URL`` / ``extra['service_url']``.
_DEFAULT_TEAMS_SERVICE_URL = "https://smba.trafficmanager.net/teams/"
# Hosts that may receive a freshly minted bearer token (blocks SSRF / token exfiltration via a
# tampered env var). Exact match only: any Azure customer can register ``<name>.trafficmanager.net``.
_ALLOWED_TEAMS_SERVICE_HOSTS = frozenset({"smba.trafficmanager.net", "smba.infra.gov.teams.microsoft.us"})
# Conservative conversation-ID charset (``thread.skype`` / ``thread.tacv2`` suffixes included) so a
# hostile value cannot path-traverse out of ``/v3/conversations/<id>/activities``.
_TEAMS_CONV_ID_RE = re.compile(r"^[A-Za-z0-9:@\-_.]+$")
_BF_TOKEN_SCOPE = "https://api.botframework.com/.default"
_TEAMS_SDK_URLS = (_DEFAULT_TEAMS_SERVICE_URL, _BF_TOKEN_SCOPE, "https://login.microsoftonline.com")  # NO_PROXY must bypass all


def _bf_token_request(tenant_id: str, client_id: str, client_secret: str) -> tuple[str, dict]:
    """(token URL, client-credentials form) for a Bot Framework bearer token."""
    return (
        f"https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token",
        {"grant_type": "client_credentials", "client_id": client_id, "client_secret": client_secret, "scope": _BF_TOKEN_SCOPE},
    )


def _is_allowed_https_host(url: str, *, check_port: bool = False) -> bool:
    """https + host in ``_ALLOWED_TEAMS_SERVICE_HOSTS`` (+ default port when asked)."""
    try:
        parsed = urlparse(url)
        if parsed.scheme != "https" or (check_port and parsed.port not in (None, 443)):
            return False
        return parsed.hostname in _ALLOWED_TEAMS_SERVICE_HOSTS
    except Exception:
        return False


def _is_botframework_attachment_url(url: str) -> bool:
    """True if ``url`` is a Bot Framework connector attachment host (may carry the bot token)."""
    return _is_allowed_https_host(url, check_port=True)


def _validate_teams_service_url(raw: str) -> Optional[str]:
    """Normalized (trailing-slash) service URL, or ``None`` if not on the allowlist."""
    if not raw or not _is_allowed_https_host(raw):
        return None
    return raw if raw.endswith("/") else raw + "/"


_ENTRA_TENANT_RE = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_WEBHOOK_MAX_PENDING = 4
_WEBHOOK_BODY_TIMEOUT = 10.0
_JWKS_MISS_BURST = 3
_JWKS_MISS_WINDOW = 10.0
_jwks_misses: deque[float] = deque()
_jwks_miss_lock = Lock()


@dataclass
class _WebhookAdmission:
    release: Callable[[], None]
    checked_token: str | None
    retry_after: int = 0


_webhook_admission: ContextVar[_WebhookAdmission | None] = ContextVar("teams_webhook_admission", default=None)


def _key_lookup_retry_after() -> int:
    # Share the refresh budget across tenants and adapters loaded from this module (one per profile).
    with _jwks_miss_lock:
        now = monotonic()
        while _jwks_misses and now - _jwks_misses[0] >= _JWKS_MISS_WINDOW:
            _jwks_misses.popleft()
        if len(_jwks_misses) >= _JWKS_MISS_BURST:
            return ceil(_JWKS_MISS_WINDOW - (now - _jwks_misses[0]))
        _jwks_misses.append(now)
        return 0


def _check_key_lookup() -> bool:
    retry_after = _key_lookup_retry_after()
    if retry_after and (admission := _webhook_admission.get()) is not None:
        admission.retry_after = retry_after
    return retry_after == 0


def _offload_webhook_validation(app: Any, bridge: _AiohttpBridgeAdapter) -> None:
    # The Teams extra supplies PyJWT. SDK 2.1.1 does synchronous key lookup inside
    # its async validator; move only validation, not activity dispatch, off-loop.
    import jwt

    validator = app.server._token_validator
    if validator is None:  # The SDK permits an explicit local-development opt-out.
        return
    validate: Callable[[str, Optional[str]], Coroutine[Any, Any, dict]] = validator.validate_token
    allowed_audiences = (app.id, f"api://{app.id}", f"api://botid-{app.id}")
    bot_issuer, entra_login = app.cloud.token_issuer, app.cloud.login_endpoint
    lock = asyncio.Lock()

    budgeted_clients: WeakSet = WeakSet()

    # Wrap actual fetches, not token validation, so cached keys need no budget and
    # both the initial lookup and PyJWT's refresh-on-miss are counted.
    def guard_fetch(target: Any, *, reserved: bool = False) -> Any:
        client = target._jwks_client
        if client not in budgeted_clients:
            fetch = client.fetch_data

            def fetch_with_budget() -> Any:
                nonlocal reserved
                if not reserved and not _check_key_lookup():
                    raise jwt.PyJWKClientError("Teams signing-key refresh budget exhausted")
                reserved = False
                return fetch()

            client.fetch_data = fetch_with_budget
            budgeted_clients.add(client)
        return target

    get_entra_validator = validator._get_entra_validator

    def entra_validator(tenant: str) -> Any:
        # A new client always fetches. Reserve that first fetch before the SDK
        # inserts the validator and potentially evicts a warm tenant.
        cold = tenant not in validator._entra_validators_by_tenant
        if cold and not _check_key_lookup():
            raise jwt.PyJWKClientError("Teams signing-key refresh budget exhausted")
        return guard_fetch(get_entra_validator(tenant), reserved=cold)

    guard_fetch(validator._service_validator)
    validator._get_entra_validator = entra_validator

    def validate_in_worker(raw_token: str, service_url: Optional[str]) -> dict:
        return asyncio.run(validate(raw_token, service_url))

    def finished(task: asyncio.Task) -> None:
        lock.release()
        if not task.cancelled():
            task.exception()  # Retrieve an error even if the request has gone away.

    def precheck_token(raw_token: str) -> None:
        # These unsigned claims only reject implausible input. The SDK still verifies
        # the signature and claims before any activity is dispatched.
        header = jwt.get_unverified_header(raw_token)
        if header.get("alg") != "RS256":
            raise jwt.InvalidTokenError("Unexpected Teams token algorithm")
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise jwt.InvalidTokenError("Missing or invalid Teams token key ID")
        claims = jwt.decode(raw_token, algorithms=["RS256"], options={"verify_signature": False})
        aud = claims.get("aud")
        audiences = aud if isinstance(aud, list) else [aud]
        if not any(value in allowed_audiences for value in audiences):
            raise jwt.InvalidTokenError("Unexpected Teams token audience")
        issuer, tenant = claims.get("iss"), claims.get("tid")
        # Agent 365 can deliver from a customer tenant, not just the bot's home tenant.
        if issuer != bot_issuer and not (
            isinstance(tenant, str) and _ENTRA_TENANT_RE.fullmatch(tenant)
            and issuer in (f"{entra_login}/{tenant}/v2.0", f"https://sts.windows.net/{tenant}/")
        ):
            raise jwt.InvalidTokenError("Unexpected Teams token issuer or tenant")

    def precheck_headers(headers: dict[str, str]) -> str | None:
        # Match SDK 2.1.1's lookup on the same plain header dictionary.
        auth = headers.get("authorization") or headers.get("Authorization") or ""
        if not auth.startswith("Bearer "):
            return None
        raw_token = auth.removeprefix("Bearer ")
        try:
            precheck_token(raw_token)
        except jwt.PyJWTError:
            return None
        return raw_token

    async def precheck_and_validate(raw_token: str, service_url: Optional[str] = None) -> dict:
        admission = _webhook_admission.get()
        if admission is None or admission.checked_token != raw_token:
            precheck_token(raw_token)

        # The SDK mutates its key caches during validation. Keep one worker per adapter
        # even if a caller disconnects during lookup.
        await lock.acquire()
        worker = asyncio.create_task(asyncio.to_thread(validate_in_worker, raw_token, service_url))
        worker.add_done_callback(finished)
        claims = await asyncio.shield(worker)
        if admission is not None:
            admission.release()
        return claims

    validator.validate_token = precheck_and_validate
    bridge.set_auth_precheck(precheck_headers)


class _AiohttpBridgeAdapter:
    """HttpServerAdapter bridging SDK route registrations into our aiohttp app; without it
    ``App()`` unconditionally imports fastapi/uvicorn and allocates a ``FastAPI()``."""

    def __init__(self, aiohttp_app: web.Application):
        self._aiohttp_app = aiohttp_app
        self._pending = 0
        self._auth_precheck: Callable[[dict[str, str]], str | None] | None = None

    def set_auth_precheck(self, check: Callable[[dict[str, str]], str | None]) -> None:
        self._auth_precheck = check

    def register_route(self, method: HttpMethod, path: str, handler: HttpRouteHandler) -> None:
        from aiohttp.web import Request, Response

        async def dispatch(body: Any, headers: dict[str, str]) -> Response:
            result: HttpResponse = await handler(HttpRequest(body=body, headers=headers))
            status = result.get("status", 200)
            resp_body = result.get("body")
            if resp_body is not None:
                return Response(status=status, body=json.dumps(resp_body), content_type="application/json")
            return Response(status=status)

        async def respond(request: Request) -> Response:
            return await dispatch(await request.json(), dict(request.headers))

        async def admitted(request: Request) -> Response:
            headers = dict(request.headers)
            checked_token = None
            if self._auth_precheck is not None:
                checked_token = self._auth_precheck(headers)
                if checked_token is None:
                    return Response(status=401, text='{"error": "Unauthorized"}', content_type="application/json")
            if self._pending >= _WEBHOOK_MAX_PENDING:
                return Response(status=503, headers={"Retry-After": "1"})
            try:
                async with asyncio.timeout(_WEBHOOK_BODY_TIMEOUT):
                    body = await request.json()
            except TimeoutError:
                return Response(status=408)
            if self._pending >= _WEBHOOK_MAX_PENDING:
                return Response(status=503, headers={"Retry-After": "1"})
            self._pending += 1
            held = True

            def release() -> None:
                nonlocal held
                if held:
                    held = False
                    self._pending -= 1

            # The SDK maps validator exceptions to 401. Carry budget refusal separately
            # across the worker boundary so only that case becomes a retryable response.
            admission = _WebhookAdmission(release, checked_token)
            token = _webhook_admission.set(admission)
            try:
                response = await dispatch(body, headers)
                if admission.retry_after:
                    return Response(status=503, headers={"Retry-After": str(admission.retry_after)})
                return response
            finally:
                _webhook_admission.reset(token)
                release()

        self._aiohttp_app.router.add_route(method, path, admitted if path == _WEBHOOK_PATH else respond)

    def serve_static(self, path: str, directory: str) -> None:
        pass

    async def start(self, port: int) -> None:
        raise NotImplementedError("aiohttp server is managed by the adapter")

    async def stop(self) -> None:
        pass


def check_requirements() -> bool:
    """PASSIVE probe (registry ``check_fn``): SDK + aiohttp importable? Never installs."""
    return TEAMS_SDK_AVAILABLE and AIOHTTP_AVAILABLE


def _credentials(config) -> tuple[str, str, str]:
    """(client_id, client_secret, tenant_id): ``config.extra`` first, then the profile-scoped env.

    client_id/tenant_id are read through the same scoped reader as the secret: under multiplex,
    ``os.environ`` holds the DEFAULT profile's app identity, and pairing it with a secondary's
    secret requests a Bot Framework token for the wrong app. ``extra`` wins so a per-profile
    config.yaml identity is never overridden by the process env.
    """
    extra = getattr(config, "extra", {}) or {}
    return (
        extra.get("client_id") or _get_scoped_secret("TEAMS_CLIENT_ID", ""),
        extra.get("client_secret") or _get_scoped_secret("TEAMS_CLIENT_SECRET", ""),
        extra.get("tenant_id") or _get_scoped_secret("TEAMS_TENANT_ID", ""))


def validate_config(config) -> bool:
    return bool(all(_credentials(config)))


def is_connected(config) -> bool:
    return validate_config(config)


def _env_enablement() -> dict | None:
    """``env_enablement_fn``: seed ``PlatformConfig.extra`` from the profile's env before adapter construction
    so ``gateway status`` reflects env-only setups without the SDK; ``None`` when not minimally configured.
    Every identity/endpoint is per-profile (the app the secret belongs to, its regional service URL, the
    cron home conversation), so a secondary is never seeded with the default profile's Teams app."""
    seed = _seed_extra_from_env((
        ("TEAMS_CLIENT_ID", "client_id", None), ("TEAMS_CLIENT_SECRET", "client_secret", None),
        ("TEAMS_TENANT_ID", "tenant_id", None), ("TEAMS_PORT", "port", int), ("TEAMS_SERVICE_URL", "service_url", None),
    ), home_env="TEAMS_HOME_CHANNEL")
    if not all(seed.get(k) for k in ("client_id", "client_secret", "tenant_id")):
        return None
    return seed


async def _standalone_send(
    pconfig, chat_id: str, message: str, *,
    thread_id: Optional[str] = None, media_files: Optional[list] = None, force_document: bool = False,
) -> dict[str, Any]:
    """Acquire a Bot Framework bearer token and POST a single message activity; used by
    ``send_message_tool._send_via_adapter`` when the gateway runner is not in this process
    (``hermes cron``). ``TEAMS_SERVICE_URL`` is allowlisted and ``chat_id`` charset-checked
    (SSRF/path traversal). ``media_files`` / ``force_document`` are signature parity only — text-only."""
    extra = getattr(pconfig, "extra", {}) or {}
    client_id, client_secret, tenant_id = _credentials(pconfig)
    if not (client_id and client_secret and tenant_id):
        return send_error("Teams standalone send: TEAMS_CLIENT_ID, TEAMS_CLIENT_SECRET, and TEAMS_TENANT_ID are all required",
                          nothing_sent=True)
    raw_service_url = extra.get("service_url") or _get_scoped_secret("TEAMS_SERVICE_URL", "") or _DEFAULT_TEAMS_SERVICE_URL
    service_url = _validate_teams_service_url(raw_service_url)
    for failed, error in (
        (service_url is None, f"TEAMS_SERVICE_URL host is not on the Bot Framework allowlist; "
                              f"expected one of {sorted(_ALLOWED_TEAMS_SERVICE_HOSTS)}"),
        (not chat_id, "chat_id (conversation ID) is required"),
        (not _TEAMS_CONV_ID_RE.match(chat_id or ""), "chat_id contains characters outside the Bot Framework conversation ID set"),
        (not _TEAMS_CONV_ID_RE.match(tenant_id), "TEAMS_TENANT_ID contains characters outside the expected set"),
        (not AIOHTTP_AVAILABLE, "aiohttp not installed")):
        if failed:
            return send_error(f"Teams standalone send: {error}", nothing_sent=True)
    token_url, token_form = _bf_token_request(tenant_id, client_id, client_secret)
    activities_url = f"{service_url}v3/conversations/{chat_id}/activities"
    try:
        import aiohttp as _aiohttp
        # Per-request timeouts so a slow STS endpoint cannot starve the activity POST.
        per_request_timeout = _aiohttp.ClientTimeout(total=15.0)
        async with _aiohttp.ClientSession(trust_env=gateway_trust_env()) as session:
            async with session.post(
                token_url, data=token_form, headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=per_request_timeout,
            ) as token_resp:
                if token_resp.status >= 400:
                    body = await token_resp.text()
                    return send_error(f"Teams standalone send: token request failed ({token_resp.status}): {body[:300]}",
                                      nothing_sent=True)  # the activity was never posted
                token_payload = await token_resp.json()
            access_token = token_payload.get("access_token")
            if not access_token:
                return send_error("Teams standalone send: token response missing access_token", nothing_sent=True)
            async with session.post(
                activities_url, json={"type": "message", "text": message, "textFormat": "markdown"},
                headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"},
                timeout=per_request_timeout,
            ) as send_resp:
                if send_resp.status >= 400:
                    body = await send_resp.text()
                    return send_error(f"Teams standalone send: activity post failed ({send_resp.status}): {body[:300]}")
                send_payload = await send_resp.json()
        return {"success": True, "message_id": send_payload.get("id")}
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.debug("Teams standalone send raised", exc_info=not (shown := describe_proxy_error(e, env_proxy_for_redaction(token_url, activities_url, trust_env=gateway_trust_env()))))
        # the text may echo the proxy URL
        return send_error(f"Teams standalone send failed: {shown or e}", nothing_sent=request_never_left(e))


# SDK module → names rebound into this module's globals by check_teams_requirements().
_SDK_IMPORTS = {
    "microsoft_teams.apps": ("App", "ActivityContext"),
    "microsoft_teams.common.http.client": ("ClientOptions",),
    "microsoft_teams.api": ("MessageActivity", "ConversationReference"),
    "microsoft_teams.api.activities.typing": ("TypingActivityInput",),
    "microsoft_teams.api.activities.invoke.adaptive_card": ("AdaptiveCardInvokeActivity",),
    "microsoft_teams.api.activities.invoke.file_consent": ("FileConsentInvokeActivity",),
    "microsoft_teams.api.models.adaptive_card": ("AdaptiveCardActionCardResponse", "AdaptiveCardActionMessageResponse"),
    "microsoft_teams.api.models.invoke_response": ("InvokeResponse", "AdaptiveCardInvokeResponse"),
    "microsoft_teams.apps.http.adapter": ("HttpMethod", "HttpRequest", "HttpResponse", "HttpRouteHandler"),
    "microsoft_teams.cards": ("AdaptiveCard", "ExecuteAction", "TextBlock")}


# NOTE: ``check_requirements`` is the
# PASSIVE probe (registry ``check_fn``, status / unit tests) — it must never trigger a pip install.
# ``check_teams_requirements`` is the ACTIVE lazy-installer, registered as ``ensure_deps_fn``: the
# registry's ``create_adapter()`` runs it when the passive probe fails, right before the gateway connects
# Teams (#79812). ``connect()`` re-checks defensively.
@contextmanager
def _suppress_third_party_dotenv() -> Iterator[None]:
    """No-op ``dotenv.load_dotenv`` while importing the Teams SDK: ``microsoft_teams.apps.app`` loads a
    cwd-discovered ``.env`` at import, mutating process-global ``os.environ``. Hermes owns dotenv loading.

    See #62935.
    """
    try:
        import dotenv as _dotenv  # dotenv-reader: ok — #62935 no-op Teams SDK import-time load_dotenv
    except ImportError:
        _dotenv = None
    original = getattr(_dotenv, "load_dotenv", None)
    if original is None:
        yield
        return
    dotenv_mod: Any = _dotenv
    dotenv_mod.load_dotenv = lambda *args, **kwargs: False
    try:
        yield
    finally:
        dotenv_mod.load_dotenv = original


def check_teams_requirements() -> bool:
    """Ensure the Teams SDK is importable, lazy-installing it on first use.

    Lazy-installs ``microsoft-teams-apps`` via
    ``pm.ensure_import("teams")`` if not present, then rebinds
    all module-level SDK globals on success. Returns True once the SDK (and
    aiohttp) are importable, False if they couldn't be installed/imported.

    ``App is not None`` means symbols are already bound — ``TEAMS_SDK_AVAILABLE``
    alone can be True from ``find_spec`` without an import having run yet.
    """
    if App is not None and AIOHTTP_AVAILABLE:
        return True

    def _import() -> dict:
        from aiohttp import web as _web
        bindings: dict = {"web": _web, "AIOHTTP_AVAILABLE": True}
        with _suppress_third_party_dotenv():
            for module_name, names in _SDK_IMPORTS.items():
                module = importlib.import_module(module_name)
                for name in names:
                    try:
                        bindings[name] = getattr(module, name)
                    except AttributeError as exc:  # same failure class as ``from X import Y``
                        raise ImportError(f"cannot import name {name!r} from {module_name!r}") from exc
        bindings["TEAMS_SDK_AVAILABLE"] = True
        return bindings

    from pm.extras import ensure_and_bind

    return ensure_and_bind("teams", _import, globals())


_CHAT_TYPES = {"personal": "dm", "groupChat": "group", "channel": "channel"}
# DOCUMENT wins over PHOTO/VIDEO/AUDIO for mixed attachments: document-context
# injection gates strictly on MessageType.DOCUMENT (same precedence as Email/Signal).
_MEDIA_KIND_PRECEDENCE = (
    ("document", MessageType.DOCUMENT), ("image", MessageType.PHOTO),
    ("video", MessageType.VIDEO), ("audio", MessageType.AUDIO))
_APPROVAL_CHOICES = {"approve_once": "once", "approve_session": "session", "approve_always": "always", "deny": "deny"}
# choice → catalog key of the card footer; resolved through ``t()`` at click time, never at import.
_APPROVAL_LABEL_KEYS = {
    "once": "platform.teams.approval.resolved_once", "session": "platform.teams.approval.resolved_session",
    "always": "platform.teams.approval.resolved_always", "deny": "platform.teams.approval.resolved_deny",
}


# FileConsentCard flow (personal chats only): Bot Framework rejects data: URIs
# for non-image attachments, so a local document is offered with a consent
# card, uploaded to the user's OneDrive on accept, then shown as a FileInfoCard.
_FILE_CONSENT_CARD_TYPE = "application/vnd.microsoft.teams.card.file.consent"
_FILE_INFO_CARD_TYPE = "application/vnd.microsoft.teams.card.file.info"
_FILE_CONSENT_TTL_SECONDS = 15 * 60
_FILE_CONSENT_MAX_BYTES = 10 * 1024 * 1024
_FILE_CONSENT_MAX_PENDING = 32
# The token round-trips through Teams and becomes a filename on disk;
# secrets.token_urlsafe(24) yields 32 chars of exactly this charset.
_FILE_CONSENT_TOKEN_RE = re.compile(r"^[A-Za-z0-9_\-]{16,64}$")
# OneDrive upload sessions require every chunk but the last to be a multiple
# of 320 KiB (and at most 60 MiB).
_FILE_UPLOAD_CHUNK_BYTES = 320 * 1024 * 32
# The consent upload URL is a OneDrive-for-Business session on the user's
# SharePoint host (commercial, GCC High, DoD, Germany, China/21Vianet); never PUT a
# snapshot elsewhere. The leading dot keeps this a domain match, not a substring one.
_FILE_UPLOAD_HOST_SUFFIXES = (
    ".sharepoint.com", ".sharepoint.us", ".sharepoint-mil.us", ".sharepoint.de", ".sharepoint.cn",
)
_FILE_CONSENT_REQUIRES_ALLOWLIST = "⛔ File delivery requires TEAMS_ALLOWED_USERS to be configured."


def _is_personal_chat_id(chat_id: str) -> bool:
    """Fallback when no ConversationReference is cached: Graph 1:1 ids end with
    ``@unq.gbl.spaces``, Bot Framework personal ids start with ``a:``; group and
    channel ids are ``19:...@thread.*``."""
    return chat_id.endswith("@unq.gbl.spaces") or chat_id.startswith("a:")


def _safe_sharepoint_file_url(url: str) -> Any:
    parsed = urlparse(url)
    if (parsed.scheme != "https" or parsed.username is not None or parsed.password is not None
            or parsed.port not in (None, 443)
            or not (parsed.hostname or "").endswith(_FILE_UPLOAD_HOST_SUFFIXES)):
        raise ValueError("Teams returned an unexpected file URL")
    return parsed


def _http_status(exc: Any) -> Optional[int]:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def _stage_file(path: str, target: Path) -> int:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as source:
        st = os.fstat(source.fileno())
        if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= _FILE_CONSENT_MAX_BYTES:
            raise ValueError("Choose a non-empty local document up to 10 MiB.")
        data = source.read(st.st_size)
        if len(data) != st.st_size:
            raise OSError("Document changed while being staged.")
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as snapshot:
        snapshot.write(data)
    return len(data)


def _approval_body(cmd: str, desc: str, *, always: bool = False) -> list:
    """Adaptive Card body blocks for an approval prompt; unless ``always``, empty ``cmd``/``desc`` omit their blocks."""
    body = []
    schedule = is_prose_kind()  # the job description is the body: nothing "flagged", no reason line
    if cmd or always:
        # The model-written job sits in a fence it cannot close, so its markup shows as text, as on every surface.
        fence = code_fence(cmd) if schedule else "```"
        body.append(TextBlock(text=f"⚠️ {ea_header_text()}", wrap=True, weight="Bolder"))
        body.append(TextBlock(text=f"{fence}\n{cmd}\n{fence}", wrap=True))
    if (desc or always) and not schedule:
        body.append(TextBlock(text=f"{t('gateway.exec_approval.reason_label')}: {desc}", wrap=True, isSubtle=True))
    return body


class TeamsAdapter(BasePlatformAdapter):
    """Microsoft Teams adapter using the microsoft-teams-apps SDK."""
    # Answers /p/<profile>/... on the default listener for a served secondary (shared_ingress).
    serves_profile_prefix: bool = True

    MAX_MESSAGE_LENGTH = 28000  # Teams text message limit (~28 KB)
    splits_long_messages = True  # send() chunks via truncate_message()

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform("teams"))
        # Kept on the instance: ``platforms.teams.extra.*`` keys are read after construction too.
        self._extra: dict[str, Any] = config.extra or {}
        self._client_id, self._client_secret, self._tenant_id = _credentials(config)
        # (token, suspend-inclusive expiry ts) for connector attachment auth; refreshed under
        # _bf_token_lock so concurrent attachments can't stampede the STS.
        self._bf_token_cache: Optional[tuple] = None
        self._bf_token_lock: Optional[asyncio.Lock] = None
        self._port = coerce_port(self._extra.get("port") or _get_scoped_secret("TEAMS_PORT", str(_DEFAULT_PORT)), _DEFAULT_PORT)
        _raw_host = self._extra.get("host") or _get_scoped_secret("TEAMS_HOST", "") or _DEFAULT_HOST  # falsy → dual-stack None
        self._host: Optional[str] = str(_raw_host) if _raw_host else None
        self._app: Optional[App] = None
        self._runner: Optional[web.AppRunner] = None
        self._dedup = MessageDeduplicator(max_size=1000)
        # chat_id → ConversationReference so proactive cards use the right conversation type.
        self._conv_refs: dict[str, Any] = {}
        self._require_mention: bool = self._parse_require_mention(config)
        # Outbound activity ids (bounded) so require_mention can exempt replies to our own messages.
        self._sent_ids: deque = deque(maxlen=500)
        # prompt id → (command preview, reason, card kind) for the resolved card; button data carries only the
        # id, because a copy per button can push a long non-ASCII command past Teams' ~28 KB card cap.
        self._approval_previews: dict[str, tuple[str, str, str]] = {}

    @staticmethod
    def _parse_require_mention(config) -> bool:
        """TEAMS_REQUIRE_MENTION (scoped) → ``require_mention`` in config.extra → false (opt-in, same
        default as TELEGRAM_REQUIRE_MENTION). Without RSC Teams only delivers mention activities to a
        group bot anyway, so the gate changes nothing until the app gains ChannelMessage.Read.Group /
        ChatMessage.Read.Chat and starts receiving every conversation message."""
        configured = _extra_or_secret(config.extra, "require_mention", "TEAMS_REQUIRE_MENTION", False)
        if isinstance(configured, bool):
            return configured
        return str(configured).strip().lower() not in {"false", "0", "no", "off"}

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        # Reconnect paths reach here without create_adapter()'s installer — re-run to bind SDK globals.
        check_teams_requirements()
        pip = f"{sys.executable} -m pip install"
        for failed, code, message in (
            (App is None or ClientOptions is None, "MISSING_SDK",
             f"microsoft-teams-apps could not be installed. Run: {pip} microsoft-teams-apps"),
            (not AIOHTTP_AVAILABLE, "MISSING_SDK", f"aiohttp not installed. Run: {pip} aiohttp"),
            (not self._client_id or not self._client_secret or not self._tenant_id, "MISSING_CREDENTIALS",
             "TEAMS_CLIENT_ID, TEAMS_CLIENT_SECRET, and TEAMS_TENANT_ID are all required")):
            if failed:
                self._set_fatal_error(code, message, retryable=False)
                return False
        try:
            # aiohttp app first — the bridge adapter wires SDK routes into it.
            # Set up aiohttp app first — the bridge adapter wires SDK routes into it. client_max_size: Bot
            # Framework activities are JSON (caps out well under 1 MiB); an explicit cap keeps
            # oversized/chunked bodies from being buffered unbounded on a 0.0.0.0 bind (same pattern as
            # webhook.py / raft, #58536/#58902).
            aiohttp_app = web.Application(client_max_size=_MAX_BODY_BYTES)
            aiohttp_app.router.add_get("/health", lambda _: web.Response(text="ok"))
            bridge = _AiohttpBridgeAdapter(aiohttp_app)
            self._app = App(
                client_id=self._client_id, client_secret=self._client_secret, tenant_id=self._tenant_id,
                http_server_adapter=bridge,
                client=ClientOptions(headers={"User-Agent": "Hermes"}))
            # Handlers (ours, then plugin on_* decorators) must be wired before initialize(),
            # which registers POST /api/messages on aiohttp_app via the bridge's register_route().
            @self._app.on_message
            async def _handle_message(ctx: ActivityContext[MessageActivity]):
                await self._on_message(ctx)

            @self._app.on_card_action
            async def _handle_card_action(
                ctx: ActivityContext[AdaptiveCardInvokeActivity],
            ) -> InvokeResponse[AdaptiveCardActionMessageResponse]:
                return await self._on_card_action(ctx)

            @self._app.on_file_consent
            async def _handle_file_consent(ctx: ActivityContext[FileConsentInvokeActivity]) -> None:
                await self._on_file_consent(ctx)

            self._wire_plugin_handlers(self._app)
            await self._app.initialize()
            _offload_webhook_validation(self._app, bridge)
            # Shared-listener mode (multiplex secondary): no bind; served at /p/<profile>/api/messages.
            from gateway.platforms.shared_ingress import bind_listener
            self._runner = await bind_listener(self, aiohttp_app, self._host, self._port, _WEBHOOK_PATH)
            self._running = True
            self._mark_connected()
            if self._runner is not None:
                logger.info(
                    "[teams] Webhook server listening on %s:%d%s",
                    self._host or "* (all interfaces, IPv4+IPv6)", self._port, _WEBHOOK_PATH)
            return True
        except Exception as e:
            self._set_fatal_error("CONNECT_FAILED", f"Teams connection failed: {e}", retryable=True)
            logger.error("[teams] Failed to connect: %s", e, exc_info=True)
            return False

    async def disconnect(self) -> None:
        self._running = False
        if self._runner:
            await self._runner.cleanup()
        self._runner = self._app = None
        self._mark_disconnected()
        logger.info("[teams] Disconnected")

    async def _get_botframework_token(self) -> str:
        """Bot Framework bearer token (client credentials), cached until ~5 min before expiry; connector
        attachments are NOT pre-authenticated, unlike SharePoint downloadUrls. The lock is created lazily
        because ``asyncio.Lock()`` in __init__ may bind the wrong loop."""
        from hermes_time import deadline_clock
        import httpx
        if self._bf_token_lock is None:
            self._bf_token_lock = asyncio.Lock()
        async with self._bf_token_lock:
            cached = self._bf_token_cache
            if cached and cached[1] > deadline_clock() + 300:
                return cached[0]
            if not (self._client_id and self._client_secret and self._tenant_id):
                raise ValueError("Missing TEAMS_CLIENT_ID/SECRET/TENANT_ID for attachment auth")
            token_url, token_form = _bf_token_request(self._tenant_id, self._client_id, self._client_secret)
            # expires_in counts from the request, so a suspend mid-request spends the lifetime.
            started = deadline_clock()
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(token_url, data=token_form)
                resp.raise_for_status()
                payload = resp.json()
            expires_at = started + float(payload.get("expires_in", 3600) or 3600)
            if deadline_clock() >= expires_at:
                raise ValueError("Bot Framework token expired while it was being requested")
            self._bf_token_cache = (payload["access_token"], expires_at)
            return self._bf_token_cache[0]

    async def _fetch_attachment_bytes(self, url: str, timeout: float = 30.0) -> bytes:
        """Download attachment bytes with SSRF protection. Connector URLs get the bot's bearer token;
        redirects and body size go through the shared guards (as the cache_*_from_url helpers)."""
        from utils.url_safety import create_ssrf_safe_async_client, is_safe_url
        from gateway.platforms.base import ssrf_redirect_guard, read_httpx_body_with_limit
        if not await asyncio.to_thread(is_safe_url, url):
            raise ValueError("Blocked unsafe attachment URL (SSRF protection)")
        headers = {"User-Agent": "Mozilla/5.0 (compatible; HermesAgent/1.0)"}
        if _is_botframework_attachment_url(url):
            try:
                headers["Authorization"] = f"Bearer {await self._get_botframework_token()}"
            except Exception as e:
                logger.warning("[teams] Could not acquire Bot Framework token for attachment: %s", e)
        async with create_ssrf_safe_async_client(
            timeout=timeout, follow_redirects=True, event_hooks={"response": [ssrf_redirect_guard]}) as client:
            async with client.stream("GET", url, headers=headers) as response:
                response.raise_for_status()
                # Never buffer .content — a lying Content-Length must not OOM the gateway.
                return await read_httpx_body_with_limit(response, media_type="attachment")

    async def _on_message(self, ctx: ActivityContext[MessageActivity]) -> None:
        activity = ctx.activity
        # Teams writes the bot's conversation identity as ``28:<app id>`` (activity.recipient) while
        # App.id is the bare app id — accept both when deciding "is this us".
        recipient_id = getattr(getattr(activity, "recipient", None), "id", None)
        bot_ids = {i for i in (self._app.id if self._app else None, recipient_id) if isinstance(i, str) and i}
        bot_ids |= {f"28:{i}" for i in tuple(bot_ids) if not i.startswith("28:")}
        if getattr(activity.from_, "id", None) in bot_ids:
            return
        msg_id = getattr(activity, "id", None)
        if msg_id and self._dedup.is_duplicate(msg_id):
            return
        conv = activity.conversation
        conv_id = getattr(conv, "id", None)
        if conv_id:  # cache the conversation reference for proactive sends (approval cards, etc.)
            self._conv_refs[conv_id] = ctx.conversation_ref
        text = activity.text if hasattr(activity, "text") and activity.text else ""
        if self._require_mention and getattr(conv, "conversation_type", None) != "personal":
            # RSC-delivered history: every channel/groupChat message arrives. Keep the ones that
            # @mention the bot or reply to one of its own messages; drop the rest BEFORE the
            # attachment loop so a gated post never downloads anything onto the host.
            if not self._activity_mentions_bot(activity, bot_ids, text) and getattr(activity, "reply_to_id", None) not in self._sent_ids:
                logger.debug("[teams] Dropping non-personal message without a bot mention (chat=%s, msg=%s)", conv_id, msg_id)
                return
        if "<at>" in text:  # strip the <at>BotName</at> tags Teams prepends for @mentions
            text = re.sub(r"<at>[^<]*</at>\s*", "", text).strip()
        from_account = activity.from_
        user_id = getattr(from_account, "aad_object_id", None) or getattr(from_account, "id", "")
        source = self.build_source(
            chat_id=conv.id,
            chat_name=getattr(conv, "name", None) or "",
            chat_type=_CHAT_TYPES.get(getattr(conv, "conversation_type", None) or "", "dm"),
            user_id=str(user_id),
            user_name=getattr(from_account, "name", None) or "",
            guild_id=getattr(conv, "tenant_id", None) or self._tenant_id,
            message_id=msg_id)
        # The fetch spends the bot's token and disk on a sender-chosen file: only the gateway's explicit True
        # permits it. The message still dispatches so the runner applies denial/pairing.
        attachments = getattr(activity, "attachments", None) or []
        if attachments and await authorization_ready(self) and self._is_sender_authorized(source.user_id, source.chat_type, source.chat_id) is not True:
            attachments = []
        media: list = [m for m in [await self._cache_attachment(a) for a in attachments] if m]
        media_kinds = [kind for _, _, kind in media]  # media items are (path, media_type, kind)
        msg_type = next((t for kind, t in _MEDIA_KIND_PRECEDENCE if kind in media_kinds), MessageType.TEXT)
        await self.handle_message(MessageEvent(
            text=text, source=source, message_type=msg_type, message_id=msg_id,
            media_urls=[path for path, _, _ in media], media_types=[mt for _, mt, _ in media]))

    @staticmethod
    def _activity_mentions_bot(activity: Any, bot_ids: set, text: str) -> bool:
        """True when a ``mention`` entity points at the bot (``mentioned.id`` is ``28:<app id>`` on the
        wire; ``bot_ids`` carries both spellings). A payload with no mention entities at all falls back
        to the rendered ``<at>`` tag; one that mentions only other people does not."""
        mentions = [e for e in getattr(activity, "entities", None) or [] if getattr(e, "type", None) == "mention"]
        if not mentions:
            return "<at>" in text
        return any(str(getattr(getattr(e, "mentioned", None), "id", "")) in bot_ids for e in mentions)

    async def _cache_attachment(self, att: Any) -> Optional[tuple]:
        """Download + cache one inbound attachment → ``(path, media_type, kind)`` or ``None``."""
        content_url = getattr(att, "content_url", None)
        content_type = (getattr(att, "content_type", None) or "").lower()
        att_name = getattr(att, "name", None) or ""
        # Skip non-file payloads: Teams mirrors the message body as a text/html attachment,
        # and cards arrive as application/vnd.microsoft.card.*
        if (content_type in ("text/html", "text/plain") and not content_url) or content_type.startswith("application/vnd.microsoft.card"):
            return None
        if content_type == "application/vnd.microsoft.teams.file.download.info":
            # Consent-free download: content carries a pre-authed SharePoint downloadUrl + file type.
            content = getattr(att, "content", None)
            if not isinstance(content, dict):
                content = getattr(content, "__dict__", None) or {}
            download_url = content.get("downloadUrl") or content.get("download_url")
            file_type = (content.get("fileType") or content.get("file_type") or "").lstrip(".")
            if not download_url:
                return None
            filename = att_name or (f"document.{file_type}" if file_type else "document")
            try:
                data = await self._fetch_attachment_bytes(download_url)
                cached = await cache_media_bytes_async(data, filename=filename, mime_type="")
                if not cached:
                    logger.warning("[teams] Unsupported document type for attachment '%s', skipping", filename)
                    return None
                return cached.path, cached.media_type, cached.kind
            except Exception as e:
                logger.warning("[teams] Failed to cache file attachment '%s': %s", filename, e)
            return None
        if content_url and content_type.startswith("image/"):
            try:
                if _is_botframework_attachment_url(content_url):
                    # Connector URL needs the bot's bearer token; the generic cache helper sends none.
                    data = await self._fetch_attachment_bytes(content_url)
                    ext = content_type.split("/")[-1].split(";")[0] or "png"
                    cached = await cache_media_bytes_async(data, filename=att_name or f"image.{ext}", mime_type=content_type)
                    if not cached:
                        logger.warning(
                            "[teams] Bot Framework attachment '%s' returned data that failed image validation, skipping",
                            att_name or content_url)
                        return None
                    return cached.path, cached.media_type, "image"
                path = await cache_image_from_url(content_url)
                return (path, content_type, "image") if path else None
            except Exception as e:
                logger.warning("[teams] Failed to cache image attachment: %s", e)
            return None
        if content_url:  # direct-URL non-image attachment (video/audio/document)
            try:
                data = await self._fetch_attachment_bytes(content_url)
                cached = await cache_media_bytes_async(data, filename=att_name, mime_type=content_type)
                return (cached.path, cached.media_type, cached.kind) if cached else None
            except Exception as e:
                logger.warning("[teams] Failed to cache attachment '%s' (%s): %s", att_name or content_url, content_type, e)
        return None

    async def _send_card(self, chat_id: str, card: AdaptiveCard) -> Any:
        """Send an AdaptiveCard, using a stored ConversationReference when available."""
        from microsoft_teams.api import MessageActivityInput
        if not self._app:
            return None
        return await self._send_via_conv_ref(chat_id, MessageActivityInput().add_card(card))

    async def _send_via_conv_ref(self, chat_id: str, activity: Any) -> Any:
        """``App.send`` to ``chat_id`` with the service URL of its cached conversation reference (else the
        App's own). microsoft-teams-apps 2.1.1 removed ``App.activity_sender``; ``service_url=`` replaces it."""
        if self._app is None:
            raise RuntimeError("Teams app not initialized")
        # A thread of a channel shares the channel's service URL.
        conv_ref = self._conv_refs.get(chat_id) or self._conv_refs.get(chat_id.partition(";messageid=")[0])
        result = await self._app.send(chat_id, activity, service_url=getattr(conv_ref, "service_url", None))
        self._remember_sent(result)
        return result

    def _remember_sent(self, result: Any) -> None:
        """Track an outbound activity id (bounded deque) for the require_mention reply exemption."""
        sent_id = getattr(result, "id", None)
        if isinstance(sent_id, str) and sent_id:
            self._sent_ids.append(sent_id)

    @staticmethod
    def _invoke_message(text: str) -> InvokeResponse[AdaptiveCardActionMessageResponse]:
        return InvokeResponse(status=200, body=AdaptiveCardActionMessageResponse(value=text))

    @staticmethod
    def _invoke_card(body: list) -> InvokeResponse[AdaptiveCardActionMessageResponse]:
        card = AdaptiveCard().with_version("1.4").with_body(body)
        return InvokeResponse(status=200, body=AdaptiveCardActionCardResponse(value=card))

    async def _on_card_action(
        self, ctx: ActivityContext[AdaptiveCardInvokeActivity]
    ) -> InvokeResponse[AdaptiveCardActionMessageResponse]:
        from approval.gate import has_blocking_approval, resolve_gateway_approval_card

        data = ctx.activity.value.action.data or {}
        hermes_action = data.get("hermes_action", "")
        session_key = data.get("session_key", "")
        if not hermes_action or not session_key:
            return self._invoke_message(t("platform.teams.approval.unknown_action"))
        denied = self._card_action_denied(ctx.activity.from_)
        if denied:
            return self._invoke_message(denied)
        choice = _APPROVAL_CHOICES.get(hermes_action)
        if not choice:
            return self._invoke_message(t("platform.teams.approval.unknown_action"))
        from gateway.approval_actor import approval_refusal, refusal_text
        clicker = getattr(ctx.activity.from_, "aad_object_id", None) or getattr(ctx.activity.from_, "id", "")
        if requester := approval_refusal(session_key, clicker, extra=self.config.extra, request_id=data.get("request_id"),
                                         choice=choice):
            return self._invoke_message(refusal_text(requester))  # shown to the clicker; card keeps its buttons
        # Cards from an older build carry cmd/desc in the button data instead.
        cmd, desc, kind = self._approval_previews.get(
            data.get("prompt_id", ""), (data.get("cmd", ""), data.get("desc", ""), "command"))
        resolved = has_blocking_approval(session_key) and resolve_gateway_approval_card(
            session_key, choice, data.get("request_id"), actor_id=clicker, extra=self.config.extra)
        with approval_kind_scope(kind):  # the click runs outside the send's binding
            body = _approval_body(cmd, desc)
            footer = t(_APPROVAL_LABEL_KEYS[choice]) if resolved else approval_expired_text("platform.shared.approval_expired")
        if not resolved:
            return self._invoke_card([*body, TextBlock(text=footer, wrap=True)])
        body.append(TextBlock(text=footer, wrap=True, weight="Bolder"))
        return self._invoke_card(body)

    @staticmethod
    def _card_action_denied(from_account: Any, requires_allowlist_text: Optional[str] = None) -> Optional[str]:
        """Default-deny gate for card clicks: require TEAMS_ALLOWED_USERS or an explicit
        TEAMS_ALLOW_ALL_USERS=true opt-in, else anyone who can message the bot could approve.
        Returns the user-facing denial text, or ``None`` when allowed; ``requires_allowlist_text``
        replaces the approval-button wording when no allowlist is configured."""
        # Scoped reads: under multiplex os.environ is the DEFAULT profile's allow-all/allowlist.
        if _get_scoped_secret("TEAMS_ALLOW_ALL_USERS", "").strip().lower() in {"1", "true", "yes"}:
            return None
        allowed_csv = _get_scoped_secret("TEAMS_ALLOWED_USERS", "").strip()
        if not allowed_csv:
            logger.warning(
                "[teams] card action rejected: TEAMS_ALLOWED_USERS not configured "
                "and TEAMS_ALLOW_ALL_USERS not set — default deny")
            return requires_allowlist_text or t("platform.teams.approval.requires_allowlist")
        clicker_id = getattr(from_account, "aad_object_id", None) or getattr(from_account, "id", "")
        allowed_ids = {uid.strip() for uid in allowed_csv.split(",") if uid.strip()}
        if "*" not in allowed_ids and clicker_id not in allowed_ids:
            logger.warning("[teams] Unauthorized card action by %s — ignoring", clicker_id)
            return t("platform.shared.not_authorized")
        return None

    _EA_CMD_BUDGET = 2000
    _EA_PREVIEWS_KEPT = 256
    _EA_CARD_ACTIONS = {"once": "approve_once", "session": "approve_session", "always": "approve_always", "deny": "deny"}
    _EA_CARD_STYLES = {"primary": "positive", "danger": "destructive"}

    async def _send_exec_approval_prompt(self, prompt: ExecApprovalPrompt) -> SendResult:
        """Adaptive Card: the shared text is split into its header / fenced command / reason blocks."""
        if not self._app:
            return SendResult(success=False, error="Teams app not initialized")
        # The resolved card shows the prompt's own command preview, looked up by id on click.
        cmd = self._truncate_preview(prompt.command, self._EA_CMD_BUDGET)
        prompt_id = uuid.uuid4().hex
        self._approval_previews[prompt_id] = (cmd, prompt.description, prompt.kind)
        if len(self._approval_previews) > self._EA_PREVIEWS_KEPT:
            self._approval_previews.pop(next(iter(self._approval_previews)))
        btn_data_base = {"session_key": prompt.session_key, "prompt_id": prompt_id}
        if prompt.request_id:
            btn_data_base["request_id"] = prompt.request_id
        actions = []
        for label, choice, style in prompt.actions:
            kw = {"style": self._EA_CARD_STYLES[style]} if style else {}
            actions.append(ExecuteAction(
                title=label, verb="hermes_approve",
                data={**btn_data_base, "hermes_action": self._EA_CARD_ACTIONS[choice]}, **kw))
        body = _approval_body(cmd, prompt.description, always=True)
        if cmd != prompt.command:  # the shared shortened-preview notice: where the rest is, or why Deny only
            body.append(TextBlock(wrap=True, text=t("gateway.exec_approval.truncated_" + (
                "full_above" if "once" in prompt.choices else "deny_only"), total=len(prompt.command))))
        body.append(TextBlock(text=format_approval_deadline_line(approval_timeout_seconds()), wrap=True))
        if prompt.smart_denied:
            body.append(TextBlock(text=self._EA_SMART_DENY_LINE.strip(), wrap=True))
        card = AdaptiveCard().with_version("1.4").with_body(body).with_actions(actions)
        try:
            result = await self._send_card(prompt.chat_id, card)
            return SendResult(success=True, message_id=getattr(result, "id", None) if result else None)
        except Exception as e:
            logger.error("[teams] send_exec_approval failed: %s", (shown := describe_proxy_error(e, env_proxy_for_redaction(*_TEAMS_SDK_URLS))) or e, exc_info=not shown)
            return SendResult(success=False, error=shown or str(e), retryable=True)

    async def send(
        self, chat_id: str, content: str, reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None
    ) -> SendResult:
        if not self._app:
            return SendResult(success=False, error="Teams app not initialized")
        last_message_id = None
        for chunk in self.truncate_message(self.format_message(content)):
            try:
                if reply_to and reply_to.isdigit() and reply_to != "0":
                    try:
                        result = await self._app.reply(chat_id, reply_to, chunk)
                    except Exception as reply_err:
                        # Group chats 400 on threaded sends; the SDK has no typed HTTP errors → fall back on any.
                        logger.debug("Teams reply() failed, falling back to flat send: %s", reply_err)
                        result = await self._app.send(chat_id, chunk)
                else:
                    result = await self._app.send(chat_id, chunk)
                last_message_id = getattr(result, "id", None)
                self._remember_sent(result)
            except Exception as e:  # the SDK's httpx client reads HTTPS_PROXY: the text may echo it
                return SendResult(success=False, error=describe_proxy_error(e, env_proxy_for_redaction(*_TEAMS_SDK_URLS)) or str(e), retryable=True)
        return SendResult(success=True, message_id=last_message_id)

    async def send_typing(self, chat_id: str, metadata: Optional[dict[str, Any]] = None) -> None:
        if self._app:
            with suppress(Exception):
                await self._app.send(chat_id, TypingActivityInput())

    def _is_personal_chat(self, chat_id: str) -> bool:
        conv_ref = self._conv_refs.get(chat_id)
        conv_type = getattr(getattr(conv_ref, "conversation", None), "conversation_type", None)
        if conv_type:
            return conv_type == "personal"
        return _is_personal_chat_id(chat_id)

    @staticmethod
    def _file_consent_dir() -> Any:
        from pathlib import Path
        from hermes_constants import get_hermes_home
        directory = Path(get_hermes_home()) / "teams_file_consents"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        return directory

    def _drop_file_consent(self, token: str) -> None:
        with suppress(OSError):
            directory = self._file_consent_dir()
            for suffix in (".bin", ".json", ".claimed"):
                with suppress(OSError):
                    (directory / f"{token}{suffix}").unlink()

    def _prune_file_consents(self) -> None:
        """Drop offers nobody answered within the TTL (their snapshots would otherwise pile up)."""
        import time
        cutoff = time.time() - _FILE_CONSENT_TTL_SECONDS
        for entry in self._file_consent_dir().iterdir():
            with suppress(OSError):
                if entry.stat().st_mtime < cutoff:
                    entry.unlink()

    async def _send_file_consent(
        self, chat_id: str, path: str, file_name: Optional[str] = None, caption: Optional[str] = None
    ) -> SendResult:
        """Offer a local file with a FileConsentCard. The file is snapshotted under
        ``$HERMES_HOME/teams_file_consents`` because the agent's path may be a temp file that is
        gone by the time the user accepts; the card context carries only an opaque token."""
        import secrets
        import time
        from microsoft_teams.api import Attachment, MessageActivityInput

        name = os.path.basename(file_name or path) or "file"
        directory = self._file_consent_dir()
        token = secrets.token_urlsafe(24)
        blob = directory / f"{token}.bin"
        try:
            lock = self.__dict__.setdefault("_file_offer_lock", asyncio.Lock())
            async with lock:
                self._prune_file_consents()
                if sum(1 for _ in directory.glob("*.bin")) >= _FILE_CONSENT_MAX_PENDING:
                    return SendResult(success=False, retryable=False, error="Too many pending Teams file offers.")
                size = await asyncio.to_thread(_stage_file, path, blob)
            fd = os.open(directory / f"{token}.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"name": name, "size": size, "chat_id": chat_id, "created": time.time()}, f)
            card = Attachment(
                content_type=_FILE_CONSENT_CARD_TYPE, name=name,
                content={
                    "description": caption or name,
                    "sizeInBytes": size,
                    "acceptContext": {"hermes_file_token": token},
                    "declineContext": {"hermes_file_token": token},
                })
            activity = MessageActivityInput().add_attachments(card)
            result = await self._send_via_conv_ref(chat_id, activity, activity)
        except Exception as exc:
            self._drop_file_consent(token)
            status = _http_status(exc)
            logger.warning("[teams] file offer failed (%s, HTTP status=%s)", type(exc).__name__, status)
            permanent = isinstance(exc, (ValueError, FileNotFoundError, PermissionError, IsADirectoryError))
            error = "Check that the document exists, is readable, and is between 1 byte and 10 MiB." if permanent else (
                f"Teams refused the file offer (HTTP {status})." if status else "Teams could not offer the document.")
            return SendResult(success=False, error=error, retryable=not permanent and
                              (status is None or status == 429 or status >= 500))
        logger.info("[teams] offered %s (%d bytes) via file consent card", name, size)
        return SendResult(success=True, message_id=getattr(result, "id", None))

    async def _on_file_consent(self, ctx: ActivityContext[FileConsentInvokeActivity]) -> None:
        """Handle the user's Allow / Decline on a FileConsentCard. The invoke must be answered
        quickly, so the upload runs as a background task; the SDK replies 200 when this returns."""
        import time

        activity = ctx.activity
        value = activity.value
        context = getattr(value, "context", None)
        if not isinstance(context, dict):
            context = getattr(context, "__dict__", None) or {}
        token = str(context.get("hermes_file_token") or "")
        if not _FILE_CONSENT_TOKEN_RE.fullmatch(token):
            logger.warning("[teams] file consent invoke without a Hermes token; ignoring")
            return
        conv_id = getattr(activity.conversation, "id", None) or ""
        raw_action = getattr(value, "action", None)
        action = str(getattr(raw_action, "value", raw_action) or "").lower()
        if not conv_id or action not in {"accept", "decline"}:
            return
        denied = self._card_action_denied(activity.from_, requires_allowlist_text=_FILE_CONSENT_REQUIRES_ALLOWLIST)
        if denied:
            await self.send(conv_id, denied)
            return
        claimed = None
        try:
            directory = self._file_consent_dir()
            pending = directory / f"{token}.json"
            claimed = directory / f"{token}.claimed"
            meta = json.loads(pending.read_text(encoding="utf-8"))
            if not isinstance(meta, dict) or meta.get("chat_id") != conv_id:
                return
            if float(meta.get("created") or 0) + _FILE_CONSENT_TTL_SECONDS < time.time():
                self._drop_file_consent(token)
                await self.send(conv_id, "That file offer has expired; ask me to send it again.")
                return
            # Scope and authorization are checked before a click can consume the offer.
            os.rename(pending, claimed)
        except FileNotFoundError:
            # A retry can arrive after the offer is claimed but before the upload finishes.
            if action == "accept" and claimed is not None:
                with suppress(OSError, ValueError):
                    active = json.loads(claimed.read_text(encoding="utf-8"))
                    if isinstance(active, dict) and active.get("chat_id") == conv_id:
                        return
            await self.send(conv_id, "That file offer has expired or was already answered.")
            return
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("[teams] could not read or claim a file offer (%s)", type(exc).__name__)
            await self.send(conv_id, "That file offer could not be processed. Please ask for the file again.")
            return
        self._conv_refs[conv_id] = ctx.conversation_ref
        if action == "decline":
            self._drop_file_consent(token)
            await self.send(conv_id, "File offer declined. Nothing was uploaded.")
            return
        task = asyncio.create_task(self._complete_file_consent(conv_id, token, meta, getattr(value, "upload_info", None)))
        tasks = self.__dict__.setdefault("_file_consent_tasks", set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return

    async def _complete_file_consent(self, chat_id: str, token: str, meta: dict, upload_info: Any) -> None:
        name = str(meta.get("name") or "file")
        try:
            upload_url = str(getattr(upload_info, "upload_url", "") or "")
            parsed = _safe_sharepoint_file_url(upload_url)
            # Microsoft allows signed tempauth URLs without app-only authentication until March 1, 2027.
            # Reject unsigned URLs rather than send documents through an unverified fallback.
            if not any(k.casefold() == "tempauth" and any(values)
                       for k, values in parse_qs(parsed.query).items()):
                await self.send(chat_id, "Teams did not supply a supported signed upload URL. "
                                "This adapter does not yet support authenticated file uploads.")
                return
            download_url = str(getattr(upload_info, "content_url", "") or "")
            _safe_sharepoint_file_url(download_url)
            await self._upload_to_consent_url(upload_url, self._file_consent_dir() / f"{token}.bin")
            from microsoft_teams.api import Attachment, MessageActivityInput
            card = Attachment(
                content_type=_FILE_INFO_CARD_TYPE,
                name=name,
                content_url=download_url,
                content={
                    "uniqueId": getattr(upload_info, "unique_id", None),
                    "fileType": getattr(upload_info, "file_type", None),
                })
            activity = MessageActivityInput().add_attachments(card)
            await self._send_via_conv_ref(chat_id, activity, activity)
            logger.info("[teams] delivered %s via file consent", name)
        except Exception as exc:
            status = _http_status(exc)
            # HTTP exceptions can contain the signed URL or the storage response body.
            reason = f"{type(exc).__name__} (HTTP {status})" if status else type(exc).__name__
            logger.warning("[teams] file consent delivery failed: %s", reason)
            with suppress(Exception):
                await self.send(chat_id, f"Could not deliver the Teams file ({reason}). Ask me to send it again.")
        finally:
            self._drop_file_consent(token)

    async def _upload_to_consent_url(self, upload_url: str, blob: Any) -> None:
        """PUT the snapshot into the pre-authenticated OneDrive upload session, chunked with
        Content-Range. The URL carries its own auth; no bearer token is sent."""
        import httpx
        from utils.url_safety import create_ssrf_safe_async_client
        total = blob.stat().st_size
        f = await asyncio.to_thread(open, blob, "rb")
        with f:
            async with create_ssrf_safe_async_client(timeout=30, follow_redirects=False, trust_env=False) as client:
                start = 0
                while start < total:
                    chunk = await asyncio.to_thread(f.read, _FILE_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        raise OSError(f"snapshot shrank during upload at byte {start} of {total}")
                    end = start + len(chunk) - 1
                    resp = await client.put(
                        upload_url, content=chunk,
                        headers={"Content-Range": f"bytes {start}-{end}/{total}", "Content-Length": str(len(chunk))})
                    expected = (200, 201) if end + 1 == total else (202,)
                    if resp.status_code not in expected:
                        raise httpx.HTTPStatusError(
                            f"Upload did not complete with the expected status ({resp.status_code}).",
                            request=resp.request, response=resp)
                    start = end + 1

    async def _send_media_attachment(
        self, chat_id: str, source: str, default_mime: str, caption: Optional[str] = None, media_label: str = "media",
        file_name: Optional[str] = None,
    ) -> SendResult:
        """Send any media file/URL as a Teams attachment (shared by send_image/video/voice/document).
        Remote URLs and existing media routes keep their existing behavior. Local non-image
        documents use a FileConsentCard only in personal chats."""
        if not self._app:
            return SendResult(success=False, error="Teams app not initialized")
        try:
            import base64
            import mimetypes
            from microsoft_teams.api import Attachment, MessageActivityInput

            if source.startswith(("http://", "https://")):
                content_url = source
                mime_type = mimetypes.guess_type(source.split("?")[0])[0] or default_mime
            else:
                path = source.removeprefix("file://")
                mime_type = mimetypes.guess_type(path)[0] or default_mime
                if media_label == "document" and not mime_type.startswith("image/"):
                    if not self._is_personal_chat(chat_id):
                        return SendResult(
                            success=False, retryable=False,
                            error=("Teams accepts local non-image files only in a personal (1:1) chat, "
                                   "through a file consent card; this conversation is a group chat or channel."))
                    return await self._send_file_consent(chat_id, path, file_name=file_name, caption=caption)
                data = await asyncio.to_thread(Path(path).read_bytes)
                content_url = f"data:{mime_type};base64,{base64.b64encode(data).decode()}"
            activity = MessageActivityInput().add_attachments(Attachment(content_type=mime_type, content_url=content_url))
            if caption:
                activity = activity.add_text(caption)
            result = await self._send_via_conv_ref(chat_id, activity)
            return SendResult(success=True, message_id=getattr(result, "id", None))
        except Exception as e:
            logger.error("[teams] send_%s failed: %s", media_label, (shown := describe_proxy_error(e, env_proxy_for_redaction(*_TEAMS_SDK_URLS))) or e, exc_info=not shown)
            return SendResult(success=False, error=shown or str(e), retryable=True)

    async def send_image(self, chat_id: str, image_url: str, caption: Optional[str] = None, reply_to: Optional[str] = None,
                         metadata: Optional[dict[str, Any]] = None) -> SendResult:
        return await self._send_media_attachment(chat_id, image_url, "image/png", caption=caption, media_label="image")

    async def send_image_file(self, chat_id: str, image_path: str, caption: Optional[str] = None,
                              reply_to: Optional[str] = None, **kwargs) -> SendResult:
        return await self.send_image(chat_id=chat_id, image_url=image_path, caption=caption, reply_to=reply_to)

    async def send_video(self, chat_id: str, video_path: str, caption: Optional[str] = None, reply_to: Optional[str] = None,
                         metadata: Optional[dict[str, Any]] = None, **kwargs) -> SendResult:
        return await self._send_media_attachment(chat_id, video_path, "video/mp4", caption=caption, media_label="video")

    async def send_voice(self, chat_id: str, audio_path: str, caption: Optional[str] = None, reply_to: Optional[str] = None,
                         metadata: Optional[dict[str, Any]] = None, **kwargs) -> SendResult:
        return await self._send_media_attachment(chat_id, audio_path, "audio/mpeg", caption=caption, media_label="voice")

    async def send_document(self, chat_id: str, file_path: str, caption: Optional[str] = None, file_name: Optional[str] = None,
                            reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None, **kwargs) -> SendResult:
        return await self._send_media_attachment(
            chat_id, file_path, "application/octet-stream", caption=caption, media_label="document",
            file_name=file_name)

    async def get_chat_info(self, chat_id: str) -> dict:
        return {"name": chat_id, "type": "unknown", "chat_id": chat_id}


_SETUP_CREDENTIALS = (
    ("Client ID", "TEAMS_CLIENT_ID", {}),
    ("Client secret", "TEAMS_CLIENT_SECRET", {"password": True}),
    ("Tenant ID", "TEAMS_TENANT_ID", {}))
_SETUP_INTRO = (  # "" → blank line
    "You'll need the Teams CLI. If you haven't already:", "  npm install -g @microsoft/teams.cli@preview",
    "  teams login", "", "Then expose port 3978 publicly (devtunnel / ngrok / cloudflared),", "and create your bot:",
    '  teams app create --name "Hermes" --endpoint "https://<tunnel>/api/messages"', "",
    "The CLI will print CLIENT_ID, CLIENT_SECRET, and TENANT_ID. Paste them below.", "")


def interactive_setup() -> None:
    from hermes_cli.config import get_env_value, save_env_value
    from hermes_cli.cli_output import prompt, prompt_yes_no, print_info, print_success, print_warning
    from hermes_cli.setup_platforms import declines_reconfigure
    if declines_reconfigure("Teams", "Reconfigure Teams?", "TEAMS_CLIENT_ID"):
        return
    for line in _SETUP_INTRO:
        print_info(line) if line else print()
    for label, env_key, prompt_kwargs in _SETUP_CREDENTIALS:
        value = prompt(label, default=get_env_value(env_key) or "", **prompt_kwargs)
        if not value:
            print_warning(f"{label} is required — skipping Teams setup")
            return
        save_env_value(env_key, value.strip())
    print()
    print_info("To find your AAD object ID for the allowlist: teams status --verbose")
    if prompt_yes_no("Restrict access to specific users? (recommended)", True):
        allowed = prompt("Allowed AAD object IDs (comma-separated)", default=get_env_value("TEAMS_ALLOWED_USERS") or "")
        if allowed:
            save_env_value("TEAMS_ALLOWED_USERS", allowed.replace(" ", ""))
            print_success("Allowlist configured")
        else:
            save_env_value("TEAMS_ALLOWED_USERS", "")
    else:
        save_env_value("TEAMS_ALLOW_ALL_USERS", "true")
        print_warning("⚠️  Open access — anyone who can message the bot can command it.")
    print()
    print_success("Teams configuration saved to ~/.hermes/.env")
    print_info("Install the app in Teams:  teams app install --id <teamsAppId>")
    print_info("Restart the gateway:       hermes gateway restart")


def _install_hint() -> str:
    """Point to the setup flow that requests PM's declared Teams extra."""
    return "Teams SDK missing — run `hermes setup`, configure Teams, then restart the gateway"


def register(ctx) -> None:
    ctx.register_platform(
        name="teams", label="Microsoft Teams", adapter_factory=lambda cfg: TeamsAdapter(cfg),
        dashboard_description="Connect Hermes to Microsoft Teams chats via the Bot Framework.",
        docs_url="https://hermes-agent.nousresearch.com/docs/user-guide/messaging/teams",
        check_fn=check_requirements,  # PASSIVE probe — never installs
        ensure_deps_fn=check_teams_requirements,  # ACTIVE lazy-installer, run by create_adapter()
        validate_config=validate_config, is_connected=is_connected,
        required_env=["TEAMS_CLIENT_ID", "TEAMS_CLIENT_SECRET", "TEAMS_TENANT_ID"],
        install_hint=_install_hint(), setup_fn=interactive_setup,
        env_enablement_fn=_env_enablement,  # env-only setups show up in gateway status
        cron_deliver_env_var="TEAMS_HOME_CHANNEL",  # deliver=teams cron home-channel routing
        standalone_sender_fn=_standalone_send,  # out-of-process cron delivery via Bot Framework REST
        allowed_users_env="TEAMS_ALLOWED_USERS", allow_all_env="TEAMS_ALLOW_ALL_USERS",
        max_message_length=28000,  # Teams supports up to ~28 KB per message
        emoji="💼", allow_update_command=True,
        platform_hint=(
            "You are chatting via Microsoft Teams. Teams renders a subset of "
            "markdown — bold (**text**), italic (*text*), and inline code "
            "(`code`) work, but complex tables or raw HTML do not. Keep "
            "responses clear and professional."))
