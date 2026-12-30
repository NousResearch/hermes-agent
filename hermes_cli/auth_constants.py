"""Shared constants, the lazy ``httpx`` proxy and :class:`AuthError` for the auth package.

Pure leaf: imports nothing from ``hermes_cli.auth`` so the per-provider modules
(``auth_nous``, ``auth_codex``, ...) can import it at module scope without cycles."""

from __future__ import annotations

import base64
import json
import math
import time
from typing import Any, Callable, Dict, Optional


# httpx is imported lazily (~30ms) because hermes_cli.auth is on the interactive-CLI startup path
# (credential_pool -> auxiliary_client -> cli_commands_mixin). The proxy resolves on first attribute
# access; ``from __future__ import annotations`` keeps ``httpx.Client`` annotations unevaluated.
import importlib as _importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import httpx
else:
    class _LazyHttpx:
        __slots__ = ("_mod",)

        def __init__(self) -> None:
            object.__setattr__(self, "_mod", None)

        def _resolve(self):
            mod = object.__getattribute__(self, "_mod")
            if mod is None:
                mod = _importlib.import_module("httpx")
                object.__setattr__(self, "_mod", mod)
            return mod

        def __getattr__(self, name):
            return getattr(self._resolve(), name)

        # set/del forward to the real module so monkeypatch.setattr("hermes_cli.auth.httpx.Client")
        # keeps working in tests.
        def __setattr__(self, name, value):
            setattr(self._resolve(), name, value)

        def __delattr__(self, name):
            delattr(self._resolve(), name)

    httpx = _LazyHttpx()

# ── Constants ───────────────────────────────────────────────────────────────────────────────────────

AUTH_STORE_VERSION = 1
AUTH_LOCK_TIMEOUT_SECONDS = 15.0

# Nous Portal defaults
DEFAULT_NOUS_PORTAL_URL = "https://portal.nousresearch.com"
DEFAULT_NOUS_INFERENCE_URL = "https://inference-api.nousresearch.com/v1"
# The free tier's (anonymous account) inference host. NAS hands it to the client on every token
# exchange (``inference_base_url``); this literal is the fallback when that field is absent or fails
# the host allowlist, because the paid host cross-refuses an anonymous JWT with a 400.
DEFAULT_NOUS_WELCOME_URL = "https://welcome-api.nousresearch.com/v1"
DEFAULT_NOUS_CLIENT_ID = "hermes-cli"
# On every guest minted since the welcome trial: True when the desktop's first install claimed it
# (``hermes_cli.welcome_trial``), False for a connector mint. Absent = minted before the trial existed.
WELCOME_CLAIM_FLAG = "welcome_claim"
NOUS_INFERENCE_INVOKE_SCOPE = "inference:invoke"
NOUS_BILLING_MANAGE_SCOPE = "billing:manage"
# Lets a ``hermes-cli`` login open, create and start Hermes Cloud machines (``hermes_cli/cloud_agents``).
NOUS_CLOUD_AGENTS_MANAGE_SCOPE = "cloud_agents:manage"
DEFAULT_NOUS_SCOPE = NOUS_INFERENCE_INVOKE_SCOPE
NOUS_DEVICE_CODE_SOURCE = "device_code"
NOUS_AUTH_PATH_INVOKE_JWT = "invoke_jwt"
ACCESS_TOKEN_REFRESH_SKEW_SECONDS = 120       # refresh 2 min before expiry
NOUS_INVOKE_JWT_MIN_TTL_SECONDS = ACCESS_TOKEN_REFRESH_SKEW_SECONDS
DEVICE_AUTH_POLL_INTERVAL_CAP_SECONDS = 1     # poll at most every 1s
DEVICE_CODE_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"
_FORM_JSON_HEADERS = {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"}
DEFAULT_CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
DEFAULT_XAI_API_BASE_URL = "https://api.x.ai/v1"
XAI_GROK_PROXY_HOST = "cli-chat-proxy.grok.com"
DEFAULT_XAI_GROK_CLIENT_VERSION = "1.0.67"
# xAI serves OAuth subscription inference on cli-chat-proxy.grok.com (api.x.ai applies
# pay-as-you-go API-team RPM limits / 0/0 to OAuth tokens). Keep `xai` API-key on api.x.ai.
DEFAULT_XAI_OAUTH_BASE_URL = f"https://{XAI_GROK_PROXY_HOST}/v1"
MINIMAX_OAUTH_CLIENT_ID = "78257093-7e40-4613-99e0-527b14b39113"
MINIMAX_OAUTH_SCOPE = "group_id profile model.completion"
MINIMAX_OAUTH_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:user_code"
MINIMAX_OAUTH_GLOBAL_BASE = "https://api.minimax.io"
MINIMAX_OAUTH_CN_BASE = "https://api.minimaxi.com"
MINIMAX_OAUTH_GLOBAL_INFERENCE = "https://api.minimax.io/anthropic"
MINIMAX_OAUTH_CN_INFERENCE = "https://api.minimaxi.com/anthropic"
MINIMAX_OAUTH_REFRESH_SKEW_SECONDS = 60
DEFAULT_QWEN_BASE_URL = "https://portal.qwen.ai/v1"
DEFAULT_OLLAMA_CLOUD_BASE_URL = "https://ollama.com/v1"
DEFAULT_ACTUAL_BASE_URL = "https://api.actual.inc/v1"
DEFAULT_ACTUAL_LOCAL_BASE_URL = "http://127.0.0.1:8080/v1"
STEPFUN_STEP_PLAN_INTL_BASE_URL = "https://api.stepfun.ai/step_plan/v1"
STEPFUN_STEP_PLAN_CN_BASE_URL = "https://api.stepfun.com/step_plan/v1"
CODEX_OAUTH_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
CODEX_OAUTH_TOKEN_URL = "https://auth.openai.com/oauth/token"
CODEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS = 120
XAI_OAUTH_ISSUER = "https://auth.x.ai"
XAI_OAUTH_DISCOVERY_URL = f"{XAI_OAUTH_ISSUER}/.well-known/openid-configuration"
XAI_OAUTH_CLIENT_ID = "b1a00492-073a-47ea-816f-4c329264a828"
XAI_OAUTH_SCOPE = "openid profile email offline_access grok-cli:access api:access"
XAI_OAUTH_DEVICE_CODE_URL = f"{XAI_OAUTH_ISSUER}/oauth2/device/code"
# xAI/Grok OAuth access tokens are short-lived (~6h). A two-minute refresh window leaves noisy
# credential-expiry gaps for gateway/cron workloads that touch the provider every ~30 min, so refresh
# up to an hour early.
XAI_ACCESS_TOKEN_REFRESH_SKEW_SECONDS = 3600
QWEN_OAUTH_CLIENT_ID = "f0304373b74a44d2b584a3fb70ca9e56"
QWEN_OAUTH_TOKEN_URL = "https://chat.qwen.ai/api/v1/oauth2/token"
QWEN_ACCESS_TOKEN_REFRESH_SKEW_SECONDS = 120
# OpenRouter PKCE (https://openrouter.ai/docs/guides/overview/auth/oauth): the "token" endpoint
# mints a plain user-controlled API key; there is no refresh token.
OPENROUTER_AUTH_URL = "https://openrouter.ai/auth"
OPENROUTER_AUTH_KEYS_URL = "https://openrouter.ai/api/v1/auth/keys"
OPENROUTER_OAUTH_DOCS_URL = "https://openrouter.ai/docs/guides/overview/auth/oauth"

OAUTH_OVER_SSH_DOCS_URL = "https://hermes-agent.nousresearch.com/docs/guides/oauth-over-ssh"
# LM Studio's default no-auth mode still needs *some* non-empty bearer for the API-key code paths to
# treat the provider as configured. Sent only to LM Studio, never to a remote service.
LMSTUDIO_NOAUTH_PLACEHOLDER = "dummy-lm-api-key"
ACTUAL_LOCAL_NOAUTH_PLACEHOLDER = "dummy-actual-local-api-key"

# Upstream rate-limit / usage-quota exhaustion (HTTP 429): transient, re-authenticating cannot resolve
# it, so it must stay distinct from missing/expired-credential errors.
CODEX_RATE_LIMITED_CODE = "codex_rate_limited"
# The same for an Anthropic key the credential pool benched after a 429 (one model, or the whole seat).
MODEL_RATE_LIMITED_CODE = "model_rate_limited"
CLAUDE_CODE_REFRESH_BLOCKED = "claude_code_refresh_blocked"
CLAUDE_CODE_RENEWAL_MESSAGE = (
    "Hermes cannot safely update this large macOS Keychain item. Renew your login in Claude Code on the Mac "
    "running Hermes, then retry. Or sign in to Anthropic separately in Hermes."
)
# An external-process provider's CLI is not installed, or every pooled login is signed out: the refusal's
# sentence names the CLI's own install or sign-in step, so every surface shows it as worded (no "/login",
# no trailing `hermes model`). Only reached when no fallback provider answered instead.
CLI_LOGIN_REFUSAL_CODES = frozenset({"missing_external_process_cli", "pool_signed_out"})


class AuthError(RuntimeError):
    """Structured auth error with UX mapping hints."""

    def __init__(
        self, message: str, *, provider: str = "", code: Optional[str] = None, relogin_required: bool = False,
        retry_after: Optional[float] = None, retryable: Optional[bool] = None, http_status: Optional[int] = None,
        retry_after_is_local: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.code = code
        self.relogin_required = relogin_required
        # Optional wait hint in seconds (a server ``Retry-After`` or a client cooldown) and whether a
        # later attempt can succeed at all. None = the raiser did not say; callers treat None as
        # "retryable, no hint" for transport-shaped errors and as terminal for auth refusals.
        self.retry_after = retry_after
        self.retry_after_is_local = retry_after_is_local
        self.retryable = retryable
        self.http_status = http_status


# The provider's token/auth service failed transiently (5xx, timeout, reset connection): the stored
# sign-in is intact and a later attempt can succeed.
TEMPORARILY_UNAVAILABLE_CODE = "temporarily_unavailable"


def retry_when(seconds: Optional[float], default: str) -> str:
    """Round only the displayed wait, never the structured retry hint."""
    return f"in {math.ceil(seconds)}s" if seconds is not None else default


def refresh_outage(provider: str, service: str, response: Optional[httpx.Response] = None) -> AuthError:
    """A token endpoint outage says nothing about the grant. Never echo transport details."""
    from agent.retry_utils import parse_retry_after_seconds
    detail = f"HTTP {response.status_code}" if response is not None else "network error"
    return AuthError(f"{service} is temporarily unavailable ({detail}).", provider=provider,
                     code=TEMPORARILY_UNAVAILABLE_CODE, retryable=True, http_status=getattr(response, "status_code", None),
                     retry_after=parse_retry_after_seconds(getattr(response, "headers", None)))


def is_transient_auth_error(error: BaseException) -> bool:
    """True for an :class:`AuthError` whose raiser said a later attempt can succeed and no re-login
    is needed (token endpoint 5xx, edge challenge): not a missing or lost credential."""
    return isinstance(error, AuthError) and error.retryable is True and not error.relogin_required


def _provider_error_factory(provider: str) -> Callable[..., AuthError]:
    def factory(message: str, code: Optional[str] = None, *, relogin: bool = False) -> AuthError:
        return AuthError(message, provider=provider, code=code, relogin_required=relogin)

    return factory


# Per-provider AuthError constructors: ``_xai_err(message, code, relogin=True)``.
_nous_err = _provider_error_factory("nous")
_xai_err = _provider_error_factory("xai-oauth")
_codex_err = _provider_error_factory("openai-codex")
_qwen_err = _provider_error_factory("qwen-oauth")
_minimax_err = _provider_error_factory("minimax-oauth")
_openrouter_err = _provider_error_factory("openrouter")


# Overrides the runtime reads in a provider's own resolver rather than through its registry ``base_url_env_var``.
OAUTH_BASE_URL_ENV_VARS: dict[str, str] = {
    "openai-codex": "HERMES_CODEX_BASE_URL",
    "nous": "NOUS_INFERENCE_BASE_URL",
    "qwen-oauth": "HERMES_QWEN_BASE_URL",
}


def _decode_jwt_claims(token: Any) -> dict[str, Any]:
    if not isinstance(token, str) or token.count(".") != 2:
        return {}
    payload = token.split(".")[1]
    payload += "=" * ((4 - len(payload) % 4) % 4)
    try:
        raw = base64.urlsafe_b64decode(payload.encode("utf-8"))
        claims = json.loads(raw.decode("utf-8"))
    except Exception:
        return {}
    return claims if isinstance(claims, dict) else {}


def jwt_expiring(token: Any, skew_seconds: int = 0) -> bool:
    """True when *token* is a JWT whose own ``exp`` falls within *skew_seconds* of now. An opaque
    token, or a JWT without a numeric ``exp``, carries no expiry of its own and reads False; a
    non-finite ``exp`` reads True."""
    exp = _decode_jwt_claims(token).get("exp")
    if not isinstance(exp, (int, float)) or isinstance(exp, bool):
        return False
    return not math.isfinite(exp) or exp <= time.time() + skew_seconds
