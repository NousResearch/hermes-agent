"""Pool rows, token identity, status and cooldown rules."""

from __future__ import annotations

import logging
import unicodedata
import uuid
from dataclasses import dataclass, field, fields
from typing import Any, Optional

import hermes_cli.auth as auth_mod
from agent.credential_persistence import sanitize_borrowed_credential_payload
from agent.credential_pool_errors import (
    COOLDOWN_KIND_TRANSIENT,
    transient_bench_seconds,
)
from agent.credential_pool_timestamps import _parse_absolute_timestamp
from hermes_cli.auth import _decode_jwt_claims
from hermes_cli.nous_auth.stored_url import usable_inference_url
from utils.text import sanitize_display_text

logger = logging.getLogger("agent.credential_pool")

# --- Status and type constants ---

STATUS_OK = "ok"
STATUS_EXHAUSTED = "exhausted"
# Terminal failure — the credential will never recover on its own (upstream
# ``token_invalidated`` / ``token_revoked``). DEAD entries are excluded from
# rotation unconditionally and only clear when an explicit write-side sync
# (e.g. ``_save_codex_tokens`` after a fresh device-code login) rewrites tokens.
STATUS_DEAD = "dead"
# ``failure_reason`` of a DEAD row that was signed out on request: kept until it is reinstated or removed.
EXPLICIT_SIGN_OUT = "explicit_sign_out"

# OAuth error reasons that mean the credential is permanently invalid
# server-side (OpenAI Codex, Anthropic, xAI, Google OAuth, RFC 6749/6750/7009).
_TERMINAL_AUTH_REASONS = frozenset({
    "token_invalidated",
    "token_revoked",
    "invalid_token",
    "invalid_grant",
    "unauthorized_client",
    "refresh_token_reused",  # single-use refresh token consumed by another process
})

# Locally generated terminal reason (no HTTP status): a refresh POST rotated a
# single-use pair but the replacement never reached its authoritative store, so
# the pre-rotation token still on disk is already spent. Kept out of
# _TERMINAL_AUTH_REASONS (upstream 401 reasons) and handled explicitly.
CREDENTIAL_PERSIST_FAILED_REASON = "credential_persist_failed"

# DEAD ``manual:*`` entries are pruned after this quiet window — they have no
# singleton to re-seed from and the user can re-add via ``hermes auth add``.
# Singleton-seeded entries (device_code, claude_code) are NOT pruned because
# ``_seed_from_singletons`` would re-create them from the same stale tokens.
DEAD_MANUAL_PRUNE_TTL_SECONDS = 24 * 60 * 60

AUTH_TYPE_OAUTH = "oauth"
AUTH_TYPE_API_KEY = "api_key"

SOURCE_MANUAL = "manual"
SOURCE_MANUAL_DEVICE_CODE = f"{SOURCE_MANUAL}:device_code"

STRATEGY_FILL_FIRST = "fill_first"
STRATEGY_ROUND_ROBIN = "round_robin"
STRATEGY_RANDOM = "random"
STRATEGY_LEAST_USED = "least_used"
SUPPORTED_POOL_STRATEGIES = {
    STRATEGY_FILL_FIRST,
    STRATEGY_ROUND_ROBIN,
    STRATEGY_RANDOM,
    STRATEGY_LEAST_USED,
}

# Cooldowns before retrying an exhausted credential. Transient 401s cool down
# briefly so single-key setups recover; a 429 that says an allowance is spent (402, billing or
# quota wording) and other failures take an hour; a throttle that names no reset backs off
# briefly (``credential_pool_errors.TRANSIENT_BACKOFF_SECONDS``, #18697).
# Provider-supplied reset_at timestamps override these defaults.
EXHAUSTED_TTL_401_SECONDS = 5 * 60
EXHAUSTED_TTL_429_SECONDS = 60 * 60
EXHAUSTED_TTL_DEFAULT_SECONDS = 60 * 60
# When the offending key is the sole non-DEAD entry, an hour-long bench means
# an hour of hard failures. Throttles (429/403/5xx) reset in seconds, so a sole
# credential cools down briefly instead.
EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS = 60

# ``FailoverReason.billing`` as a bare string: the pool persists classified
# failure semantics to JSON and must not import the classifier.
FAILURE_REASON_BILLING = "billing"

# Billing verdict resting on an ambiguous body (#82154): Anthropic's "out of
# extra usage" 400 is returned both for genuine overage and for a server-side
# content-filter rejection, which leaves the credential healthy. Unverified
# billing gets the short transient cooldown; genuine depletion re-latches.
FAILURE_REASON_BILLING_UNVERIFIED = "billing_unverified"

# Throttle window for the "no available entries" INFO line. Credential selection runs on a hot path (every model call, plus auxiliary tasks like
# compression/moa/titles), so when a pool is empty or fully exhausted the un-throttled log fires on *every*
# selection. On Windows several Hermes processes share one rotating log guarded by concurrent-log-handler's
# cross-process lock; that per-selection volume storms the lock (``RuntimeError: Cannot acquire lock after
# 20 attempts``), pegs a core, and stalls the asyncio event loop long enough to fail the Desktop backend
# readiness handshake ("Timed out connecting to Hermes backend after 15000ms"). Logging the condition at
# most once per window preserves the signal while removing the storm — same class of fix as the warn-once
# dedup in #58265.
NO_AVAILABLE_ENTRIES_LOG_THROTTLE_SECONDS = 60.0

# Pool key prefix for custom OpenAI-compatible endpoints: all share
# provider='custom' but are keyed 'custom:<normalized_name>'.
CUSTOM_POOL_PREFIX = "custom:"

# Fields only round-tripped through JSON — never used for logic as attributes.
_EXTRA_KEYS = frozenset({
    "token_type", "scope", "client_id", "portal_base_url", "obtained_at",
    "expires_in", "agent_key_id", "agent_key_expires_in", "agent_key_reused",
    "agent_key_obtained_at", "tls", "secret_source", "secret_fingerprint", "claude_owner_fp",
    # Nous guest identity (``auth_method: anonymous``): the anon_ credential is the refresh material.
    "auth_method", "account_tier", "anon_token", "user_id", "org_id",
    # Classified failure semantics for the last exhaustion (agent/error_classifier.py).
    # Providers return 403 for both an edge throttle and a spending limit, so the
    # raw status cannot size a cooldown; persisted so a restart doesn't downgrade
    # a billing bench to a 60s transient cooldown.
    "failure_reason",
    # The cooldown kind (``credential_pool_errors.bench_kind``) and, for transient throttles, the repeat
    # count and time of the last one: a reload must keep a 30s throttle bench from reading as the hour.
    "cooldown_kind", "transient_strikes", "transient_at",
})

# Nous singleton metadata mirrored between auth.json state and ``entry.extra``.
_NOUS_EXTRA_STATE_KEYS = (
    "obtained_at", "expires_in", "agent_key_id",
    "agent_key_expires_in", "agent_key_reused", "agent_key_obtained_at",
    "auth_method", "account_tier", "anon_token", "user_id", "org_id",
)

# ``replace(entry, **_CLEAR_STATUS)`` returns an entry with no error state.
_CLEAR_STATUS: dict[str, Any] = {
    "last_status": None,
    "last_status_at": None,
    "last_error_code": None,
    "last_error_reason": None,
    "last_error_message": None,
    "last_error_reset_at": None,
}
_MARK_OK: dict[str, Any] = {**_CLEAR_STATUS, "last_status": STATUS_OK}


def _normalize_pool_auth_type(provider: str, token: Any, auth_type: Any) -> str:
    """Infer pool auth metadata for token formats with one unambiguous meaning."""
    if provider == "anthropic" and isinstance(token, str) and token.startswith("sk-ant-oat"):
        return AUTH_TYPE_OAUTH
    return str(auth_type or AUTH_TYPE_API_KEY)


@dataclass
class PooledCredential:
    provider: str
    id: str
    label: str
    auth_type: str
    priority: int
    source: str
    access_token: str
    refresh_token: Optional[str] = None
    last_status: Optional[str] = None
    last_status_at: Optional[float] = None
    last_error_code: Optional[int] = None
    last_error_reason: Optional[str] = None
    last_error_message: Optional[str] = None
    last_error_reset_at: Optional[float] = None
    # Epoch of the last deliberate ``hermes auth reset`` of this entry. Sticky: a later exhaustion
    # stamps a newer ``last_status_at``, so "reset postdates status" stays decidable across processes.
    status_cleared_at: Optional[float] = None
    base_url: Optional[str] = None
    expires_at: Optional[str] = None
    expires_at_ms: Optional[int] = None
    last_refresh: Optional[str] = None
    inference_base_url: Optional[str] = None
    agent_key: Optional[str] = None
    agent_key_expires_at: Optional[str] = None
    request_count: int = 0
    # Per-model cooldowns, apart from the credential-wide status auth and billing failures set, and each one's
    # kind ("entitlement" | "window"), recorded so it is never guessed from the time left (#156399).
    model_cooldowns: Optional[dict[str, float]] = None
    model_cooldown_kinds: Optional[dict[str, str]] = None
    # Whether each model cooldown's deadline came from the provider (a reset timestamp or Retry-After).
    # Only those are recorded resets; a local backoff timer, and a legacy row that carries no source,
    # must not be promoted to a provider window (#179999).
    model_cooldown_provider_dated: Optional[dict[str, bool]] = None
    extra: dict[str, Any] = field(default_factory=dict)
    # Runtime binding for the borrowed login. Never copy account IDs into auth.json.
    claude_owner: Optional[tuple[str, str]] = field(default=None, repr=False)
    # What auth.json keeps while ``base_url`` is only a fallback ("" for no address); None: ``base_url`` itself.
    saved_base_url: Optional[str] = field(default=None, repr=False)

    def __post_init__(self):
        if self.extra is None:
            self.extra = {}
        self.auth_type = _normalize_pool_auth_type(self.provider, self.access_token, self.auth_type)

    def __getattr__(self, name: str):
        if name in _EXTRA_KEYS:
            return self.extra.get(name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute {name!r}")

    @classmethod
    def from_dict(cls, provider: str, payload: dict[str, Any]) -> PooledCredential:
        field_names = {f.name for f in fields(cls) if f.name != "provider"}
        data = {k: payload.get(k) for k in field_names if k in payload}
        # Rehydrated last_status_at may be an ISO string from to_dict() — normalize to float epoch
        if isinstance(data.get("last_status_at"), str):
            data["last_status_at"] = _parse_absolute_timestamp(data["last_status_at"])
        # Every non-field key rides in ``extra`` (to_dict writes them all back), so metadata a plugin
        # stores on its own rows survives load -> save -> load. ``_EXTRA_KEYS`` stays the attribute
        # surface for core logic; unknown keys are opaque payload. ``provider`` is the row's owner
        # (excluded from ``field_names`` above), never metadata — sweeping it in would write a
        # stray provider name back over the row on to_dict().
        data["extra"] = {
            k: v for k, v in payload.items() if k not in field_names and k != "provider" and v is not None
        }
        data.setdefault("id", uuid.uuid4().hex[:6])
        data.setdefault("label", payload.get("source", provider))
        data.setdefault("auth_type", AUTH_TYPE_API_KEY)
        data.setdefault("priority", 0)
        data.setdefault("source", SOURCE_MANUAL)
        data.setdefault("access_token", "")
        return cls(provider=provider, **data)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        field_names = set()
        for field_def in fields(self):
            field_names.add(field_def.name)
            if field_def.name in {"provider", "extra", "claude_owner", "saved_base_url"}:
                continue
            value = getattr(self, field_def.name)
            if value is not None or field_def.name in _CLEAR_STATUS:
                result[field_def.name] = value
        if self.saved_base_url is not None:
            result.pop("base_url", None)
            if self.saved_base_url:
                result["base_url"] = self.saved_base_url
        for k, v in self.extra.items():
            # Extra flattens to top level; a metadata key colliding with a row field
            # must not overwrite it on persist (it would reload as the field).
            if v is not None and k in field_names:
                logger.debug("credential %s: dropping extra key %r that collides with a row field",
                             self.id, k)
            elif v is not None:
                result[k] = v
        return sanitize_borrowed_credential_payload(result, self.provider)

    @property
    def runtime_api_key(self) -> str:
        if self.provider == "nous":
            # Nous stores the runtime inference credential in agent_key for
            # compatibility. It must be a NAS invoke JWT.
            for token, expires_at, obtained_at in (
                (self.agent_key, self.agent_key_expires_at, self.agent_key_obtained_at),
                (self.access_token, self.expires_at, self.obtained_at),
            ):
                if (
                    isinstance(token, str)
                    and token.strip()
                    and auth_mod._nous_invoke_jwt_is_usable(
                        token, scope=getattr(self, "scope", None), expires_at=expires_at, obtained_at=obtained_at,
                    )
                ):
                    return token.strip()
            return ""
        return str(self.access_token or "")

    @property
    def runtime_base_url(self) -> Optional[str]:
        if self.provider == "nous":
            guest = {"auth_method": getattr(self, "auth_method", None)}
            return (usable_inference_url({**guest, "inference_base_url": self.inference_base_url})
                    or usable_inference_url({**guest, "inference_base_url": self.base_url}) or None)
        if self.provider in ("openai-codex", "openrouter", "xai-oauth"):
            # Rows keep the canonical URL; the profile's route override (HERMES_CODEX_BASE_URL, a regional
            # OpenRouter model.base_url) wins for every reader: first pick AND a 401/429 rotation (_swap_credential).
            from hermes_cli.runtime_provider import pool_row_route_override
            return pool_row_route_override(self.provider, self.base_url) or self.base_url
        return self.base_url


_MAX_TOKEN_LABEL_LEN = 120


def label_from_token(token: str, fallback: str) -> str:
    """The account name a login token carries, else ``fallback``. The claim is the issuer's text and is printed
    in credential lists, so it is kept to one line without control, invisible or text-direction characters."""
    claims = _decode_jwt_claims(token)
    for key in ("email", "preferred_username", "upn"):
        value = claims.get(key)
        if isinstance(value, str):
            label = "".join(c for c in sanitize_display_text(value) if c.isspace() or unicodedata.category(c)[0] != "C")
            label = " ".join(label.split())
            if label:
                return label[:_MAX_TOKEN_LABEL_LEN]
    return fallback


def _codex_principal_identity(access_token: Any) -> Optional[tuple[str, str]]:
    """``(chatgpt_account_id, principal)`` of a Codex access token, or None when either is missing.
    Decoded without signature verification: this only decides whether two credentials Hermes
    already holds belong to the same principal, never whether a token is valid. The member
    discriminator is ``chatgpt_user_id`` when present — unlike ``sub``, it survives an IdP
    change on re-login (#144236); ``sub`` stays for older tokens without it.
    """
    claims = _decode_jwt_claims(access_token)
    auth_claims = claims.get("https://api.openai.com/auth") if isinstance(claims, dict) else None
    account_id = auth_claims.get("chatgpt_account_id") if isinstance(auth_claims, dict) else None
    user_id = auth_claims.get("chatgpt_user_id") if isinstance(auth_claims, dict) else None
    subject = user_id if isinstance(user_id, str) and user_id.strip() else claims.get("sub")
    if not (isinstance(account_id, str) and account_id.strip() and isinstance(subject, str) and subject.strip()):
        return None
    return account_id.strip(), subject.strip()


def _codex_entry_tracks_singleton(entry: PooledCredential, singleton_tokens: dict[str, Any]) -> bool:
    """Whether a Codex pool entry may adopt the auth.json singleton's token pair.

    ``device_code`` IS the singleton. ``manual:device_code`` is ambiguous: a legacy alias of the
    singleton (same account, must follow its rotations) or an independent account added with
    ``hermes auth add openai-codex`` (must never be overwritten — adopting turned two logins into
    one account, both hitting the same usage limit). Same principal proves the alias; unknown
    identity fails closed.
    """
    if entry.source == "device_code":
        return True
    if entry.source != SOURCE_MANUAL_DEVICE_CODE:
        return False
    entry_identity = _codex_principal_identity(entry.access_token)
    return entry_identity is not None and entry_identity == _codex_principal_identity(singleton_tokens.get("access_token"))


def _next_priority(entries: list[PooledCredential]) -> int:
    return max((entry.priority for entry in entries), default=-1) + 1


def _is_manual_source(source: str) -> bool:
    normalized = (source or "").strip().lower()
    return normalized == SOURCE_MANUAL or normalized.startswith(f"{SOURCE_MANUAL}:")


def _signed_out_on_request(entry: PooledCredential) -> bool:
    """A login its owner paused, which can be reinstated, rather than one whose grant failed."""
    return entry.last_status == STATUS_DEAD and entry.failure_reason == EXPLICIT_SIGN_OUT


def _prunable_manual_login(entry: PooledCredential) -> bool:
    return (_is_manual_source(entry.source) and not _signed_out_on_request(entry)
            and not auth_mod.pool_is_per_profile(entry.provider))


def _exhausted_ttl(
    error_code: Optional[int],
    *,
    sole_credential: bool = False,
    failure_reason: Optional[str] = None,
    cooldown_kind: Optional[str] = None,
    transient_strikes: Any = None,
) -> int:
    """Return cooldown seconds based on the HTTP status that caused exhaustion.

    *sole_credential*: the pool has nothing to rotate to, so transient
    throttles (429 and the catch-all default covering 403/5xx/unknown) are
    capped to a brief cooldown; 401 keeps its own already-short TTL.

    *failure_reason* is the classifier verdict: an OpenRouter ``key limit
    exceeded`` and an xAI spending block both arrive as 403 but are billing,
    and a 60s retry on a spent account just re-fails. Billing keeps the full
    bench regardless of status; 402 is billing by definition.
    Unverified billing (#82154) gets the short cooldown regardless of pool
    size (the credential may be healthy), unless the status is a true 402.

    *cooldown_kind* ``transient`` (a throttle that named no reset) backs off by repeat count
    (*transient_strikes*) instead of the hour, still capped for a sole credential; ``quota`` keeps
    the hour. A kindless row (written before kinds were recorded) keeps the status table.
    """
    if error_code == 401:
        return EXHAUSTED_TTL_401_SECONDS
    if cooldown_kind == COOLDOWN_KIND_TRANSIENT:
        brief = transient_bench_seconds(transient_strikes)
        return min(brief, EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS) if sole_credential else brief
    base = EXHAUSTED_TTL_429_SECONDS if error_code == 429 else EXHAUSTED_TTL_DEFAULT_SECONDS
    if failure_reason == FAILURE_REASON_BILLING_UNVERIFIED and error_code != 402:
        return min(base, EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS)
    is_billing = error_code == 402 or failure_reason == FAILURE_REASON_BILLING
    if sole_credential and not is_billing:
        return min(base, EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS)
    return base


def _exhausted_until(entry: PooledCredential, *, sole_credential: bool = False) -> Optional[float]:
    if entry.last_status != STATUS_EXHAUSTED:
        return None
    reset_at = _parse_absolute_timestamp(entry.last_error_reset_at)
    if reset_at is not None:
        return reset_at
    if entry.last_status_at:
        return entry.last_status_at + _exhausted_ttl(
            entry.last_error_code,
            sole_credential=sole_credential,
            failure_reason=entry.failure_reason,
            cooldown_kind=entry.cooldown_kind,
            transient_strikes=entry.transient_strikes,
        )
    return None
