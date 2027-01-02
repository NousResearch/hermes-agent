"""Model-scoped rate-limit cooldowns for pooled credentials.

Anthropic enforces its API rate limits (requests / tokens per minute) per
model, so a generic 429 for one Claude model says nothing about the same
credential's standing for its sibling models. Such a 429 is recorded as a
cooldown on the requested model only, beside the credential-wide status that
auth, billing and payment failures keep benching the whole credential with.

A Claude subscription 429 that names a spent account-wide plan window is the
exception: every model on that account is refused until the window resets, so
the credential is benched as a whole (#149112).
"""
from __future__ import annotations

import time
from typing import Any, Dict, Iterable, Optional, TYPE_CHECKING

from agent.credential_pool_errors import (
    COOLDOWN_KIND_ENTITLEMENT, COOLDOWN_KIND_TRANSIENT, COOLDOWN_KIND_WINDOW, COOLDOWN_KINDS, bench_fields,
)
from agent.credential_pool_timestamps import _parse_absolute_timestamp
from agent.credential_sources import claude_code_row_off
from agent.retry_utils import LIVE_RETRY_WAIT_CAP_S

if TYPE_CHECKING:
    from agent.credential_pool import PooledCredential

# Claude subscription plan windows. A plan 429 carries ``anthropic-ratelimit-unified-status: rejected``
# and names the refusing window in ``anthropic-ratelimit-unified-representative-claim``. ``five_hour``
# and ``seven_day`` cap the whole account; a family claim (``seven_day_opus``) caps one model family.
ACCOUNT_WIDE_PLAN_WINDOWS = frozenset({"five_hour", "seven_day"})
# Reason codes and messages that say the account's usage allowance is spent.
_USAGE_LIMIT_REASON_TOKENS = ("usage_limit_reached", "gousagelimit")
_USAGE_LIMIT_MESSAGE_TOKENS = ("usage limit reached", "usage limit has been reached")


def record_plan_window(context: dict[str, Any], headers: Any) -> None:
    """Record the Claude plan window a rejected response names as ``subscription_window``, and the
    window's ``anthropic-ratelimit-unified-reset`` as ``reset_at`` when nothing earlier set one. For an
    account-wide window a future unified reset is authoritative and replaces any earlier value
    (``retry-after`` times the next request, not the window)."""
    if str(headers.get("anthropic-ratelimit-unified-status") or "").strip().lower() != "rejected":
        return
    claim = str(headers.get("anthropic-ratelimit-unified-representative-claim") or "").strip().lower()
    if claim:
        context["subscription_window"] = claim
    reset_at = _parse_absolute_timestamp(headers.get("anthropic-ratelimit-unified-reset"))
    if reset_at is not None and (
            "reset_at" not in context or (claim in ACCOUNT_WIDE_PLAN_WINDOWS and reset_at > time.time())):
        context["reset_at"] = reset_at


def account_window_spent(error_context: Optional[dict[str, Any]]) -> bool:
    """The 429 names a spent account-wide plan window: no model on the credential is served."""
    return str((error_context or {}).get("subscription_window") or "") in ACCOUNT_WIDE_PLAN_WINDOWS


def usage_allowance_spent(error_context: Optional[dict[str, Any]]) -> bool:
    """The error says an allowance is spent, so the caller rotates on the first 429 instead of retrying
    the same credential. Any rejected Claude plan window counts; ``account_window_spent`` decides its
    scope (whole credential or one model)."""
    reason = str((error_context or {}).get("reason") or "").lower()
    message = str((error_context or {}).get("message") or "").lower()
    return bool((error_context or {}).get("subscription_window")) or any(
        t in reason for t in _USAGE_LIMIT_REASON_TOKENS) or any(t in message for t in _USAGE_LIMIT_MESSAGE_TOKENS)


def first_429_rotates(
    error_context: Optional[dict[str, Any]], pool: Any, failed: Any, model: Optional[str], base_url: Optional[str],
) -> bool:
    """Rotate on the first 429 instead of retrying the same credential: the allowance is spent, or the
    provider's reset outlasts a live wait (or its credit is held, however briefly) AND an idle sibling can
    take over. A sole credential keeps its one retry for the wait: benching it first would leave the next
    selection with nothing (#147070)."""
    return usage_allowance_spent(error_context) or (
        (bool((error_context or {}).get("credit_hold")) or _reset_outlasts_live_wait(error_context))
        and _idle_sibling(pool, failed, model, base_url))


def _idle_sibling(pool: Any, failed: Any, model: Optional[str], base_url: Optional[str]) -> bool:
    """Check the swap's endpoint constraint before rotation benches the failed key."""
    from agent.credential_pool import AUTH_TYPE_OAUTH, STATUS_DEAD, STATUS_EXHAUSTED, credential_pool_entry_serves_endpoint
    failed_id, failed_key = getattr(failed, "id", None), getattr(failed, "runtime_api_key", None)
    # Selection can resync logins and persist pruned rows. This retry decision only needs a snapshot.
    return any(
        e.id != failed_id and e.last_status not in (STATUS_DEAD, STATUS_EXHAUSTED)
        and model_cooldown_until(e, model) is None
        and (key := e.runtime_api_key) and key != failed_key
        and (e.auth_type != AUTH_TYPE_OAUTH or (e.access_token or "").strip())
        and not claude_code_row_off(pool.provider, e)
        and credential_pool_entry_serves_endpoint(e, base_url)
        for e in pool.candidates())


def _reset_outlasts_live_wait(error_context: Optional[dict[str, Any]]) -> bool:
    """The provider's reset (``reset_at`` as ``extract_api_error_context`` records it from Retry-After, a body
    field, a reset header or the message) is further out than a live retry waits: the one retry would sleep
    on a credential that cannot serve this turn while a pooled sibling sits idle (#147070)."""
    reset_at = _parse_absolute_timestamp((error_context or {}).get("reset_at"))
    return reset_at is not None and reset_at - time.time() > LIVE_RETRY_WAIT_CAP_S


# A Codex ChatGPT-account model entitlement 400 is a plan property, not a window: bench the
# (credential, model) pair until an explicit ``hermes auth reset`` clears model_cooldowns (#71970).
MODEL_ENTITLEMENT_BENCH_SECONDS = 365 * 24 * 60 * 60
# The longest rate window a provider resets on is a week (Claude ``seven_day``): a 429 model cooldown never
# outlasts it plus a day of slack, so a bogus ``reset_at`` months out cannot bench a login for months. A
# usage allowance can be monthly; anything further out than that is an entitlement bench (#156377).
MODEL_WINDOW_COOLDOWN_CAP_SECONDS = 8 * 24 * 60 * 60
MODEL_USAGE_WINDOW_CAP_SECONDS = 32 * 24 * 60 * 60
# A usage-window plan limit: this model is refused until the allowance resets; every other model
# (a Free one, or any while another allowance has room) stays usable on the same credential.
FAILURE_REASON_USAGE_WINDOW = "usage_window"
# Kind of a per-model cooldown, stored beside it in ``model_cooldown_kinds`` (#156399): the
# ``credential_pool_errors`` kinds, the same vocabulary a credential-wide bench records (#18697).


def pool_failure_reason(reason: Any, error_context: Optional[dict[str, Any]], billing_unverified: bool) -> str:
    """The pool's failure reason for a rotation (*reason* is a ``FailoverReason``). A usage-window 402
    benches only the refused model, and so does a model that needs paid credits: buying them brings it back, so it
    must not get the year-long entitlement bench. An ambiguous billing body is sized as transient, not 1 hour."""
    from agent.error_classifier import FailoverReason
    if (error_context or {}).get("model_credits") or (
            reason == FailoverReason.billing and (error_context or {}).get("usage_window")):
        return FAILURE_REASON_USAGE_WINDOW
    if reason == FailoverReason.billing and billing_unverified:
        from agent.credential_pool import FAILURE_REASON_BILLING_UNVERIFIED
        return FAILURE_REASON_BILLING_UNVERIFIED
    return reason.value


def is_entitlement_bench(entry: PooledCredential, model: str, until: float, now: float) -> bool:
    """Whether *entry*'s cooldown for *model* says the plan lacks the model, not that a window is cooling.

    The kind recorded beside the cooldown answers (``model_cooldown_kinds``): the time left shrinks, so a
    year-long bench would read as a window in its last month. A kindless row (written before kinds were
    recorded) falls back to that reading: further out than any rate window resets.
    """
    kind = (entry.model_cooldown_kinds or {}).get(model)
    if kind in COOLDOWN_KINDS:
        return kind == COOLDOWN_KIND_ENTITLEMENT
    return until - now > MODEL_USAGE_WINDOW_CAP_SECONDS


def model_cooldown_until(entry: PooledCredential, model: Optional[str]) -> Optional[float]:
    """Active cooldown blocking *entry* for *model*, or ``None``.

    Callers that do not know the model stay conservative about rate windows: any
    active one blocks them, so an unscoped route cannot reuse a throttled credential.
    An entitlement bench never blocks them: it says the plan lacks one model, not
    that the login is cooling, and a model-less caller benched for a year reads a
    healthy login as gone (#156377).
    """
    cooldowns = entry.model_cooldowns or {}
    now = time.time()
    values = (cooldowns.get(model),) if model else [
        until for scoped, until in cooldowns.items()
        if isinstance(until, (int, float)) and not is_entitlement_bench(entry, scoped, until, now)]
    active = [float(until) for until in values if isinstance(until, (int, float)) and until > now]
    return max(active) if active else None


def model_hold_is_local(entry: PooledCredential, until: float) -> bool:
    """Whether the cooldown ending at *until* is a local retry estimate, not a provider window.

    Only a provider-supplied deadline is a recorded reset; a legacy row carrying no source is
    unverified, so it stays local backoff instead of promoting an old timer to a provider window.
    A model-less route has several cooldowns and takes the maximum; one provider-supplied deadline
    among those attaining *until* makes it a reset.
    """
    dated = entry.model_cooldown_provider_dated or {}
    now = time.time()
    winners = [
        scoped for scoped, value in (entry.model_cooldowns or {}).items()
        if isinstance(value, (int, float)) and float(value) == until
        and not is_entitlement_bench(entry, scoped, value, now)
    ]
    return not any(dated.get(scoped) for scoped in winners)


def merge_model_cooldowns(*maps: Any) -> dict[str, float]:
    """Latest reset per model across snapshots — each writer only observed its own model."""
    merged: dict[str, float] = {}
    for cooldowns in maps:
        if not isinstance(cooldowns, dict):
            continue
        for model, until in cooldowns.items():
            if isinstance(until, (int, float)):
                merged[model] = max(float(until), merged.get(model, 0.0))
    return merged


def merge_model_cooldown_kinds(cooldowns: dict[str, float], *rows: dict[str, Any]) -> Optional[dict[str, str]]:
    """The kind of each merged cooldown, from the row whose reset won (a later row on a tie)."""
    kinds: dict[str, str] = {}
    for row in rows:
        row_cooldowns, row_kinds = row.get("model_cooldowns") or {}, row.get("model_cooldown_kinds") or {}
        kinds.update({model: row_kinds[model] for model, until in cooldowns.items()
                      if model in row_kinds and row_cooldowns.get(model) == until})
    return kinds or None


def merge_model_cooldown_provider_dated(
    cooldowns: dict[str, float], *rows: dict[str, Any],
) -> Optional[dict[str, bool]]:
    """Whether each merged deadline was provider-supplied, from the row whose reset won."""
    dated: dict[str, bool] = {}
    for row in rows:
        row_cooldowns = row.get("model_cooldowns") or {}
        row_dated = row.get("model_cooldown_provider_dated") or {}
        dated.update({model: bool(row_dated[model]) for model, until in cooldowns.items()
                      if model in row_dated and row_cooldowns.get(model) == until})
    return dated or None


def merge_row_model_cooldowns(
    entry: dict[str, Any], disk_entry: dict[str, Any], base_fingerprint: Optional[str] = None,
) -> tuple[dict[str, Any], bool]:
    """``(entry with the store row's model cooldowns merged in, whether entry is a re-login)``.

    Each writer observed only its own models, so the latest reset per model wins, with its kind. A
    changed secret (token, or a borrowed row's fingerprint) is a re-login that cleared its benches on
    purpose: the old key's cooldowns are never copied back onto the new one. Only a change this writer
    made counts: a borrowed row whose stored fingerprint moved off the one this writer read
    (*base_fingerprint*) holds a peer's newer key, which keeps its place and its cooldowns.
    """
    disk_fingerprint = disk_entry.get("secret_fingerprint")
    if base_fingerprint and disk_fingerprint and disk_fingerprint != base_fingerprint:
        entry = {**entry, "secret_fingerprint": disk_fingerprint}
    mem, disk = (row.get("access_token") or row.get("secret_fingerprint") or "" for row in (entry, disk_entry))
    if mem and disk and mem != disk:
        return entry, True
    cooldowns = merge_model_cooldowns(disk_entry.get("model_cooldowns"), entry.get("model_cooldowns"))
    if not cooldowns:
        return entry, False
    merged = {k: v for k, v in entry.items()
              if k not in ("model_cooldown_kinds", "model_cooldown_provider_dated")}
    kinds = merge_model_cooldown_kinds(cooldowns, disk_entry, entry)
    dated = merge_model_cooldown_provider_dated(cooldowns, disk_entry, entry)
    return {**merged, "model_cooldowns": cooldowns,
            **({"model_cooldown_kinds": kinds} if kinds else {}),
            **({"model_cooldown_provider_dated": dated} if dated else {})}, False


class CredentialPoolModelCooldownMixin:
    if TYPE_CHECKING:
        provider: str
        _lock: Any
        _entries: list[PooledCredential]

    def token_is_blocked(self, token: str, *, model: Optional[str] = None) -> bool:
        """Whether a pool cooldown blocks *token* for *model*: a cooldown on that model, or a
        credential-wide 429 bench (a spent plan window refuses every model).

        Closes the paths that hand out a native Anthropic token without
        selecting it from the pool (env / borrowed credentials). Tokens the
        pool does not know fail open: no row can attribute a cooldown to them.
        """
        from agent.credential_pool import _exhausted_until

        now = time.time()
        with self._lock:
            sole = self._is_sole_credential()
            return any(
                entry.runtime_api_key == token and (
                    model_cooldown_until(entry, model) is not None
                    or (entry.last_error_code == 429 and (_exhausted_until(entry, sole_credential=sole) or 0) > now)
                )
                for entry in self._entries
            )

    def token_account_reset(self, token: str) -> Optional[float]:
        """When the latest credential-wide 429 bench on *token* ends (a spent plan window refuses
        every model until then), or ``None`` when none is active."""
        from agent.credential_pool import _exhausted_until

        now = time.time()
        with self._lock:
            sole = self._is_sole_credential()
            resets = [until for entry in self._entries
                      if entry.runtime_api_key == token and entry.last_error_code == 429
                      and (until := _exhausted_until(entry, sole_credential=sole) or 0) > now]
        return max(resets) if resets else None

    def _is_model_scoped_failure(
        self, status_code: Optional[int], model: Optional[str], failure_reason: Optional[str],
        error_context: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Anthropic per-model 429s, and a Codex ChatGPT-account model entitlement 400: the
        account cannot use *model*, but the credential stays valid for every other model (#71970).
        A spent account-wide plan window is not: it refuses every model (#149112)."""
        from agent.credential_pool import FAILURE_REASON_BILLING, FAILURE_REASON_BILLING_UNVERIFIED

        if not model or account_window_spent(error_context):
            return False
        if failure_reason in ("model_entitlement", FAILURE_REASON_USAGE_WINDOW):
            return True
        return (
            self.provider == "anthropic" and status_code == 429
            and failure_reason not in (FAILURE_REASON_BILLING, FAILURE_REASON_BILLING_UNVERIFIED)
        )

    def _cool_down_model(
        self, entry: PooledCredential, model: str, error_context: Optional[dict[str, Any]],
        failure_reason: Optional[str] = None,
    ) -> None:
        """Record a cooldown for *model* on *entry* and every sibling sharing its key.

        Same TTL policy as a credential-wide 429 (provider ``reset_at`` wins, capped at
        the longest real window; a throttle naming no reset backs off briefly per repeat on the
        key; a sole credential keeps its short bench), except a ``model_entitlement``
        rejection, which stays benched until the explicit reset path clears it.
        Siblings matter because a ``model_config`` twin seeded from the same key
        would otherwise be re-selected for the very model that just failed.
        Caller holds the lock.
        """
        from agent.credential_pool import _exhausted_ttl, _normalize_error_context

        now = time.time()
        strike, reset_at = None, None
        if failure_reason == "model_entitlement":
            kind, until = COOLDOWN_KIND_ENTITLEMENT, now + MODEL_ENTITLEMENT_BENCH_SECONDS
        else:  # the credential-wide bench's kind and reset, then the model caps
            kind, reset_at, extra = bench_fields(entry.extra, 429, _normalize_error_context(error_context), failure_reason)
            kind = kind or COOLDOWN_KIND_WINDOW
            strike = extra.get("transient_strikes") if kind == COOLDOWN_KIND_TRANSIENT else None
            cap = MODEL_USAGE_WINDOW_CAP_SECONDS if failure_reason == FAILURE_REASON_USAGE_WINDOW else (
                MODEL_WINDOW_COOLDOWN_CAP_SECONDS)
            until = min(now + cap, reset_at or (now + _exhausted_ttl(
                429, sole_credential=self._is_sole_credential(), cooldown_kind=kind, transient_strikes=strike)))
        # The provider's own deadline (a reset header or Retry-After) is a recorded reset even when the
        # verdict reads transient; a TTL the pool computed is local backoff.
        provider_dated = reset_at is not None
        failed_key = entry.runtime_api_key
        for scoped in list(self._entries):
            if scoped.id != entry.id and not (failed_key and scoped.runtime_api_key == failed_key):
                continue
            cooldowns = merge_model_cooldowns(scoped.model_cooldowns, {model: until})
            kinds = dict(scoped.model_cooldown_kinds or {})
            dated = dict(scoped.model_cooldown_provider_dated or {})
            winning = (scoped.model_cooldowns or {}).get(model)
            # A shorter losing failure must not relabel the deadline that wins: provenance travels
            # only with the cooldown it describes.
            if not isinstance(winning, (int, float)) or until >= winning:
                kinds[model] = kind
                dated[model] = provider_dated
            extra = scoped.extra if strike is None else {**scoped.extra, "transient_strikes": strike, "transient_at": now}
            self._adopt(scoped, persist=False, model_cooldowns=cooldowns, model_cooldown_kinds=kinds,
                        model_cooldown_provider_dated=dated, extra=extra)
        self._persist()

    def entitlement_benched(self, model: str) -> bool:
        """Whether every live credential remembers *model* as an entitlement failure.

        The year-long entitlement bench is distinct from a short model rate-limit window.
        Read-only: this check never clears, refreshes, rotates or persists pool state.
        """
        from agent.credential_pool import STATUS_DEAD
        from agent.model_metadata import strip_codex_context_variant_suffix

        now = time.time()
        target = strip_codex_context_variant_suffix(model) if self.provider == "openai-codex" else model

        def entitlement_until(entry: PooledCredential) -> Optional[float]:
            values = []
            for key, until in (entry.model_cooldowns or {}).items():
                candidate = strip_codex_context_variant_suffix(key) if self.provider == "openai-codex" else key
                if candidate == target and isinstance(until, (int, float)) and until > now:
                    values.append(float(until))
            return max(values) if values else None

        with self._lock:
            live = [
                entry for entry in self._entries
                if entry.last_status != STATUS_DEAD and bool(entry.runtime_api_key)
            ]
            return bool(live) and all(
                (until := entitlement_until(entry)) is not None
                and until - now >= MODEL_ENTITLEMENT_BENCH_SECONDS / 2
                for entry in live
            )

    def limit_state(self, models: Iterable[str]) -> Optional[dict[str, Any]]:
        """What a picker should say about this pool's rate limits, or ``None`` when nothing is limited.

        ``{"scope": "account", "resets_at": epoch}`` when every live entry is benched credential-wide
        (the whole login is out; another model won't help), else ``{"scope": "models", "models":
        {model: epoch}}`` for the given *models* no usable entry can serve until a model cooldown
        ends. Entitlement benches (a year: the plan lacks the model) aren't windows that reset, so
        they're left out. Read-only: never clears or persists a cooldown.
        """
        from agent.credential_pool import STATUS_DEAD, _exhausted_until
        from agent.credential_pool_selection import rows_for_publisher

        now = time.time()
        with self._lock:
            rows = rows_for_publisher(self.provider, self._entries)  # ty: ignore[missing-attribute]
            live = [entry for entry in rows if entry.last_status != STATUS_DEAD]
            sole = len(live) <= 1
            benched = {entry.id: until for entry in live
                       if (until := _exhausted_until(entry, sole_credential=sole)) and until > now}
            if live and len(benched) == len(live):
                return {"scope": "account", "resets_at": min(benched.values())}
            usable = [entry for entry in live if entry.id not in benched]
            cooled: dict[str, float] = {}
            for model in models:
                waits = [(until, entry) for entry in usable if (until := model_cooldown_until(entry, model))]
                if usable and len(waits) == len(usable):
                    until, entry = min(waits, key=lambda wait: wait[0])
                    if not is_entitlement_bench(entry, model, until, now):
                        cooled[model] = until
        return {"scope": "models", "models": cooled} if cooled else None
