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
from collections import Counter
from dataclasses import replace
from math import nextafter
from typing import Any, Dict, Iterable, Optional, TYPE_CHECKING

from agent.credential_pool_errors import (
    COOLDOWN_KIND_ENTITLEMENT, COOLDOWN_KIND_QUOTA, COOLDOWN_KIND_TRANSIENT, COOLDOWN_KIND_WINDOW,
    COOLDOWN_KINDS, bench_fields,
)
from agent.credential_pool_timestamps import _parse_absolute_timestamp
from agent.credential_sources import claude_code_row_off
from agent.retry_utils import LIVE_RETRY_WAIT_CAP_S

if TYPE_CHECKING:
    from agent.credential_pool import PooledCredential

ALLOWANCE_SCOPE_CREDENTIAL = "credential"
_ALLOWANCE_PREFIX = "allowance:"
_FREE_EXEMPT_SUFFIX = ":free_exempt"


def _is_structurally_free_model(model: Optional[str]) -> bool:
    """Structural free-route naming convention (not mutable provider model lists)."""
    if not model:
        return False
    m = str(model).strip().lower()
    return m.endswith(":free") or m.startswith("stealth/") or "/free" in m or m.endswith("-free")


def allowance_scope_for_failure(
    error_context: Optional[dict[str, Any]], failure_reason: Optional[str], *, model: Optional[str] = None,
) -> str:
    """Explicit allowance scope from trusted classifier metadata, else credential-wide (fail closed)."""
    scope = str((error_context or {}).get("allowance_scope") or "").strip().lower()
    return scope or ALLOWANCE_SCOPE_CREDENTIAL


def _provider_allowance_hook(provider: Optional[str]):
    if not provider:
        return None
    try:
        from providers import get_provider_profile
        hook = getattr(get_provider_profile(provider), "allowance_scope_blocks_model", None)
        return hook if callable(hook) else None
    except Exception:
        return None


def _provider_legacy_migration_hook(provider: Optional[str]):
    if not provider:
        return None
    try:
        from providers import get_provider_profile
        hook = getattr(get_provider_profile(provider), "legacy_scoped_cooldown_migration", None)
        return hook if callable(hook) else None
    except Exception:
        return None


def _scope_blocks_model(
    scope: str,
    model: Optional[str],
    *,
    cooldowns: Optional[dict[str, float]] = None,
    now: Optional[float] = None,
    provider: Optional[str] = None,
) -> bool:
    """Whether cooldown key *scope* blocks *model* at *now*."""
    if not scope:
        return False
    if scope.startswith(_ALLOWANCE_PREFIX):
        if scope.endswith(_FREE_EXEMPT_SUFFIX):
            return False
        if model is None:
            return True
        name = scope[len(_ALLOWANCE_PREFIX):]
        ts = time.time() if now is None else now
        exempt_until = cooldowns.get(f"{_ALLOWANCE_PREFIX}{name}{_FREE_EXEMPT_SUFFIX}") if cooldowns else None
        free_exempt = isinstance(exempt_until, (int, float)) and float(exempt_until) > ts
        hook = _provider_allowance_hook(provider)
        if hook is not None:
            verdict = hook(name, model, free_exempt)
            if verdict is not None:
                return bool(verdict)
        if free_exempt and _is_structurally_free_model(model):
            return False
        return True
    if model is None:
        return True
    return scope == model


def cooldown_blocks_model(entry: PooledCredential, model: Optional[str], now: Optional[float] = None) -> bool:
    """True when *entry*'s credential-wide or scoped cooldown state blocks *model*."""
    from agent.credential_pool import STATUS_EXHAUSTED, _exhausted_until

    ts = time.time() if now is None else now
    if entry.last_status == STATUS_EXHAUSTED:
        until = _exhausted_until(entry)
        if until is not None and until > ts:
            return True
    cooldowns = entry.model_cooldowns or {}
    for scope, until in cooldowns.items():
        if not isinstance(until, (int, float)) or until <= ts:
            continue
        if _scope_blocks_model(str(scope), model, cooldowns=cooldowns, now=ts, provider=entry.provider):
            return True
    return False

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
        for e in pool.entries())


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

    Includes both plain model-id cooldowns and named allowance scopes (``allowance:*``).
    Callers that do not know the model stay conservative about rate windows: any active
    non-entitlement cooldown blocks them, while entitlement benches remain excluded so a
    year-long model entitlement rejection does not hide an otherwise usable login (#156377).
    """
    cooldowns = entry.model_cooldowns or {}
    now = time.time()
    if not model:
        active = [
            float(until) for scoped, until in cooldowns.items()
            if not str(scoped).endswith(_FREE_EXEMPT_SUFFIX)
            and isinstance(until, (int, float)) and until > now
            and not is_entitlement_bench(entry, str(scoped), float(until), now)
        ]
        return max(active) if active else None
    direct = cooldowns.get(model)
    active = [float(direct)] if isinstance(direct, (int, float)) and direct > now else []
    for scope, until in cooldowns.items():
        if not isinstance(until, (int, float)) or until <= now:
            continue
        scope_str = str(scope)
        if scope_str.startswith(_ALLOWANCE_PREFIX) and _scope_blocks_model(
            scope_str, model, cooldowns=cooldowns, now=now, provider=entry.provider,
        ):
            active.append(float(until))
    return max(active) if active else None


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
    merged = {k: v for k, v in entry.items() if k != "model_cooldown_kinds"}
    kinds = merge_model_cooldown_kinds(cooldowns, disk_entry, entry)
    return {**merged, "model_cooldowns": cooldowns, **({"model_cooldown_kinds": kinds} if kinds else {})}, False


class CredentialPoolModelCooldownMixin:
    provider: str

    def _project_legacy_scoped_cooldowns(
        self, entries: list[PooledCredential], now: float, hook: Any,
    ) -> tuple[list[PooledCredential], set[str], list[str]]:
        """Project legacy mis-scoped credential-wide rows into ``allowance:<scope>`` cooldowns.

        Shares each migrated allowance deadline across same-key siblings, clears only rows the
        provider hook recognizes as legacy mis-scoped refusals, and returns any API keys still
        blocked by an independent DEAD/EXHAUSTED sibling row.
        """
        from agent.credential_pool import STATUS_DEAD, _MARK_OK, _exhausted_until

        sole = sum(e.last_status != STATUS_DEAD for e in entries) <= 1
        deadlines: dict[tuple[str, str], tuple[float, str]] = {}
        legacy_scopes: dict[str, str] = {}
        for entry in entries:
            key = entry.runtime_api_key
            if not key:
                continue
            scope_name = hook(entry)
            if scope_name:
                scope_key = f"{_ALLOWANCE_PREFIX}{scope_name}"
                legacy_scopes[entry.id] = scope_key
                until = _exhausted_until(entry, sole_credential=sole) or 0.0
                kind = COOLDOWN_KIND_WINDOW if entry.last_error_reset_at else COOLDOWN_KIND_QUOTA
                if until > now:
                    prev_until, prev_kind = deadlines.get((key, scope_key), (0.0, kind))
                    deadlines[(key, scope_key)] = (max(until, prev_until), kind if until >= prev_until else prev_kind)
            for sc, val in (entry.model_cooldowns or {}).items():
                if str(sc).startswith(_ALLOWANCE_PREFIX) and not str(sc).endswith(_FREE_EXEMPT_SUFFIX):
                    if isinstance(val, (int, float)) and val > now:
                        sc_kind = (entry.model_cooldown_kinds or {}).get(sc) or COOLDOWN_KIND_WINDOW
                        prev_until, prev_kind = deadlines.get((key, str(sc)), (0.0, sc_kind))
                        if val > prev_until:
                            deadlines[(key, str(sc))] = (float(val), sc_kind)

        projected: list[PooledCredential] = []
        migrated_ids: list[str] = []
        for entry in entries:
            updates: dict[str, Any] = {}
            if entry.id in legacy_scopes:
                migrated_ids.append(entry.id)
                cleared = max(
                    nextafter(entry.last_status_at or 0.0, float("inf")),
                    _parse_absolute_timestamp(entry.status_cleared_at) or 0.0,
                )
                extra = {k: v for k, v in (entry.extra or {}).items() if k != "failure_reason"}
                updates = {**_MARK_OK, "status_cleared_at": cleared, "extra": extra}
            key = entry.runtime_api_key
            if key and any(k == key for k, _ in deadlines):
                new_cd = dict(entry.model_cooldowns or {})
                new_kinds = dict(entry.model_cooldown_kinds or {})
                cd_changed = False
                for (dk, scope_key), (until, kind) in deadlines.items():
                    if dk != key:
                        continue
                    if scope_key not in legacy_scopes.values() and entry.id not in legacy_scopes:
                        continue
                    if (new_cd.get(scope_key) or 0.0) < until:
                        new_cd[scope_key] = until
                        new_kinds[scope_key] = kind
                        cd_changed = True
                if cd_changed:
                    updates["model_cooldowns"] = new_cd
                    updates["model_cooldown_kinds"] = new_kinds or None
            projected.append(replace(entry, **updates) if updates else entry)

        keys = Counter(e.runtime_api_key for e in projected if e.runtime_api_key)
        blocked_keys = {
            e.runtime_api_key for e in projected
            if e.runtime_api_key and keys[e.runtime_api_key] > 1 and (
                e.last_status == STATUS_DEAD or (_exhausted_until(e, sole_credential=sole) or 0.0) > now
            )
        }
        return projected, blocked_keys, migrated_ids

    def _apply_legacy_scoped_migrations(
        self, rows: list[PooledCredential], now: float, *, commit: bool,
    ) -> tuple[list[PooledCredential], set[str]]:
        """Run provider-declared legacy allowance migration on the existing pool flow.

        Read-only callers (``commit=False``, e.g. ``choose``) project over a fresh read-only disk
        snapshot without mutating memory or disk. Write callers (``commit=True``, e.g. ``select``/
        ``commit``/``reclaim``) synchronize under the store lock first so newer peer refusals are
        never overwritten, then persist migrated rows atomically.
        """
        hook = _provider_legacy_migration_hook(self.provider)
        if hook is None:
            return rows, set()
        from agent.credential_pool import PooledCredential
        from agent.credential_pool_selection import _reconciled
        from hermes_cli.auth import _entry_ids, read_credential_pool

        if not commit:
            disk_by_id = _entry_ids(read_credential_pool(self.provider))
            loaded = [
                _reconciled(entry, disk_by_id[entry.id], counters=False, health=True)
                if entry.id in disk_by_id else entry
                for entry in rows
            ]
            loaded_ids = {e.id for e in loaded}
            disk_only = [
                PooledCredential.from_dict(self.provider, row)
                for rid, row in disk_by_id.items() if rid not in loaded_ids
            ]
            projected, blocked_keys, _ = self._project_legacy_scoped_cooldowns(loaded + disk_only, now, hook)
            return projected[:len(loaded)], blocked_keys

        # Synchronize against disk before migrating so a peer's newer refusal always wins.
        with self._store_synced():  # ty: ignore[missing-attribute]
            synced_rows = self._usable_rows()  # ty: ignore[missing-attribute]
            disk_by_id = _entry_ids(read_credential_pool(self.provider))
            synced_ids = {e.id for e in synced_rows}
            disk_only = [
                PooledCredential.from_dict(self.provider, row)
                for rid, row in disk_by_id.items() if rid not in synced_ids
            ]
            projected, blocked_keys, migrated_ids = self._project_legacy_scoped_cooldowns(
                synced_rows + disk_only, now, hook,
            )
            projected_loaded = projected[:len(synced_rows)]
            if migrated_ids:
                by_id = {e.id: e for e in projected_loaded}
                self._entries = [by_id.get(e.id, e) for e in self._entries]
                self._persist(status_cleared_ids=migrated_ids)  # ty: ignore[missing-attribute]
                synced_rows = self._usable_rows()  # ty: ignore[missing-attribute]
                projected_loaded = synced_rows
            return projected_loaded, blocked_keys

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
        """Model/allowance-scoped failures: the credential stays usable for models outside scope.

        Includes Anthropic per-model 429s, Codex model entitlements, usage-window model limits,
        and explicit provider allowance scopes whose membership is defined by the provider profile
        (or carry an explicit free exemption). Account-wide plan windows and unknown non-exempt
        scopes fail closed as credential-wide (#149112)."""
        from agent.credential_pool import FAILURE_REASON_BILLING, FAILURE_REASON_BILLING_UNVERIFIED

        if account_window_spent(error_context):
            return False
        scope = allowance_scope_for_failure(error_context, failure_reason, model=model)
        if scope != ALLOWANCE_SCOPE_CREDENTIAL:
            free_exempt = bool((error_context or {}).get("allowance_free_exempt") is True)
            if free_exempt:
                return True
            hook = _provider_allowance_hook(self.provider)
            if hook is not None and hook(scope, model, False) is not None:
                return True
            return False
        if not model:
            return False
        if failure_reason in ("model_entitlement", FAILURE_REASON_USAGE_WINDOW):
            return True
        return (
            self.provider == "anthropic" and status_code == 429
            and failure_reason not in (FAILURE_REASON_BILLING, FAILURE_REASON_BILLING_UNVERIFIED)
        )

    def _cool_down_model(
        self, entry: PooledCredential, model: str, error_context: Optional[dict[str, Any]],
        failure_reason: Optional[str] = None, *, status_code: Optional[int] = None,
    ) -> None:
        """Record a scoped cooldown on *entry* and every sibling sharing its key.

        Scope is a plain model id for per-model failures, or ``allowance:<name>`` for a named
        shared allowance. Retains ``bench_fields`` cooldown kinds, transient strike backoff,
        and the window/usage-window cooldown caps. Free-exempt allowance scopes also store
        ``allowance:<name>:free_exempt`` with the same deadline so expiry transitions cleanly
        if a later non-exempt refusal extends ``allowance:<name>``.
        Caller holds the lock.
        """
        from agent.credential_pool import _exhausted_ttl, _normalize_error_context

        now = time.time()
        ctx = _normalize_error_context(error_context)
        scope_name = allowance_scope_for_failure(ctx, failure_reason, model=model)
        is_allowance = scope_name != ALLOWANCE_SCOPE_CREDENTIAL
        scope_key = f"{_ALLOWANCE_PREFIX}{scope_name}" if is_allowance else model
        strike = None
        if failure_reason == "model_entitlement" and not is_allowance:
            kind, until = COOLDOWN_KIND_ENTITLEMENT, now + MODEL_ENTITLEMENT_BENCH_SECONDS
        else:  # the credential-wide bench's kind and reset, then the model/allowance caps
            code = 429 if status_code is None else status_code
            kind, reset_at, extra = bench_fields(entry.extra, code, ctx, failure_reason)
            kind = kind or COOLDOWN_KIND_WINDOW
            strike = extra.get("transient_strikes") if kind == COOLDOWN_KIND_TRANSIENT else None
            cap = (
                MODEL_USAGE_WINDOW_CAP_SECONDS
                if is_allowance or failure_reason == FAILURE_REASON_USAGE_WINDOW
                else MODEL_WINDOW_COOLDOWN_CAP_SECONDS
            )
            until = min(now + cap, reset_at or (now + _exhausted_ttl(
                code, sole_credential=self._is_sole_credential(), cooldown_kind=kind, transient_strikes=strike)))
        updates = {scope_key: until}
        kind_updates = {scope_key: kind}
        if is_allowance and ctx.get("allowance_free_exempt") is True:
            updates[f"{scope_key}{_FREE_EXEMPT_SUFFIX}"] = until
        failed_key = entry.runtime_api_key
        for scoped in list(self._entries):
            if scoped.id != entry.id and not (failed_key and scoped.runtime_api_key == failed_key):
                continue
            cooldowns = merge_model_cooldowns(scoped.model_cooldowns, updates)
            kinds = {**(scoped.model_cooldown_kinds or {}), **kind_updates}
            extra = scoped.extra if strike is None else {**scoped.extra, "transient_strikes": strike, "transient_at": now}
            self._adopt(scoped, persist=False, model_cooldowns=cooldowns, model_cooldown_kinds=kinds, extra=extra)
        self._persist()

    def limit_state(self, models: Iterable[str]) -> Optional[dict[str, Any]]:
        """What a picker should say about this pool's rate limits, or ``None`` when nothing is limited.

        ``{"scope": "account", "resets_at": epoch}`` when every live entry is benched credential-wide
        (the whole login is out; another model won't help), else ``{"scope": "models", "models":
        {model: epoch}}`` for the given *models* no usable entry can serve until a model cooldown
        ends. Entitlement benches (a year: the plan lacks the model) aren't windows that reset, so
        they're left out. Read-only: never clears or persists a cooldown.
        """
        from agent.credential_pool import STATUS_DEAD, _exhausted_until

        now = time.time()
        with self._lock:
            live = [entry for entry in self._entries if entry.last_status != STATUS_DEAD]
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
