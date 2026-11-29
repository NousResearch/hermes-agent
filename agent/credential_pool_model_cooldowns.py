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

from agent.credential_pool_timestamps import _parse_absolute_timestamp

# Structural free-route detection: naming convention, not mutable entitlements.
# ``:free`` suffix (OpenRouter-style) and ``stealth/`` prefix (opencode-go free lanes).
def _is_structurally_free_model(model: Optional[str]) -> bool:
    if not model:
        return False
    m = str(model).strip().lower()
    return m.endswith(":free") or m.startswith("stealth/") or "/free" in m or m.endswith("-free")


# Allowance scope stored in error_context["allowance_scope"]. A scope represents one shared
# quota bucket. "credential" is the whole credential (auth/billing/spending limit with no
# narrower proven scope). Any other string is a named allowance bucket.
ALLOWANCE_SCOPE_CREDENTIAL = "credential"


def allowance_scope_for_failure(error_context: Optional[dict[str, Any]], failure_reason: Optional[str], *, model: Optional[str] = None) -> str:
    """Classify the allowance scope for a failure.

    The scope is explicit only when the provider/classifier supplied trusted evidence
    (e.g. GoUsageLimitError -> go_subscription_paid). Unknown/ambiguous billing stays
    credential-wide (fail closed) so we never treat an exhausted shared allowance as model-only.
    """
    ctx = error_context or {}
    scope = str(ctx.get("allowance_scope") or "").strip().lower()
    if scope:
        return scope
    # Usage-window model limits (Nous 402 usage_window, Codex model entitlement) are model-scoped;
    # pool_failure_reason marks them and _is_model_scoped_failure handles them. Keep credential here.
    return ALLOWANCE_SCOPE_CREDENTIAL


def cooldown_blocks_model(entry: "PooledCredential", model: Optional[str], now: Optional[float] = None) -> bool:
    """True when *entry*'s cooldown state blocks *model*.

    Credential-wide exhaustion blocks every model. Scoped allowance cooldowns (model_cooldowns keys
    that are allowance scopes, not plain model ids) block only models that draw on that allowance.
    A free-exempt paid-subscription scope never blocks structurally free models.
    """
    from agent.credential_pool import STATUS_EXHAUSTED, _exhausted_until

    ts = time.time() if now is None else now
    # Credential-wide bench blocks everything.
    if entry.last_status == STATUS_EXHAUSTED:
        until = _exhausted_until(entry)
        if until is not None and until > ts:
            return True
    cooldowns = entry.model_cooldowns or {}
    for scope, until in cooldowns.items():
        if not isinstance(until, (int, float)) or until <= ts:
            continue
        if _scope_blocks_model(scope, model, cooldowns=cooldowns):
            return True
    return False


def _scope_blocks_model(scope: str, model: Optional[str], *, cooldowns: Optional[dict[str, float]] = None) -> bool:
    """Does cooldown scope *scope* apply to *model*?"""
    if not scope:
        return False
    # Named allowance scope format: "allowance:<name>" blocks matching models; the exemption marker
    # "allowance:<name>:free_exempt" is stored alongside and means structurally-free models are not blocked.
    if scope.startswith("allowance:"):
        # Exemption marker itself is not a blocker key.
        if scope.endswith(":free_exempt"):
            return False
        name = scope[len("allowance:"):]
        free_exempt = bool(cooldowns and cooldowns.get(f"allowance:{name}:free_exempt"))
        if free_exempt and _is_structurally_free_model(model):
            return False
        # Paid subscription allowance scope: blocks non-free models.
        if name in ("go_subscription_paid", "paid_subscription", "subscription_paid"):
            return not _is_structurally_free_model(model)
        # Wallet-backed Zen scope: blocks wallet-backed routes. Structural freeness is not
        # authorization evidence; only an explicit independent-authorization exemption keeps a
        # zero-cost route eligible on the same key.
        if name in ("zen_wallet", "wallet"):
            if free_exempt and _is_structurally_free_model(model):
                return False
            return True
        # Zen free-usage allowance: blocks structurally free Zen routes only. It is not evidence
        # that PAYG/wallet-backed routes on the same credential are exhausted.
        if name in ("zen_free_usage", "zen_free"):
            return _is_structurally_free_model(model)
        # Unknown named allowance: fail closed for non-free, allow free only if explicitly exempt.
        if free_exempt:
            return not _is_structurally_free_model(model)
        return True
    # Legacy/plain model-id cooldown: blocks that model only; unknown model is conservative.
    if model is None:
        return True
    return scope == model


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


# A Codex ChatGPT-account model entitlement 400 is a plan property, not a window: bench the
# (credential, model) pair until an explicit ``hermes auth reset`` clears model_cooldowns (#71970).
MODEL_ENTITLEMENT_BENCH_SECONDS = 365 * 24 * 60 * 60
# A usage-window plan limit: this model is refused until the allowance resets; every other model
# (a Free or non-Large one) stays usable on the same credential.
FAILURE_REASON_USAGE_WINDOW = "usage_window"


def pool_failure_reason(reason: Any, error_context: Optional[dict[str, Any]], billing_unverified: bool) -> str:
    """The pool's failure reason for a rotation (*reason* is a ``FailoverReason``). A usage-window 402
    benches only the refused model; an ambiguous billing body is sized as transient, not a 1-hour bench."""
    from agent.error_classifier import FailoverReason
    if reason == FailoverReason.billing and (error_context or {}).get("usage_window"):
        return FAILURE_REASON_USAGE_WINDOW
    if reason == FailoverReason.billing and billing_unverified:
        from agent.credential_pool import FAILURE_REASON_BILLING_UNVERIFIED
        return FAILURE_REASON_BILLING_UNVERIFIED
    return reason.value


def model_cooldown_until(entry: PooledCredential, model: Optional[str]) -> Optional[float]:
    """Active cooldown blocking *entry* for *model*, or ``None``.

    Includes both plain model-id cooldowns and named allowance scopes
    (``allowance:*``). Callers that do not know the model stay conservative:
    any active blocking cooldown blocks them.
    """
    cooldowns = entry.model_cooldowns or {}
    now = time.time()
    if not model:
        active = [float(until) for k, until in cooldowns.items()
                  if not str(k).endswith(":free_exempt") and isinstance(until, (int, float)) and until > now]
        return max(active) if active else None
    # Direct model-id cooldown.
    direct = cooldowns.get(model)
    active = [float(direct)] if isinstance(direct, (int, float)) and direct > now else []
    # Allowance scopes.
    for scope, until in cooldowns.items():
        if not isinstance(until, (int, float)) or until <= now:
            continue
        if str(scope).startswith("allowance:") and _scope_blocks_model(str(scope), model, cooldowns=cooldowns):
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


class CredentialPoolModelCooldownMixin:
    provider: str
    _persisted_token_pairs: dict[str, tuple[Any, Any]]

    @staticmethod
    def _is_legacy_zen_free_refusal(entry: PooledCredential) -> bool:
        from agent.credential_pool import STATUS_EXHAUSTED

        if entry.last_status != STATUS_EXHAUSTED or entry.last_error_code != 429:
            return False
        if str(entry.last_error_reason or "").strip().lower() not in ("", "billing"):
            return False
        text = str(entry.last_error_message or "").lower()
        return "freeusagelimiterror" in text or "free usage limit reached" in text

    def _project_zen_free_refusals(
        self, entries: list[PooledCredential], now: float,
    ) -> list[PooledCredential]:
        """Share the free deadline by key, but clear only rows that prove the legacy error."""
        from agent.credential_pool import STATUS_DEAD, _MARK_OK, _exhausted_until

        scope = "allowance:zen_free_usage"
        sole = sum(e.last_status != STATUS_DEAD for e in entries) <= 1
        deadlines: dict[str, float] = {}
        legacy = set()
        for entry in entries:
            key = entry.runtime_api_key
            if not key:
                continue
            scoped = (entry.model_cooldowns or {}).get(scope)
            if isinstance(scoped, (float, int)) and scoped > now:
                deadlines[key] = max(scoped, deadlines.get(key, 0.0))
            if self._is_legacy_zen_free_refusal(entry):
                legacy.add(entry.id)
                until = _exhausted_until(entry, sole_credential=sole) or 0.0
                if until > now:
                    deadlines[key] = max(until, deadlines.get(key, 0.0))

        projected = []
        for entry in entries:
            updates = {}
            if entry.id in legacy:
                # Fence the converted observation, not newer failures peers have yet to write.
                cleared = max(nextafter(entry.last_status_at or 0.0, float("inf")),
                              _parse_absolute_timestamp(entry.status_cleared_at) or 0.0)
                updates = {**_MARK_OK, "status_cleared_at": cleared}
            if (until := deadlines.get(entry.runtime_api_key)) is not None and (
                (entry.model_cooldowns or {}).get(scope) != until
            ):
                updates["model_cooldowns"] = {**(entry.model_cooldowns or {}), scope: until}
            projected.append(replace(entry, **updates) if updates else entry)
        return projected

    def _migrate_zen_free_refusals(self, now: float) -> list[PooledCredential]:
        """Update only owned rows, re-checking exact failure evidence under the writer lock."""
        from agent.credential_pool import PooledCredential, _MARK_OK, _auth_store_lock
        from hermes_cli.auth import _entry_ids, _load_auth_store, _save_auth_store, read_credential_pool

        with _auth_store_lock():
            store = _load_auth_store()
            pool = store.get("credential_pool", {})
            rows = pool.get(self.provider) if isinstance(pool, dict) else None
            if not rows:
                # Global fallback is read-only from this profile.
                return [PooledCredential.from_dict(self.provider, row)
                        for row in _entry_ids(read_credential_pool(self.provider)).values()]
            by_id = _entry_ids(rows)
            entries = [PooledCredential.from_dict(self.provider, row) for row in by_id.values()]
            projected = self._project_zen_free_refusals(entries, now)
            cleared_keys = {old.runtime_api_key for old, new in zip(entries, projected)
                            if old.last_status != new.last_status}
            if not cleared_keys:
                return entries
            for old, new in zip(entries, projected):
                if old.runtime_api_key not in cleared_keys:
                    continue
                row = by_id[old.id]
                if old.last_status != new.last_status:
                    row.update(_MARK_OK, status_cleared_at=new.status_cleared_at)
                    row.pop("failure_reason", None)
                if new.model_cooldowns != old.model_cooldowns:
                    row["model_cooldowns"] = new.model_cooldowns
            _save_auth_store(store)
            return [PooledCredential.from_dict(self.provider, row) for row in by_id.values()]

    def _zen_selection_state(
        self, now: float, *, commit: bool,
    ) -> tuple[list[PooledCredential], set[str]]:
        """Project from current store state, not a warm pool's superseded refusal."""
        from agent.credential_pool import PooledCredential, STATUS_DEAD, _exhausted_until
        from hermes_cli.auth import _POOL_STATUS_FIELDS, _entry_ids, read_credential_pool

        rows = _entry_ids(read_credential_pool(self.provider))
        stored = [PooledCredential.from_dict(self.provider, row) for row in rows.values()]
        if commit and any(self._is_legacy_zen_free_refusal(e) for e in stored):
            stored = self._migrate_zen_free_refusals(now)

        # Only loaded identities can be selected; new disk siblings still contribute refusals.
        # Keep local priority/count and hydrated auth material for matching identities.
        by_id = {entry.id: entry for entry in stored}
        loaded = {}
        for entry in self._entries:
            disk = by_id.get(entry.id)
            if disk is None:
                if entry.id not in self._persisted_token_pairs:
                    loaded[entry.id] = entry
            elif not disk.runtime_api_key or disk.runtime_api_key == entry.runtime_api_key:
                updates = {f: getattr(disk, f) for f in _POOL_STATUS_FIELDS}
                extra = {**entry.extra, "failure_reason": disk.failure_reason}
                loaded[entry.id] = replace(entry, **updates, model_cooldowns=disk.model_cooldowns, extra=extra)
        combined = list(loaded.values()) + [entry for entry in stored if entry.id not in loaded]
        projected = self._project_zen_free_refusals(combined, now)
        sole = sum(e.last_status != STATUS_DEAD for e in projected) <= 1
        keys = Counter(e.runtime_api_key for e in projected)
        blocked_keys = {e.runtime_api_key for e in projected if e.runtime_api_key and keys[e.runtime_api_key] > 1 and (
            e.last_status == STATUS_DEAD or (_exhausted_until(e, sole_credential=sole) or 0.0) > now
        )}
        if commit:
            # Adopt store-won statuses, but don't store the projection of borrowed rows.
            self._entries = [loaded.get(entry.id, entry) for entry in self._entries]
        return projected[:len(loaded)], blocked_keys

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
        """Model/allowance-scoped failures: the credential remains usable for models outside scope.

        Includes Anthropic per-model 429s, Codex model entitlements, usage-window model limits,
        and explicit provider allowance scopes (e.g. Go paid-subscription plan wall) that leave an
        independently eligible free route on the same key. A spent account-wide plan window and
        unknown credential-wide billing/auth failures are not scoped."""
        from agent.credential_pool import FAILURE_REASON_BILLING, FAILURE_REASON_BILLING_UNVERIFIED

        if account_window_spent(error_context):
            return False
        scope = allowance_scope_for_failure(error_context, failure_reason, model=model)
        if scope != ALLOWANCE_SCOPE_CREDENTIAL:
            free_exempt = bool((error_context or {}).get("allowance_free_exempt"))
            # Known scopes that structurally exempt free routes are allowance-scoped even when the
            # triggering model is free/unmodeled - the scope blocks paid/wallet routes, not the credential.
            known_free_exempt_scopes = {
                "go_subscription_paid", "paid_subscription", "subscription_paid",
            }
            known_wallet_scopes = {"zen_wallet", "wallet"}
            known_free_block_scopes = {"zen_free_usage", "zen_free"}
            if not model:
                return (
                    free_exempt
                    or scope in known_free_exempt_scopes
                    or scope in known_wallet_scopes
                    or scope in known_free_block_scopes
                )
            probe_cooldowns = {f"allowance:{scope}:free_exempt": 1.0} if free_exempt else {}
            blocks_this = _scope_blocks_model(f"allowance:{scope}", model, cooldowns=probe_cooldowns)
            if not blocks_this:
                # Does not block this model, but may block others. Keep scoped.
                return (
                    free_exempt
                    or scope in known_free_exempt_scopes
                    or scope in known_wallet_scopes
                    or scope in known_free_block_scopes
                )
            # Blocks this model; scoped if some other model class remains eligible.
            if (
                free_exempt
                or scope in known_free_exempt_scopes
                or scope in known_wallet_scopes
                or scope in known_free_block_scopes
            ):
                return True
            # Unknown named allowance with no exemption: fail closed as credential-wide.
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
        failure_reason: Optional[str] = None,
    ) -> None:
        """Record a scoped cooldown on *entry* and every sibling sharing its key.

        Scope is a plain model id for per-model failures, or ``allowance:<name>`` for a named
        shared allowance (e.g. Go paid subscription window). Free-exempt allowance scopes also
        write ``allowance:<name>:free_exempt`` so structurally free routes remain selectable.
        Caller holds the lock.
        """
        from agent.credential_pool import _exhausted_ttl, _normalize_error_context

        ctx = _normalize_error_context(error_context)
        if failure_reason == "model_entitlement":
            until = time.time() + MODEL_ENTITLEMENT_BENCH_SECONDS
        else:
            until = ctx.get("reset_at") or (
                time.time() + _exhausted_ttl(429, sole_credential=self._is_sole_credential())
            )
        scope_name = allowance_scope_for_failure(ctx, failure_reason, model=model)
        if scope_name == ALLOWANCE_SCOPE_CREDENTIAL:
            scope_key = model
        else:
            scope_key = f"allowance:{scope_name}"
        updates = {scope_key: until}
        if scope_name != ALLOWANCE_SCOPE_CREDENTIAL and ctx.get("allowance_free_exempt"):
            updates[f"{scope_key}:free_exempt"] = until
        failed_key = entry.runtime_api_key
        for scoped in list(self._entries):
            if scoped.id != entry.id and not (failed_key and scoped.runtime_api_key == failed_key):
                continue
            cooldowns = merge_model_cooldowns(scoped.model_cooldowns, updates)
            self._adopt(scoped, persist=False, model_cooldowns=cooldowns)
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
                waits = [model_cooldown_until(entry, model) for entry in usable]
                if waits and all(waits) and min(waits) - now < MODEL_ENTITLEMENT_BENCH_SECONDS / 2:
                    cooled[model] = min(waits)
        return {"scope": "models", "models": cooled} if cooled else None
