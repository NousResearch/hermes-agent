from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, Callable, Optional
from urllib.parse import urlparse

import httpx

from agent.anthropic_credentials import _is_oauth_token
from agent.allowance.anthropic import resolve_anthropic_usage_token as resolve_anthropic_token
from agent.i18n_styles import styled
from agent.retry_utils import parse_retry_after_seconds
from hermes_cli.auth import AuthError, _read_codex_tokens, resolve_codex_runtime_credentials
from hermes_cli.auth_codex import _codex_pool_route_base_url
from hermes_cli.runtime_provider import resolve_runtime_provider
from hermes_time import safe_strftime

if TYPE_CHECKING:
    from typing import TypeGuard

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class AccountUsageRateLimited(Exception):
    """A usage endpoint answered 429: do not re-poll before ``reset_at``.

    Raised by a fetcher (today: Anthropic ``/api/oauth/usage``) and turned into an
    honest unavailable snapshot by :func:`fetch_account_usage` — the provider is
    rate-limited, not missing a credential. ``retry_after_s`` is the parsed
    ``retry-after`` value (delta-seconds, or an HTTP-date converted to a delay);
    ``reset_at`` is the wall-clock time the limit lifts.
    """

    def __init__(self, retry_after_s: float) -> None:
        now = _utc_now()
        try:
            seconds = float(retry_after_s)
            self.retry_after_s = max(0.0, seconds) if math.isfinite(seconds) else DEFAULT_RATE_LIMIT_S
            self.reset_at = now + timedelta(seconds=self.retry_after_s)
        except (OverflowError, ValueError):
            # An infinite or unrepresentable header must not abort the rest of a pool refresh.
            self.retry_after_s = DEFAULT_RATE_LIMIT_S
            self.reset_at = now + timedelta(seconds=self.retry_after_s)
        super().__init__(
            f"usage endpoint rate-limited; retry after {self.retry_after_s:g}s"
        )


def _as_rate_limited(exc: BaseException) -> Optional[AccountUsageRateLimited]:
    """*exc* as a rate limit when it is one: a fetcher's own ``AccountUsageRateLimited``, or any
    usage endpoint's HTTP 429 (built-in fetchers and plugin hooks alike raise ``httpx`` errors)."""
    if isinstance(exc, AccountUsageRateLimited):
        return exc
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
        retry_after = parse_retry_after_seconds(exc.response.headers)
        return AccountUsageRateLimited(DEFAULT_RATE_LIMIT_S if retry_after is None else retry_after)
    return None


# No ``retry-after`` header (or an unparseable one): fall back to the picker's normal
# refresh interval instead of hammering the endpoint on every picker open.
DEFAULT_RATE_LIMIT_S = 120.0


@dataclass(frozen=True)
class AccountUsageWindow:
    label: str
    used_percent: Optional[float] = None
    reset_at: Optional[datetime] = None
    detail: Optional[str] = None
    # ``account``: exhausting this window exhausts the whole login (Codex session/weekly).
    # ``model``: the window caps only one model family (Anthropic Opus/Sonnet weekly) and can
    # never imply the account itself is out of quota.
    scope: str = "account"


@dataclass(frozen=True)
class AccountUsageSnapshot:
    provider: str
    source: str
    fetched_at: datetime
    title: str = "Account limits"
    plan: Optional[str] = None
    windows: tuple[AccountUsageWindow, ...] = ()
    details: tuple[str, ...] = ()
    unavailable_reason: Optional[str] = None
    # Stable account identity of the credential the snapshot was fetched with (e.g. a decoded
    # Codex JWT principal), when the provider supports one. Never a secret; ``None`` = the
    # fetcher cannot tell accounts apart, so the snapshot belongs to the provider's legacy slot.
    identity: Optional[str] = None
    # Exact decoded provider response body (no headers/credentials) for integrations that need
    # fields Hermes does not normalize yet. Only populated by providers that fetch a JSON body.
    raw: Optional[dict] = None
    # Usage-window plans only: the stacked bar layout. Every other snapshot
    # renders exactly as before.
    usage_window: bool = False
    # Each model's share of the usage so far (persistent pooled allowances): proportions of one
    # allowance, never per-model windows or caps.
    model_shares: tuple[tuple[str, float], ...] = ()

    @property
    def available(self) -> bool:
        return bool(self.windows or self.details) and not self.unavailable_reason


def _snapshot(provider: str, source: str, windows: list, details: list, **kw: Any) -> AccountUsageSnapshot:
    return AccountUsageSnapshot(provider=provider, source=source, fetched_at=_utc_now(), windows=tuple(windows), details=tuple(details), **kw)


def _title_case_slug(value: Optional[str]) -> Optional[str]:
    cleaned = str(value or "").strip()
    return cleaned.replace("_", " ").replace("-", " ").title() if cleaned else None


def _parse_dt(value: Any) -> Optional[datetime]:
    if value in {None, ""}:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=UTC)
    if not isinstance(value, str) or not (text := value.strip()):
        return None
    text = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(text)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _format_reset(dt: Optional[datetime]) -> str:
    if not dt:
        return "unknown"
    stamp = safe_strftime(dt.astimezone(), "%Y-%m-%d %H:%M %Z")
    total_seconds = int((dt - _utc_now()).total_seconds())
    if total_seconds <= 0:
        return f"now ({stamp})"
    hours, rem = divmod(total_seconds, 3600)
    minutes = rem // 60
    if hours >= 24:
        days, hours = divmod(hours, 24)
        return f"in {days}d {hours}h ({stamp})"
    return f"in {hours}h {minutes}m ({stamp})" if hours else f"in {minutes}m ({stamp})"


def _reset_phrase(dt: Optional[datetime]) -> str:
    """``resets in 23h`` — no wall-clock stamp (those wrap and collide in the TUI)."""
    if not dt:
        return "resets soon"
    try:
        from hermes_cli.model_picker_usage import format_resets_in
        return format_resets_in(int(dt.timestamp() * 1000))
    except Exception:
        logger.debug("Reset phrase formatting failed", exc_info=True)
        return f"resets {_format_reset(dt)}"


_POLICY_FETCH_MODES = ("background", "on_demand")
_POLICY_DISPLAY_MODES = ("low_only", "persistent")
UNAVAILABLE_USAGE_TEXT = "Usage temporarily unavailable"


def _policy_percent(value: Any, default: float) -> float:
    # Range check before any float conversion: an out-of-range int (10**400) would overflow it.
    if type(value) not in (int, float) or not 0 <= value <= 100 or not math.isfinite(value):
        return default
    return float(value)


def normalize_account_usage_policy(raw: Any) -> dict[str, Any]:
    """``ProviderProfile.account_usage_policy()`` with every field present and valid. Unknown keys,
    wrong types and out-of-range values fall back to defaults; nothing here raises."""
    raw = raw if isinstance(raw, Mapping) else {}

    def pick(key: str, allowed: tuple, default: Any) -> Any:
        value = raw.get(key)
        return value if isinstance(value, str) and value in allowed else default

    display = pick("display_mode", _POLICY_DISPLAY_MODES, "low_only")
    persistent = display == "persistent"
    precision = raw.get("precision")
    warn = _policy_percent(raw.get("warn_used_percent"), 80.0)
    danger = _policy_percent(raw.get("danger_used_percent"), 95.0)
    if danger < warn:
        warn, danger = 80.0, 95.0
    label = raw.get("summary_label")
    label = label.strip()[:120] if isinstance(label, str) and label.strip() else None
    return {
        "fetch_mode": pick("fetch_mode", _POLICY_FETCH_MODES, "background"),
        "display_mode": display,
        "precision": precision if type(precision) is int and precision in (0, 1) else (1 if persistent else 0),
        "warn_used_percent": warn,
        "danger_used_percent": danger,
        "show_in_status": raw.get("show_in_status") is True,
        "show_unavailable": raw.get("show_unavailable") if type(raw.get("show_unavailable")) is bool else persistent,
        "summary_label": label,
    }


def declared_account_usage_policy(provider: Optional[str]) -> Optional[dict[str, Any]]:
    """The normalized policy *provider*'s profile declares, or None when it declares none (or the
    profile cannot be resolved / its hook raises: fail open to the built-in behavior)."""
    slug = str(provider or "").strip().lower()
    if not slug:
        return None
    try:
        from providers import get_provider_profile

        profile = get_provider_profile(slug)
        hook = getattr(profile, "account_usage_policy", None) if profile is not None else None
        raw = hook() if callable(hook) else None
        return normalize_account_usage_policy(raw) if isinstance(raw, Mapping) else None
    except Exception:  # health: allow BLE001 -- a plugin's policy hook must never break a usage surface
        logger.debug("account_usage_policy failed for %r", slug, exc_info=True)
        return None


def account_usage_policy(provider: Optional[str]) -> dict[str, Any]:
    """The normalized policy for *provider*: its declared one, else the defaults."""
    return declared_account_usage_policy(provider) or normalize_account_usage_policy(None)


def render_account_usage_lines(snapshot: Optional[AccountUsageSnapshot], *, markdown: bool = False) -> list[str]:
    if not snapshot:
        return []
    policy = declared_account_usage_policy(snapshot.provider)
    if policy and policy["display_mode"] == "persistent":
        return _render_persistent_usage_lines(snapshot, policy)
    if snapshot.usage_window:
        return _render_usage_window_lines(snapshot)
    title = styled(snapshot.title, "strong") if markdown else snapshot.title
    plan = f" ({snapshot.plan})" if snapshot.plan else ""
    lines = [f"📈 {title}", f"Provider: {snapshot.provider}{plan}"]
    for window in snapshot.windows:
        if window.used_percent is None:
            base = f"{window.label}: unavailable"
        else:
            used = float(window.used_percent)
            base = f"{window.label}: {max(0, round(100 - used))}% remaining ({max(0, round(used))}% used)"
        if window.reset_at:
            base += f" • resets {_format_reset(window.reset_at)}"
        elif window.detail:
            base += f" • {window.detail}"
        lines.append(base)
    lines.extend(snapshot.details)
    if snapshot.unavailable_reason:
        lines.append(f"Unavailable: {snapshot.unavailable_reason}")
    return lines


def _persistent_number(value: float, precision: int) -> str:
    return f"{value:.{precision}f}" if precision else str(round(value))


def _render_persistent_usage_lines(snapshot: AccountUsageSnapshot, policy: dict[str, Any]) -> list[str]:
    """One pooled allowance: summary, ASCII bar, reset, and each model's share of the usage so far
    (shares of the total, never per-model caps). Plain text on every surface."""
    from agent.i18n import t

    window = snapshot.windows[0] if snapshot.available and snapshot.windows else None
    used = window.used_percent if window else None
    if (window is None or not isinstance(used, (int, float)) or not math.isfinite(used)
            or (window.reset_at and window.reset_at <= _utc_now())):
        return [t("account_usage.persistent.unavailable")] if policy["show_unavailable"] else []
    used = min(100.0, max(0.0, float(used)))
    precision = policy["precision"]
    label = policy["summary_label"] or snapshot.title or snapshot.provider
    filled = round(used / 5)
    lines = [t("account_usage.persistent.summary", label=label, used=_persistent_number(used, precision),
               remaining=_persistent_number(100 - used, precision)),
             f"[{'#' * filled}{'-' * (20 - filled)}]"]
    if window.reset_at:
        lines.append(t("account_usage.persistent.reset", time=_format_reset(window.reset_at)))
    shares = valid_model_shares(snapshot) if used else []
    if shares:
        lines.append(t("account_usage.persistent.shares"))
        lines.extend(f"  {model}: {_persistent_number(share, precision)}%" for model, share in shares)
    return lines


def valid_model_shares(snapshot: Optional[AccountUsageSnapshot]) -> list[tuple[str, float]]:
    """*snapshot*'s model shares that are real percentages (0 < share <= 100), in order. The range
    check runs before ``math.isfinite`` so an out-of-range int (10**400) never overflows a float."""
    return [(str(model), float(share)) for model, share in getattr(snapshot, "model_shares", None) or ()
            if type(share) in (int, float) and 0 < share <= 100 and math.isfinite(share)]


_UsageKey = str | Callable[[], str] | None


def account_limit_lines(provider: Optional[str], *, base_url: Optional[str] = None, api_key: _UsageKey = None,
                        markdown: bool = False) -> list[str]:
    """``/usage``'s provider plan-limits block on every surface: the built-in fetcher, else the plugin
    profile's ``fetch_account_usage`` hook (Claude plan limits on DirectSDK). [] when there is none."""
    if not provider:
        return []
    return render_account_usage_lines(fetch_account_usage(provider, base_url=base_url, api_key=api_key),
                                      markdown=markdown)


def _render_usage_window_lines(snapshot: AccountUsageSnapshot) -> list[str]:
    """Usage-window plans: plain stacked bar lines for CLI ``/usage`` and the TUI panel. No emoji,
    no ANSI, no markdown — Ink ``<Text>`` would otherwise count escape bytes as width and smear the wrap."""
    if snapshot.plan:
        lines = [snapshot.plan]
    else:
        lines = [snapshot.title, f"Provider: {snapshot.provider}"]
    label_w = max((len(window.label) for window in snapshot.windows), default=0)
    for window in snapshot.windows:
        label = f"{window.label:<{label_w}}" if label_w else window.label
        if window.used_percent is None:
            base = f"{label}  unavailable"
        else:
            used = max(0.0, min(100.0, float(window.used_percent))) / 100.0
            try:
                from hermes_cli.model_picker_usage import format_percent_used, render_bar
                bar, pct = render_bar(used), format_percent_used(used)
            except Exception:
                logger.debug("Usage bar rendering failed", exc_info=True)
                bar, pct = "", f"{int(used * 100)}%"
            base = f"{label}  {bar}  {pct} used" if bar else f"{label}  {pct} used"
        if window.reset_at:
            base += f"  ·  {_reset_phrase(window.reset_at)}"
        elif window.detail:
            base += f"  ·  {window.detail}"
        lines.append(base)
    lines.extend(snapshot.details)
    if snapshot.unavailable_reason:
        lines.append(f"Unavailable: {snapshot.unavailable_reason}")
    return lines


def _is_num(v: Any) -> TypeGuard[float]:
    return isinstance(v, (int, float))


def _codex_backend_urls(base_url: str) -> tuple[str, str, str]:
    """Codex backend endpoints (usage, reset-credits list, consume). Mirrors the Codex CLI's PathStyle
    split: ``/backend-api`` bases use the ChatGPT ``/wham/`` paths; everything else ``/api/codex/``."""
    normalized = (base_url or "").strip().rstrip("/") or "https://chatgpt.com/backend-api/codex"
    normalized = normalized.removesuffix("/codex")
    prefix = normalized + ("/wham" if "/backend-api" in normalized else "/api/codex")
    return (prefix + "/usage", prefix + "/rate-limit-reset-credits", prefix + "/rate-limit-reset-credits/consume")


class NoCodexUsageCredential(RuntimeError):
    """No Codex credential anywhere: the usage fetcher's "nothing to report", not a failed fetch."""


class UsageCredentialUnavailable(RuntimeError):
    """Credentials are configured but none can be used now (quota cooldown, disabled): a failed fetch
    whose cause is this fixed text, never "no credential"."""

    def __init__(self) -> None:
        super().__init__("every configured credential is cooling down or disabled")


def _resolve_codex_usage_credentials(
    base_url: Optional[str], api_key: Optional[str], *, force_refresh: bool = False,
) -> tuple[str, str, Optional[str]]:
    """Codex quota credentials: explicit live-agent creds → native runtime resolver (itself pool-aware) → direct
    pool select. Native OAuth stores device-code logins in the pool, so the singleton store alone is not enough."""
    explicit_key = str(api_key or "").strip()
    if explicit_key and not force_refresh:
        return explicit_key, str(base_url or "").strip(), None
    if explicit_key:
        # Forced retry for a live agent's own credential: refresh THAT credential (singleton or the
        # pool entry that issued it), never re-resolve — that would render another pool account's usage.
        try:
            singleton_key = str((_read_codex_tokens().get("tokens") or {}).get("access_token", "") or "").strip()
        except AuthError:
            singleton_key = ""
        if singleton_key != explicit_key:
            from agent.credential_pool import load_pool
            entry = load_pool("openai-codex").try_refresh_matching(api_key_hint=explicit_key)
            if entry is None:
                raise RuntimeError("Could not refresh the Codex credential this session runs on")
            return entry.runtime_api_key, _codex_pool_route_base_url(entry.runtime_base_url or base_url), None
    # Only AuthError is caught so tier 3 can run: a broad except would mask a transient refresh/network failure
    # and hand back a DIFFERENT pool account's usage; such errors must propagate to the fail-open outer guard.
    # account_id is best-effort: a partial singleton store must not sink a usable credential.
    try:
        # Tier 2: the native runtime resolver. It ALREADY falls back to the credential pool when the
        # singleton is empty (see ``resolve_codex_runtime_credentials`` — issue #32992), so in a pool-only
        # setup this returns a usable ``source="credential_pool"`` token. A refresh/network error must
        # propagate — the outer ``fetch_account_usage`` guard fails open (shows nothing this turn) rather
        # than reporting the wrong account.
        creds = (
            resolve_codex_runtime_credentials(refresh_if_expiring=True, force_refresh=True)
            if force_refresh
            else resolve_codex_runtime_credentials(refresh_if_expiring=True)
        )
        account_id: Optional[str] = None
        try:
            tokens = _read_codex_tokens().get("tokens") or {}
            account_id = str(tokens.get("account_id", "") or "").strip() or None
        except AuthError:
            # Pool-only creds carry no singleton account_id; header is optional.
            logger.debug("codex ▸ /usage account_id read failed (best-effort)", exc_info=True)
        return creds["api_key"], str(creds.get("base_url", "") or "").strip(), account_id
    except AuthError:
        logger.debug("codex ▸ /usage runtime resolver returned no creds; trying pool", exc_info=True)
    # Tier 3: pool credentials have no account_id concept → header omitted.
    from agent.credential_pool import load_pool
    pool = load_pool("openai-codex")
    entry = pool.select()
    if entry is None:
        if pool.entries():
            raise UsageCredentialUnavailable()
        raise NoCodexUsageCredential("No available openai-codex credential in credential pool")
    # Pool rows keep the canonical URL; a gateway key must go to its route host, not chatgpt.com (#121486).
    return entry.runtime_api_key, _codex_pool_route_base_url(entry.runtime_base_url or base_url), None


def _codex_banked_resets(payload: dict) -> int:
    raw = (payload.get("rate_limit_reset_credits") or {}).get("available_count")
    return int(raw) if _is_num(raw) else 0


def _codex_headers(token: str, account_id: Optional[str]) -> dict[str, str]:
    """auth.json's ``account_id`` wins over the JWT claim; the JWT still supplies the residency header."""
    from agent.codex_headers import codex_account_headers
    return {"Authorization": f"Bearer {token}", "Accept": "application/json", "User-Agent": "codex-cli",
            **codex_account_headers(token), **({"ChatGPT-Account-ID": account_id} if account_id else {})}


def _get_json(url: str, headers: dict[str, str], *, timeout: float) -> dict:
    with httpx.Client(timeout=timeout) as client:
        response = client.get(url, headers=headers)
        response.raise_for_status()
    return response.json() or {}


def _usage_windows(
    source: dict, mapping: tuple[tuple[str, str], ...], used_key: str, reset_key: str, *, fraction: bool = False,
    label_fn: Optional[Callable[[dict, str], str]] = None,
    model_scoped: frozenset[str] | set[str] = frozenset(),
) -> list[AccountUsageWindow]:
    """Build windows from ``source[key][used_key]``; ``fraction`` scales values <= 1 to percent.

    ``label_fn`` can customize labels from each provider window. ``model_scoped`` keys
    describe limits scoped to a model family, not the whole account.
    """
    windows: list[AccountUsageWindow] = []
    for key, label in mapping:
        window = source.get(key) or {}
        used = window.get(used_key)
        if used is None:
            continue
        used = float(used)
        if fraction and used <= 1:
            used *= 100
        windows.append(AccountUsageWindow(
            label=label_fn(window, label) if label_fn else label,
            used_percent=used,
            reset_at=_parse_dt(window.get(reset_key)),
            scope="model" if key in model_scoped else "account",
        ))
    return windows


# Published Codex quota windows by ``limit_window_seconds``: 5h session and 7-day weekly.
_CODEX_WINDOW_LABELS_BY_SECONDS = {18000: "Session", 604800: "Weekly"}
_CODEX_WINDOW_POSITIONAL_LABELS = (("primary_window", "Session"), ("secondary_window", "Weekly"))


def _codex_window_labels(rate_limit: dict) -> tuple[tuple[str, str], ...]:
    """Label Codex windows by their published duration, not response position (#65387).

    The usage API keys windows ``primary_window``/``secondary_window`` by position; when only the
    weekly limit is returned it occupies ``primary_window`` and the positional mapping mislabeled it
    ``Session``. Windows whose ``limit_window_seconds`` is missing or unrecognized keep the legacy
    positional label so duration-less payloads render exactly as before.
    """
    labels = []
    for key, fallback in _CODEX_WINDOW_POSITIONAL_LABELS:
        window = rate_limit.get(key) or {}
        seconds = window.get("limit_window_seconds") if isinstance(window, dict) else None
        label = _CODEX_WINDOW_LABELS_BY_SECONDS.get(int(seconds), fallback) if _is_num(seconds) else fallback
        labels.append((key, label))
    return tuple(labels)


def _plural(count: int) -> str:
    return "s" if count != 1 else ""


def _codex_credits_line(credits: Any) -> Optional[str]:
    """The Codex CLI's credit row (``codex-rs/tui/src/status/rate_limits.rs::credit_status_row``).

    ``balance`` arrives as a STRING (backend model ``CreditStatusDetails.balance: Option<Option<String>>``)
    denominated in Codex credits, not dollars — a numeric-only gate dropped the line for every real
    account. ``unlimited`` renders even without ``has_credits``; a hidden balance is "available".
    """
    if not isinstance(credits, dict):
        return None
    if credits.get("unlimited"):
        return "Credits balance: unlimited"
    if not credits.get("has_credits"):
        return None
    raw = credits.get("balance")
    try:
        value = float(str(raw).strip()) if raw is not None and not isinstance(raw, bool) else None
    except ValueError:
        value = None
    if value is not None and math.isfinite(value) and value > 0:
        return f"Credits balance: {math.floor(value + 0.5)} credits"  # Rust ``f64::round`` (half away from zero)
    return "Credits balance: available"


def _fetch_codex_account_usage(
    base_url: Optional[str] = None, api_key: Optional[str] = None, attempt: Optional[_UsageAttempt] = None,
) -> Optional[AccountUsageSnapshot]:
    return _fetch_codex_account_usage_impl(base_url, api_key, read_only=False, attempt=attempt)


def _fetch_codex_account_usage_read_only(
    base_url: Optional[str] = None, api_key: Optional[str] = None, attempt: Optional[_UsageAttempt] = None,
) -> Optional[AccountUsageSnapshot]:
    """Picker-cache variant: a 401 is reported, never repaired. The live-agent path
    (``_fetch_codex_account_usage``) retries via a forced credential refresh because the
    session it serves owns that credential; a per-credential read of the pool must NOT
    rotate, refresh or mutate anything — it just marks that account unknown."""
    return _fetch_codex_account_usage_impl(base_url, api_key, read_only=True, attempt=attempt)


def _fetch_codex_account_usage_impl(
    base_url: Optional[str] = None, api_key: Optional[str] = None, *, read_only: bool = False,
    attempt: Optional[_UsageAttempt] = None,
) -> Optional[AccountUsageSnapshot]:
    try:
        token, resolved_base_url, account_id = _resolve_codex_usage_credentials(base_url, api_key)
    except NoCodexUsageCredential:
        return None  # not signed in: the same None as every fetcher with no credential, and not logged
    try:
        if attempt is not None:
            attempt.bind("openai-codex", token, resolved_base_url)
        payload = _get_json(
            _codex_backend_urls(resolved_base_url)[0], _codex_headers(token, account_id), timeout=15.0,
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 401:
            raise
        if read_only:
            # Never refresh/rotate on the picker's read-only path — surface the failure.
            raise
        token, resolved_base_url, account_id = _resolve_codex_usage_credentials(
            base_url, api_key, force_refresh=True,
        )
        if attempt is not None:
            attempt.bind("openai-codex", token, resolved_base_url)
        payload = _get_json(
            _codex_backend_urls(resolved_base_url)[0], _codex_headers(token, account_id), timeout=15.0,
        )
    rate_limit = payload.get("rate_limit") or {}
    windows = _usage_windows(rate_limit, _codex_window_labels(rate_limit), "used_percent", "reset_at")
    details: list[str] = []
    count = _codex_banked_resets(payload)
    if count > 0:
        details.append(f"You have {count} reset{_plural(count)} banked - use /usage reset to activate")
    credits_line = _codex_credits_line(payload.get("credits"))
    if credits_line:
        details.append(credits_line)
    return _snapshot("openai-codex", "usage_api", windows, details, plan=_title_case_slug(payload.get("plan_type")),
                     identity=_codex_snapshot_identity(token), raw=payload)


def _codex_snapshot_identity(token: str) -> Optional[str]:
    """Trusted per-account identity of a Codex credential: the decoded JWT principal
    (``chatgpt_account_id`` + ``sub``), never the token itself. Two credentials for one
    workspace member share it, so pool accounts are counted once, honestly."""
    from agent.credential_pool import _codex_principal_identity

    principal = _codex_principal_identity(token)
    return f"codex:{principal[0]}:{principal[1]}" if principal else None


@dataclass(frozen=True)
class CodexResetRedeemResult:
    """Outcome of a `/usage reset` attempt against the Codex backend."""

    status: str  # reset|nothing_to_reset|no_credit|already_redeemed|not_exhausted|no_credits_banked|unavailable
    message: str
    available_count: int = 0
    windows_reset: int = 0

    @property
    def redeemed(self) -> bool:
        return self.status == "reset"


# Client-side guard: a window only counts as exhausted when fully used; below this, redeeming a banked reset
# wastes most of its value → block, point at --force.
_CODEX_WINDOW_EXHAUSTED_PERCENT = 100.0


def _unavailable(message: str) -> CodexResetRedeemResult:
    return CodexResetRedeemResult(status="unavailable", message=message)


def _codex_reset_guard(payload: dict, available: int, force: bool) -> Optional[CodexResetRedeemResult]:
    """Refuse a redemption that would be wasted (no banked credits, or no window fully used and not ``force``)."""
    if available <= 0:
        return CodexResetRedeemResult(status="no_credits_banked", message="No banked reset credits on this account — nothing to redeem.")
    rate_limit = payload.get("rate_limit") or {}
    used_pcts = [float(u) for u in ((rate_limit.get(k) or {}).get("used_percent") for k in ("primary_window", "secondary_window"))
                 if _is_num(u)]
    worst_used: Optional[float] = max(0.0, *used_pcts) if used_pcts else None
    if force or (worst_used is not None and worst_used >= _CODEX_WINDOW_EXHAUSTED_PERCENT):
        return None
    usage_note = (f"your busiest window is only {worst_used:.0f}% used" if worst_used is not None
                  else "your current usage could not be confirmed as exhausted")
    return CodexResetRedeemResult(
        status="not_exhausted", available_count=available,
        message=(f"⚠️ Not redeeming: {usage_note}. A banked reset restores your FULL 5h + weekly limits, so spending it "
                 f"now would waste most of it. You have {available} reset{_plural(available)} banked. "
                 f"Use `/usage reset --force` to redeem anyway."),
    )


def _codex_reset_outcome(body: dict, available: int, access_token: str) -> CodexResetRedeemResult:
    """Map the consume response ``code`` to a result and unfreeze only the redeemed pool credential."""
    code = str(body.get("code", "") or "").strip().lower()
    remaining = max(0, available - 1)
    outcomes: dict[str, tuple[str, int]] = {
        "reset": (f"✅ Reset redeemed — your usage limits have been reset. {remaining} banked reset{_plural(remaining)} remaining.",
                  remaining),
        "nothing_to_reset": ("Backend reports nothing to reset — your limits aren't exhausted. The credit was NOT spent.", available),
        "no_credit": ("Backend reports no available reset credit on this account.", 0),
        "already_redeemed": ("This redemption was already processed — no additional credit was spent.", remaining),
    }
    if code not in outcomes:
        return _unavailable(f"Unexpected response from the Codex backend: {body!r}")
    windows_reset = 0
    if code == "reset":
        # Quota is restored upstream — lift persisted pool cooldowns so the credential isn't frozen behind a
        # stale ``last_error_reset_at``.
        try:
            from hermes_cli.auth import clear_codex_pool_quota_cooldowns
            clear_codex_pool_quota_cooldowns(access_token)
        except Exception:
            logger.debug("Failed to clear Codex pool cooldowns after reset redemption", exc_info=True)
        raw = body.get("windows_reset")
        windows_reset = int(raw) if _is_num(raw) else 0
    message, count = outcomes[code]
    return CodexResetRedeemResult(status=code, message=message, available_count=count, windows_reset=windows_reset)


def redeem_codex_reset_credit(
    *, base_url: Optional[str] = None, api_key: Optional[str] = None, force: bool = False,
) -> CodexResetRedeemResult:
    """Redeem one banked Codex rate-limit reset credit (`/usage reset`), mirroring the Codex CLI picker: GET usage →
    guard (a reset restores the WHOLE 5h + weekly allowance, and the backend's own ``nothing_to_reset`` guard is
    less clear) → POST consume with a fresh UUID ``redeem_request_id`` and no ``credit_id`` (the backend picks the
    next credit). Never raises: every failure returns a result."""
    import uuid
    try:
        token, resolved_base_url, account_id = _resolve_codex_usage_credentials(base_url, api_key)
    except Exception:
        return _unavailable("No Codex credentials available. Run `hermes auth` to sign in with your ChatGPT account.")
    redeem_request_id = str(uuid.uuid4())
    try:
        for attempt in range(2):
            usage_url, _credits_url, consume_url = _codex_backend_urls(resolved_base_url)
            headers = _codex_headers(token, account_id)
            try:
                with httpx.Client(timeout=15.0) as client:
                    usage_resp = client.get(usage_url, headers=headers)
                    usage_resp.raise_for_status()
                    payload = usage_resp.json() or {}
                    available = _codex_banked_resets(payload)
                    refused = _codex_reset_guard(payload, available, force)
                    if refused is not None:
                        return refused
                    consume_resp = client.post(
                        consume_url, headers={**headers, "Content-Type": "application/json"},
                        json={"redeem_request_id": redeem_request_id},
                    )
                    consume_resp.raise_for_status()
                    body = consume_resp.json() or {}
                break
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 401 or attempt > 0:
                    raise
                try:
                    token, resolved_base_url, account_id = _resolve_codex_usage_credentials(
                        base_url, api_key, force_refresh=True,
                    )
                except Exception:
                    # Refresh token dead too: the 401 hint (re-login) is the actionable message.
                    raise exc from None
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code in (401, 403):
            return _unavailable(f"Codex backend rejected the request (HTTP {code}). Reset credits require ChatGPT-account "
                                "(OAuth) auth — run `hermes auth` and sign in with your ChatGPT account.")
        return _unavailable(f"Codex backend error (HTTP {code}) — try again shortly.")
    except Exception as exc:
        return _unavailable(f"Could not reach the Codex backend: {exc}")
    return _codex_reset_outcome(body, available, token)


def _get_anthropic_usage_payload(token: str) -> dict:
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json", "Content-Type": "application/json",
               "anthropic-beta": "oauth-2025-04-20", "User-Agent": "claude-code/2.1.0"}
    return _get_json("https://api.anthropic.com/api/oauth/usage", headers, timeout=15.0)


def _load_anthropic_pool():
    from agent.credential_pool import load_pool
    return load_pool("anthropic")


def _refresh_anthropic_usage_token(stale_token: str) -> Optional[str]:
    """A replacement for the rejected *stale_token*, or None. Never raises.

    Only a pool OAuth entry with refresh material is force-refreshed: the pool benches an entry it
    cannot refresh, and a usage read must not disable a credential (an env token, a manual login).
    When no entry holds *stale_token* any more, another process already renewed it: re-read the
    read-only resolver and take the saved replacement instead of reporting the 401."""
    from agent.credential_pool import AUTH_TYPE_OAUTH

    try:
        pool = _load_anthropic_pool()
        issuer = next((e for e in pool.entries() if e.runtime_api_key == stale_token), None)
        if issuer is None:
            current = (resolve_anthropic_token() or "").strip()
            return current if current != stale_token and _is_oauth_token(current) else None
        if issuer.auth_type != AUTH_TYPE_OAUTH or not issuer.refresh_token:
            return None
        entry = pool.try_refresh_matching(api_key_hint=stale_token, credential_id=issuer.id)
    except Exception:
        logger.debug("Anthropic usage: pool refresh after 401 failed", exc_info=True)
        return None
    token = str(getattr(entry, "runtime_api_key", "") or getattr(entry, "access_token", "") or "").strip() if entry else ""
    return token if token and token != stale_token else None


@dataclass
class _UsageAttempt:
    """Per-fetch, non-secret identity, including when a retry raises instead of returning a snapshot."""

    identity: Optional[str] = None
    base_url: Optional[str] = field(default=None, repr=False)

    automatic: bool = False

    def bind(self, provider: str, token: str, base_url: str) -> None:
        from agent.account_usage_cache import _token_identity

        from agent.allowance.route import destination_bound

        # Check the actual, final destination again after resolution (including on retry).
        if self.automatic and not destination_bound(provider, base_url, token):
            raise ValueError("Unconfirmed usage destination")
        self.identity = _token_identity(provider, token)
        self.base_url = base_url

    def anthropic_payload(self, token: str) -> dict:
        from agent.account_usage_cache import _token_identity

        self.identity = _token_identity("anthropic", token)
        return _get_anthropic_usage_payload(token)


def _fetch_anthropic_account_usage(
    base_url: Optional[str] = None, api_key: Optional[str] = None, attempt: Optional[_UsageAttempt] = None,
) -> Optional[AccountUsageSnapshot]:
    # An explicit api_key (live agent / per-credential pool read) must not be shadowed by
    # the ambient OAuth singleton: fetch_account_usage(base_url, api_key) promises to
    # report the credential that owns the request, not whichever account OAuth last
    # activated in this process. Fall back only when no explicit credential was supplied.
    explicit = str(api_key or "").strip()
    token = explicit or (resolve_anthropic_token() or "").strip()
    if not token:
        return None
    if not _is_oauth_token(token):
        return _snapshot("anthropic", "oauth_usage_api", [], [],
                         unavailable_reason="Anthropic account limits are only available for OAuth-backed Claude accounts.")
    attempt = attempt or _UsageAttempt()
    try:
        payload = attempt.anthropic_payload(token)
    except httpx.HTTPStatusError as exc:
        # The resolver is deliberately read-only, so a pool row whose access token expired while no
        # inference ran (e.g. dashboards polling `hermes usage`) answers 401 here forever. Refresh
        # exactly that row through the pool (locked, single-use-safe, persisted) and retry once.
        # An explicit credential belongs to its caller's refresh path and is never rotated here.
        # A 429 propagates: ``fetch_account_usage`` reports it as a rate limit for every fetcher.
        if exc.response.status_code != 401 or explicit:
            raise
        refreshed = _refresh_anthropic_usage_token(token)
        if not refreshed:
            raise
        token = refreshed
        payload = attempt.anthropic_payload(token)
    windows = _usage_windows(
        payload, (("five_hour", "Current session"), ("seven_day", "Current week"), ("seven_day_opus", "Opus week"),
                  ("seven_day_sonnet", "Sonnet week")), "utilization", "resets_at", fraction=True,
        model_scoped={"seven_day_opus", "seven_day_sonnet"},
    )
    details: list[str] = []
    extra = payload.get("extra_usage") or {}
    used_credits, monthly_limit = extra.get("used_credits"), extra.get("monthly_limit")
    if extra.get("is_enabled") and _is_num(used_credits) and _is_num(monthly_limit):
        details.append(f"Extra usage: {used_credits:.2f} / {monthly_limit:.2f} {extra.get('currency') or 'USD'}")
    return _snapshot("anthropic", "oauth_usage_api", windows, details, identity=attempt.identity)


def _fetch_openrouter_account_usage(base_url: Optional[str], api_key: Optional[str],
                                    attempt: Optional[_UsageAttempt] = None) -> Optional[AccountUsageSnapshot]:
    # A bound session must not select or even load an ambient pool.
    runtime = ({"api_key": api_key, "base_url": base_url} if api_key and base_url else
               resolve_runtime_provider(requested="openrouter", explicit_base_url=base_url, explicit_api_key=api_key))
    resolved = runtime.get("api_key")
    token = resolved.strip() if isinstance(resolved, str) else ""
    if not token:
        return None
    normalized = str(runtime.get("base_url", "") or "").rstrip("/")
    if attempt is not None:
        attempt.bind("openrouter", token, normalized)
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    with httpx.Client(timeout=10.0) as client:
        def _data(path: str) -> dict:
            resp = client.get(f"{normalized}/{path}", headers=headers)
            resp.raise_for_status()
            return (resp.json() or {}).get("data") or {}
        credits = _data("credits")
        try:
            key_data = _data("key")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429:
                raise
            key_data = {}
        except (httpx.RequestError, ValueError, AttributeError):
            key_data = {}
    balance = float(credits.get("total_credits") or 0.0) - float(credits.get("total_usage") or 0.0)
    details = [f"Credits balance: ${max(0.0, balance):.2f}"]
    windows: list[AccountUsageWindow] = []
    limit, limit_remaining, usage = key_data.get("limit"), key_data.get("limit_remaining"), key_data.get("usage")
    limit_reset = str(key_data.get("limit_reset") or "").strip()
    if _is_num(limit) and float(limit) > 0 and _is_num(limit_remaining) and 0 <= float(limit_remaining) <= float(limit):
        limit_value, remaining_value = float(limit), float(limit_remaining)
        detail_parts = [f"${remaining_value:.2f} of ${limit_value:.2f} remaining", *([f"resets {limit_reset}"] if limit_reset else [])]
        windows.append(AccountUsageWindow(label="API key quota", used_percent=((limit_value - remaining_value) / limit_value) * 100,
                                          detail=" • ".join(detail_parts)))
    if _is_num(usage):
        usage_parts = [f"API key usage: ${float(usage):.2f} total"]
        for key, label in (("usage_daily", "today"), ("usage_weekly", "this week"), ("usage_monthly", "this month")):
            value = key_data.get(key)
            if _is_num(value) and float(value) > 0:
                usage_parts.append(f"${float(value):.2f} {label}")
        details.append(" • ".join(usage_parts))
    from agent.account_usage_cache import _token_identity

    return _snapshot("openrouter", "credits_api", windows, details, identity=_token_identity("openrouter", token))


def _money_symbol(currency: str) -> str:
    normalized = currency.strip().upper()
    if normalized == "CNY":
        return "¥"
    if normalized == "USD":
        return "$"
    return f"{normalized} " if normalized else ""


def _decimal_or_none(value: Any) -> Optional[Decimal]:
    try:
        parsed = Decimal(str(value).strip())
    except (InvalidOperation, ValueError, TypeError):
        return None
    return parsed if parsed.is_finite() else None


def _format_money(value: Decimal, currency: str) -> str:
    return f"{_money_symbol(currency)}{value:.2f}"


def _is_deepseek_base_url(base_url: Optional[str]) -> bool:
    try:
        host = urlparse(str(base_url or "")).hostname or ""
    except Exception:
        return False
    host = host.lower().strip(".")
    return host == "deepseek.com" or host.endswith(".deepseek.com")


def _resolve_deepseek_balance_url(base_url: Optional[str]) -> str:
    parsed = urlparse(str(base_url or "").strip() or "https://api.deepseek.com")
    scheme = parsed.scheme or "https"
    netloc = parsed.netloc or parsed.path or "api.deepseek.com"
    return f"{scheme}://{netloc.rstrip('/')}/user/balance"


def _fetch_deepseek_account_usage(
    base_url: Optional[str], api_key: Optional[str], attempt: Optional[_UsageAttempt] = None,
) -> Optional[AccountUsageSnapshot]:
    if api_key:
        runtime = {
            "base_url": (base_url or "https://api.deepseek.com").strip(),
            "api_key": str(api_key).strip(),
        }
    else:
        runtime = resolve_runtime_provider(
            requested="deepseek",
            explicit_base_url=base_url,
            explicit_api_key=api_key,
        )
    token = str(runtime.get("api_key", "") or "").strip()
    if not token:
        return None
    resolved_base_url = str(runtime.get("base_url", "") or base_url or "https://api.deepseek.com")
    if attempt is not None:
        attempt.bind("deepseek", token, resolved_base_url)
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    with httpx.Client(timeout=10.0) as client:
        response = client.get(_resolve_deepseek_balance_url(resolved_base_url), headers=headers)
        response.raise_for_status()
    payload = response.json() or {}
    details: list[str] = []
    for info in payload.get("balance_infos") or []:
        if not isinstance(info, dict):
            continue
        currency = str(info.get("currency") or "").strip().upper()
        total = _decimal_or_none(info.get("total_balance"))
        if total is None:
            continue
        parts = [f"Balance: {_format_money(total, currency)}"]
        if currency:
            parts[0] += f" {currency}"
        subparts: list[str] = []
        granted = _decimal_or_none(info.get("granted_balance"))
        topped_up = _decimal_or_none(info.get("topped_up_balance"))
        if granted is not None and granted > 0:
            subparts.append(f"granted {_format_money(granted, currency)}")
        if topped_up is not None and topped_up > 0:
            subparts.append(f"topped up {_format_money(topped_up, currency)}")
        if subparts:
            parts.append(f"({', '.join(subparts)})")
        details.append(" ".join(parts))
    unavailable_reason = None
    if payload.get("is_available") is False and not details:
        unavailable_reason = "DeepSeek API balance is insufficient."
    return AccountUsageSnapshot(
        provider="deepseek",
        source="balance_api",
        identity=attempt.identity if attempt is not None else None,
        fetched_at=_utc_now(),
        title="Account balance",
        details=tuple(details),
        unavailable_reason=unavailable_reason,
    )


_UsageFetcher = Callable[[Optional[str], Optional[str], _UsageAttempt], Optional[AccountUsageSnapshot]]
_USAGE_FETCHERS: dict[str, _UsageFetcher] = {
    "openai-codex": _fetch_codex_account_usage, "anthropic": _fetch_anthropic_account_usage,
    "openrouter": _fetch_openrouter_account_usage, "deepseek": _fetch_deepseek_account_usage,
}

# Picker per-credential variants: same parsers/fetch shape, but a failure is never repaired by
# rotating/refreshing a credential (see ``fetch_account_usage(read_only=True)``).
_READ_ONLY_USAGE_FETCHERS: dict[str, _UsageFetcher] = {
    "openai-codex": _fetch_codex_account_usage_read_only,
}


# Wall-clock bound on a plugin profile's ``fetch_account_usage`` hook. The built-in fetchers above carry
# their own httpx timeouts; a plugin hook is arbitrary code, and the gateway/TUI ``/usage`` paths await
# this function with no deadline of their own (only the CLI wraps it in a 10 s future), so the bound
# lives here where every surface shares it.
PLUGIN_USAGE_HOOK_DEADLINE_S = 10.0


def _call_plugin_usage_hook(profile, base_url: Optional[str], api_key: _UsageKey) -> Optional[AccountUsageSnapshot]:
    """Run the profile hook under the shared deadline. Exceptions, and a hook past the deadline
    (``TimeoutError``), re-raise in the caller so ``fetch_account_usage`` fails open, names the
    cause, and prints no worker-thread traceback on ``/usage``."""
    from agent.deadline import run_bounded_sync
    from hermes_sdk.models import AccountUsage
    from providers.base import ProviderProfile
    from providers.model import usage_snapshot

    if api_key is not None and not isinstance(api_key, str):
        if not callable(api_key) or getattr(type(profile), "supports_callable_usage_key", False) is not True:
            return None
    if type(profile).fetch_account_usage is ProviderProfile.fetch_account_usage:
        return None  # base no-op: no thread to spawn
    bounded = run_bounded_sync(
        lambda: profile.fetch_account_usage(base_url=base_url, api_key=api_key),
        PLUGIN_USAGE_HOOK_DEADLINE_S, label="plugin-account-usage")
    if bounded.timed_out:
        raise TimeoutError(f"provider usage hook exceeded {PLUGIN_USAGE_HOOK_DEADLINE_S:g}s")
    usage = bounded.value
    return usage_snapshot(profile.name, usage) if isinstance(usage, AccountUsage) else usage


def describe_fetch_error(exc: BaseException) -> str:
    """Short, non-secret cause of a failed usage fetch.

    Only structured fields Hermes controls are spelled out: an HTTP status (with the standard
    reason phrase) and the fixed text of ``UsageCredentialUnavailable``. Every other exception —
    a transport error (``ConnectError``, ``ReadTimeout``), a plugin hook's, an ``OSError`` —
    contributes only its class name: its message is free text a transport or plugin chose, and an
    opaque credential in it is something no redaction pattern can recognize."""
    name = type(exc).__name__
    if isinstance(exc, httpx.HTTPStatusError):
        # The standard phrase, not the server's status line: a remote party controls that text.
        code = exc.response.status_code
        return f"{name}: HTTP {code} {httpx.codes.get_reason_phrase(code)}".rstrip()
    if isinstance(exc, UsageCredentialUnavailable):
        return str(exc)
    return name


def fetch_account_usage(
    provider: Optional[str], *, base_url: Optional[str] = None, api_key: _UsageKey = None,
    read_only: bool = False, identity_id: Optional[str] = None,
    on_error: Optional[Callable[[BaseException], None]] = None,
    _attempt: Optional[_UsageAttempt] = None,
) -> Optional[AccountUsageSnapshot]:
    """Snapshot for *provider*, or None: no credential, no usage endpoint, or an exception from
    the fetch (fail-open — ``/usage`` shows nothing rather than breaking a turn). ``on_error``
    receives that exception so a CLI surface can name the cause; it never changes the return."""
    from agent.account_usage_cache import remember_account_usage

    slug = str(provider or "").strip().lower()
    # The picker's per-credential path resolves variants that never rotate/refresh a credential
    # on failure (Codex 401), so a read cannot repair or bench a pool entry it does not own.
    fetcher = _READ_ONLY_USAGE_FETCHERS.get(slug) if read_only else None
    if fetcher is None:
        fetcher = _USAGE_FETCHERS.get(slug)
    # DeepSeek-compatible custom providers expose the same balance endpoint. Keep normal
    # provider/plugin dispatch untouched when the custom base URL is not a DeepSeek host.
    if fetcher is None and _is_deepseek_base_url(base_url):
        fetcher = _fetch_deepseek_account_usage
    import time as _time

    from agent.account_usage_cache import _login_id, _token_identity

    started = _time.monotonic()
    # The login this fetch reads under, captured before it starts: the single-account slot keeps
    # the reading for that login only.
    login_id = None
    # A command-backed key belongs to the plugin. Never mint, stringify or
    # substitute an ambient login, including for cache and throttle attribution.
    opaque = api_key is not None and not isinstance(api_key, str)
    if identity_id is None and not opaque:
        login_id = _token_identity(slug, api_key.strip()) if api_key else _login_id(slug)
    attempt = _attempt or _UsageAttempt()
    try:
        if fetcher:
            if opaque:
                return None
            snapshot = fetcher(base_url, api_key, attempt)
        else:
            from providers import get_provider_profile

            profile = get_provider_profile(slug)
            snapshot = _call_plugin_usage_hook(profile, base_url, api_key) if profile else None
    except Exception as exc:  # health: allow BLE001 -- fail-open /usage boundary; no exc_info: a plugin traceback can carry an opaque credential
        limited = _as_rate_limited(exc)
        if limited is not None:
            # Rate-limited, not credential-less: record the deadline so the background
            # refresh does not re-poll before it (each 429 would restart the penalty),
            # and report it honestly instead of "no credential is configured". The last
            # good snapshot stays cached — a windowless snapshot is never stored.
            from agent.account_usage_cache import note_rate_limited

            if not opaque:
                note_rate_limited(slug, limited.retry_after_s, identity_id=identity_id or attempt.identity or login_id,
                                  started_monotonic=started, base_url=attempt.base_url or base_url)
            return _snapshot(slug, slug, [], [],
                             unavailable_reason=f"Rate limited; retry after {_format_reset(limited.reset_at)}")
        # No handler means logging setup failed: lastResort would add a second stderr line to the
        # CLI's one-line contract, while the caller still gets the cause through ``on_error``.
        # A pool in cooldown is an expected state, not a failure: every background refresh would
        # otherwise write a WARNING to agent.log/errors.log for the whole cooldown.
        if logger.hasHandlers():
            logger.log(logging.DEBUG if isinstance(exc, UsageCredentialUnavailable) else logging.WARNING,
                       "Account usage fetch failed for provider %r: %s",
                       slug or "<configured>", describe_fetch_error(exc))
        if on_error is not None:
            on_error(exc)
        policy = declared_account_usage_policy(slug)
        if policy and policy["display_mode"] == "persistent" and policy["show_unavailable"]:
            return _snapshot(slug, slug, [], [], unavailable_reason=UNAVAILABLE_USAGE_TEXT)
        return None
    # CLI, per-turn and pooled reads all update the same slot for the resolved login.
    if not opaque:
        remember_account_usage(provider, snapshot, identity_id=identity_id, base_url=attempt.base_url or base_url,
                               started_monotonic=started, login_id=attempt.identity or login_id)
    return snapshot


# Published plugin API (hermes_cli/data/plugin_api.json lists this whole module): names that moved to the Nous
# sibling stay importable here; catalog plugins import build_credits_view and build_nous_credits_snapshot.
# Bottom of the file because the sibling late-imports this facade.
from agent.usage_gauges import BP_FULL
from agent.account_usage_nous import (
    CreditsView,
    apply_header_gauge,
    build_credits_view,
    build_nous_credits_snapshot,
    nous_credits_lines,
    nous_credits_usage_fields,
    nous_credits_view,
)
