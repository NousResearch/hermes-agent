"""Spend gate for auxiliary LLM calls: a durable ledger enforced before every attempt.

Every auxiliary slot (``kanban_decomposer``, ``triage_specifier``, ``approval``,
``goal_judge``, ``compression``, ...) funnels through ``agent.auxiliary_client``,
so the gate sits there — once per physical provider request. Same-provider
retries, parameter-strip retries and every ``fallback_chain`` / main-chain /
discovery candidate are separate attempts and therefore separate reservations: an
exhausted budget stops the whole chain instead of migrating to a more expensive
route. (Incident: one aux slot made ~4 270 paid calls in ~110 h with no in-process
ceiling; the only limit was the provider's billing alert.)

Design:

* Ledger: SQLite (WAL) at ``$HERMES_HOME/aux_ledger.db``. One row per attempt: timestamp, UTC hour, UTC day,
  slot, subject, model, provider, ``reserved``/``committed`` state, reserved and
  effective USD, and the committed prompt/output token counts. The four buckets
  the gate enforces are just indexed sums over those rows:
  ``(slot, hour)``, ``(slot, day)``, ``(global, day)`` and ``(subject)`` calls.
* ``reserve()`` runs BEFORE the provider request inside a ``BEGIN IMMEDIATE``
  transaction: it sums the buckets, refuses with :class:`BudgetExceeded` when any
  configured limit would be crossed, otherwise inserts a ``reserved`` row whose
  USD estimate is ``prompt_tokens * input_price + max_tokens * output_price``
  (prices from ``agent.usage_pricing.get_pricing_entry``; prompt tokens are a
  character-count approximation, 3 chars per token, rounded up).
* ``commit()`` runs after the response: it replaces the reservation with the
  actual cost from the response's ``usage``. A response without usage (or with a
  model that has no known price) leaves the reservation in place — the ledger
  never under-counts an attempt the provider may have billed.

Config (read fresh on every call, like every other ``auxiliary.*`` knob):
``auxiliary.budget.{enabled, global_per_day_usd, per_hour_usd, per_day_usd,
per_subject_calls}`` are the defaults for every slot; a slot can override them
with ``auxiliary.<task>.budget.{per_hour_usd, per_day_usd, per_subject_calls}``.
A limit of ``0`` (or ``null``) disables that bucket. Defaults live in
``hermes_cli/config_defaults.py``; this module's ``_DEFAULTS`` is only the
fallback when a minimal config omits the block entirely.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

# Mirrors DEFAULT_CONFIG["auxiliary"]["budget"] (kept here so a minimal config
# without the block still gets the same sane defaults, not "unlimited").
_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "global_per_day_usd": 25.0,
    "per_hour_usd": 2.0,
    "per_day_usd": 10.0,
    "per_subject_calls": 50,
}
# Output tokens assumed when the caller sent no ``max_tokens`` at all.
_DEFAULT_OUTPUT_TOKENS = 1024
# Characters per token for the prompt-size estimate (conservative: English code
# averages ~3.6-4.0, Cyrillic ~2.2-2.6; 3 rounds the reservation up).
_CHARS_PER_TOKEN = 3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS aux_spend (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    hour TEXT NOT NULL,
    day TEXT NOT NULL,
    slot TEXT NOT NULL,
    subject TEXT,
    model TEXT NOT NULL DEFAULT '',
    provider TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT 'reserved',
    reserved_usd REAL NOT NULL,
    usd REAL NOT NULL,
    prompt_tokens INTEGER,
    output_tokens INTEGER
);
CREATE INDEX IF NOT EXISTS idx_aux_spend_day ON aux_spend (day);
CREATE INDEX IF NOT EXISTS idx_aux_spend_slot_day ON aux_spend (slot, day);
CREATE INDEX IF NOT EXISTS idx_aux_spend_slot_hour ON aux_spend (slot, hour);
CREATE INDEX IF NOT EXISTS idx_aux_spend_subject ON aux_spend (subject);
"""


class BudgetExceeded(RuntimeError):
    """The auxiliary spend gate refused a call: a configured budget bucket is exhausted.

    Deliberately non-retryable and never followed by another route: the budget is
    shared by every attempt of the call (same-provider retry, fallback chain,
    main-chain fallback), so continuing would only spend more of the same budget.
    """

    def __init__(self, message: str, *, slot: str, subject: Optional[str], bucket: str,
                 limit: float, current: float) -> None:
        super().__init__(message)
        self.slot = slot
        self.subject = subject
        self.bucket = bucket
        self.limit = limit
        self.current = current


@dataclass(frozen=True)
class Reservation:
    """One admitted attempt (an ``aux_spend`` row) handed to :func:`commit`."""

    row_id: int
    db_path: str
    slot: str
    subject: Optional[str]
    model: str
    provider: str
    base_url: str
    reserved_usd: float


_LOCK = threading.RLock()
_READY: set[str] = set()


def ledger_path() -> Path:
    """Durable ledger location: ``$HERMES_HOME/aux_ledger.db`` (profile-safe)."""
    return Path(get_hermes_home()) / "aux_ledger.db"


def reset_ledger_cache() -> None:
    """Forget which files were schema-initialised in this process (tests / ledger deletion)."""
    with _LOCK:
        _READY.clear()


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
    conn.execute("PRAGMA busy_timeout=30000")
    key = str(path)
    if key not in _READY:
        with _LOCK:
            if key not in _READY:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(_SCHEMA)
                _READY.add(key)
    return conn


def _aux_config() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
    except Exception:
        logger.debug("Auxiliary spend gate: config unavailable; using built-in defaults", exc_info=True)
        return {}
    aux = cfg.get("auxiliary", {}) if isinstance(cfg, dict) else {}
    return aux if isinstance(aux, dict) else {}


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _as_number(value: Any, default: float) -> float:
    if value is None or isinstance(value, bool):
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _limits(slot: str, aux_cfg: dict[str, Any]) -> dict[str, float]:
    raw_base = aux_cfg.get("budget")
    base: dict[str, Any] = raw_base if isinstance(raw_base, dict) else {}
    raw_task = aux_cfg.get(slot)
    task_block: dict[str, Any] = raw_task if isinstance(raw_task, dict) else {}
    raw_slot_budget = task_block.get("budget")
    slot_budget: dict[str, Any] = raw_slot_budget if isinstance(raw_slot_budget, dict) else {}

    def pick(key: str) -> float:
        chosen = base.get(key) if key == "global_per_day_usd" else slot_budget.get(key, base.get(key))
        return _as_number(chosen if chosen is not None else _DEFAULTS[key], _DEFAULTS[key])

    return {
        "enabled": _as_bool(base.get("enabled", _DEFAULTS["enabled"]), bool(_DEFAULTS["enabled"])),
        "global_per_day_usd": pick("global_per_day_usd"),
        "per_hour_usd": pick("per_hour_usd"),
        "per_day_usd": pick("per_day_usd"),
        "per_subject_calls": pick("per_subject_calls"),
    }


def _content_chars(content: Any) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, (list, tuple)):
        total = 0
        for part in content:
            if isinstance(part, str):
                total += len(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    total += len(text)
                elif isinstance(part.get("content"), str):
                    total += len(part["content"])
                elif part.get("type") in {"image_url", "image", "input_image"}:
                    total += 1024  # a small image is ~256 tokens; 1024 chars ≈ 341 est. tokens
            else:
                total += len(str(part))
        return total
    return len(str(content or ""))


def _estimate_prompt_tokens(messages: Any) -> int:
    chars = 0
    for message in messages or ():
        if isinstance(message, dict):
            chars += _content_chars(message.get("content"))
        else:
            chars += _content_chars(getattr(message, "content", None))
    return max(1, chars // _CHARS_PER_TOKEN + 1)


def estimate_call_usd(*, model: str, provider: str = "", base_url: str = "",
                      messages: Any = (), max_tokens: Optional[int] = None) -> float:
    """Upper-bound USD for one attempt: prompt tokens x input price + max_tokens x output price.

    Zero when the route has no known price (free / subscription-included / unknown model):
    the call is still counted in the ``calls`` buckets.
    """
    if not model:
        return 0.0
    try:
        from agent.usage_pricing import get_pricing_entry
        entry = get_pricing_entry(model, provider=provider or None, base_url=base_url or None)
    except Exception:
        logger.debug("Auxiliary spend gate: price lookup failed for %s", model, exc_info=True)
        return 0.0
    if entry is None:
        return 0.0
    input_rate = float(entry.input_cost_per_million or 0)
    output_rate = float(entry.output_cost_per_million or 0)
    prompt_tokens = _estimate_prompt_tokens(messages)
    try:
        output_cap = int(max_tokens) if max_tokens else _DEFAULT_OUTPUT_TOKENS
    except (TypeError, ValueError):
        output_cap = _DEFAULT_OUTPUT_TOKENS
    return prompt_tokens * input_rate / 1_000_000 + max(output_cap, 0) * output_rate / 1_000_000


def _deny(label: str, *, slot: str, subject: Optional[str], bucket: str, limit: float,
          current: float, estimate: float, window: str) -> BudgetExceeded:
    message = (
        f"Auxiliary spend gate: {slot} denied — {label} budget exhausted "
        f"({window}: ${current:.4f} used + ${estimate:.4f} reserved > ${limit:.4f} limit"
        + (f"; subject={subject}" if subject else "") + ")"
    )
    logger.warning("%s", message)
    return BudgetExceeded(message, slot=slot, subject=subject, bucket=bucket, limit=limit, current=current)


def _admit(conn: sqlite3.Connection, *, slot: str, subject: Optional[str], hour: str, day: str,
           estimate: float, limits: dict[str, float]) -> Optional[BudgetExceeded]:
    """Run every bucket check inside the caller's write transaction; None when admitted."""
    def total(where: str, params: tuple) -> float:
        row = conn.execute(
            f"SELECT COALESCE(SUM(usd), 0) FROM aux_spend WHERE {where}", params).fetchone()
        return float(row[0] or 0.0)

    epsilon = 1e-9
    if limits["per_hour_usd"] > 0:
        current = total("slot = ? AND hour = ?", (slot, hour))
        if current + estimate > limits["per_hour_usd"] + epsilon:
            return _deny("per-hour", slot=slot, subject=subject, bucket="slot_hour",
                         limit=limits["per_hour_usd"], current=current, estimate=estimate, window=hour)
    if limits["per_day_usd"] > 0:
        current = total("slot = ? AND day = ?", (slot, day))
        if current + estimate > limits["per_day_usd"] + epsilon:
            return _deny("per-day", slot=slot, subject=subject, bucket="slot_day",
                         limit=limits["per_day_usd"], current=current, estimate=estimate, window=day)
    if limits["global_per_day_usd"] > 0:
        current = total("day = ?", (day,))
        if current + estimate > limits["global_per_day_usd"] + epsilon:
            return _deny("global per-day", slot=slot, subject=subject, bucket="global_day",
                         limit=limits["global_per_day_usd"], current=current, estimate=estimate, window=day)
    if subject and limits["per_subject_calls"] > 0:
        row = conn.execute("SELECT COUNT(*) FROM aux_spend WHERE subject = ?", (subject,)).fetchone()
        current_calls = float(row[0] or 0)
        if current_calls + 1 > limits["per_subject_calls"] + epsilon:
            return _deny("per-subject calls", slot=slot, subject=subject, bucket="subject_calls",
                         limit=limits["per_subject_calls"], current=current_calls, estimate=0.0,
                         window="lifetime")
    return None


def reserve(slot: str, subject: Optional[str], *, model: str = "", provider: str = "",
            base_url: str = "", messages: Any = (), max_tokens: Optional[int] = None,
            now: Optional[float] = None) -> Optional[Reservation]:
    """Admit one physical aux attempt and reserve its estimated cost.

    Returns a :class:`Reservation` to hand to :func:`commit`, or ``None`` when the gate
    is disabled. Raises :class:`BudgetExceeded` (before any row is written) when a
    configured bucket is exhausted.
    """
    aux_cfg = _aux_config()
    limits = _limits(slot, aux_cfg)
    if not limits["enabled"]:
        return None
    ts = time.time() if now is None else float(now)
    moment = datetime.fromtimestamp(ts, tz=UTC)
    hour, day = moment.strftime("%Y-%m-%dT%H"), moment.strftime("%Y-%m-%d")
    estimate = estimate_call_usd(model=model, provider=provider, base_url=base_url,
                                 messages=messages, max_tokens=max_tokens)
    path = ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        conn = _connect(path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            denied = _admit(conn, slot=slot, subject=subject, hour=hour, day=day,
                            estimate=estimate, limits=limits)
            if denied is not None:
                conn.execute("ROLLBACK")
                raise denied
            cursor = conn.execute(
                "INSERT INTO aux_spend (ts, hour, day, slot, subject, model, provider, state,"
                " reserved_usd, usd) VALUES (?, ?, ?, ?, ?, ?, ?, 'reserved', ?, ?)",
                (ts, hour, day, slot, subject, model or "", provider or "", estimate, estimate))
            row_id = int(cursor.lastrowid)
            conn.execute("COMMIT")
        except BudgetExceeded:
            raise
        except Exception:  # health: allow BLE001 -- rollback and re-raise: a failed ledger write must not admit the call
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
    return Reservation(row_id=row_id, db_path=str(path), slot=slot, subject=subject, model=model or "",
                       provider=provider or "", base_url=base_url or "", reserved_usd=estimate)


def commit(reservation: Optional[Reservation], response: Any) -> None:
    """Replace the reservation with the response's actual cost, when the response reports usage.

    No usage, no known price, or a pricing error leaves the reserved estimate in place: the
    attempt happened and the ledger must not under-count it. Best-effort — a ledger failure
    never breaks the aux call the caller already received.
    """
    if reservation is None:
        return
    raw_usage = getattr(response, "usage", None)
    if raw_usage is None:
        return
    try:
        from agent.usage_pricing import estimate_usage_cost, normalize_usage, with_served_service_tier
        usage = with_served_service_tier(
            normalize_usage(raw_usage, provider=reservation.provider or None), response)
        if not (usage.input_tokens or usage.output_tokens or usage.cache_read_tokens
                or usage.cache_write_tokens or usage.reasoning_tokens):
            return
        model = str(getattr(response, "model", "") or "") or reservation.model or "unknown"
        cost = estimate_usage_cost(model, usage, provider=reservation.provider or None,
                                   base_url=reservation.base_url or None)
        if cost.amount_usd is None:
            return
        actual = float(cost.amount_usd)
    except Exception:  # health: allow BLE001 -- pricing failure keeps the reservation; must not break the aux call
        logger.debug("Auxiliary spend gate: commit pricing failed; reservation stands", exc_info=True)
        return
    try:
        path = Path(reservation.db_path)
        with _LOCK:
            conn = _connect(path)
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "UPDATE aux_spend SET usd = ?, state = 'committed', model = ?,"
                    " prompt_tokens = ?, output_tokens = ? WHERE id = ?",
                    (actual, model, int(usage.prompt_tokens or 0), int(usage.output_tokens or 0),
                     reservation.row_id))
                conn.execute("COMMIT")
            except Exception:  # health: allow BLE001 -- rollback and re-raise to the best-effort boundary below
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
    except Exception:  # health: allow BLE001 -- best-effort ledger write must never break the received response
        logger.debug("Auxiliary spend gate: commit write failed", exc_info=True)


def reserve_for_call(task: Optional[str], subject: Optional[str], *, kwargs: dict[str, Any],
                     provider: Optional[str], client: Any) -> Optional[Reservation]:
    """Reserve one physical attempt for an auxiliary request (the ``call_llm`` wiring).

    ``BudgetExceeded`` propagates untouched (the caller must not retry or fall back); any other
    ledger failure is logged and the call is allowed — the gate must not break aux traffic it
    cannot account.
    """
    try:
        return reserve(
            task or "unknown", subject,
            model=str(kwargs.get("model") or ""),
            provider=str(provider or ""), base_url=str(getattr(client, "base_url", "") or ""),
            messages=kwargs.get("messages") or [],
            max_tokens=kwargs.get("max_tokens") or kwargs.get("max_completion_tokens"),
        )
    except BudgetExceeded:
        raise
    except Exception:  # health: allow BLE001 -- ledger IO failure fails open; the call is admitted unaccounted
        logger.debug("Auxiliary %s: spend ledger unavailable; allowing call", task or "call", exc_info=True)
        return None


def commit_for_response(reservation: Optional[Reservation], response: Any) -> None:
    """Best-effort ``commit`` for an auxiliary response (no-op when the gate was off)."""
    if reservation is None:
        return
    try:
        commit(reservation, response)
    except Exception:  # health: allow BLE001 -- accounting must never break the aux call that already succeeded
        logger.debug("Auxiliary spend gate: commit failed", exc_info=True)
