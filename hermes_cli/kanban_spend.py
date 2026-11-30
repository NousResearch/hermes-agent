"""Cumulative per-card estimated spend cap for Kanban dispatch.

A Kanban run records the estimated model spend of its turns on its
``worker_result`` event (``spent_usd``, written by the gateway owner in
``gateway/session_kanban.py``). Before the dispatcher spawns another run for a
card it sums the reported spend across the card's earlier runs and holds the
card when that total reaches ``kanban.max_card_spend_usd`` (default $5.00).

The states this module decides:

- no prior run ($0 recorded): spawn.
- prior spend below the cap: spawn.
- prior spend at or above the cap: hold, one ``spend_capped`` event naming the
  spend and the cap.
- cap disabled (``0``, a negative number, or ``null``): spawn.
- a prior run that ended without reporting spend: counted as unknown, not as
  zero and not against the cap (an unreadable legacy run must not freeze a
  card forever); the hold payload reports how many runs were unknown.
- an operator sign-off recorded as a task comment whose first line is
  ``spend-override: <usd>``: the effective ceiling rises to that amount. A
  later, lower directive lowers it again (the newest directive wins).

The sign-off rides a comment, not a new CLI verb, so it is recordable from
every surface that can comment on a card (CLI, gateway ``/kanban comment``,
dashboard) and stays visible in the card's thread. The comment author is
carried into the verdict for the audit trail.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

DEFAULT_MAX_CARD_SPEND_USD = 5.0

# Distinguishes "caller did not pass a cap" (read config) from an explicit
# None/0 (cap disabled).
_UNSET = object()

# A sign-off must be the whole first line of the comment: prose that mentions
# the directive must not grant budget. ``spend-override: 25``, ``spend-override:
# $7.50`` and ``Spend-Override: 1,000`` all match.
_SIGNOFF_RE = re.compile(r"^spend-override:\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*$", re.IGNORECASE)
# Authors the kernel itself writes comments under; they never grant budget.
_MACHINE_AUTHORS = frozenset({"dispatcher", "preflight", "system", "hermes-system"})


def _as_decimal(value: Any) -> Optional[Decimal]:
    """Parse a finite non-bool amount into ``Decimal``; None when unusable."""
    if isinstance(value, bool):
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return parsed if parsed.is_finite() else None


def configured_max_card_spend_usd() -> Optional[float]:
    """``kanban.max_card_spend_usd`` in dollars, or None when the cap is disabled.

    Absent falls back to :data:`DEFAULT_MAX_CARD_SPEND_USD` (the key is in
    ``DEFAULT_CONFIG``). ``0``, a negative number or an explicit ``null``
    disables the cap. A value that cannot be read as a finite number falls back
    to the default: a typo must not silently disarm the budget.
    """
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly() or {}
        kanban = cfg.get("kanban") if isinstance(cfg, dict) else None
    except Exception:  # health: allow BLE001 -- a config read failure must fall back to the default cap, never crash a dispatch tick
        return DEFAULT_MAX_CARD_SPEND_USD
    if not isinstance(kanban, dict):
        return DEFAULT_MAX_CARD_SPEND_USD
    raw = kanban.get("max_card_spend_usd", DEFAULT_MAX_CARD_SPEND_USD)
    if raw is None:
        return None
    amount = _as_decimal(raw)
    if amount is None:
        return DEFAULT_MAX_CARD_SPEND_USD
    return float(amount) if amount > 0 else None


@dataclass(frozen=True)
class CardSpend:
    """Recorded spend across one card's runs."""

    recorded_usd: Decimal = Decimal(0)
    reported_runs: tuple[int, ...] = ()
    unknown_runs: tuple[int, ...] = ()

    @property
    def run_count(self) -> int:
        return len(self.reported_runs) + len(self.unknown_runs)


@dataclass(frozen=True)
class SpendVerdict:
    """Result of evaluating one card against the cumulative spend cap."""

    allowed: bool
    recorded_usd: Decimal
    cap_usd: Optional[Decimal]
    effective_cap_usd: Optional[Decimal]
    signoff_usd: Optional[Decimal]
    signoff_author: Optional[str]
    reported_runs: tuple[int, ...]
    unknown_runs: tuple[int, ...]

    @property
    def run_count(self) -> int:
        return len(self.reported_runs) + len(self.unknown_runs)


def _payload_dict(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def recorded_card_spend(conn, task_id: str) -> CardSpend:
    """Sum the ``spent_usd`` a card's runs reported on their ``worker_result`` events.

    The latest ``worker_result`` event per run wins (a run's attempts all share
    its id). Runs that ended without a readable cost are ``unknown_runs``; their
    spend is not estimated. Event pruning (``hermes kanban gc``) only touches
    done/archived cards, so a reopened card may legitimately lose an old
    run's record and read as unknown.
    """
    spent: dict[int, Decimal] = {}
    for row in conn.execute(
        "SELECT run_id, payload FROM task_events "
        "WHERE task_id = ? AND kind = 'worker_result' ORDER BY id ASC",
        (task_id,),
    ):
        run_id = row["run_id"]
        if not isinstance(run_id, int):
            continue
        amount = _as_decimal(_payload_dict(row["payload"]).get("spent_usd"))
        if amount is None or amount < 0:
            # Latest word on this run: unknown must not inherit an earlier one.
            spent.pop(run_id, None)
        else:
            spent[run_id] = amount

    ended = [
        int(row["id"])
        for row in conn.execute(
            "SELECT id FROM task_runs WHERE task_id = ? AND ended_at IS NOT NULL ORDER BY id ASC",
            (task_id,),
        )
    ]
    reported = tuple(run_id for run_id in ended if run_id in spent)
    unknown = tuple(run_id for run_id in ended if run_id not in spent)
    total = sum((spent[run_id] for run_id in reported), Decimal(0))
    return CardSpend(recorded_usd=total, reported_runs=reported, unknown_runs=unknown)


def latest_operator_signoff(conn, task_id: str) -> Optional[tuple[Decimal, str]]:
    """Newest ``spend-override: <usd>`` comment on the card, or None.

    Only the comment's first line, and only an exact directive line, counts.
    Machine-authored comments never grant budget.
    """
    rows = conn.execute(
        "SELECT author, body FROM task_comments WHERE task_id = ? "
        "ORDER BY created_at DESC, id DESC",
        (task_id,),
    )
    for row in rows:
        author = str(row["author"] or "").strip()
        if author.lower() in _MACHINE_AUTHORS:
            continue
        lines = str(row["body"] or "").strip().splitlines()
        if not lines:
            continue
        match = _SIGNOFF_RE.match(lines[0].strip())
        if match is None:
            continue
        amount = _as_decimal(match.group(1).replace(",", ""))
        if amount is None or amount <= 0:
            continue
        return amount, author or "unknown"
    return None


def evaluate_card_spend(
    conn, task_id: str, *, cap_usd: Any = _UNSET,
) -> SpendVerdict:
    """Decide whether one card may start another run under the spend cap.

    ``cap_usd`` defaults to the configured ``kanban.max_card_spend_usd``;
    passing it explicitly (tests, diagnostics) skips the config read. None
    disables the cap.
    """
    if cap_usd is _UNSET:
        cap_usd = configured_max_card_spend_usd()
    cap = _as_decimal(cap_usd)
    if cap is not None and cap <= 0:
        cap = None
    spend = recorded_card_spend(conn, task_id)
    signoff = latest_operator_signoff(conn, task_id)
    effective = None
    if cap is not None:
        effective = signoff[0] if signoff and signoff[0] > cap else cap
    allowed = effective is None or spend.recorded_usd < effective
    return SpendVerdict(
        allowed=allowed,
        recorded_usd=spend.recorded_usd,
        cap_usd=cap,
        effective_cap_usd=effective,
        signoff_usd=signoff[0] if signoff else None,
        signoff_author=signoff[1] if signoff else None,
        reported_runs=spend.reported_runs,
        unknown_runs=spend.unknown_runs,
    )


def record_hold(conn, task_id: str, verdict: SpendVerdict) -> None:
    """Append one ``spend_capped`` event per spend/cap state, never one per tick."""
    from hermes_cli import kanban_db as kb

    payload = hold_payload(verdict)
    with kb.write_txn(conn):
        last = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1",
            (task_id,),
        ).fetchone()
        if (last is not None and last["kind"] == "spend_capped"
                and kb._json_dict(last["payload"]) == payload):
            return
        kb._append_event(conn, task_id, "spend_capped", payload)


def hold_if_over_cap(
    conn, task_id: str, *, cap_usd: Any = _UNSET, dry_run: bool = False,
) -> Optional[str]:
    """``hold_reason`` when the card must not start another run, else None.

    The dispatcher's one call: it decides and, outside a dry run, records the
    durable ``spend_capped`` event (deduped by state).
    """
    verdict = evaluate_card_spend(conn, task_id, cap_usd=cap_usd)
    if verdict.allowed:
        return None
    if not dry_run:
        record_hold(conn, task_id, verdict)
    return hold_reason(verdict)


def hold_card(
    conn, task_id: str, sink: list, *, dry_run: bool = False,
) -> bool:
    """Append ``(task_id, reason)`` to ``sink`` and return True when the card is held.

    The dispatcher's one call per candidate card: ``sink`` is its
    ``DispatchResult.spend_capped`` list, so the hold lands in the tick report.
    """
    reason = hold_if_over_cap(conn, task_id, dry_run=dry_run)
    if reason is not None:
        sink.append((task_id, reason))
    return reason is not None


def hold_reason(verdict: SpendVerdict) -> str:
    """One sentence naming cumulative spend and cap, plus the ways out."""
    runs = verdict.run_count
    noun = "run" if runs == 1 else "runs"
    text = (
        f"${verdict.recorded_usd:.2f} recorded across {runs} prior {noun} meets or "
        f"exceeds the ${verdict.effective_cap_usd:.2f} cumulative spend cap"
    )
    if verdict.signoff_usd is not None:
        text += f" (operator sign-off approves through ${verdict.signoff_usd:.2f})"
    if verdict.unknown_runs:
        count = len(verdict.unknown_runs)
        unknown_noun = "run" if count == 1 else "runs"
        verb = "is" if count == 1 else "are"
        text += f"; {count} prior {unknown_noun} reported no cost and {verb} not counted"
    text += (
        ". Comment `spend-override: <usd>` on the card to sign off a higher amount, "
        "raise `kanban.max_card_spend_usd`, or set it to 0 to disable the cap."
    )
    return text


def hold_payload(verdict: SpendVerdict) -> dict:
    """Durable ``spend_capped`` event payload (JSON-safe scalars only)."""
    return {
        "spent_usd": float(verdict.recorded_usd),
        "cap_usd": None if verdict.cap_usd is None else float(verdict.cap_usd),
        "effective_cap_usd": (
            None if verdict.effective_cap_usd is None else float(verdict.effective_cap_usd)
        ),
        "signoff_usd": None if verdict.signoff_usd is None else float(verdict.signoff_usd),
        "signoff_author": verdict.signoff_author,
        "runs": verdict.run_count,
        "reported_runs": list(verdict.reported_runs),
        "unknown_runs": list(verdict.unknown_runs),
    }


__all__ = [
    "DEFAULT_MAX_CARD_SPEND_USD",
    "CardSpend",
    "SpendVerdict",
    "configured_max_card_spend_usd",
    "evaluate_card_spend",
    "hold_card",
    "hold_if_over_cap",
    "hold_payload",
    "hold_reason",
    "latest_operator_signoff",
    "record_hold",
    "recorded_card_spend",
]
