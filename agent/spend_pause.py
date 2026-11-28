"""Estimated-spend gates checked before the next main-model call.

Two contracts, keyed on the session's own source label:

* **Local and oneshot sessions** (the unattended surfaces, ``sessions.source`` ``local`` or
  ``oneshot``) halt hard once the session's estimated spend reaches ``agent.session_spend_ceiling_usd``
  (default $5.00; ``0`` or ``null`` disables). A local transport session is the gateway's
  ``local`` source; a oneshot is a finite ``-z`` / ``-q`` run.
* **Interactive sessions** keep the operator checkpoint: at or above
  ``agent.interactive_spend_ceiling_usd`` (default $20.00) the next model call asks the operator to
  approve the next band, and pauses when no surface can answer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

from hermes_cli.config import load_config
from tools.approval import _presence, request_tool_approval

logger = logging.getLogger(__name__)

DEFAULT_INTERACTIVE_SPEND_CEILING_USD = Decimal("20.00")
DEFAULT_SESSION_SPEND_CEILING_USD = Decimal("5.00")

# The sources whose spend halts hard: the gateway's local transport (stored ``local``) and a
# finite oneshot run. Everything else keeps the interactive approval contract.
HARD_GATED_SESSION_SOURCES = frozenset({"local", "oneshot"})

# Interactive creation labels the storage layer stores as ``local`` (its peer refresh rewrites
# cli/tui/gui/acp to the transport label), so the gate reads the same label cost reports group by.
_LOCAL_POLICY_LABELS = frozenset({"local", "cli", "tui", "gui", "desktop", "acp"})


@dataclass(frozen=True)
class SpendPauseDecision:
    allowed: bool
    message: str = ""
    turn_exit_reason: str = "interactive_spend_pause"
    failed: bool = False


def _spend_ceiling(config_key: str, default: Decimal, label: str) -> Decimal | None:
    """A configured dollar ceiling, or None when disabled (``0``/``null``) or non-finite."""
    raw = (load_config().get("agent") or {}).get(config_key, default)
    if raw is None:  # an explicit null disables the gate; a missing key falls back to *default*
        return None
    try:
        ceiling = Decimal(str(raw))
    except (InvalidOperation, TypeError, ValueError):
        logger.warning("Invalid %s %r; using $%s", label, raw, default)
        return default
    if not ceiling.is_finite():
        return default
    return None if ceiling <= 0 else ceiling


def configured_spend_ceiling() -> Decimal | None:
    """Return the interactive checkpoint in dollars, or None when disabled."""
    return _spend_ceiling(
        "interactive_spend_ceiling_usd", DEFAULT_INTERACTIVE_SPEND_CEILING_USD,
        "interactive spend ceiling",
    )


def configured_session_spend_ceiling() -> Decimal | None:
    """Return the local/oneshot hard ceiling in dollars, or None when disabled."""
    return _spend_ceiling(
        "session_spend_ceiling_usd", DEFAULT_SESSION_SPEND_CEILING_USD,
        "session spend ceiling",
    )


def _active_local_policy() -> Any:
    """The frozen launch policy of this turn (None outside a gateway local session)."""
    try:
        from gateway.session_policy import active_policy
    except Exception:  # health: allow BLE001 -- an install without the gateway package
        return None
    return active_policy()


def session_spend_source(agent: Any) -> str:
    """The stored ``sessions.source`` label this turn belongs to.

    A gateway local turn carries its creation label on the frozen policy, where the interactive
    surfaces (cli/tui/gui/acp) are stored as ``local``; a oneshot policy keeps its own label.
    A standalone CLI or library turn has no policy and falls back to its platform's source.
    """
    policy = _active_local_policy()
    label = str(getattr(policy, "source", "") or "").strip() if policy is not None else ""
    if label:
        return "local" if label in _LOCAL_POLICY_LABELS else label
    from agent.session_source import session_source_for
    return session_source_for(getattr(agent, "platform", None))


def _session_spent(agent: Any) -> Decimal:
    try:
        return Decimal(str(getattr(agent, "session_estimated_cost_usd", 0) or 0))
    except (InvalidOperation, TypeError, ValueError):
        return Decimal(0)


def _has_approval_surface() -> bool:
    _, is_cli, is_gateway, is_ask = _presence()
    return bool(is_cli or is_gateway or is_ask)


def _hard_gate_decision(agent: Any, source: str) -> Optional[SpendPauseDecision]:
    """The hard halt for a local/oneshot session at its ceiling, else None."""
    ceiling = configured_session_spend_ceiling()
    if ceiling is None:
        return None
    spent = _session_spent(agent)
    if spent < ceiling:
        return None
    message = (
        f"Stopped before the next model call: {source} session estimated spend "
        f"${spent:.2f} reached the ${ceiling:.2f} hard ceiling "
        "(agent.session_spend_ceiling_usd; 0 disables)."
    )
    logger.warning("%s", message)
    return SpendPauseDecision(False, message, "session_spend_gate", True)


def authorize_spend(agent: Any) -> SpendPauseDecision:
    """Gate the next main-model call: a hard halt on local/oneshot, a checkpoint otherwise."""
    source = session_spend_source(agent)
    if source in HARD_GATED_SESSION_SOURCES:
        return _hard_gate_decision(agent, source) or SpendPauseDecision(True)

    ceiling = configured_spend_ceiling()
    if ceiling is None or not _has_approval_surface():
        return SpendPauseDecision(True)
    spent = _session_spent(agent)

    previous_setting = getattr(agent, "_spend_pause_ceiling_setting_usd", None)
    if previous_setting != ceiling:
        agent._spend_pause_ceiling_setting_usd = ceiling
        agent._spend_pause_approved_through_usd = Decimal(0)
    approved_through = getattr(agent, "_spend_pause_approved_through_usd", Decimal(0))
    effective_ceiling = max(ceiling, approved_through)
    if spent < effective_ceiling:
        return SpendPauseDecision(True)

    next_ceiling = effective_ceiling
    while spent >= next_ceiling:
        next_ceiling += ceiling
    reason = (
        f"Interactive session estimated spend is ${spent:.2f}, at or above the "
        f"${effective_ceiling:.2f} ceiling. Approve model calls through ${next_ceiling:.2f}?"
    )
    result = request_tool_approval(
        "provider_call", reason,
        rule_key=f"interactive-spend-through-{next_ceiling:.2f}",
    )
    if not (result.get("approved") and result.get("user_approved")):
        return SpendPauseDecision(
            False,
            f"Paused at ${spent:.2f} estimated spend. Further billable model calls require operator approval.",
        )

    agent._spend_pause_approved_through_usd = next_ceiling
    logger.info(
        "Operator approved interactive session spend through $%.2f (recorded spend $%.2f)",
        next_ceiling, spent,
    )
    return SpendPauseDecision(True)
