"""Small policy helpers for bounded automatic context rollovers.

The rollover is deliberately a runtime decision.  It uses the configured effective
compression threshold and the existing session publication path; it does not alter
configuration or delete transcript rows.
"""

from __future__ import annotations

from typing import Any


_HARD_PRE_BUDGET_TRIGGERS = frozenset({"turn_start_threshold", "pre_api", "post_tool"})


def should_force_hard_pre_budget_rollover(
    agent: Any, *, trigger: str | None, approx_tokens: int | None
) -> bool:
    """Return whether this automatic threshold pass should rotate to a child session.

    This is intentionally narrow: one persistent, attended session may take one
    threshold rollover, while manual/idle/overflow compactions and delegated or
    council/review work retain their existing behavior.  The caller records the
    current child id after a successful rotation, which bounds the policy to one
    fresh-session boundary per session.
    """
    if trigger not in _HARD_PRE_BUDGET_TRIGGERS:
        return False
    if not isinstance(approx_tokens, int) or isinstance(approx_tokens, bool):
        return False
    compressor = getattr(agent, "context_compressor", None)
    try:
        threshold = int(getattr(compressor, "threshold_tokens", 0) or 0)
    except (TypeError, ValueError):
        return False
    if threshold <= 0 or approx_tokens < threshold:
        return False
    if not bool(getattr(agent, "compression_enabled", False)):
        return False
    if not getattr(agent, "_session_db", None) or not getattr(agent, "session_id", None):
        return False
    if not bool(getattr(agent, "compression_in_place", True)):
        return False
    if getattr(agent, "api_mode", None) == "codex_app_server":
        return False

    provider = str(getattr(agent, "provider", "") or "").strip().lower()
    platform = str(getattr(agent, "platform", "") or "").strip().lower()
    if provider == "moa" or platform == "subagent" or bool(getattr(agent, "is_subagent", False)):
        return False
    if bool(getattr(agent, "_review_defer_compaction_before_first_response", False)) and not bool(
        getattr(agent, "_turn_received_provider_response", False)
    ):
        return False

    # A successful rollover stores the current child id here.  A new session id
    # (including /new) naturally re-arms the policy without a config/state write.
    if getattr(agent, "_hard_pre_budget_rollover_session_id", None) == agent.session_id:
        return False

    try:
        from agent.session_source import is_attended

        return bool(is_attended(agent))
    except Exception:
        # A policy helper must never break compression on a partial/test agent.
        return False
