"""Delegated-runtime routing for ``compress_context``: runtimes that own or decline Hermes compaction."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from agent.compaction.conversation_compression import _Request

logger = logging.getLogger("agent.compaction.conversation_compression")


def _maybe_route_delegated_compaction(req: _Request, messages: list) -> Optional[tuple[list, str]]:
    """Handle compaction for any registered delegated runtime; return None to continue Hermes compaction."""
    from agent.compaction.conversation_compression import _route_codex_compaction
    from agent.compaction.persistence.store import _checkpoint_blocked
    from agent.compaction.ui.telemetry import _emit_bypassed_attempt_telemetry
    from agent.delegated_runtime import delegated_runtime_for_agent

    agent = req.agent
    spec = delegated_runtime_for_agent(agent)
    if spec is None:
        return None
    # `is True`: MagicMock attributes are truthy.
    checkpoint_required = getattr(agent, "compression_checkpoint_required", False) is True
    if checkpoint_required and spec.refuses_checkpoint_required:
        blocked = _checkpoint_blocked(
            f"{spec.api_mode} owns the authoritative thread and does not expose a truthful pre-compaction transcript boundary"
        )
        req.emit_bypassed(f"exception:{type(blocked).__name__}", route=spec.api_mode)
        raise blocked
    if spec.api_mode == "codex_app_server":
        return _route_codex_compaction(req, messages)
    if not spec.supports_hermes_compaction:
        logger.info(
            "Skipping Hermes context compression for delegated runtime %s (owns_authoritative_thread=%s)",
            spec.api_mode, spec.owns_authoritative_thread,
        )
        _emit_bypassed_attempt_telemetry(
            agent, req.attempt.started_at, commit_status="skipped", failure_class="delegated_runtime_unsupported",
            approx_tokens=req.approx_tokens, route=spec.api_mode, attempt_seed=req.attempt.seed,
        )
        return req.unchanged(messages)
    return None
