"""Context compaction: one lazy PEP 562 public surface for policy, guard, session, cut planning, and row classification.

Names are imported on first use: turn-loop checks read ``policy`` and ``guard`` on every turn;
heavier summarization and commit modules load only when a compaction actually runs.
"""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.compaction.cut_plan import (
        align_boundary_backward,
        align_boundary_forward,
        find_last_assistant_idx,
        find_last_user_idx,
        is_real_user_turn,
        real_user_indices_desc,
        sanitize_tool_pairs,
        walk_tail_budget,
    )
    from agent.compaction.guard import (
        GuardDecision,
        GuardSnapshot,
        Trigger,
        TriggerClass,
        block_reason,
        evaluate_local,
        is_tripped,
        trigger_class,
    )
    from agent.compaction.policy import (
        DEFAULT_IMAGE_COST,
        FALLBACK_CONTEXT_LENGTH,
        CompactionPolicy,
        compute_tail_budget,
        compute_threshold,
        stated_window,
    )
    from agent.compaction._cut_planner import CutPlanFact, plan_compaction_cut
    from agent.compaction.row_kinds import RowKind, classify_row, is_real_user_message, is_summary_carrier
    from agent.compaction.session import CompactionOutcome, CompactionReport, CompactionSession

_LAZY: dict[str, tuple[str, str]] = {
    "CompactionOutcome": ("agent.compaction.session", "CompactionOutcome"),
    "CompactionPolicy": ("agent.compaction.policy", "CompactionPolicy"),
    "CompactionReport": ("agent.compaction.session", "CompactionReport"),
    "CompactionSession": ("agent.compaction.session", "CompactionSession"),
    "CutPlanFact": ("agent.compaction._cut_planner", "CutPlanFact"),
    "DEFAULT_IMAGE_COST": ("agent.compaction.policy", "DEFAULT_IMAGE_COST"),
    "FALLBACK_CONTEXT_LENGTH": ("agent.compaction.policy", "FALLBACK_CONTEXT_LENGTH"),
    "GuardDecision": ("agent.compaction.guard", "GuardDecision"),
    "GuardSnapshot": ("agent.compaction.guard", "GuardSnapshot"),
    "RowKind": ("agent.compaction.row_kinds", "RowKind"),
    "Trigger": ("agent.compaction.guard", "Trigger"),
    "TriggerClass": ("agent.compaction.guard", "TriggerClass"),
    "align_boundary_backward": ("agent.compaction.cut_plan", "align_boundary_backward"),
    "align_boundary_forward": ("agent.compaction.cut_plan", "align_boundary_forward"),
    "block_reason": ("agent.compaction.guard", "block_reason"),
    "classify_row": ("agent.compaction.row_kinds", "classify_row"),
    "compute_tail_budget": ("agent.compaction.policy", "compute_tail_budget"),
    "compute_threshold": ("agent.compaction.policy", "compute_threshold"),
    "evaluate_local": ("agent.compaction.guard", "evaluate_local"),
    "find_last_assistant_idx": ("agent.compaction.cut_plan", "find_last_assistant_idx"),
    "find_last_user_idx": ("agent.compaction.cut_plan", "find_last_user_idx"),
    "is_real_user_message": ("agent.compaction.row_kinds", "is_real_user_message"),
    "is_real_user_turn": ("agent.compaction.cut_plan", "is_real_user_turn"),
    "is_summary_carrier": ("agent.compaction.row_kinds", "is_summary_carrier"),
    "is_tripped": ("agent.compaction.guard", "is_tripped"),
    "plan_compaction_cut": ("agent.compaction._cut_planner", "plan_compaction_cut"),
    "real_user_indices_desc": ("agent.compaction.cut_plan", "real_user_indices_desc"),
    "sanitize_tool_pairs": ("agent.compaction.cut_plan", "sanitize_tool_pairs"),
    "stated_window": ("agent.compaction.policy", "stated_window"),
    "trigger_class": ("agent.compaction.guard", "trigger_class"),
    "walk_tail_budget": ("agent.compaction.cut_plan", "walk_tail_budget"),
}


def _bind_held_orchestrator() -> None:
    """Answer ``agent.compaction.conversation_compression`` with the orchestrator a pre-update process holds.

    Releases before v1.1.2 had no ``agent.compaction`` package, so a process started on one and still running
    after ``hermes update`` loads this file fresh the first time newer code imports the orchestrator by its
    current name, while it already holds its own orchestrator as ``agent.conversation_compression``. Loading
    the moved module beside that process's older modules fails (v1.0.7's flat ``agent.context_engine`` has no
    ``host``), so the current name is bound to the held module instead, as the old name was answered before
    the move. A shim at the old path that is still forwarding here is not a held module: it is skipped, and in
    a process started on this layout the two names are one module already.
    """
    held = sys.modules.get("agent.conversation_compression")
    if held is None or "agent.compaction.conversation_compression" in sys.modules:
        return
    if getattr(getattr(held, "__spec__", None), "_initializing", False) or not callable(
            held.__dict__.get("compress_context")):
        return
    sys.modules["agent.compaction.conversation_compression"] = held
    globals()["conversation_compression"] = held


def _bind_held_compressor() -> None:
    """Answer ``agent.compaction.context_compressor`` with the engine a pre-update process holds.

    A process started on a release before v1.1.2 holds its compressor as ``agent.context_compressor`` beside
    that release's dependencies. Loading the moved file there fails before it could reuse anything: it imports
    names those cached dependencies lack (v0.21.6's ``agent.image_eviction_policy`` has no
    ``outbound_retired_image_ids``; v0.23.6's ``persistence.workers.vocabulary`` has no proactive-prune keys).
    So the current name is bound to the held module, which keeps its ``ContextCompressor`` class and summary-route
    pin. Only a fully initialized module that defines the class counts: a shim at the old path that is still
    forwarding here owns nothing, and in a process started on this layout the two names are one module already.
    """
    held = sys.modules.get("agent.context_compressor")
    if held is None or "agent.compaction.context_compressor" in sys.modules:
        return
    if getattr(getattr(held, "__spec__", None), "_initializing", False) or not isinstance(
            held.__dict__.get("ContextCompressor"), type):
        return
    sys.modules["agent.compaction.context_compressor"] = held
    globals()["context_compressor"] = held


_bind_held_orchestrator()
_bind_held_compressor()


def __getattr__(name: str) -> object:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module 'agent.compaction' has no attribute {name!r}")
    value = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = sorted(_LAZY)
