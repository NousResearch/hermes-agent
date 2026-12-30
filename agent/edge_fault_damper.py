"""Edge-mode fault loop damper — blocks repeat tool calls that already failed.

The scratchpad's ``[sig:...]`` markers under ``**Faults:**`` are the single
durable source of truth for blocked call signatures; ``_edge_failed_signatures``
is the runtime projection resynchronized from those markers. Removing a
``[sig:...]`` marker from the scratchpad (via assistant echo / absorb) clears
that signature immediately so a deliberate retry can proceed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)

_SIG_MARK = re.compile(r"\[sig:([^\]\s]+)\]")
_LOCK_INIT_GUARD = threading.Lock()
_FALLBACK_DAMPER_RLOCK = threading.RLock()
_RLOCK_TYPE = type(_FALLBACK_DAMPER_RLOCK)


def _damper_lock(agent: Any) -> threading.RLock:
    lock = getattr(agent, "_edge_damper_lock", None)
    if isinstance(lock, _RLOCK_TYPE):
        return lock
    with _LOCK_INIT_GUARD:
        lock = getattr(agent, "_edge_damper_lock", None)
        if not isinstance(lock, _RLOCK_TYPE):
            lock = threading.RLock()
            try:
                agent._edge_damper_lock = lock
            except (AttributeError, TypeError):
                return _FALLBACK_DAMPER_RLOCK  # fallback for immutable doubles
        return lock


def edge_fault_damper_enabled(agent: Any) -> bool:
    """True when edge mode is on and the consecutive-failure cap is > 0.

    ``edge_max_consecutive_tool_failures: 0`` (default) fully disables the
    damper: no signature recording, no repeat blocking, and no interrupt.
    """
    if not getattr(agent, "edge_mode", False):
        return False
    try:
        return int(getattr(agent, "_edge_max_consecutive_tool_failures", 0) or 0) > 0
    except (TypeError, ValueError):
        return False


def edge_tool_signature(tool_name: str, function_args: Optional[dict[str, Any]]) -> str:
    """Stable signature for matching duplicate failing calls."""
    name = (tool_name or "").strip().lower()
    try:
        body = json.dumps(function_args or {}, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError, OverflowError):
        body = str(function_args or {})
    digest = hashlib.sha256(f"{name}\0{body}".encode()).hexdigest()[:24]
    return f"{name}|{digest}"


def parse_sig_markers_from_text(text: str) -> set[str]:
    """Collect ``tool|digest`` tokens from ``[sig:…]`` markers in markdown."""
    found: set[str] = set()
    for m in _SIG_MARK.finditer(text or ""):
        token = (m.group(1) or "").strip()
        if token and "|" in token:
            found.add(token.lower())
    return found


def resync_edge_failed_signatures(agent: Any) -> None:
    """Authoritatively replace ``_edge_failed_signatures`` from scratchpad markers."""
    with _damper_lock(agent):
        if not edge_fault_damper_enabled(agent):
            agent._edge_failed_signatures = set()
            return
        scratch = getattr(agent, "_edge_scratchpad", "") or ""
        agent._edge_failed_signatures = (
            {s.lower() for s in parse_sig_markers_from_text(scratch)} if scratch.strip() else set()
        )


def _active_failed_signatures(agent: Any) -> set[str]:
    """Pure read of active blocked signatures from the scratchpad source of truth."""
    if not edge_fault_damper_enabled(agent):
        return set()
    scratch = getattr(agent, "_edge_scratchpad", "") or ""
    if not scratch.strip():
        return set()
    return {s.lower() for s in parse_sig_markers_from_text(scratch)}


def clear_edge_failed_signature(agent: Any, sig: str) -> None:
    """Remove *sig* from scratchpad markers and runtime set without dropping headers or sibling faults."""
    if not getattr(agent, "edge_mode", False):
        return
    target = (sig or "").strip().lower()
    if not target:
        return
    with _damper_lock(agent):
        scratch = getattr(agent, "_edge_scratchpad", "") or ""
        if scratch:
            marker = f"[sig:{target}]"
            marker_re = re.compile(re.escape(marker), re.IGNORECASE)
            changed = False
            kept: list[str] = []
            for line in scratch.splitlines():
                if not marker_re.search(line):
                    kept.append(line)
                    continue
                changed = True
                # Dedicated auto-fault bullet with only this sig marker: drop the bullet line.
                if (
                    line.lstrip().startswith("- [auto]")
                    and parse_sig_markers_from_text(line) == {target}
                ):
                    continue
                # Header or shared line: strip only this marker token, keeping the rest intact.
                stripped = marker_re.sub("", line)
                stripped = re.sub(r"[ \t]{2,}", " ", stripped).rstrip()
                kept.append(stripped)
            if changed:
                agent._edge_scratchpad = "\n".join(kept)
                from agent.edge_working_memory import persist_edge_scratchpad_now

                persist_edge_scratchpad_now(agent)
        resync_edge_failed_signatures(agent)


def edge_precheck_tool_repeat(
    agent: Any,
    tool_name: str,
    function_args: Optional[dict[str, Any]],
) -> Optional[str]:
    """Return a synthetic error string if this call should be blocked."""
    if not edge_fault_damper_enabled(agent):
        return None
    sig = edge_tool_signature(tool_name, function_args)
    with _damper_lock(agent):
        blocked = _active_failed_signatures(agent)
    if sig.lower() not in blocked:
        return None
    return (
        "[Hermes edge fault damper] This tool call matches a previously failed "
        f"action (`{tool_name}` with the same arguments digest). It was blocked "
        "to prevent a deterministic repeat loop after context compaction. Alter "
        "the parameters, fix the environment (permissions, missing commands, "
        "paths), or explicitly remove the matching "
        f"`[sig:{sig}]` line from **Faults:** in your scratchpad before retrying."
    )


def edge_record_tool_result_for_damper(
    agent: Any,
    tool_name: str,
    function_args: Optional[dict[str, Any]],
    result: str,
) -> None:
    """After a tool runs, record failures so identical calls can be blocked."""
    if not edge_fault_damper_enabled(agent):
        return
    try:
        from agent.display import _detect_tool_failure
    except ImportError:
        logger.debug("edge fault: _detect_tool_failure unavailable", exc_info=True)
        return
    try:
        failed, _reason = _detect_tool_failure(tool_name, result or "")
    except Exception:
        logger.debug("edge fault: failure detection raised", exc_info=True)
        return
    with _damper_lock(agent):
        if not failed:
            agent._edge_consecutive_tool_failures = 0
            return

        try:
            cur = int(getattr(agent, "_edge_consecutive_tool_failures", 0) or 0) + 1
            agent._edge_consecutive_tool_failures = cur
            cap = int(getattr(agent, "_edge_max_consecutive_tool_failures", 0) or 0)
            if cur >= cap:
                agent._interrupt_requested = True
                logger.warning(
                    "edge fault: consecutive tool failures %s >= cap %s — requesting interrupt",
                    cur,
                    cap,
                )
        except Exception:
            logger.debug("edge fault: consecutive failure counter update failed", exc_info=True)

        sig = edge_tool_signature(tool_name, function_args).lower()
        if sig in _active_failed_signatures(agent):
            return

        try:
            from agent.edge_working_memory import append_auto_fault_blocker, persist_edge_scratchpad_now

            preview = result if isinstance(result, str) else str(result)
            agent._edge_scratchpad = append_auto_fault_blocker(
                getattr(agent, "_edge_scratchpad", "") or "",
                tool_name,
                sig,
                preview,
            )
            persist_edge_scratchpad_now(agent)
        except Exception:
            logger.debug("edge fault scratchpad append failed", exc_info=True)

        resync_edge_failed_signatures(agent)


def edge_tool_result_budget(agent: Any) -> Any:
    """Return the edge-mode ``BudgetConfig`` when active, else ``None``."""
    if not getattr(agent, "edge_mode", False):
        return None
    from tools.results import BudgetConfig

    edge_budget = getattr(agent, "_tool_result_budget", None)
    return edge_budget if isinstance(edge_budget, BudgetConfig) else None


def edge_apply_dispatch_block(
    agent: Any,
    tool_name: str,
    function_args: Optional[dict[str, Any]],
    block_body: Any,
    block_error_type: Any,
) -> tuple[Any, Any]:
    """Return ``(block_body, block_error_type)`` with edge repeat-loop blocking applied."""
    if block_body is None and getattr(agent, "edge_mode", False):
        damper_block = edge_precheck_tool_repeat(agent, tool_name, function_args)
        if damper_block is not None:
            return {"error": damper_block}, "edge_fault_damper"
    return block_body, block_error_type


def edge_post_commit_tool_result(
    agent: Any,
    function_name: str,
    function_args: Optional[dict[str, Any]],
    function_result: Any,
    persisted_result: Any,
    budget: Any,
    *,
    blocked: bool,
    observed: bool = True,
    guardrail: Any = None,
) -> Any:
    """Apply edge-mode truncation and record non-deferred results for the fault damper.

    Concurrent batches pass ``guardrail`` to defer observation into call order; those
    slots record into the fault damper inside ``ConcurrentBatchLanding._join``.
    Unobserved/cancelled slots (``observed=False``) are never recorded as failures.
    """
    if not getattr(agent, "edge_mode", False):
        return persisted_result
    if isinstance(persisted_result, str):
        from agent.edge_working_memory import edge_mode_truncate_string_tool_result

        persisted_result = edge_mode_truncate_string_tool_result(
            agent, persisted_result, budget=budget, tool_name=function_name,
        )
    if observed and not blocked and guardrail is None:
        edge_record_tool_result_for_damper(
            agent, function_name, function_args,
            function_result if isinstance(function_result, str) else "",
        )
    return persisted_result
