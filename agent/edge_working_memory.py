"""Edge-mode working memory scratchpad helpers.

Gated by ``agent.edge_mode`` in config. Keeps a dense markdown scratchpad
in agent runtime state, persists it via ``SessionRepository``
(``edge_working_memory`` column), and integrates with context compression
(focus topic + post-compaction deltas) without mutating the cached system
prompt. Subagents on the same profile inherit parent facts while anchoring
their ``Goal`` line to their own brief.

API-time user-message injection uses a **turn-frozen snapshot** of the
formatted injection block (``begin_edge_turn_injection`` /
``edge_turn_injection_block``) routed through ``agent/turn_context.py``'s
shared API-content composer and ``api_content`` sidecar so mid-turn mutations
never rewrite an already-sent user prefix and resumed turns replay the exact
same bytes.
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Optional, Sequence

from agent.agent_init_session import agent_interface
from persistence import SessionId
from session_rules.turns import (
    LEGACY_SUMMARY_PREFIX,
    SUMMARY_PREFIX,
    _HISTORICAL_SUMMARY_PREFIXES,
    flatten_message_text,
    user_originated_turn_view,
)
from utils import is_truthy_value

logger = logging.getLogger(__name__)

# Dense header (legacy ### CRITICAL STATE still accepted for absorb / merges)
SCRATCHPAD_HEADER = "### CRIT"
SCRATCHPAD_MARKERS = ("### CRIT", "### CRITICAL STATE")
_GOAL_LINE_RE = re.compile(r"^([ \t]*-[ \t]*\*\*(?:Primary )?Goal:\*\*)[ \t]*(.*)$", re.IGNORECASE | re.MULTILINE)
_NEXT_SECTION_RE = re.compile(r"(?:^|\n)###[ \t]+NEXT\b[\s\S]*?(?=\n#{1,6}[ \t]+|\Z)", re.IGNORECASE)
_SCRATCHPAD_START_RE = re.compile(r"^###[ \t]+(?:CRIT|CRITICAL STATE)\b", re.MULTILINE)
_STOP_TOKENS = ("\n\n---\n", "\n---\n", "\n## ", "\n# ")


def normalize_goal_text(raw: Any) -> str:
    """Extract clean plain text from a string or multimodal content list.

    Ignores non-text blocks (e.g. ``image_url``) so base64 data never enters
    the scratchpad or ``state.db``.
    """
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, list):
        return flatten_message_text(raw).strip()
    return ""


def _read_stored_scratchpad(agent: Any, sid: str) -> Optional[str]:
    """Load persisted scratchpad through the persistence interface (or test mock fallback)."""
    store = agent_interface(agent)
    if store is not None:
        return store.sessions.get_edge_working_memory(SessionId(sid))
    db = getattr(agent, "_session_db", None)
    reader = getattr(db, "get_edge_working_memory", None)
    if callable(reader):
        return reader(sid)
    return None


def persist_edge_scratchpad_now(agent: Any) -> None:
    """Write scratchpad to the session store immediately after any mutation."""
    if not getattr(agent, "edge_mode", False):
        return
    sid = getattr(agent, "session_id", None) or ""
    if not sid:
        return
    value = getattr(agent, "_edge_scratchpad", "") or ""
    try:
        store = agent_interface(agent)
        if store is not None:
            store.sessions.update_edge_working_memory(SessionId(sid), value)
            return
        db = getattr(agent, "_session_db", None)
        writer = getattr(db, "update_edge_working_memory", None)
        if callable(writer):
            writer(sid, value)
    except Exception:
        logger.debug("persist_edge_scratchpad_now failed", exc_info=True)


def extract_primary_goal_from_scratchpad(scratchpad: str) -> str:
    m = _GOAL_LINE_RE.search(scratchpad or "")
    if m:
        return (m.group(2) or "").strip()
    return ""


def _normalize_guard_text(s: str) -> str:
    """Collapse whitespace for fuzzy goal / user anchoring (SLM paraphrase)."""
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _typed_ask_from_message(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    meta = message.get("display_metadata")
    if isinstance(meta, dict):
        for key in ("typed_ask", "user_text"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def first_user_anchor_text(messages: Sequence[Any]) -> str:
    """Return the text of the first user-originated turn (skipping synthetic handoffs)."""
    for msg in messages or ():
        if not isinstance(msg, dict):
            continue
        view = user_originated_turn_view(msg)
        if view is None:
            continue
        typed = _typed_ask_from_message(msg)
        if typed:
            return typed
        text = normalize_goal_text(view.get("content"))
        if text:
            return text
    return ""


def _text_anchor_matches(goal: str, anchor: str) -> bool:
    if len(goal) >= 4 and (goal[:80] in anchor or anchor[:200] in goal):
        return True
    return len(goal) >= 40 and any(goal[i : i + 40] in anchor for i in range(0, len(goal) - 39, 15))


def scratchpad_matches_conversation_anchor(scratchpad: str, messages: Sequence[Any]) -> bool:
    """True when the scratchpad goal is populated and still anchors to the first user turn."""
    goal = extract_primary_goal_from_scratchpad(scratchpad)
    if not goal or goal == "?":
        return False
    anchor = first_user_anchor_text(messages)
    if not anchor:
        return False
    g = goal.strip()
    fu = anchor.strip()
    if _text_anchor_matches(g, fu):
        return True
    g_n = _normalize_guard_text(g)
    fu_n = _normalize_guard_text(fu)
    if _text_anchor_matches(g_n, fu_n):
        return True
    g_words = set(re.findall(r"[a-z0-9]{4,}", g_n))
    fu_words = set(re.findall(r"[a-z0-9]{4,}", fu_n))
    if len(g_words) >= 2:
        overlap = g_words & fu_words
        if len(overlap) >= max(2, min(len(g_words), 1 + len(g_words) // 3)):
            return True
    return False


def _clamp_goal(goal: Any) -> str:
    clean = re.sub(r"[\r\n]+", " ", normalize_goal_text(goal)).strip() or "?"
    if len(clean) > 2000:
        clean = clean[:1997] + "..."
    return clean


def default_scratchpad(primary_goal: Any) -> str:
    """Dense template — keyword-first, minimal filler."""
    goal = _clamp_goal(primary_goal)
    return (
        f"{SCRATCHPAD_HEADER}\n"
        f"- **Goal:** {goal}\n"
        f"- **Phase:** explore\n\n"
        "### KNOW\n"
        "- **Facts:** —\n"
        "- **Faults:** —\n\n"
        "### NEXT\n"
        "- [ ] —\n"
        "- [ ] —"
    )


def refresh_scratchpad_goal(scratchpad: str, new_goal: Any) -> str:
    """Rewrite ``**Goal:**`` to *new_goal* while preserving ``Facts`` and ``Faults``."""
    clean = _clamp_goal(new_goal)
    base = (scratchpad or "").strip()
    if not base:
        return default_scratchpad(clean)
    if _GOAL_LINE_RE.search(base):
        return _GOAL_LINE_RE.sub(lambda m: f"{m.group(1)} {clean}", base, count=1)
    if base.startswith(SCRATCHPAD_HEADER) or base.startswith(SCRATCHPAD_MARKERS[1]):
        lines = base.splitlines()
        return "\n".join([lines[0], f"- **Goal:** {clean}", *lines[1:]])
    return f"{SCRATCHPAD_HEADER}\n- **Goal:** {clean}\n\n{base}"


def inherit_scratchpad_for_child(parent_scratchpad: str, child_goal: Any) -> str:
    """Carry parent facts/faults into a delegated child while anchoring Goal and resetting NEXT."""
    updated = refresh_scratchpad_goal(parent_scratchpad, child_goal)
    next_block = "### NEXT\n- [ ] Complete delegated brief\n- [ ] —"
    cleaned = _NEXT_SECTION_RE.sub("", updated)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).rstrip()
    return f"{cleaned}\n\n{next_block}"


def ensure_scratchpad_initialized(agent: Any, primary_goal: Any) -> None:
    """Create or reload the session scratchpad once when edge mode is on."""
    if not getattr(agent, "edge_mode", False):
        return
    existing = (getattr(agent, "_edge_scratchpad", None) or "").strip()
    if existing:
        return
    sid = getattr(agent, "session_id", None) or ""
    if sid:
        try:
            stored = _read_stored_scratchpad(agent, sid)
        except Exception:
            logger.debug("load edge scratchpad failed", exc_info=True)
            stored = None
        if stored and str(stored).strip():
            agent._edge_scratchpad = str(stored)
            from agent.edge_fault_damper import resync_edge_failed_signatures

            resync_edge_failed_signatures(agent)
            return
    agent._edge_scratchpad = default_scratchpad(primary_goal)
    persist_edge_scratchpad_now(agent)


def format_edge_working_memory_injection(scratchpad: str) -> str:
    """Formatted per-turn working-memory block (no trailing newline so ``.strip()`` matches byte-for-byte)."""
    body = (scratchpad or "").strip()
    if not body:
        body = default_scratchpad("(user msg)")
    return (
        "<!-- edge_wm -->\n"
        "### EDGE_WM\n"
        f"Sync: echo full block from `{SCRATCHPAD_HEADER}` in assistant when edited.\n\n"
        f"{body}"
    )


def begin_edge_turn_injection(agent: Any) -> None:
    """Freeze the formatted scratchpad injection block for the current user turn.

    Live ``_edge_scratchpad`` may still mutate mid-turn (assistant absorb, fault
    damper lines, compaction deltas). Freezing the exact block keeps the wire
    prefix byte-stable across tool rounds and matches the persisted ``api_content``
    sidecar on replay.
    """
    if not getattr(agent, "edge_mode", False):
        agent._edge_scratchpad_turn_injection = ""
        return
    scratch = getattr(agent, "_edge_scratchpad", "") or ""
    agent._edge_scratchpad_turn_injection = format_edge_working_memory_injection(scratch)


def edge_turn_injection_block(agent: Any) -> str:
    """Return the turn-frozen formatted injection block, or ``""`` when edge mode is off."""
    if not getattr(agent, "edge_mode", False):
        return ""
    frozen = getattr(agent, "_edge_scratchpad_turn_injection", None)
    if isinstance(frozen, str):
        return frozen
    return format_edge_working_memory_injection(getattr(agent, "_edge_scratchpad", "") or "")


def _facts_needle_order(scratchpad: str) -> str:
    for n in ("**Facts:**", "**Validated Facts:**"):
        if n in (scratchpad or ""):
            return n
    return "**Facts:**"


def _faults_needle_order(scratchpad: str) -> str:
    for n in ("**Faults:**", "**Faults & Blockers:**"):
        if n in (scratchpad or ""):
            return n
    return "**Faults:**"


def _insert_bullet_after_needle(scratchpad: str, needle: str, bullet_line: str) -> str:
    """Insert ``bullet_line`` on the line directly after the line containing *needle*.

    Strips a lone placeholder dash (``—`` / ``-``) on the header line and never
    splices mid-line or creates duplicate section headers on empty input.
    """
    base = scratchpad if (scratchpad or "").strip() else default_scratchpad("?")
    pos = base.find(needle)
    if pos == -1:
        return base.rstrip() + "\n\n" + needle + "\n" + bullet_line
    line_end = base.find("\n", pos + len(needle))
    if line_end == -1:
        line_end = len(base)
    tail = base[pos + len(needle) : line_end]
    prefix = base[: pos + len(needle)] + ("" if tail.strip() in ("", "—", "-") else tail)
    suffix = base[line_end:]
    return prefix + "\n" + bullet_line + suffix


def append_auto_fault_blocker(
    scratchpad: str,
    tool_name: str,
    sig: str,
    err_preview: str,
) -> str:
    """Insert an auto fault line under ``**Faults:**`` (legacy ``**Faults & Blockers:**``)."""
    preview = re.sub(r"[\r\n]+", " ", err_preview or "").strip()
    preview = re.sub(r"\[sig:", "[sig_:", preview, flags=re.IGNORECASE)
    if len(preview) > 240:
        preview = preview[:237] + "..."
    bullet_line = f"- [auto] `{tool_name}` [sig:{sig}] err:{preview or '?'}"
    base = scratchpad if (scratchpad or "").strip() else default_scratchpad("?")
    return _insert_bullet_after_needle(base, _faults_needle_order(base), bullet_line)


def merge_focus_topic_with_scratchpad(
    focus_topic: Optional[str],
    scratchpad: str,
) -> Optional[str]:
    """Blend manual /compress focus with validated scratchpad guidance."""
    sp = (scratchpad or "").strip()
    if not sp:
        return focus_topic
    if focus_topic and str(focus_topic).strip():
        return f"{focus_topic.strip()}\n\n---\nEDGE_WM:\n{sp}"
    return f"Prioritize EDGE_WM facts:\n{sp}"


def extract_compression_summary_text(messages: Sequence[Any]) -> str:
    """Find the newest compaction summary body in compressed message lists."""
    newest = ""
    prefixes = (SUMMARY_PREFIX, LEGACY_SUMMARY_PREFIX, *_HISTORICAL_SUMMARY_PREFIXES)
    for msg in messages or ():
        if not isinstance(msg, dict):
            continue
        text = normalize_goal_text(msg.get("content"))
        if not text:
            continue
        candidate = ""
        for prefix in prefixes:
            if prefix and prefix in text:
                idx = text.find(prefix) + len(prefix)
                candidate = text[idx:].strip()
                break
        if not candidate:
            continue
        end = candidate.find("--- END OF CONTEXT SUMMARY")
        if end != -1:
            candidate = candidate[:end].strip()
        if candidate:
            newest = candidate
    return newest


def append_compaction_delta_to_scratchpad(scratchpad: str, summary: str) -> str:
    """Append one dense compaction bullet under ``**Facts:**`` / legacy Validated Facts."""
    snippet = re.sub(r"[\r\n]+", " ", (summary or "").strip())
    if len(snippet) > 1200:
        snippet = snippet[:1197] + "..."
    if not snippet:
        return scratchpad or ""
    base = scratchpad if (scratchpad or "").strip() else default_scratchpad("?")
    return _insert_bullet_after_needle(base, _facts_needle_order(base), f"- [cmpct] {snippet}")


def absorb_assistant_scratchpad_update(agent: Any, assistant_text: str) -> None:
    """If the model echoed a full scratchpad block, replace runtime state and resync damper."""
    if not getattr(agent, "edge_mode", False):
        return
    text = (assistant_text or "").replace("\r\n", "\n").replace("\r", "\n")
    match = _SCRATCHPAD_START_RE.search(text)
    if match is None:
        return
    marker = match.group(0)
    extracted = text[match.start() :].strip()
    stop_indices = [
        idx for stop in _STOP_TOKENS
        if (idx := extracted.find(stop, len(marker) + 5)) != -1
    ]
    if stop_indices:
        extracted = extracted[: min(stop_indices)].strip()
    if len(extracted) < len(marker) + 10:
        return
    if len(extracted) > 16_000:
        extracted = extracted[:16_000] + "\n\n…(truncated)"
    from agent.edge_fault_damper import _damper_lock, resync_edge_failed_signatures

    with _damper_lock(agent):
        agent._edge_scratchpad = extracted
        resync_edge_failed_signatures(agent)
        persist_edge_scratchpad_now(agent)


def _parse_edge_budget(raw: Any, default: int = 4000) -> int:
    if isinstance(raw, bool) or raw is None:
        return default
    try:
        num = float(raw) if isinstance(raw, float) else int(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(num):
        return default
    return max(256, int(num))


def _parse_edge_flush_ratio(raw: Any, default: float = 0.82) -> float:
    if isinstance(raw, bool) or raw is None:
        return default
    try:
        ratio = float(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(ratio):
        return default
    return max(0.5, min(0.99, ratio))


def _parse_edge_failure_cap(raw: Any, default: int = 0) -> int:
    if isinstance(raw, bool) or raw is None:
        return default
    try:
        return max(0, int(raw))
    except (TypeError, ValueError, OverflowError):
        return default


def init_edge_agent_state(
    agent: Any,
    agent_section: Any,
    *,
    edge_mode: bool | None = None,
    local_context_budget: int | None = None,
) -> None:
    """Initialize edge-native mode state and tool-result budget on *agent*."""
    section = agent_section if isinstance(agent_section, dict) else {}
    if edge_mode is not None:
        agent.edge_mode = bool(edge_mode)
    else:
        raw_edge = section.get("edge_mode", False)
        agent.edge_mode = raw_edge if isinstance(raw_edge, bool) else is_truthy_value(raw_edge)
    raw_budget = local_context_budget if local_context_budget is not None else section.get("local_context_budget", 4000)
    agent.local_context_budget = _parse_edge_budget(raw_budget, 4000)
    agent._edge_context_flush_ratio = _parse_edge_flush_ratio(section.get("edge_context_flush_ratio", 0.82), 0.82)
    agent._edge_max_consecutive_tool_failures = _parse_edge_failure_cap(
        section.get("edge_max_consecutive_tool_failures", 0), 0,
    )
    agent._edge_consecutive_tool_failures = 0
    agent._edge_scratchpad = ""
    agent._edge_scratchpad_turn_injection = ""
    agent._edge_failed_signatures = set()
    if agent.edge_mode:
        from tools.results import BudgetConfig

        edge_trigger = min(4000, agent.local_context_budget)
        agent._tool_result_budget = BudgetConfig(
            default_result_size=edge_trigger,
            preview_size=min(1500, edge_trigger),
            tool_overrides={"terminal": edge_trigger, "execute_code": edge_trigger},
        )
    else:
        agent._tool_result_budget = None


def resolve_edge_threshold_tokens_cap(agent: Any, configured_cap: Any) -> int | None:
    """Clamp compaction ``threshold_tokens_cap`` for edge mode (no-op when off)."""
    valid_cap: int | None = None
    if configured_cap is not None and not isinstance(configured_cap, bool):
        if not (isinstance(configured_cap, float) and not math.isfinite(configured_cap)):
            try:
                ival = int(configured_cap)
                if ival > 0:
                    valid_cap = ival
            except (TypeError, ValueError, OverflowError):
                valid_cap = None
    if not getattr(agent, "edge_mode", False):
        return valid_cap
    budget = _parse_edge_budget(getattr(agent, "local_context_budget", 4000), 4000)
    ratio = _parse_edge_flush_ratio(getattr(agent, "_edge_context_flush_ratio", 0.82), 0.82)
    edge_cap = max(256, int(budget * ratio))
    return min(valid_cap, edge_cap) if valid_cap is not None else edge_cap


def apply_edge_threshold_cap_to_compressor(agent: Any, cc: Any) -> Any:
    """Apply edge mode's threshold cap through ``ContextCompressor.threshold_tokens_cap``.

    Avoids forcing eager context-length resolution when ``_threshold_tokens`` is still
    deferred (``None``), and clears ``_tail_token_budget`` when re-clamping an already
    resolved compressor so stale tail budgets do not linger.
    """
    if not getattr(agent, "edge_mode", False) or cc is None:
        return cc
    resolved = resolve_edge_threshold_tokens_cap(agent, getattr(cc, "threshold_tokens_cap", None))
    if resolved is not None and hasattr(cc, "threshold_tokens_cap"):
        cc.threshold_tokens_cap = resolved
        if getattr(cc, "_threshold_tokens", None) is not None and hasattr(cc, "_apply_threshold_tokens_cap"):
            cc._apply_threshold_tokens_cap()
            cc._tail_token_budget = None
    return cc


def _edge_mode_head_tail(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = f"\n...[truncated {len(text) - limit} chars (edge_mode)]...\n"
    keep = max(limit - len(marker), 64)
    head = int(keep * 0.65)
    tail = max(keep - head, 0)
    return text[:head] + marker + (text[-tail:] if tail else "")


def edge_mode_truncate_string_tool_result(
    agent: Any,
    result: str,
    *,
    budget: Any = None,
    tool_name: str = "",
) -> str:
    """Cap oversized string tool results in edge mode without corrupting JSON envelopes or spill markers."""
    if not getattr(agent, "edge_mode", False) or not isinstance(result, str):
        return result
    from tools.results import DEFAULT_BUDGET, PERSISTED_OUTPUT_TAG

    if PERSISTED_OUTPUT_TAG in result:
        return result
    resolved_budget = budget
    if resolved_budget is None:
        from agent.edge_fault_damper import edge_tool_result_budget

        resolved_budget = edge_tool_result_budget(agent) or DEFAULT_BUDGET
    raw_limit = resolved_budget.tool_overrides.get(tool_name, resolved_budget.default_result_size)
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, (int, float)) or not math.isfinite(raw_limit):
        return result
    limit = int(raw_limit)
    if limit <= 0 or len(result) <= limit:
        return result
    # Preserve valid JSON for structured tool outputs (terminal, execute_code, etc.).
    stripped = result.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            payload = json.loads(stripped)
        except (json.JSONDecodeError, ValueError, TypeError):
            payload = None
        if isinstance(payload, dict):
            shrunk = dict(payload)
            field_budget = max(limit // 2, 256)
            changed = False
            for key in ("output", "stdout", "stderr", "content", "result", "error"):
                val = shrunk.get(key)
                if isinstance(val, str) and len(val) > field_budget:
                    shrunk[key] = _edge_mode_head_tail(val, field_budget)
                    changed = True
            if changed:
                shrunk.setdefault("edge_truncated", True)
                candidate = json.dumps(shrunk, ensure_ascii=False)
                if len(candidate) <= max(limit, 512):
                    return candidate
            # Fallback if unknown keys hold the bulk: keep valid JSON wrapper.
            return json.dumps(
                {
                    "edge_truncated": True,
                    "original_chars": len(result),
                    "preview": _edge_mode_head_tail(result, max(limit - 128, 256)),
                },
                ensure_ascii=False,
            )
    return _edge_mode_head_tail(result, limit)


def edge_prepare_turn(agent: Any, original_user_message: Any, *, blocked: bool) -> None:
    """Initialize and freeze the turn scratchpad snapshot (or clear when blocked)."""
    if blocked:
        agent._edge_scratchpad_turn_injection = ""
        return
    if getattr(agent, "edge_mode", False):
        ensure_scratchpad_initialized(agent, original_user_message)
        begin_edge_turn_injection(agent)


def edge_refresh_turn_injection_if_compressed(agent: Any, *, compressed: bool, blocked: bool) -> None:
    """Refresh the frozen turn injection after preflight compaction when not blocked."""
    if compressed and not blocked and getattr(agent, "edge_mode", False):
        begin_edge_turn_injection(agent)


def edge_absorb_tool_round(agent: Any, turn_content: str) -> None:
    """Absorb a scratchpad echo from a tool-round assistant message after stripping think blocks."""
    if getattr(agent, "edge_mode", False):
        absorb_assistant_scratchpad_update(agent, agent._strip_think_blocks(turn_content))


def edge_absorb_final_response(agent: Any, final_response: Any, *, promoted: bool) -> None:
    """Absorb a scratchpad echo from a non-promoted final assistant response."""
    if getattr(agent, "edge_mode", False) and not promoted and final_response:
        absorb_assistant_scratchpad_update(agent, final_response)


def edge_compaction_focus_topic(
    agent: Any,
    focus_topic: Optional[str],
    messages: Sequence[Any],
) -> Optional[str]:
    """Blend scratchpad guidance into compaction ``focus_topic`` when anchored."""
    if not getattr(agent, "edge_mode", False):
        return focus_topic
    sp = getattr(agent, "_edge_scratchpad", "") or ""
    if scratchpad_matches_conversation_anchor(sp, messages):
        return merge_focus_topic_with_scratchpad(focus_topic, sp)
    if sp.strip():
        logger.debug(
            "edge scratchpad goal diverged from first user anchor — omitting from compaction focus (session=%s)",
            getattr(agent, "session_id", None) or "none",
        )
    return focus_topic


def edge_apply_post_compaction_scratchpad(
    agent: Any,
    messages_before_compression: Sequence[Any],
    compressed: Sequence[Any],
) -> None:
    """Refresh divergent goal anchor and append post-compaction summary delta."""
    if not getattr(agent, "edge_mode", False):
        return
    sp = getattr(agent, "_edge_scratchpad", "") or ""
    if not scratchpad_matches_conversation_anchor(sp, messages_before_compression):
        anchor = first_user_anchor_text(messages_before_compression)
        if anchor:
            sp = refresh_scratchpad_goal(sp, anchor)
    delta = extract_compression_summary_text(compressed)
    if delta:
        sp = append_compaction_delta_to_scratchpad(sp, delta)
    agent._edge_scratchpad = sp
    persist_edge_scratchpad_now(agent)


def edge_child_init_kwargs(parent_agent: Any, cross_profile: bool) -> dict[str, Any]:
    """Return edge constructor kwargs for a delegated child (isolated across profiles)."""
    if cross_profile:
        return {"edge_mode": None, "local_context_budget": None}
    return {
        "edge_mode": getattr(parent_agent, "edge_mode", None),
        "local_context_budget": getattr(parent_agent, "local_context_budget", None),
    }


def edge_inherit_child_state(child: Any, parent_agent: Any, cross_profile: bool, goal: Any) -> None:
    """Copy same-profile parent edge settings, compressor cap, and anchored scratchpad to *child*."""
    if cross_profile or not getattr(child, "edge_mode", False):
        return
    from agent.edge_fault_damper import resync_edge_failed_signatures

    child._edge_context_flush_ratio = getattr(parent_agent, "_edge_context_flush_ratio", 0.82)
    child._edge_max_consecutive_tool_failures = getattr(parent_agent, "_edge_max_consecutive_tool_failures", 0)
    apply_edge_threshold_cap_to_compressor(child, getattr(child, "context_compressor", None))
    child._edge_scratchpad = inherit_scratchpad_for_child(
        getattr(parent_agent, "_edge_scratchpad", "") or "", goal,
    )
    resync_edge_failed_signatures(child)
