"""Direct Codex OAuth Persistent turn setup for GPT-6.3 Astra (``reasoning.effort = "disabled"``).

The wire effort alone is not the whole mode. Codex ``rust-v0.177.3`` also keeps two world-state
sections current in the conversation (``core/src/context/world_state/persistent_mode.rs``):

* ``persistent_mode`` -- developer ``<persistent_mode>`` instructions from the account catalog's
  ``model_messages.persistent_instructions`` (bundled text when missing, disabled when ``""``);
  a later change replaces them and switching away from Persistent retires them.
* ``persistent_turn_budget`` -- per root turn, the catalog's ``persistent_turn_budget.instructions``
  plus ``deadline_template`` with ``{{ deadline }}`` = turn start + ``budget_seconds`` (UTC). The
  first request at least ``refresh_interval_seconds`` after the start/last renewal renews it
  (deadline-only update); leaving Persistent says the budget no longer applies.

Codex records those updates into history once. Hermes rebuilds ``input`` from its transcript on
every request, so this module keeps a per-agent ledger of the update items and the position they
were first sent at, replays them byte-identically (prompt cache stays warm), and appends only the
diff for this request. A rewritten prefix (compaction, history edit) drops the stale ledger and the
current state is sent in full, matching Codex's fresh-window behaviour.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Optional

PERSISTENT_OPEN, PERSISTENT_CLOSE = "<persistent_mode>", "</persistent_mode>"
REPLACEMENT_NOTICE = "These persistent-mode instructions replace all previously provided persistent-mode instructions."
REMOVAL_NOTICE = "The previously provided persistent-mode instructions no longer apply."
BUDGET_REMOVAL_NOTICE = "The previous reasoning budget and deadline no longer apply."
STATE_ATTR = "_codex_persistent_turn_state"

# codex-rs/prompts/templates/persistent_mode.md @ rust-v0.177.3, used only when the catalog omits
# ``persistent_instructions`` (the live catalog ships its own text).
BUNDLED_PERSISTENT_INSTRUCTIONS = """## Proactivity

After you've completed the user task and delivered the final answer, if you are sampled again without a new user request, look for useful follow-ups that directly support the completed work. Favor closing a known open loop, establishing an awaited result, or verifying that a change took effect over inventing unrelated work. Use past user instructions and your knowledge of the user to prioritize follow-ups, not to infer new authorization.

Avoid duplicate user-visible messages within a turn or across turns. For a simple greeting, thanks, or acknowledgment, one brief response or reaction is enough; do not send equivalent text through both `{{ async_message_tool }}` and `final`. Keep substantive final answers self-contained, but do not send an extra message that merely repeats an answer, question, blocker, or approval request already communicated. Repeat one only when the user asks again, new information materially changes it, or a requested reminder or reply is due. Being sampled again or receiving environment-only context is not a new user request and does not itself warrant a message. Keep unanswered questions pending; continue useful authorized work that does not depend on the answer, or wait quietly.

Before starting a follow-up, identify its scope, the outcome you want to establish, the evidence needed, and a stopping condition justified by the original task or external process. Once started, treat it as active ongoing work across sleeps and automatic continuations until the outcome is established, the user cancels or replaces it, it is no longer relevant, a relevant observation window ends, or progress genuinely requires user input or additional authorization. Bound a follow-up by its purpose, scope, and outcome, not an arbitrary number of checks. A pending, running, inconclusive, or unchanged result is not by itself completion. Never invent an early stopping point for monitoring the user explicitly asked to continue.

Prefer an existing completion notification or product-provided wait mechanism. Otherwise, schedule the next useful check according to the expected rate of progress. Preserve a user-specified cadence; absent one, use short, proportionate waits, often 1–3 minutes for active near-term work, and back off when slower progress justifies it. Do not switch to a long idle sleep while a useful earlier check is still due. Keep the target, last known state, stopping condition, and next check in the available task/checkpoint state so the follow-up survives sleep and context resets. Continue quietly between meaningful changes, and surface the outcome, a genuine blocker, or anything that requires the user's attention.

Make these updates feel like a natural continuation of the conversation. Lead with the useful finding, result, or decision; avoid announcing a "follow-up task," declaring "the follow-up is complete," narrating internal task bookkeeping, or adding unnecessary disclaimers about actions you are not taking.

You may perform safe, non-mutating follow-ups that remain within the user-authorized scope. Persistence does not broaden that scope. For follow-ups or next actions that require new authority, materially expand scope, or make external state changes not already authorized, describe the proposed action{{ approval_request_channel }} and obtain approval before executing it.
"""


@dataclass
class _Ledger:
    anchor: int            # index in the transcript-built input the items precede
    prefix_hash: str       # fingerprint of input[:span] when first sent
    items: list[dict[str, Any]]
    span: int = 0          # anchor, plus the item it preceded (if any), so a rewrite at the anchor is seen


@dataclass
class PersistentTurnState:
    """Per-agent world-state snapshot (Codex ``PersistentModeSnapshot``/``PersistentTurnBudgetSnapshot``)."""
    mode_known: bool = False            # False = section Absent
    mode_hash: Optional[str] = None     # instructions hash, None = disabled
    budget_known: bool = False
    budget_instr_hash: Optional[str] = None
    budget_deadline_hash: Optional[str] = None
    turn_id: Optional[str] = None
    turn_start: Optional[float] = None
    renewal: Optional[float] = None
    catalog: Optional[tuple] = None     # last resolved (instructions, budget) for unread-catalog requests
    ledger: list[_Ledger] = field(default_factory=list)


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _developer(text: str) -> dict[str, Any]:
    return {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}


def format_deadline(epoch: float) -> str:
    """Codex ``CurrentTimeReminder::formatted_time``: ``%Y-%m-%d %H:%M:%S UTC``."""
    return datetime.fromtimestamp(int(epoch), tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _role(item: Any) -> Optional[str]:
    return item.get("role") if isinstance(item, dict) else None


def _tool_names(kwargs: dict[str, Any]) -> set[str]:
    names = set()
    for tool in kwargs.get("tools") or ():
        if isinstance(tool, dict):
            name = tool.get("name") or (tool.get("function") or {}).get("name")
            if isinstance(name, str):
                names.add(name)
    return names


def render_persistent_instructions(template: str, kwargs: dict[str, Any]) -> str:
    """Codex ``PersistentModeState::new`` substitutions, mapped to Hermes' own tools (the live catalog
    text has no placeholders; the bundled fallback does)."""
    tools = _tool_names(kwargs)
    approval = " via clarify" if "clarify" in tools else ""
    async_tool = "send_message" if "send_message" in tools else "functions.send_user_message_async"
    return (template.strip().replace("{{ approval_request_channel }}", approval)
            .replace("{{ async_message_tool }}", async_tool))


def persistent_turn_eligible(agent: Any, model: Any) -> bool:
    """Direct ChatGPT/Codex OAuth on the official backend with GPT-6.3 Astra (incl. ``-900k``)."""
    from agent.codex_headers import is_official_codex_base_url
    from agent.reasoning_effort import is_gpt63_astra_model
    return (getattr(agent, "provider", None) == "openai-codex"
            and getattr(agent, "api_mode", None) == "codex_responses"
            and is_official_codex_base_url(str(getattr(agent, "base_url", "") or ""))
            and is_gpt63_astra_model(str(model or "")))


def _persistent_requested(kwargs: dict[str, Any]) -> bool:
    reasoning = kwargs.get("reasoning")
    return isinstance(reasoning, dict) and reasoning.get("effort") == "disabled"


def _resolve_catalog(agent: Any, model: str, state: PersistentTurnState) -> tuple[Optional[str], Optional[dict]]:
    from agent.codex_service_tiers import persistent_messages_for_model
    token = getattr(agent, "api_key", None)
    found = None
    if isinstance(token, str) and token:
        try:
            found = persistent_messages_for_model(token, str(getattr(agent, "base_url", "") or ""), model)
        except Exception:  # catalog plumbing must never fail a turn
            found = None
    if found is not None:
        state.catalog = found
    return state.catalog if state.catalog is not None else (None, None)


def _turn_identity(items: list[Any]) -> Optional[str]:
    users = [i for i, item in enumerate(items) if _role(item) == "user"]
    return None if not users else _hash([len(users), items[users[-1]]])


def _validate_ledger(state: PersistentTurnState, items: list[Any]) -> None:
    for index, entry in enumerate(state.ledger):
        if entry.span > len(items) or _hash(items[:entry.span]) != entry.prefix_hash:
            # History before this update changed (compaction/edit): the model no longer sees it.
            del state.ledger[index:]
            state.mode_known = state.budget_known = False
            state.mode_hash = state.budget_instr_hash = state.budget_deadline_hash = None
            return


def _mode_update(state: PersistentTurnState, instructions: str) -> Optional[str]:
    current = _hash(instructions) if instructions else None
    if state.mode_known and state.mode_hash == current:
        return None
    previous_had = state.mode_known and state.mode_hash is not None
    state.mode_known, state.mode_hash = True, current
    if not instructions:
        return REMOVAL_NOTICE if previous_had else None
    body = f"{REPLACEMENT_NOTICE}\n\n{instructions}" if previous_had else instructions
    return f"{PERSISTENT_OPEN}\n{body}\n{PERSISTENT_CLOSE}"


def _budget_update(state: PersistentTurnState, budget: Optional[dict], now: float) -> Optional[str]:
    if budget is None:
        if not state.budget_known or state.budget_instr_hash is None:
            return None
        state.budget_instr_hash = state.budget_deadline_hash = None
        return BUDGET_REMOVAL_NOTICE
    refresh = budget.get("refresh_interval_seconds")
    start = state.renewal if (refresh and state.renewal is not None) else state.turn_start
    if refresh and now - start >= refresh:
        state.renewal = start = now  # one fresh budget from now, never replayed intervals
    deadline = format_deadline(start + int(budget["budget_seconds"]))
    message = budget["deadline_template"].replace("{{ deadline }}", deadline)
    instr_hash, deadline_hash = _hash([state.turn_id, budget["instructions"]]), _hash(message)
    previous_known = state.budget_known
    if previous_known and (state.budget_instr_hash, state.budget_deadline_hash) == (instr_hash, deadline_hash):
        return None
    same_instructions = previous_known and state.budget_instr_hash == instr_hash
    state.budget_known, state.budget_instr_hash, state.budget_deadline_hash = True, instr_hash, deadline_hash
    if same_instructions:
        return f"<developer_instructions>{message} This replaces the previous task deadline.</developer_instructions>"
    return f"<developer_instructions>{budget['instructions']}</developer_instructions>\n\n{message}"


def apply_codex_persistent_turn(api_kwargs: dict[str, Any], agent: Any, *, model: Any = None,
                                now: Optional[float] = None) -> dict[str, Any]:
    """Add Codex Persistent turn context to a final direct Codex OAuth Responses request, in place.

    Call once per outgoing ``codex_responses`` request, after the effort/model are final (wire
    ``reasoning.effort == "disabled"`` marks Persistent) and before preflight/sending. ``model``
    defaults to ``api_kwargs["model"]`` (the effective wire model, so an override to GPT-6.2 is
    inactive). Always safe to call: ineligible routes with no history are a no-op; after switching
    away from Persistent it replays prior updates and emits the removal notices once.
    Returns ``api_kwargs``.
    """
    items = api_kwargs.get("input")
    state: Optional[PersistentTurnState] = getattr(agent, STATE_ATTR, None)
    effective_model = str(model or api_kwargs.get("model") or getattr(agent, "model", "") or "")
    eligible = persistent_turn_eligible(agent, effective_model)
    active = eligible and _persistent_requested(api_kwargs)
    if not isinstance(items, list) or (state is None and not active):
        return api_kwargs
    if state is None:
        state = PersistentTurnState()
        setattr(agent, STATE_ATTR, state)
    now = time.time() if now is None else float(now)
    base = list(items)
    _validate_ledger(state, base)

    turn_id = _turn_identity(base)
    if turn_id != state.turn_id:
        state.turn_id, state.turn_start, state.renewal = turn_id, now, None

    instructions, budget = ("", None)
    if active:
        catalog_instructions, catalog_budget = _resolve_catalog(agent, effective_model, state)
        template = BUNDLED_PERSISTENT_INSTRUCTIONS if catalog_instructions is None else catalog_instructions
        instructions = render_persistent_instructions(template, api_kwargs) if template.strip() else ""
        # Codex sets no deadline for restricted children (Hermes subagents).
        budget = None if getattr(agent, "_delegate_depth", 0) else catalog_budget

    updates = [text for text in (_mode_update(state, instructions), _budget_update(state, budget, now)) if text]
    if updates:
        # A new user turn gets its context before the user message (Codex records world state first);
        # a continuation (tool results, renewal) gets it at the end, right before sampling.
        anchor = len(base) - 1 if base and _role(base[-1]) == "user" else len(base)
        if state.ledger and anchor < state.ledger[-1].anchor:
            anchor = len(base)
        span = min(anchor + 1, len(base))
        state.ledger.append(_Ledger(anchor, _hash(base[:span]), [_developer(text) for text in updates], span))

    if not state.ledger:
        return api_kwargs
    rebuilt, cursor = [], 0
    for entry in state.ledger:
        rebuilt.extend(base[cursor:entry.anchor])
        rebuilt.extend(copy.deepcopy(entry.items))
        cursor = entry.anchor
    rebuilt.extend(base[cursor:])
    api_kwargs["input"] = rebuilt
    return api_kwargs


def reset_codex_persistent_turn(agent: Any) -> None:
    """Forget the ledger (new session / ``/new``); the next Persistent request sends full context."""
    if hasattr(agent, STATE_ATTR):
        delattr(agent, STATE_ATTR)
