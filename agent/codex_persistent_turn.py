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
every request, so this module keeps a per-session ledger of the update items and the position they
were first sent at, replays them byte-identically (prompt cache stays warm), and appends only the
diff for this request. The ledger is durable session data (``state_meta`` key
``codex.persistent_turn.v1.<session_id>``), so an evicted/rebuilt agent -- a reasoning change through
``session.mutate`` evicts the cached agent, as does resume -- still replays what was sent and still
sends the removal notices when leaving Persistent. Only texts this module generates are restored. A rewritten prefix (compaction or history edit) drops
the stale ledger and resends current state in full.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, NamedTuple, Optional

PERSISTENT_OPEN, PERSISTENT_CLOSE = "<persistent_mode>", "</persistent_mode>"
REPLACEMENT_NOTICE = "These persistent-mode instructions replace all previously provided persistent-mode instructions."
REMOVAL_NOTICE = "The previously provided persistent-mode instructions no longer apply."
BUDGET_REMOVAL_NOTICE = "The previous reasoning budget and deadline no longer apply."
STATE_ATTR = "_codex_persistent_turn_state"
SAVED_ATTR = "_codex_persistent_turn_saved"
# The saved state from before the updates of a request the endpoint has not answered yet.
UNSENT_ATTR = "_codex_persistent_turn_unsent"
# How many ledger updates the request built last carries (a Responses request; other modes never pass here).
_BUILT_ATTR = "_codex_persistent_turn_built"
# The session whose saved row this agent looked for and did not find.
_NO_ROW_ATTR = "_codex_persistent_turn_no_row"
META_PREFIX = "codex.persistent_turn.v1."
# True on the agent while it builds its iteration-limit summary request.
SUMMARY_ATTR = "_iteration_summary_request"
# ``failure_reason`` of a turn that ended because the endpoint refused Persistent.
PERSISTENT_REJECTED = "persistent_rejected"
PERSISTENT_REJECTED_NOTICE = ("The endpoint rejected Persistent reasoning, so it was turned off for this chat. "
                              "Send the message again to run it at the chat's normal reasoning effort.")
# Added when the profile's own configured effort is Persistent: turning it off for one chat is not enough.
PERSISTENT_PROFILE_NOTICE = ("This profile's own setting is Persistent (agent.reasoning_effort in its config.yaml), "
                             "so every new chat is refused once in the same way until that setting is changed.")
# A refusal of the reasoning setting beyond the wordings ``agent.error_classifier`` knows: the wire effort
# named as a level or an effort ('level "disabled" not supported, valid levels: low, ...'), the levels the
# endpoint does accept, ``reasoning.effort``, reasoning that "cannot be disabled". Never the bare word
# ("image input is disabled") nor a history item typed ``reasoning``. "Valid levels" and the field's name
# count only next to reasoning wording of their own (a level, the effort, the field being unsupported): a
# tool of the request can have a ``reasoning_effort`` parameter, and a schema error quotes that name.
_EFFORT_REFUSAL = re.compile(
    r'\blevel\W{0,4}disabled\b|\beffort\b[^.\n]{0,40}\bdisabled\b|\bdisabled\b[^.\n]{0,40}\beffort\b'
    r'|valid reasoning levels|\b(?:reasoning|effort)\b[^\n]{0,60}\bvalid levels\b'
    r'|\bvalid levels\b[^\n]{0,60}\b(?:reasoning|effort)\b'
    r'|reasoning[ ._]effort[^\n]{0,60}\b(?:levels?|disabled)\b|\b(?:levels?|disabled)\b[^\n]{0,60}reasoning[ ._]effort'
    r'|\breasoning[ .]effort\b[^\n]{0,60}(?:not supported|unsupported|not allowed|invalid)'
    r'|(?:not supported|unsupported|not allowed|invalid)[^\n]{0,60}\breasoning[ .]effort\b'
    r'|\breasoning\b[^.\n]{0,60}cannot be disabled'
    r'|\breasoning\.experimental\b')  # the public Responses field Persistent is sent in

# Used only on an unavailable catalog. Do not advertise tools the client may not have.
BUNDLED_PERSISTENT_INSTRUCTIONS = """## Proactivity
Keep working on the requested task until it is complete, blocked, or the user stops it.
Check the result before finishing. Ask for authorization{{ approval_request_channel }} when required.
A longer task budget does not authorize unrelated work or additional actions."""


@dataclass
class _Ledger:
    anchor: int            # index in the transcript-built input the items precede
    prefix_hash: str       # fingerprint of input[:span] when first sent
    items: list[dict[str, Any]]
    span: int = 0          # anchor, plus the item it preceded (if any), so a rewrite at the anchor is seen


@dataclass
class PersistentTurnState:
    """Per-agent world-state snapshot (Codex ``PersistentModeSnapshot``/``PersistentTurnBudgetSnapshot``)."""
    session_id: Optional[str] = None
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
    measured: int = 0                   # leading ledger entries the provider's current usage reading includes
    # entries an answered request carried, until its usage reading is recorded (:func:`reading_recorded`)
    pending: Optional[int] = None


class ProjectedRequest(NamedTuple):
    """A request dispatch may build, and its updates that the token pressure leaves out."""
    body: dict[str, Any]
    unmeasured: list[dict[str, Any]]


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


# Match only the hint, not the surrounding sentence: it can contain the deadline.
_CLOCK_HINT = (
    r"\b(?:[Yy]ou can )?(?:[Uu]se|[Cc]heck) clock\.curr_time\b"
    r"(?: to check current time after long periods of thinking| to see what is left| before you stop)?"
)


def _clock_wording(text: str, kwargs: dict[str, Any]) -> str:
    """Adapt clock hints once when the update enters the ledger. Replays send the stored text."""
    if "clock.curr_time" not in text or any(
            isinstance(tool, dict) and tool.get("type") == "clock" for tool in kwargs.get("tools") or ()):
        return text
    if "terminal" in _tool_names(kwargs):
        return text.replace("use clock.curr_time", "run `date -u`").replace("clock.curr_time", "`date -u`")

    # Inline hints take their leading separator, leaving the sentence punctuation intact.
    text = re.sub(r"(?:[;,] *| and )" + _CLOCK_HINT, "", text)
    text = re.sub(r" ?" + _CLOCK_HINT + r"(?:[;,] *|[.!?]?)", "", text)
    return text.replace("clock.curr_time", "")


# Codex app tools the mode text tells the model to call. Hermes has none of them, and a model told to call one
# spends steps looking for it.
_CODEX_ONLY_TOOLS = ("update_up_next", "send_message_to_user_async", "send_user_message_async")


def _tools_wording(text: str, kwargs: dict[str, Any]) -> str:
    """Say in the mode text which of the tools it names this request lacks and what to do instead. Like the clock
    wording, decided once when the update enters the ledger; replays send the stored text."""
    tools = _tool_names(kwargs)
    missing = [f"`{name}`" for name in _CODEX_ONLY_TOOLS if name in text and name not in tools]
    if not missing or not text.endswith(PERSISTENT_CLOSE):
        return text
    note = (f"This app has no {' or '.join(missing)} tool: skip those steps, do not look for them, and share "
            "progress as commentary.")
    if "terminal" in tools:
        note += " To sleep between checks, run `sleep` in a foreground `terminal` call with a timeout that covers it."
    return f"{text.removesuffix(PERSISTENT_CLOSE)}\n## This app\n\n{note}\n{PERSISTENT_CLOSE}"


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


def ordinary_reasoning(model: Any) -> Optional[dict]:
    """The ordinary effort of a chat on ``model`` (``ordinary_reasoning_config`` of the profile's config);
    unset, the route's own default, when that config cannot be read."""
    try:
        from hermes_cli.config import load_config_readonly
        from hermes_cli.reasoning_persistent import ordinary_reasoning_config
        return ordinary_reasoning_config(load_config_readonly(), model)
    except Exception:  # an unreadable config must not keep the level
        logging.getLogger(__name__).debug("Could not resolve the ordinary reasoning effort", exc_info=True)
        return None


def _side_agent(agent: Any) -> bool:
    """Not the chat's own agent: a delegated subagent, a fork of the chat (the background review, a ``/btw`` side
    question, a plugin's fork or side question: every fork names its origin on its agent). A turn Hermes starts in
    the chat itself (a finished delegation, a notification, a wake-up) names no origin on the agent."""
    depth, origin = getattr(agent, "_delegate_depth", 0), getattr(agent, "_turn_origin", None)
    return ((isinstance(depth, int) and depth > 0) or (isinstance(origin, str) and bool(origin))
            or getattr(agent, "side_agent", False) is True  # /bg and the other background agents
            or getattr(agent, "_memory_write_origin", None) == "background_review")  # the skill curator


def _side_request(agent: Any) -> bool:
    """Not the chat's own turn on its own route: any request of a :func:`_side_agent`, a request on a fallback
    provider, the iteration-limit summary."""
    return _side_agent(agent) or any(getattr(agent, flag, False) is True
                                     for flag in (SUMMARY_ATTR, "_provider_fallback_active", "_pre_agent_fallback"))


@contextlib.contextmanager
def iteration_summary_request(agent: Any):
    """While the agent builds its iteration-limit summary request, which is a side request."""
    setattr(agent, SUMMARY_ATTR, True)
    try:
        yield
    finally:
        setattr(agent, SUMMARY_ATTR, False)


def request_reasoning(agent: Any, model: Any = None) -> tuple[Any, bool]:
    """``(reasoning config to send, set aside)`` for the request this agent builds for ``model`` (default:
    its own). With Persistent selected, a side request and a request to a model or route that does not
    offer the level go out at the chat's ordinary effort, never at the route's strongest level
    (``set aside`` is True; the caller keeps it on ``agent._persistent_set_aside``, and
    :func:`apply_codex_persistent_turn` then adds no Persistent items). The selection itself stays: back
    on a route that offers it, the chat's own turns are Persistent again. Every other request sends the
    agent's own config."""
    config = getattr(agent, "reasoning_config", None)
    if not (isinstance(config, dict) and config.get("enabled") is not False
            and str(config.get("effort") or "").strip().lower() == "persistent"):
        return config, False
    model = model or getattr(agent, "model", "")
    from agent.reasoning_effort import route_effort
    offered = route_effort("persistent", getattr(agent, "provider", None), model, getattr(agent, "api_mode", None),
                           getattr(agent, "base_url", None)) == "persistent"
    return (config, False) if offered and not _side_request(agent) else (ordinary_reasoning(model), True)


def _resolve_catalog(agent: Any, model: str, state: PersistentTurnState) -> None:
    """Refresh ``state.catalog`` from the account catalog; an unread one keeps the last good answer."""
    from agent.codex_service_tiers import persistent_messages_for_model
    token = getattr(agent, "api_key", None)
    found = None
    if isinstance(token, str) and token:
        try:
            found = persistent_messages_for_model(token, str(getattr(agent, "base_url", "") or ""), model)
        except (ValueError, OSError, RuntimeError):  # reuse the last good account catalog
            found = None
    if found is not None:
        state.catalog = found


def _turn_identity(items: list[Any], agent: Any = None) -> Optional[str]:
    # The loop's root-turn id survives internal continuation rows (stop-gate nudges, incomplete
    # retries), which are user-role on the wire; counting wire user items would renew the deadline.
    root = getattr(agent, "_current_turn_id", None)
    if isinstance(root, str) and root:
        return _hash(["turn", root])
    users = [i for i, item in enumerate(items) if _role(item) == "user"]
    return None if not users else _hash([len(users), items[users[-1]]])


def _validate_ledger(state: PersistentTurnState, items: list[Any]) -> None:
    for index, entry in enumerate(state.ledger):
        if entry.span > len(items) or _hash(items[:entry.span]) != entry.prefix_hash:
            # History before this update changed (compaction/edit): the model no longer sees it.
            del state.ledger[index:]
            state.measured = min(state.measured, index)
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
    if state.turn_start is None:
        state.turn_start = now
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


def _meta_store(agent: Any) -> Any:
    if getattr(agent, "_persist_disabled", False):
        return None
    db = getattr(agent, "persistence", None) or getattr(agent, "_session_db", None)
    return getattr(db, "state_meta", None)


def _generated_text(text: Any) -> bool:
    return isinstance(text, str) and (text.startswith((PERSISTENT_OPEN, "<developer_instructions>"))
                                      or text in (REMOVAL_NOTICE, BUDGET_REMOVAL_NOTICE))


def _state_to_json(state: PersistentTurnState) -> str:
    data = {k: getattr(state, k) for k in ("session_id", "mode_known", "mode_hash", "budget_known",
                                           "budget_instr_hash", "budget_deadline_hash", "turn_id",
                                           "turn_start", "renewal", "measured", "pending")}
    data["catalog"] = list(state.catalog) if state.catalog is not None else None
    data["ledger"] = [{"anchor": e.anchor, "prefix_hash": e.prefix_hash, "span": e.span,
                       "texts": [i["content"][0]["text"] for i in e.items]} for e in state.ledger]
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def _state_from_json(raw: Optional[str], session_id: Any) -> Optional[PersistentTurnState]:
    """Rebuild a saved state; anything malformed or foreign is ignored (the next request sends full context)."""
    try:
        data = json.loads(raw) if raw else None
        if not isinstance(data, dict) or data.get("session_id") != session_id:
            return None
        ledger = []
        for e in data.get("ledger") or ():
            texts = e["texts"]
            if not (isinstance(e["anchor"], int) and isinstance(e["span"], int) and isinstance(e["prefix_hash"], str)
                    and isinstance(texts, list) and texts and all(_generated_text(t) for t in texts)):
                return None
            ledger.append(_Ledger(e["anchor"], e["prefix_hash"], [_developer(t) for t in texts], e["span"]))
        catalog = data.get("catalog")
        measured = data.get("measured", len(ledger))  # a row saved before this was kept: all included
        pending = data.get("pending")
        if pending is not None and (type(pending) is not int or pending < 0):
            return None
        state = PersistentTurnState(
            session_id=session_id, mode_known=bool(data.get("mode_known")), mode_hash=data.get("mode_hash"),
            budget_known=bool(data.get("budget_known")), budget_instr_hash=data.get("budget_instr_hash"),
            budget_deadline_hash=data.get("budget_deadline_hash"), turn_id=data.get("turn_id"),
            turn_start=data.get("turn_start"), renewal=data.get("renewal"),
            catalog=tuple(catalog) if isinstance(catalog, list) and len(catalog) == 2 else None, ledger=ledger,
            measured=max(0, min(int(measured), len(ledger))), pending=pending)
        for name in ("mode_hash", "budget_instr_hash", "budget_deadline_hash", "turn_id"):
            if getattr(state, name) is not None and not isinstance(getattr(state, name), str):
                return None
        for name in ("turn_start", "renewal"):
            if getattr(state, name) is not None and not isinstance(getattr(state, name), (int, float)):
                return None
        return state
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def _read_state(agent: Any, session_id: Any) -> tuple[Optional[PersistentTurnState], Optional[str], bool]:
    """The session's saved state, the row it came from (``None, None`` without a usable one) and whether the
    store could be read: an outage is not a missing row."""
    store = _meta_store(agent)
    if store is None or not isinstance(session_id, str) or not session_id:
        return None, None, True
    try:
        raw = store.get(META_PREFIX + session_id)
    except Exception:  # a store outage must not fail the request; this request starts fresh
        logging.getLogger(__name__).debug("Could not read Persistent turn state", exc_info=True)
        return None, None, False
    state = _state_from_json(raw, session_id)
    return state, raw if state is not None else None, True


def _session_state(agent: Any, *, load: bool = True) -> tuple[Optional[PersistentTurnState], bool]:
    """This session's live state, and whether its saved row could be read. A rebuilt agent (eviction after a
    reasoning change, resume) picks it up from the saved row, with the undo record of updates not answered yet;
    ``load=False`` leaves the agent as it is."""
    session_id = getattr(agent, "session_id", None)
    state = getattr(agent, STATE_ATTR, None)
    if isinstance(state, PersistentTurnState) and state.session_id == session_id:
        return state, True
    state, raw, readable = _read_state(agent, session_id)
    if state is None or not load:
        return state, readable
    setattr(agent, STATE_ATTR, state)
    setattr(agent, SAVED_ATTR, raw)
    unsent = json.loads(raw).get("unsent") if raw else None
    if isinstance(unsent, str):
        setattr(agent, UNSENT_ATTR, unsent)
    return state, True


def _save_state(agent: Any, state: PersistentTurnState) -> None:
    store = _meta_store(agent)
    if store is None or not isinstance(state.session_id, str) or not state.session_id:
        return
    raw = _state_to_json(state)
    unsent = getattr(agent, "__dict__", {}).get(UNSENT_ATTR)
    if unsent is not None:  # a rebuilt agent can still take the updates back
        raw = json.dumps({**json.loads(raw), "unsent": unsent}, sort_keys=True, separators=(",", ":"))
    if getattr(agent, SAVED_ATTR, None) == raw:
        return
    try:
        store.set(META_PREFIX + state.session_id, raw)
        setattr(agent, SAVED_ATTR, raw)
    except Exception:  # keep the in-memory ledger; the next request retries the write
        logging.getLogger(__name__).debug("Could not save Persistent turn state", exc_info=True)


def _measured(agent: Any, state: PersistentTurnState) -> int:
    """How many leading ledger entries the current usage reading includes: those the request it answered carried,
    however old they are. An answer whose reading was not recorded (refused, truncated, no usage) leaves the old
    reading, and either may be the one in place: the smaller number holds in both cases."""
    measured = state.measured if state.pending is None else min(state.measured, state.pending)
    return min(measured, len(state.ledger))


def _settle_measured(agent: Any, state: PersistentTurnState) -> None:
    state.measured, state.pending = _measured(agent, state), None


def unmeasured_updates(agent: Any, items: Any, *, measured: bool,
                       state: Optional[PersistentTurnState] = None) -> list[dict[str, Any]]:
    """The ledger updates among the request's ``items`` that its token pressure leaves out. A provider reading
    (``measured``) includes those the request it answered carried (:func:`_measured`). A rough figure counts
    transcript rows only."""
    state = state or getattr(agent, STATE_ATTR, None)
    if state is None:
        return []
    return carried_updates([item for entry in state.ledger[_measured(agent, state) if measured else 0:]
                            for item in entry.items], items)


def carried_updates(updates: list[dict[str, Any]], items: Any) -> list[dict[str, Any]]:
    """The ``updates`` the request ``items`` (as sent) carry."""
    if not isinstance(items, list):
        return []
    sent = {part["text"] for item in items if _role(item) == "developer" and isinstance(item.get("content"), list)
            for part in item["content"] if isinstance(part, dict) and isinstance(part.get("text"), str)}
    return [item for item in updates if item["content"][0]["text"] in sent]


def _advance(state: PersistentTurnState, base: list[Any], api_kwargs: dict[str, Any], agent: Any,
             now: float) -> bool:
    """Bring ``state`` up to this request. True when that added updates to its ledger."""
    turn_id = _turn_identity(base, agent)
    if turn_id != state.turn_id:
        state.turn_id, state.turn_start, state.renewal = turn_id, now, None

    instructions, budget = ("", None)
    if _persistent_requested(api_kwargs):
        catalog_instructions, catalog_budget = state.catalog if state.catalog is not None else (None, None)
        template = BUNDLED_PERSISTENT_INSTRUCTIONS if catalog_instructions is None else catalog_instructions
        instructions = render_persistent_instructions(template, api_kwargs) if template.strip() else ""
        # Codex sets no deadline for restricted children (Hermes subagents).
        budget = None if getattr(agent, "_delegate_depth", 0) else catalog_budget

    updates = [text for text in (_mode_update(state, instructions), _budget_update(state, budget, now)) if text]
    if not updates:
        return False
    # A new user turn gets its context before the user message (Codex records world state first);
    # a continuation (tool results, renewal) gets it at the end, right before sampling.
    anchor = len(base) - 1 if base and _role(base[-1]) == "user" else len(base)
    if state.ledger and anchor < state.ledger[-1].anchor:
        anchor = len(base)
    span = min(anchor + 1, len(base))
    rendered = [_developer(_tools_wording(_clock_wording(text, api_kwargs), api_kwargs)) for text in updates]
    state.ledger.append(_Ledger(anchor, _hash(base[:span]), rendered, span))
    return True


def _with_ledger(state: PersistentTurnState, base: list[Any]) -> list[Any]:
    """``base`` with every update of the ledger at the position it was first sent at."""
    rebuilt, cursor = [], 0
    for entry in state.ledger:
        rebuilt.extend(base[cursor:entry.anchor])
        rebuilt.extend(copy.deepcopy(entry.items))
        cursor = entry.anchor
    rebuilt.extend(base[cursor:])
    return rebuilt


def _cached_catalog(agent: Any, model: str) -> tuple[bool, Optional[tuple]]:
    """``(fresh, what _resolve_catalog will find)``, without a fetch. Not fresh: dispatch has to read the catalog
    again. A fresh catalog that does not list the model finds None, and dispatch keeps the last texts."""
    from agent import codex_service_tiers as tiers
    from agent.model_metadata import _codex_oauth_token_fingerprint
    token, base_url = getattr(agent, "api_key", None), str(getattr(agent, "base_url", "") or "")
    if not isinstance(token, str) or not token:
        return False, None
    record = tiers._catalogs.get(_codex_oauth_token_fingerprint(token, base_url))
    if record is None or time.time() - record.fetched_at >= tiers._TTL:
        return False, None
    return True, tiers.persistent_messages_for_model(token, base_url, model)


def project_codex_persistent_turn(api_kwargs: dict[str, Any], agent: Any, *, measured: bool = True,
                                  now: Optional[float] = None) -> Optional[list[ProjectedRequest]]:
    """The requests :func:`apply_codex_persistent_turn` may make of ``api_kwargs``, for pricing them before one is
    built; all of them have to fit. The agent, its ledger and the saved row stay as they are, and the account
    catalog is not fetched. Usually there is one. The ledger's history check failing here adds the largest
    request it can lead to: dispatch still normalises rows (whitespace, merged users), so that does not prove a
    rewrite; if it is one, at least the last update goes.

    None when the added context is unknown: no catalog has been read yet, or the cached one has expired, so
    dispatch reads it again and its texts may come back longer or with a budget added. ``measured`` as in
    :func:`unmeasured_updates`. A caller skips it for a request that :func:`request_reasoning` sets aside."""
    items = api_kwargs.get("input")
    model = str(api_kwargs.get("model") or "")
    if not isinstance(items, list) or not persistent_turn_eligible(agent, model):
        return [ProjectedRequest(api_kwargs, [])]
    state, _readable = _session_state(agent, load=False)
    active = _persistent_requested(api_kwargs)
    if state is None and not active:
        return [ProjectedRequest(api_kwargs, [])]
    state = copy.deepcopy(state) if state is not None else PersistentTurnState(
        session_id=getattr(agent, "session_id", None))
    _settle_measured(agent, state)
    fresh, found = _cached_catalog(agent, model) if active else (True, None)
    if found is not None:
        state.catalog = found
    if active and (not fresh or state.catalog is None):
        return None
    states = [state]
    rewritten = copy.deepcopy(state)
    _validate_ledger(rewritten, items)
    if len(rewritten.ledger) < len(state.ledger):
        rewritten.ledger = copy.deepcopy(state.ledger[:-1])
        rewritten.measured = min(state.measured, len(rewritten.ledger))
        states.append(rewritten)
    now = time.time() if now is None else float(now)
    projected = []
    for possible in states:
        _advance(possible, items, api_kwargs, agent, now)
        body = {**api_kwargs, "input": _with_ledger(possible, items)}
        projected.append(ProjectedRequest(
            body, unmeasured_updates(agent, body["input"], measured=measured, state=possible)))
    return projected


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
    session_id = getattr(agent, "session_id", None)
    setattr(agent, _BUILT_ATTR, 0)
    if state is not None and state.session_id != session_id:
        reset_codex_persistent_turn(agent)
    if not persistent_turn_eligible(agent, effective_model) or getattr(agent, "_persistent_set_aside", False) is True:
        return api_kwargs  # a side request: no Persistent items, and the chat's ledger stays as it is
    active = _persistent_requested(api_kwargs)
    if not isinstance(items, list):
        return api_kwargs
    state, _readable = _session_state(agent)
    if state is None:
        if not active:
            return api_kwargs
        state = PersistentTurnState(session_id=session_id)
        setattr(agent, STATE_ATTR, state)
    _settle_measured(agent, state)  # before the history check below can trim the ledger
    now = time.time() if now is None else float(now)
    base = list(items)
    unsent = None if not active or UNSENT_ATTR in getattr(agent, "__dict__", {}) else _state_to_json(state)
    _validate_ledger(state, base)
    if active:
        _resolve_catalog(agent, effective_model, state)
    if _advance(state, base, api_kwargs, agent, now) and unsent is not None:
        setattr(agent, UNSENT_ATTR, unsent)  # until the endpoint answers, a refusal can take these updates back

    _save_state(agent, state)
    if state.ledger:
        api_kwargs["input"] = _with_ledger(state, base)
        setattr(agent, _BUILT_ATTR, len(state.ledger))
    return api_kwargs


def reset_codex_persistent_turn(agent: Any) -> None:
    """Forget the ledger (new session / ``/new``); the next Persistent request sends full context."""
    for attr in (STATE_ATTR, SAVED_ATTR, UNSENT_ATTR, _BUILT_ATTR, _NO_ROW_ATTR):
        if hasattr(agent, attr):
            delattr(agent, attr)


def request_accepted(agent: Any) -> None:
    """The endpoint answered the request: the updates it first carried are part of the conversation. An
    answer to a request without them (set aside, on another model or route, from a fallback provider) says
    nothing about them: they stay unanswered. Called on every route before the answer's usage is read: the
    usage reading it may give includes the updates this request carried and no others."""
    own = getattr(agent, "__dict__", {})
    carried = own.pop(_BUILT_ATTR, 0)
    if (getattr(agent, "api_mode", None) != "codex_responses" or getattr(agent, "_persistent_set_aside", False) is True
            or any(getattr(agent, flag, False) is True for flag in ("_provider_fallback_active", "_pre_agent_fallback"))):
        carried = 0  # the count, if any, is a lost request's
    session_id = getattr(agent, "session_id", None)
    if STATE_ATTR in own and own[STATE_ATTR].session_id != session_id:
        reset_codex_persistent_turn(agent)
    if STATE_ATTR not in own and (_side_agent(agent) or own.get(_NO_ROW_ATTR, own) == session_id):
        return  # a fork's reading is not the chat's, and most chats never had a ledger
    state, readable = _session_state(agent)
    if state is None:
        if readable:  # an outage is retried on the next answer
            setattr(agent, _NO_ROW_ATTR, session_id)
        return
    if carried:
        own.pop(UNSENT_ATTR, None)
    _settle_measured(agent, state)
    if carried != state.measured:
        state.pending = carried
    _save_state(agent, state)


def reading_recorded(agent: Any) -> None:
    """The answer :func:`request_accepted` saw installed its usage reading: it includes the updates that request
    carried, and no others, whatever its size."""
    state = getattr(agent, "__dict__", {}).get(STATE_ATTR)
    if (not isinstance(state, PersistentTurnState) or state.pending is None
            or state.session_id != getattr(agent, "session_id", None)):
        return
    state.measured, state.pending = min(state.pending, len(state.ledger)), None
    _save_state(agent, state)


def _persistent_request(api_kwargs: Any) -> bool:
    """A request sent as Persistent: wire effort ``disabled`` (Codex OAuth) or ``experimental.persistent``."""
    if not isinstance(api_kwargs, dict):
        return False
    from agent.codex_responses_adapter import is_persistent_reasoning_request
    return _persistent_requested(api_kwargs) or is_persistent_reasoning_request(api_kwargs)


def _refuses_reasoning_setting(error: Any) -> bool:
    """The endpoint explicitly refused the reasoning setting, in every form the refusal arrives in:
    HTTP 400/403/422, or no status (a stream ``error`` frame, a ``response.failed`` body)."""
    if getattr(error, "status_code", None) not in (None, 400, 403, 422):
        return False
    from agent.error_classifier import (
        _REASONING_MANDATORY_PATTERN, _REASONING_PARAM_REJECTION, is_workspace_reasoning_rejection,
    )
    body = getattr(error, "body", None)
    text = " ".join(str(part) for part in (
        error, getattr(error, "message", ""), json.dumps(body, default=str) if body is not None else "")).lower()
    return (is_workspace_reasoning_rejection(text) or _REASONING_MANDATORY_PATTERN in text
            or bool(_REASONING_PARAM_REJECTION.search(text) or _EFFORT_REFUSAL.search(text)))


def _take_back_unsent(agent: Any) -> None:
    """Drop the updates the endpoint never accepted, in memory and in the durable ledger: a chat with no
    accepted Persistent request carries no Persistent text afterwards, any other one replays what was
    accepted and gets the removal notices on its next ordinary request."""
    unsent = getattr(agent, "__dict__", {}).pop(UNSENT_ATTR, None)
    state = _state_from_json(unsent, getattr(agent, "session_id", None)) if isinstance(unsent, str) else None
    if state is not None:
        current, _readable = _session_state(agent)
        if current is not None:  # the usage reading may have changed since the record was made
            state.measured, state.pending = min(_measured(agent, current), len(state.ledger)), None
        setattr(agent, STATE_ATTR, state)
        _save_state(agent, state)


def leave_refused_persistent(agent: Any, error: Any, api_kwargs: Any) -> Optional[tuple[str, str]]:
    """``(notice, the endpoint's own words)`` that end the turn when the endpoint refused the reasoning
    setting of a Persistent request, else None. The caller sends nothing more for this turn (no retry, no
    reasoning recovery, no other effort, no fallback provider). This agent's level becomes the chat's
    ordinary effort; the owner of the chat reads ``failure_reason == PERSISTENT_REJECTED`` and stores the same."""
    if not _persistent_request(api_kwargs) or not _refuses_reasoning_setting(error):
        return None
    _take_back_unsent(agent)
    agent.reasoning_config = ordinary_reasoning(getattr(agent, "model", ""))
    agent.reasoning_user_override = False  # the chat's ordinary effort is nobody's pick: agent.adaptive_reasoning applies
    summarize = getattr(agent, "_summarize_api_error", None)
    detail = str(summarize(error) if callable(summarize) else error)[:300]
    # The route snapshot a fallback turn returns to keeps a level of its own: not the refused one.
    snapshot = getattr(agent, "_primary_runtime", None)
    if isinstance(snapshot, dict) and snapshot.get("reasoning_config") is not None:
        snapshot["reasoning_config"] = dict(agent.reasoning_config) if agent.reasoning_config else None
    notice = PERSISTENT_REJECTED_NOTICE
    if _profile_says_persistent(getattr(agent, "model", "")):
        notice = f"{notice} {PERSISTENT_PROFILE_NOTICE}"
    return notice, detail


def _profile_says_persistent(model: Any) -> bool:
    """The profile's own configured effort for ``model`` is Persistent (unknown reads as no)."""
    try:
        from hermes_cli.config import load_config_readonly
        from hermes_constants import resolve_reasoning_config
        resolved = resolve_reasoning_config(load_config_readonly(), str(model or ""))
    except (OSError, ValueError, TypeError, AttributeError):  # an unreadable config adds no sentence
        return False
    return (isinstance(resolved, dict) and resolved.get("enabled") is not False
            and str(resolved.get("effort") or "").strip().lower() == "persistent")


class _RefusedBody(RuntimeError):
    """A refusal read from a response body, shaped like the SDK's status errors."""

    body: Any = None


def refused_persistent_response(agent: Any, response: Any, api_kwargs: Any) -> Optional[tuple[str, str]]:
    """:func:`leave_refused_persistent` for a refusal that came back as a ``response.failed`` body."""
    if not _persistent_request(api_kwargs):
        return None
    error = getattr(response, "error", None)
    if getattr(response, "status", None) != "failed" or error is None:
        return None
    message = error.get("message") if isinstance(error, dict) else getattr(error, "message", None)
    refusal = _RefusedBody(str(message or error))
    refusal.body = error if isinstance(error, (str, dict)) else {"message": str(message or ""), "error": str(error)}
    return leave_refused_persistent(agent, refusal, api_kwargs)


def refused_persistent_result(refused: tuple[str, str], messages: Any, api_calls: Any) -> dict[str, Any]:
    """The result of a turn that ended on a refused Persistent request (``refused`` from
    :func:`leave_refused_persistent`): failed, not retryable as sent. The reply is the notice alone, so a
    chat platform shows no provider text; the endpoint's own words stay in ``error`` and the log."""
    notice, detail = refused
    return {"final_response": notice, "messages": messages, "api_calls": api_calls, "completed": False,
            "failed": True, "error": f"{notice} ({detail})", "failure_reason": PERSISTENT_REJECTED,
            "failure_retryable": False}


def refused_request_status(error: Any) -> Any:
    """The HTTP status a refused Persistent request came back with, as the request-error hook reports it."""
    return getattr(error, "status_code", None)


def refused_response_status(response: Any) -> Any:
    """The error code of a failed response body that refused a Persistent request, for the same hook."""
    return getattr(getattr(response, "error", None), "code", None)
