"""The JSON wire: the stdin payload a hook receives and the stdout directive it may return,
translated into the Hermes shape per event (``_parse_response``)."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_DEFAULT_BLOCK_MESSAGE = "Blocked by shell hook."

# kwargs promoted to top-level payload keys; everything else lands under ``extra``.
_TOP_LEVEL_PAYLOAD_KEYS = {"tool_name", "args", "session_id", "parent_session_id"}


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat().replace("+00:00", "Z")


def _payload_fields(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Common stdin/POST payload fields (shared with outbound webhooks); key order is wire order."""
    try:
        cwd = str(Path.cwd())
    except OSError:
        cwd = ""
    from hermes_cli.profiles import get_active_profile_name
    from agent.delegation_context import owned_kanban_task
    extra = {k: v for k, v in kwargs.items() if k not in _TOP_LEVEL_PAYLOAD_KEYS}
    # Resolve in the firing execution before the descendant environment is scrubbed.
    # This is payload metadata, never permission for the hook to act as the worker.
    extra["kanban_task_id"] = owned_kanban_task()
    return {
        "tool_name": kwargs.get("tool_name"),
        "tool_input": kwargs.get("args") if isinstance(kwargs.get("args"), dict) else None,
        "session_id": kwargs.get("session_id") or kwargs.get("parent_session_id") or "",
        "cwd": cwd,
        # Resolved at fire time: a multiplexed gateway's hook script must know which profile fired it.
        "profile": get_active_profile_name(),
        "extra": extra,
    }


def _serialize_payload(event: str, kwargs: dict[str, Any]) -> str:
    """Render the stdin JSON payload; unserialisable values are stringified."""
    return json.dumps({"hook_event_name": event, **_payload_fields(kwargs)}, ensure_ascii=False, default=str)


def _is_json_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except json.JSONDecodeError:
        return False


def _block_message(primary: Any, secondary: Any) -> str:
    """Validated string block message (primary wins), falling back to the default."""
    raw = primary or secondary
    return raw if isinstance(raw, str) and raw else _DEFAULT_BLOCK_MESSAGE

# pre_tool_call dialects in check order — Hermes ``action`` then Claude-Code ``decision`` — as (verb key,
# block-message primary, secondary, modify payload key); both translate to the canonical Hermes shape.
_PRE_TOOL_DIALECTS = (("action", "message", "reason", "args"), ("decision", "reason", "message", "tool_input"))


def _parse_pre_tool_call(data: dict[str, Any]) -> Optional[dict[str, Any]]:
    for verb, primary, secondary, _ in _PRE_TOOL_DIALECTS:
        if data.get(verb) == "block":
            return {"action": "block", "message": _block_message(data.get(primary), data.get(secondary))}
    for verb, _, _, payload in _PRE_TOOL_DIALECTS:
        if data.get(verb) == "modify" and isinstance(data.get(payload), dict):
            return {"action": "modify", "args": data[payload]}
    # Hermes-only escalation to the human-approval gate (#92553). Claude-Code's ``decision:
    # approve`` means auto-ALLOW, so it is deliberately not mapped onto this.
    if data.get("action") == "approve":
        directive: dict[str, Any] = {"action": "approve"}
        for key in ("message", "rule_key"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                directive[key] = value.strip()
        return directive
    return None


def _parse_pre_verify(data: dict[str, Any]) -> Optional[dict[str, Any]]:
    # "continue" (Hermes) / "block" (Claude-Code Stop) both mean keep going; no message is a no-op.
    action = str(data.get("action") or data.get("decision") or "").strip().lower()
    message = data.get("message") or data.get("reason")
    if action in {"continue", "block"} and isinstance(message, str) and message.strip():
        return {"action": "continue", "message": message.strip()}
    return None


def _parse_context(data: dict[str, Any]) -> Optional[dict[str, Any]]:
    context = data.get("context")
    return {"context": context} if isinstance(context, str) and context.strip() else None


def _parse_pre_llm_call(data: dict[str, Any]) -> Optional[dict[str, Any]]:
    # A turn veto before any inference request, in either dialect (as for pre_tool_call); else context.
    for verb, primary, secondary, _ in _PRE_TOOL_DIALECTS:
        if data.get(verb) == "block":
            return {"action": "block", "message": _block_message(data.get(primary), data.get(secondary))}
    return _parse_context(data)

_RESPONSE_PARSERS: dict[str, Callable[[dict[str, Any]], Optional[dict[str, Any]]]] = {
    "pre_tool_call": _parse_pre_tool_call, "pre_verify": _parse_pre_verify, "pre_llm_call": _parse_pre_llm_call,
}


def _lower_permission(verdict: Any, reason: Any, updated: Any) -> dict[str, Any]:
    """A permission verdict (``deny``/``ask``/``allow``) in the flat dialect: ``deny`` blocks, ``ask``
    is "route to the human" (the Hermes approval-gate escalation), ``allow`` is a no-op (hooks never
    auto-allow, same ruling as the flat ``decision: approve``) unless it carries a rewrite."""
    if verdict == "deny":
        return {"decision": "block", "reason": reason}
    if verdict == "ask":
        return {"action": "approve", "message": reason}
    return {"decision": "modify", "tool_input": updated} if isinstance(updated, dict) else {}


def _lowered_directives(event: str, data: dict[str, Any]) -> list[dict[str, Any]]:
    """Every directive the reply carries in either foreign shape, each read on its own."""
    nested = data.get("hookSpecificOutput")
    nested = nested if isinstance(nested, dict) else {}
    reason = data.get("agent_message") or data.get("user_message") or data.get("stopReason")
    found = [
        _lower_permission(nested.get("permissionDecision"), nested.get("permissionDecisionReason"),
                          nested.get("updatedInput")),
        _lower_permission(data.get("permission"), reason, data.get("updated_input")),
    ]
    if nested.get("decision") == "block":  # Stop / SubagentStop nested form
        found.append({"decision": "block", "reason": nested.get("reason")})
    if event == "pre_llm_call" and data.get("continue") is False:
        found.append({"decision": "block", "reason": reason})
    if event == "pre_verify" and isinstance(data.get("followup_message"), str) and data["followup_message"].strip():
        found.append({"action": "continue", "message": data["followup_message"]})
    return [d for d in found if d]


# Most severe first. One table ranks every directive a reply carries, Hermes-native ones included.
_DIRECTIVE_RANK = ("block", "approve", "continue", "modify")
_FOREIGN_KEYS = frozenset({"hookSpecificOutput", "permission", "agent_message", "user_message", "updated_input",
                           "additional_context", "continue", "followup_message", "stopReason"})


def _directive_rank(directive: dict[str, Any]) -> int:
    verb = directive.get("action") or directive.get("decision")
    return _DIRECTIVE_RANK.index(verb) if verb in _DIRECTIVE_RANK else len(_DIRECTIVE_RANK)


def _call_rule_key(kwargs: dict[str, Any]) -> str:
    """Approval grain of one tool call: the tool and its exact arguments."""
    args = json.dumps(kwargs.get("args"), sort_keys=True, ensure_ascii=False, default=str)
    return f"{kwargs.get('tool_name')}:call:{hashlib.sha256(args.encode('utf-8', 'surrogatepass')).hexdigest()[:16]}"


def _flatten_reply_dialects(event: str, data: dict[str, Any], call_key: str = "") -> dict[str, Any]:
    """Lower the two other agent-hook reply shapes onto the flat dialect the parsers read.

    The nested shape: ``{"hookSpecificOutput": {"permissionDecision", "permissionDecisionReason",
    "updatedInput", "additionalContext"}}`` (Stop: nested ``decision: block``). The flat permission shape
    uses its own keys: ``{"permission", "agent_message", "user_message", "updated_input"}``, ``additional_context``,
    ``continue: false`` to refuse a submitted prompt, and a stop hook's ``followup_message`` to keep going.
    A reply mixing shapes yields exactly one directive: the most severe of every directive it carries
    (block > approval escalation > continue > modify), Hermes-native ones included; a tie goes to the
    Hermes directive so its own fields (``message``, ``rule_key``, ``args``) survive. Contexts are kept.
    The other shapes have no ``rule_key``, so their ask takes ``call_key``: a session or always answer
    covers that exact call, never every later ask on the tool."""
    if not _FOREIGN_KEYS & data.keys():
        return data
    native = _RESPONSE_PARSERS.get(event, _parse_context)({k: v for k, v in data.items() if k not in _FOREIGN_KEYS})
    # Native first: on a tie the reply's own directive (with its message, rule_key, args) wins.
    candidates = ([native] if native and _directive_rank(native) < len(_DIRECTIVE_RANK) else []) + _lowered_directives(event, data)
    # Only actionable pre_verify directives may outrank a valid keep-going request.
    # An ask or a message-less Stop block would otherwise suppress it altogether.
    if event == "pre_verify":
        candidates = [d for d in candidates if _parse_pre_verify(d) is not None]
    best = min(candidates, key=_directive_rank, default={})
    winner = {k: v for k, v in best.items() if k != "context"}
    if call_key and best is not native and best.get("action") == "approve":
        winner["rule_key"] = call_key
    nested = data.get("hookSpecificOutput")
    contexts = [c for c in ((native or {}).get("context"),
                            nested.get("additionalContext") if isinstance(nested, dict) else None,
                            data.get("additional_context")) if isinstance(c, str) and c.strip()]
    return {**winner, "context": "\n\n".join(contexts)} if contexts else winner


def _parse_response(event: str, stdout: str, call_key: str = "") -> Optional[dict[str, Any]]:
    """Translate stdout JSON into a Hermes wire-shape dict, or ``None``."""
    stdout = (stdout or "").strip()
    if not stdout:
        return None
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        logger.warning("shell hook stdout was not valid JSON (event=%s): %s", event, stdout[:200])
        return None
    if not isinstance(data, dict):
        return None
    return _RESPONSE_PARSERS.get(event, _parse_context)(_flatten_reply_dialects(event, data, call_key))
