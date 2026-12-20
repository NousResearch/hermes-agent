"""Per-tool approval policy: ``approvals.tools`` maps tool rules to allow / ask / deny.

A rule is a tool name or fnmatch glob (``send_message``, ``mcp_gmail_*``), optionally narrowed to one
argument value: ``send_message(target=telegram:*)`` matches only calls whose ``target`` argument
matches the value glob. The argument matches when any value it carries does: the whole (stripped)
text, each element of a list or value of a nested mapping, and for a recipient list such as
``"ok@a.example, Bob <bad@blocked.example>"`` each item and its bare address, so a recipient cannot
hide behind a co-recipient or a display name. A missing argument reads as its handler default
(``send_message`` action ``send``) or as empty.

Enforced at both tool dispatch funnels (``agent.tool_executor._dispatch_authorized_once`` for the agent
loop, ``model_tools._pre_dispatch_guards`` for direct callers: execute_code RPC, connector batches, Tool
Search re-dispatch) on the FINAL arguments, after plugin ``modify`` hooks. The decision is this code's,
never a model's: the smart-approval reviewer is not consulted and no text the model reads can change it.

Three invariants:

- The strictest matching rule decides: deny, then ask, then allow. Specificity never loosens a rule,
  so ``send_message: allow`` next to ``"send_*": ask`` still asks, and a denied target stays blocked
  whatever else matches.
- An ask approval is bound to the exact invocation. The grant key carries a digest of the canonical
  arguments and the prompt shows the redacted arguments plus the rule that asked, so a session/always
  answer for ``send_message(to=alice)`` never covers ``send_message(to=bob)``.
- A policy that cannot be established blocks. A reader or evaluator error, a non-mapping
  ``approvals.tools``, a malformed rule or an unknown verb refuses the call; only an absent or empty
  map means "no policy".
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from email.utils import parseaddr
from typing import Any

logger = logging.getLogger(__name__)

_VERBS = ("allow", "ask", "deny")
_STRICTNESS = {"allow": 0, "ask": 1, "deny": 2}
_DISPLAY_ARGS_CHARS = 600
_TARGETED = re.compile(r"(?P<tool>[^()=]+)\((?P<arg>[A-Za-z_]\w*)=(?P<value>.*)\)")
_RECIPIENT_SEPARATORS = re.compile(r"[,;]")


class ToolPolicyUnavailable(Exception):
    """``approvals.tools`` is configured but cannot be read or understood."""


@dataclass(frozen=True)
class ToolRule:
    """One ``approvals.tools`` entry, parsed once where it enters from config."""

    key: str
    tool: str
    verb: str
    arg: str | None = None
    value: str | None = None

    def matches(self, tool_name: str, args: Any) -> bool:
        if not fnmatch.fnmatchcase(tool_name.lower(), self.tool):
            return False
        if self.arg is None or self.value is None:
            return True
        raw = args.get(self.arg) if isinstance(args, dict) else None
        normalize = _HANDLER_ARG_NORMALIZERS.get((tool_name.lower(), self.arg))
        texts = (normalize(raw),) if normalize else _arg_texts(raw)
        return any(fnmatch.fnmatchcase(text.lower(), self.value) for text in texts)


def _send_message_action(raw: Any) -> str:
    # Mirrors send_message_tool: only these exact values branch; anything else, absent included, sends.
    return raw if raw in ("list", "react", "unreact") else "send"


# How a handler reads an argument, where that differs from its literal value.
_HANDLER_ARG_NORMALIZERS = {("send_message", "action"): _send_message_action}


def _arg_texts(value: Any) -> Iterator[str]:
    """Every text a rule value glob is tried against for one argument value, cheapest first.

    Lazy so a match stops at the first hit: the whole value is serialized once at the top, nested
    items only yield their own texts.
    """
    if value is None:
        yield ""
    elif isinstance(value, str):
        yield from _string_texts(value)
    else:
        yield json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
        yield from _nested_texts(value)


def _nested_texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield from _string_texts(value)
    elif isinstance(value, (dict, list, tuple)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _nested_texts(item)
    elif value is None:
        yield ""
    else:
        yield json.dumps(value, ensure_ascii=False, default=str)


def _string_texts(text: str) -> Iterator[str]:
    yield text
    yield text.strip()
    pieces = _RECIPIENT_SEPARATORS.split(text) if _RECIPIENT_SEPARATORS.search(text) else (text,)
    for item in pieces:
        item = item.strip()
        if not item:
            continue
        yield item
        if "<" in item or "(" in item:  # display name or RFC 5322 comment around the address
            address = parseaddr(item)[1].strip()
            if address:
                yield address


def _parse_rule(key: Any, value: Any) -> ToolRule:
    verb = value.strip().lower() if isinstance(value, str) else value
    if verb not in _VERBS:
        raise ToolPolicyUnavailable(f"approvals.tools[{key!r}] = {value!r} is not one of allow/ask/deny")
    if not isinstance(key, str) or not key.strip():
        raise ToolPolicyUnavailable(f"approvals.tools has an empty or non-text rule {key!r}")
    text = key.strip()
    if "(" not in text and ")" not in text:
        return ToolRule(key=text, tool=text.lower(), verb=verb)
    targeted = _TARGETED.fullmatch(text)
    if targeted is None or not targeted["tool"].strip():
        raise ToolPolicyUnavailable(f"approvals.tools rule {key!r} is not 'tool' or 'tool(argument=glob)'")
    return ToolRule(key=text, tool=targeted["tool"].strip().lower(), verb=verb,
                    arg=targeted["arg"], value=targeted["value"].strip().lower())


def _policy_rules() -> list[ToolRule]:
    from hermes_cli.config import load_config_readonly

    # A parse failure serves the last-known-good config (which still carries the user's policy); a
    # FailedConfigRead of bare defaults only happens when no copy of the file ever parsed, so no
    # policy from it was ever in force.
    raw = (load_config_readonly().get("approvals") or {}).get("tools")
    if raw is None:
        return []
    if not isinstance(raw, dict):
        raise ToolPolicyUnavailable(f"approvals.tools must be a mapping of tool rule -> allow/ask/deny, got {type(raw).__name__}")
    return [_parse_rule(key, value) for key, value in raw.items()]


def evaluate_tool_policy(tool_name: str, args: Any) -> tuple[str | None, list[ToolRule], list[ToolRule]]:
    """``(verb, deciding_rules, matched_rules)``: the strictest verb among the matching rules (None when
    no rule matches), the rules carrying that verb, and every matching rule in config order."""
    matched = [rule for rule in _policy_rules() if rule.matches(tool_name, args)]
    if not matched:
        return None, [], []
    verb = max((rule.verb for rule in matched), key=_STRICTNESS.__getitem__)
    return verb, [rule for rule in matched if rule.verb == verb], matched


def _evaluate_or_unavailable(tool_name: str, args: Any) -> tuple[str | None, list[ToolRule], list[ToolRule]]:
    """:func:`evaluate_tool_policy`, with any reader or evaluator fault raised as
    :class:`ToolPolicyUnavailable` so the runtime and the dry run refuse the same calls."""
    try:
        return evaluate_tool_policy(tool_name, args)
    except ToolPolicyUnavailable as exc:
        logger.warning("approvals.tools unusable: %s", exc)
        raise
    except Exception as exc:  # reader fault: a configured deny/ask must not vanish with it
        logger.warning("approvals.tools could not be read: %s", exc, exc_info=True)
        raise ToolPolicyUnavailable(f"{type(exc).__name__}: {exc}") from exc


def explain_tool_call(tool_name: str, args: Any) -> dict:
    """Dry-run preview of the decision for one call: never prompts, persists or runs anything.
    An unusable policy previews as ``deny`` with the reason, exactly as the runtime would block.
    ``invocation`` is the call as an approval prompt would show it (redacted, truncated)."""
    invocation = _display_invocation(tool_name, args)
    try:
        verb, deciding, matched = _evaluate_or_unavailable(tool_name, args)
    except ToolPolicyUnavailable as exc:
        return {"tool": tool_name, "invocation": invocation, "verdict": "deny", "deciding_rules": [],
                "matched": [], "detail": str(exc)}
    verdict = verb or "allow"
    detail = {
        "allow": "runs without an approvals.tools prompt (other guards still apply)",
        "ask": "asks a person every time; a session/always answer covers only these exact arguments",
        "deny": "blocked, even under --yolo or approvals.mode: off",
    }[verdict]
    return {"tool": tool_name, "invocation": invocation, "verdict": verdict,
            "deciding_rules": [rule.key for rule in deciding],
            "matched": [{"rule": rule.key, "verb": rule.verb} for rule in matched], "detail": detail}


def _rule_names(rules: list[ToolRule]) -> str:
    return ", ".join(f'"{rule.key}"' for rule in rules)


def _invocation_digest(tool_name: str, args: Any) -> str:
    canonical = json.dumps({"tool": tool_name, "args": args}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _display_invocation(tool_name: str, args: Any) -> str:
    from agent.redact import redact_approval_display

    shown = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    if len(shown) > _DISPLAY_ARGS_CHARS:
        shown = shown[:_DISPLAY_ARGS_CHARS] + f"… ({len(shown)} chars)"
    return redact_approval_display(f"{tool_name} {shown}", force=True)


def _unavailable_message(tool_name: str, reason: str) -> str:
    return (f"BLOCKED: '{tool_name}' was not run because the per-tool approval policy (approvals.tools in "
            f"config.yaml) could not be evaluated: {reason}. Do NOT retry; ask the user to fix the policy.")


def tool_policy_block(tool_name: str, args: Any, approval_callback=None) -> str | None:
    """Block message for this call under ``approvals.tools``, or None when it may run."""
    try:
        verb, deciding, _ = _evaluate_or_unavailable(tool_name, args)
    except ToolPolicyUnavailable as exc:
        return _unavailable_message(tool_name, str(exc))
    if verb is None or verb == "allow":
        return None
    rules = _rule_names(deciding)
    if verb == "deny":
        return (f"BLOCKED: this '{tool_name}' call matches the user's approvals.tools deny rule {rules} "
                "(config.yaml). It cannot run, not even with --yolo or approvals.mode: off. Do NOT retry it, "
                "and do not reach the same target another way.")
    from tools.approval import _run_approval_gate

    description = f"approvals.tools rule {rules} asks before this call; approving covers only these exact arguments"
    result = _run_approval_gate(
        pattern_key=f"tool_policy:{tool_name}:{_invocation_digest(tool_name, args)}",
        description=description, display_target=_display_invocation(tool_name, args),
        approval_callback=approval_callback, subject=f"Tool '{tool_name}' requires approval ({description})",
        advice="Find an alternative approach.", require_human=True,
        autoapprove_log_prefix=f"approvals.tools ask for '{tool_name}'",
        no_human_block_message=(f"BLOCKED: '{tool_name}' matches the approvals.tools ask rule {rules} and no user is "
                                "present to approve it. Do NOT retry; report that it needs the user's approval."),
    )
    if result.get("approved"):
        return None
    return result.get("message") or f"BLOCKED: '{tool_name}' was not approved (approvals.tools rule {rules})."
