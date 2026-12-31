"""Per-tool approval policy: ``approvals.tools`` maps tool rules to allow / ask / deny.

A rule is a tool name or fnmatch glob (``send_message``, ``mcp_gmail_*``), optionally narrowed to one
argument value: ``send_message(target=telegram:*)`` matches only calls whose ``target`` argument
matches the value glob. The argument matches when any value it carries does: the whole (stripped)
text, each element of a list or value of a nested mapping, and for a recipient list such as
``"ok@a.example, Bob <bad@blocked.example>"`` each item and its bare address, so a recipient cannot
hide behind a co-recipient or a display name. A missing argument reads as its handler default
(``send_message`` action ``send``) or as empty.

Enforced at both tool dispatch funnels (``agent.tool_executor._dispatch_authorized_once`` for the agent
loop, the innermost ``tools.calls._execute_tool`` dispatch for direct callers: execute_code RPC, connector
batches, Tool Search re-dispatch) on the FINAL arguments, after plugin ``modify`` hooks and
``tool_execution`` middleware. The decision is this code's, never a model's: the smart-approval
reviewer is not consulted and no text the model reads can change it.

The same call settles every other per-call approval (:func:`tools.approval_gate.gate.decide_after_policy`),
so a call gets at most one card: a deny rule refuses before anything is asked, an ask rule's card shows what
the call will do (a file tool's change, a tool's declared preview) and still grants only these exact
arguments, and with no matching rule ``approvals.scope: all`` and approval tools ask with their own grants.

Three invariants:

- The strictest matching rule decides: deny, then ask, then allow. Specificity never loosens a rule,
  so ``send_message: allow`` next to ``"send_*": ask`` still asks, and a denied target stays blocked
  whatever else matches.
- An ask approval is bound to the exact invocation. The grant key carries a digest of the canonical
  arguments and the prompt shows the redacted arguments plus the rule that asked, so a session/always
  answer for ``send_message(to=alice)`` never covers ``send_message(to=bob)``.
- A policy that cannot be established blocks. A config.yaml that cannot be read, or that fails to parse with
  no last-known-good copy while its text could declare ``tools:``, an evaluator
  error, a non-mapping ``approvals`` / ``approvals.tools``, a blank or non-string key, a malformed rule or an
  unknown verb refuses the call; only an absent or empty map means "no policy".
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from agent.redact import (REDACT_WALK_DEPTH_MARKER, REDACT_WALK_MAX_DEPTH, is_secret_field_name,
                          redact_approval_display)
from approval.gate import _run_approval_gate
from approval import context as approval_context
from hermes_cli.config_read_errors import FailedConfigRead
from tools.approval_gate.gate import decide_after_policy

logger = logging.getLogger(__name__)

_VERBS = ("allow", "ask", "deny")
_STRICTNESS = {"allow": 0, "ask": 1, "deny": 2}
_DISPLAY_ARGS_CHARS = 600
_TARGETED = re.compile(r"(?P<tool>[^()=]+)\((?P<arg>[A-Za-z_]\w*)=(?P<value>.*)\)")
# ``${NAME}``, alone or after a scheme word. Not ``$NAME`` or ``{name}``: a literal password can look like those.
_VARIABLE_REFERENCE = re.compile(r"(?:(?:bearer|basic|token|bot) )?\$\{(?:env:)?[A-Za-z_][A-Za-z0-9_]*\}", re.IGNORECASE)
_ROUTING_FIELDS = frozenset({"host", "hostname", "port", "domain", "account"})
# A name, ``account@host``, ``host:port`` or an IPv6 address; never ``user:password@host``.
_ROUTING_VALUE = re.compile(r"[\w.+-]{1,253}(?:@[\w.-]{1,253}|:\d{1,5})?"
                            r"|(?=[^:]*:[^:]*:)[0-9A-Fa-f:.]{2,45}|\[[0-9A-Fa-f:.]{2,45}\](?::\d{1,5})?")
# Units of text, not credentials: ``max_tokens``, ``stop_tokens``.
_TEXT_TOKENS = re.compile(r"(?:(?:max|min|input|output|prompt|completion|context|total|stop|special|reasoning|cached)_?)+tokens",
                          re.IGNORECASE)
_RECIPIENT_SEPARATORS = re.compile(r"[,;]")
# Maximal runs between address delimiters; one with an "@" is an address token. A bare character-class
# run never backtracks, so extraction stays linear on any length or nesting of brackets and quotes.
_ADDR_TOKEN_RE = re.compile(r'[^\s<>,;:"()\[\]]+')
# RFC 5322 allows folding whitespace and comments around "@" and "." (``bad @ x``, ``bad@(c)x``). Runs are
# collapsed first so the bounded " ?" pattern stays linear; a bare ``\s*([@.])\s*`` is quadratic on long runs.
_WHITESPACE_RUN_RE = re.compile(r"\s+")
_SPACE_AROUND_ADDR_PUNCT_RE = re.compile(r" ?([@.]) ?")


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
    stripped = text.strip()
    if stripped != text:
        yield stripped
    # Display names, comments and quotes may hold separators ("Bob, Jr" <bad@x>, bad@x (Bob, Jr)), so
    # every address token is pulled out of the whole text rather than trusting the naive split below.
    if "@" in text:
        for source in (text, _without_cfws(text)):
            for match in _ADDR_TOKEN_RE.finditer(source):
                token = match.group()
                if "@" in token and token != stripped:
                    yield token
    if _RECIPIENT_SEPARATORS.search(text):
        for item in _RECIPIENT_SEPARATORS.split(text):
            item = item.strip()
            if item and item != stripped:
                yield item


def _without_cfws(text: str) -> str:
    """``text`` with RFC 5322 comments dropped and whitespace around ``@`` and ``.`` removed, in linear time."""
    if "(" in text:
        out: list[str] = []
        depth, quoted, escaped = 0, False, False
        for ch in text:
            if escaped or ch == "\\":
                escaped = not escaped
                if depth == 0:
                    out.append(ch)
            elif quoted:
                out.append(ch)
                quoted = ch != '"'
            elif ch == "(":
                depth += 1
                if depth == 1:
                    out.append(" ")
            elif ch == ")" and depth:
                depth -= 1
            elif depth == 0:
                out.append(ch)
                quoted = ch == '"'
        text = "".join(out)
    return _SPACE_AROUND_ADDR_PUNCT_RE.sub(r"\1", _WHITESPACE_RUN_RE.sub(" ", text))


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
    # The deny floor's read: a broken config.yaml keeps its last-known-good policy, and with none it fails
    # closed only when its text could declare ``tools:`` (or cannot be read), so an unrelated typo leaves
    # users without a policy working instead of blocking every tool.
    approvals = approval_context._get_approval_config()
    if isinstance(approvals, FailedConfigRead):
        error = approvals.read_error
        raise ToolPolicyUnavailable(f"config.yaml could not be read ({type(error).__name__}: {error})")
    if approvals is None:
        return []
    if not isinstance(approvals, dict):
        raise ToolPolicyUnavailable(f"approvals must be a mapping, got {type(approvals).__name__}")
    raw = approvals.get("tools")
    if raw is None:
        return []
    if not isinstance(raw, dict):
        raise ToolPolicyUnavailable(f"approvals.tools must be a mapping of tool rule -> allow/ask/deny, got {type(raw).__name__}")
    return [_parse_rule(key, value) for key, value in raw.items()]


def evaluate_tool_policy(tool_name: str, args: Any) -> tuple[str | None, list[ToolRule], list[ToolRule]]:
    """``(verb, deciding_rules, matched_rules)``: the strictest verb among the matching rules (None when
    no rule matches), the rules carrying that verb, and every matching rule in config order."""
    names: tuple[str, ...] = (tool_name,)
    if tool_name.startswith("mcp__"):
        from tools.mcp.schema import names_for_user_rules  # health: allow PLC0415 -- heavy import, already loaded once an MCP tool exists
        names = names_for_user_rules(tool_name)
    matched = [rule for rule in _policy_rules() if any(rule.matches(name, args) for name in names)]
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


def _mask_secret_fields(value: Any, depth: int = 0) -> Any:
    """A copy of ``value`` whose credentials read ``***``. A short or quoted header value (``Basic``,
    ``Digest``) has no shape the text rules know, so a name decides, at any nesting depth: the field's own, the
    ``name`` / ``key`` beside a ``value``, or the first item of a ``[name, value]`` pair. Past the walk limit
    the rest is replaced, not shown raw: a deep value must still produce a prompt."""
    if depth >= REDACT_WALK_MAX_DEPTH:
        return REDACT_WALK_DEPTH_MARKER
    if isinstance(value, dict):
        labels = [held for key, held in value.items() if str(key).casefold() in ("name", "key")]
        shown = {}
        for key, held in value.items():
            names = [key, *labels] if str(key).casefold() == "value" else [key]
            secret = next((name for name in names if _holds_secret(name, held)), None)
            shown[key] = _mask_secret_fields(held, depth + 1) if secret is None else _mask_secret(secret, held)
        return shown
    if not isinstance(value, (list, tuple)):
        return value
    # A first item with a space in it is prose, not a name.
    if len(value) == 2 and _holds_secret(value[0], value[1]) and not re.search(r"\s", value[0]):
        return [value[0], _mask_secret(value[0], value[1])]
    return [_mask_secret_fields(item, depth + 1) for item in value]


def _mask_secret(name: str, held: Any) -> Any:
    """``***`` for a credential, except the parts that say where the call goes: a variable reference, and the
    host or account in a record. Only ``credentials`` and entries with a ``name`` and a ``value`` are records;
    in ``passwords: {"account": ...}`` the key is a label and its value the password."""
    if isinstance(held, str) and _VARIABLE_REFERENCE.fullmatch(held):
        return held
    if isinstance(held, (list, tuple)):
        items = [_mask_secret(name, item) if isinstance(item, (dict, str)) else "***" for item in held]
        return items if any(item != "***" for item in items) else "***"
    if isinstance(held, dict) and (name.casefold().endswith(("credential", "credentials")) or {"name", "value"} <= held.keys()):
        routing = {key: part for key, part in held.items()
                   if key in _ROUTING_FIELDS and _ROUTING_VALUE.fullmatch(str(part))}
        # One entry stands for all other fields: an unknown field's name can be the secret itself.
        return {**routing, **({"***": "***"} if len(routing) < len(held) else {})} if routing else "***"
    return "***"


def _holds_secret(name: Any, held: Any) -> bool:
    """A credential field by its name or the plural of one. An unset or empty value and a switch under it show
    nothing secret, nor does a number under a plural: ``tokens: 500`` is a count."""
    if not isinstance(name, str) or held is None or isinstance(held, bool) or (
            isinstance(held, (str, list, tuple, dict)) and not held):
        return False
    name = name.replace("-", "_")  # ``key-material`` is ``key_material``
    if _is_credential_name(name):
        return True
    return (name.endswith(("s", "S")) and not isinstance(held, (int, float)) and _is_credential_name(name[:-1])
            and not _TEXT_TOKENS.fullmatch(name))


def _is_credential_name(name: str) -> bool:
    return is_secret_field_name(name) or name.casefold().endswith(("authorization", "cookie", "passphrase"))


def _display_invocation(tool_name: str, args: Any) -> str:
    return _format_invocation(tool_name, _mask_secret_fields(args))


def _format_invocation(tool_name: str, masked_args: Any) -> str:
    """``masked_args`` went through :func:`_mask_secret_fields` once, as the whole call: a part of the call can
    lack the label that marks its value, and a second pass would mask the host a record still shows."""
    # Redact the whole serialization first: a cut through a secret leaves a fragment the patterns miss.
    shown = redact_approval_display(json.dumps(masked_args, sort_keys=True, ensure_ascii=False, default=str),
                                    force=True)
    if len(shown) > _DISPLAY_ARGS_CHARS:
        shown = shown[:_DISPLAY_ARGS_CHARS] + f"… ({len(shown)} chars)"
    return f"{tool_name} {shown}"


def _unavailable_message(tool_name: str) -> str:
    # Generic on purpose: the reason (config values, exception text) goes to the log, never the model.
    return (f"BLOCKED: '{tool_name}' was not run because the per-tool approval policy (approvals.tools in "
            "config.yaml) could not be evaluated; call blocked. Do NOT retry; ask the user to check the policy "
            "(details are in the Hermes log).")


def _ask(tool_name: str, args: Any, approval_callback, rules: str, shown: str | None = None) -> tuple[str | None, dict]:
    """``(block_message, gate_result)`` of the ask card. ``shown`` replaces the redacted arguments with
    what the call will do; the grant stays bound to the exact arguments either way."""
    description = f"approvals.tools rule {rules} asks before this call; approving covers only these exact arguments"
    result = _run_approval_gate(
        pattern_key=f"tool_policy:{tool_name}:{_invocation_digest(tool_name, args)}",
        description=description, display_target=shown or _display_invocation(tool_name, args),
        approval_callback=approval_callback, subject=f"Tool '{tool_name}' requires approval ({description})",
        advice="Find an alternative approach.", require_human=True,
        autoapprove_log_prefix=f"approvals.tools ask for '{tool_name}'",
        no_human_block_message=(f"BLOCKED: '{tool_name}' matches the approvals.tools ask rule {rules} and no user is "
                                "present to approve it. Do NOT retry; report that it needs the user's approval."),
    )
    if result.get("approved"):
        return None, result
    return result.get("message") or f"BLOCKED: '{tool_name}' was not approved (approvals.tools rule {rules}).", result


def _evaluate(tool_name: str, args: Any, approval_callback, ids: dict[str, str]) -> str | None:
    try:
        verb, deciding, _ = _evaluate_or_unavailable(tool_name, args)
    except ToolPolicyUnavailable:
        return _unavailable_message(tool_name)
    rules = _rule_names(deciding)
    if verb == "deny":
        return (f"BLOCKED: this '{tool_name}' call matches the user's approvals.tools deny rule {rules} "
                "(config.yaml). It cannot run, not even with --yolo or approvals.mode: off. Do NOT retry it, "
                "and do not reach the same target another way.")
    return decide_after_policy(tool_name, args, verb,
                               lambda shown: _ask(tool_name, args, approval_callback, rules, shown), **ids)


def tool_policy_block(tool_name: str, args: Any, approval_callback=None, *, task_id: str = "",
                      tool_call_id: str = "", turn_id: str = "", session_id: str = "") -> str | None:
    """Block message for this call, or None when it may run: the ``approvals.tools`` verdict composed with
    the full-scope gate and approval tools, so the call gets at most one card. The ids bind the card and
    its decision to this call (file tools scope a grant by the task's workspace).

    Fails closed: any fault while reading the policy or running the ask gate blocks the call, so a
    configured deny/ask never vanishes with the error at either dispatch funnel.
    """
    ids = {"task_id": task_id, "tool_call_id": tool_call_id, "turn_id": turn_id, "session_id": session_id}
    try:
        return _evaluate(tool_name, args, approval_callback, ids)
    except Exception as exc:
        logger.warning("approvals.tools could not be evaluated for %r: %s", tool_name, exc, exc_info=True)
        return _unavailable_message(tool_name)
