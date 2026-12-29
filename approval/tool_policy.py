"""Per-tool approval policy: ``approvals.tools`` maps tool rules to allow / ask / deny.

A rule is a tool name or fnmatch glob (``send_message``, ``mcp_gmail_*``), optionally narrowed to one
argument value: ``send_message(target=telegram:*)`` matches only calls whose ``target`` argument
matches the value glob. The argument matches when any value it carries does: the whole (stripped)
text, each element of a list or value of a nested mapping, and for a recipient list such as
``"ok@a.example, Bob <bad@blocked.example>"`` each item and its bare address (a quoted local part read
as the mailbox it names), so a recipient cannot hide behind a co-recipient, a display name or quoting. A missing argument reads as its handler default
(``send_message`` action ``send``) or as empty.

Enforced at both tool dispatch funnels (``agent.tool_executor._dispatch_authorized_once`` for the agent
loop, the innermost ``tools.calls._execute_tool`` dispatch for direct callers: execute_code RPC, connector
batches, Tool Search re-dispatch) on the FINAL arguments, after plugin ``modify`` hooks and
``tool_execution`` middleware. The decision is this code's, never a model's: the smart-approval
reviewer is not consulted and no text the model reads can change it.

Three invariants:

- The strictest matching rule decides: deny, then ask, then allow. Specificity never loosens a rule,
  so ``send_message: allow`` next to ``"send_*": ask`` still asks, and a denied target stays blocked
  whatever else matches.
- An ask approval is bound to the exact invocation. The grant key carries a digest of the canonical
  arguments and the prompt shows the redacted arguments plus the rule that asked, so a session/always
  answer for ``send_message(to=alice)`` never covers ``send_message(to=bob)``.
- A policy that cannot be established blocks. A config.yaml that cannot be read, or that fails to parse with
  no last-known-good copy while its text could declare ``approvals.tools`` or ``approvals.deny``, an evaluator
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

from agent.redact import redact_approval_display
from approval.gate import _run_approval_gate
from approval import context as approval_context
from hermes_cli.config_read_errors import FailedConfigRead

logger = logging.getLogger(__name__)

_VERBS = ("allow", "ask", "deny")
_STRICTNESS = {"allow": 0, "ask": 1, "deny": 2}
_DISPLAY_ARGS_CHARS = 600
_TARGETED = re.compile(r"(?P<tool>[^()=]+)\((?P<arg>[A-Za-z_]\w*)=(?P<value>.*)\)")
_RECIPIENT_SEPARATORS = re.compile(r"[,;]")
# Maximal runs between address delimiters; one with an "@" is an address token. A bare character-class
# run never backtracks, so extraction stays linear on any length or nesting of brackets and quotes.
_ADDR_TOKEN_RE = re.compile(r'[^\s<>,;:"()\[\]]+')
# RFC 5322 allows folding whitespace and comments around "@" and "." (``bad @ x``, ``bad@(c)x``). Runs are
# collapsed first so the bounded " ?" pattern stays linear; a bare ``\s*([@.])\s*`` is quadratic on long runs.
_WHITESPACE_RUN_RE = re.compile(r"\s+")
_SPACE_AROUND_ADDR_PUNCT_RE = re.compile(r" ?([@.]) ?")
# RFC 5322 specials: an atom is a maximal run of anything else (non-ASCII included, as in _ADDR_TOKEN_RE).
_ATOM_RE = re.compile(r'[^\s()<>\[\]:;@\\,."]+')
# Quoted-string / domain-literal content up to (not including) its closing character. Each step takes one
# run or one quoted-pair, and no two steps can match the same text, so a match is linear and stops at the first closer.
_QUOTED_CONTENT_RE = re.compile(r'[^"\\]*(?:\\.[^"\\]*)*', re.DOTALL)
_LITERAL_CONTENT_RE = re.compile(r"[^\]\\]*(?:\\.[^\]\\]*)*", re.DOTALL)
_QUOTED_PAIR_RE = re.compile(r"\\(.)", re.DOTALL)
_DOT_ATOM_RE = re.compile(r'[^\s()<>\[\]:;@\\,."\x00-\x1f\x7f]+(?:\.[^\s()<>\[\]:;@\\,."\x00-\x1f\x7f]+)*')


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
        # The tokens above split at quotes, so a quoted local part (``"bad"@x``) left only ``@x``: it met a
        # domain glob but never the exact-mailbox rule for the same mailbox.
        if '"' in text:
            yield from _quoted_mailboxes(text)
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


def _address_tokens(text: str) -> Iterator[tuple[str, str]]:
    """RFC 5322 lexical tokens of ``text``: ``("w", atom)``, ``("q", quoted-string content, quoted-pairs
    decoded)``, ``("d", domain literal)``, ``(".", "")``, ``("@", "")``, ``("s", "")`` for folding whitespace
    or a comment, ``("x", "")`` for any other delimiter. A quote or ``[`` with no closing partner is a plain
    delimiter and, once one scan finds none, no later one rescans; an unclosed comment ends the text.
    One pass: linear on any length, nesting or quoting."""
    unclosed: set[str] = set()
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "(":
            depth, i = 1, i + 1
            while i < n and depth:
                c = text[i]
                i += 2 if c == "\\" else 1
                depth += (c == "(") - (c == ")")
            if depth:
                return
            yield "s", ""
        elif ch in "\"[" and ch not in unclosed:
            content = (_QUOTED_CONTENT_RE if ch == '"' else _LITERAL_CONTENT_RE).match(text, i + 1)
            j = content.end() if content else n  # always matches (it accepts empty content)
            if j >= n or text[j] != ('"' if ch == '"' else "]"):
                unclosed.add(ch)
                yield "x", ""
                i += 1
            else:
                yield ("q", _QUOTED_PAIR_RE.sub(r"\1", text[i + 1:j])) if ch == '"' else ("d", text[i:j + 1])
                i = j + 1
        elif (space := _WHITESPACE_RUN_RE.match(text, i)) is not None:
            yield "s", ""
            i = space.end()
        elif ch in "@.":
            yield ch, ""
            i += 1
        elif (atom := _ATOM_RE.match(text, i)) is not None:
            yield "w", atom.group()
            i = atom.end()
        else:
            yield "x", ""
            i += 1


def _quoted_mailboxes(text: str) -> Iterator[str]:
    """The bare ``local@domain`` of every address whose local part holds a quoted string, read as the
    mailbox it names (RFC 5322 3.4.1): ``"bad"@x``, ``"b\\ad" (c) @ x`` and ``bad@x`` are one mailbox, as are
    ``"a"."b"@x`` and ``a.b@x``.
    Quoted content is kept exactly, so a local part that is no dot-atom unquoted stays quoted
    (``"b a d"@x``, ``"a . b"@x``) and never reads as another mailbox; comments and folding whitespace
    outside quotes are dropped. Streams the tokens once, holding only the current address."""
    local: list[str] = []  # word ("." word)* right before the current token, quoted content decoded
    quoted, last = False, ""  # local holds a quoted word; its last piece: "w" word, "." dot, "" none
    domain: list[str] | None = None  # the labels after the "@" of a quoted local part
    dlast = ""  # the domain's last piece: "w" label, "." dot, "d" literal, "" none
    for kind, value in _address_tokens(text):
        if kind == "s":
            continue
        if domain is not None:
            if (kind == "w" and dlast in ("", ".")) or (kind == "d" and not dlast) or (kind == "." and dlast == "w"):
                domain.append(value or ".")
                dlast = kind
                continue
            yield from _mailbox(local, domain)
            local, quoted, last, domain, dlast = [], False, "", None, ""
        if kind in "wq":
            if last != ".":
                local, quoted = [], False
            local.append(value)
            quoted, last = quoted or kind == "q", "w"
        elif kind == "." and last == "w":
            local.append(".")
            last = "."
        elif kind == "@" and last == "w" and quoted:
            domain, dlast = [], ""
        else:
            local, quoted, last = [], False, ""
    if domain is not None:
        yield from _mailbox(local, domain)


def _mailbox(local: list[str], domain: list[str]) -> Iterator[str]:
    if domain and domain[-1] == ".":
        domain.pop()
    if not domain:
        return
    bare = "".join(local)
    if _DOT_ATOM_RE.fullmatch(bare) is None:
        bare = '"' + bare.replace("\\", "\\\\").replace('"', '\\"') + '"'
    yield bare + "@" + "".join(domain)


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
    # closed only when its text could declare ``approvals.tools`` or ``approvals.deny`` (or cannot be read), so
    # an unrelated typo, or a stock ``tools:`` key outside ``approvals``, leaves users without a policy working
    # instead of blocking every tool.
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


def _display_invocation(tool_name: str, args: Any) -> str:
    # Redact the whole serialization first: a cut through a secret leaves a fragment the patterns miss.
    shown = redact_approval_display(json.dumps(args, sort_keys=True, ensure_ascii=False, default=str), force=True)
    if len(shown) > _DISPLAY_ARGS_CHARS:
        shown = shown[:_DISPLAY_ARGS_CHARS] + f"… ({len(shown)} chars)"
    return f"{tool_name} {shown}"


def _unavailable_message(tool_name: str) -> str:
    # Generic on purpose: the reason (config values, exception text) goes to the log, never the model.
    return (f"BLOCKED: '{tool_name}' was not run because the per-tool approval policy (approvals.tools in "
            "config.yaml) could not be evaluated; call blocked. Do NOT retry; ask the user to check the policy "
            "(details are in the Hermes log).")


def _ask(tool_name: str, args: Any, approval_callback, rules: str) -> str | None:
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


def _evaluate(tool_name: str, args: Any, approval_callback) -> str | None:
    try:
        verb, deciding, _ = _evaluate_or_unavailable(tool_name, args)
    except ToolPolicyUnavailable:
        return _unavailable_message(tool_name)
    if verb is None or verb == "allow":
        return None
    rules = _rule_names(deciding)
    if verb == "deny":
        return (f"BLOCKED: this '{tool_name}' call matches the user's approvals.tools deny rule {rules} "
                "(config.yaml). It cannot run, not even with --yolo or approvals.mode: off. Do NOT retry it, "
                "and do not reach the same target another way.")
    return _ask(tool_name, args, approval_callback, rules)


def tool_policy_block(tool_name: str, args: Any, approval_callback=None) -> str | None:
    """Block message for this call under ``approvals.tools``, or None when it may run.

    Fails closed: any fault while reading the policy or running the ask gate blocks the call, so a
    configured deny/ask never vanishes with the error at either dispatch funnel.
    """
    try:
        return _evaluate(tool_name, args, approval_callback)
    except Exception as exc:
        logger.warning("approvals.tools could not be evaluated for %r: %s", tool_name, exc, exc_info=True)
        return _unavailable_message(tool_name)
