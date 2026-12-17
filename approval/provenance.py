"""Why a flagged command ran without a prompt, and why one that prompts was not covered.

When a prior user decision (a ``command_allowlist`` entry, an 'always' approval, or an
earlier approval in this session) covers every finding in a dangerous command, the guard still
approves silently; these helpers attach that provenance to the guard result and turn it into
the terminal tool's ``approval`` note, so the run is explained instead of looking like a bypass.
When nothing saved covers it, :func:`prompt_reason` is the one line the approval prompt shows:
the policy that asked, what a saved choice already covers, and the nearest saved rule of THIS
profile that did not match. It reads only the asking chat's and profile's own grants, so it never
names another chat or profile. Provenance never decides anything: callers build it only after
the approval check reached its verdict.
"""

import re
from difflib import SequenceMatcher
from fnmatch import fnmatchcase

from agent.i18n import t


def preapproved_result(findings: list[tuple[str, str]], scope_of) -> dict:
    """Approved guard result for *findings* ``[(pattern_key, description)]`` that are all already
    approved; ``scope_of(key)`` labels each one 'permanent' or 'session'."""
    return {
        "approved": True,
        "message": None,
        "pre_approved": [{"description": text, "scope": scope_of(key)} for key, text in findings],
    }


def allowlisted_result(rule: str, description: str) -> dict:
    """Approved guard result for a flagged command waved through by a ``command_allowlist`` entry."""
    return {
        "approved": True,
        "message": None,
        "pre_approved": [{"description": description, "scope": "allowlist", "rule": rule}],
    }


_SCOPE_PHRASES = {
    "allowlist": "the command_allowlist entry `{rule}` in config.yaml",
    "permanent": "an 'always' approval the user saved earlier",
    # Both a 'session' and an 'always' answer session-approve their keys, so a session-only grant may
    # be what is left of an 'always' answer whose command_allowlist entry the operator removed.
    "session": "an approval the user gave earlier in this session",
}


def preapproval_note(entries: list[dict]) -> str:
    """One-sentence ``approval`` note for a guard result's ``pre_approved`` entries."""
    flagged = "; ".join(entry["description"] for entry in entries)
    reasons = []
    for entry in entries:
        phrase = _SCOPE_PHRASES[entry["scope"]].format(rule=entry.get("rule", ""))
        if len(entries) > 1:
            phrase = f"{entry['description']}: {phrase}"
        if phrase not in reasons:
            reasons.append(phrase)
    return f"Command was flagged ({flagged}) and auto-approved by {'; '.join(reasons)}."


# How the approval policy reached a person, as ``approval.why.<layer>``.
PROMPT_LAYERS = ("manual", "smart_escalated", "smart_denied", "one_run")


def _program(command: str) -> str:
    """The command word a ``command_allowlist`` entry would be written for (leading ``VAR=x``
    assignments skipped, path stripped), or ``""``."""
    for word in command.split():
        if "=" in word and not word.startswith(("-", "/", ".")) and word.split("=", 1)[0].isidentifier():
            continue
        return word.rsplit("/", 1)[-1]
    return ""


def _shared_lead(command: str, entry: str) -> int:
    """How many leading words *entry* shares with *command* (a glob word matches as a glob)."""
    shared = 0
    for have, rule in zip(command.split(), entry.split()):
        if not fnmatchcase(have, rule):
            break
        shared += 1
    return shared


def _displayable_rule(rule: str) -> str | None:
    # Saved entries include detector descriptions and arbitrary credentials. Only
    # quote a known command shape, never a user-provided target or option value.
    if re.fullmatch(r"git (?:status|diff|log|fetch|push|pull|add|commit|show|branch|checkout)", rule):
        return rule
    mode = re.fullmatch(r"chmod ([0-7]{3,4}) [a-zA-Z0-9_.*?/-]+", rule)
    return f"chmod {mode[1]} …" if mode else None


def nearest_saved_rule(command: str, entries) -> str | None:
    """The asking profile's saved command rule (exact text or glob) closest to *command*, or None.

    Only rules written for the same program qualify. Closest = most leading words in common,
    then the most similar text, then spelling for a stable tie. Only a rule that does not cover
    *command* reaches here: a covering one would have approved it before any prompt."""
    command = (command or "").strip()
    program = _program(command)
    if not program:
        return None
    rules = {e.strip() for e in entries if isinstance(e, str) and e.strip()}
    same = [rule for rule in rules if _program(rule) == program and _displayable_rule(rule)]
    if not same:
        return None
    return min(same, key=lambda rule: (-_shared_lead(command, rule),
                                       -SequenceMatcher(None, command, rule).ratio(), rule))


def prompt_reason(layer: str, *, pending: str, covered: list[tuple[str, str]] | None = None,
                  near_rule: str | None = None, chained: bool = False) -> str:
    """The approval prompt's "why am I being asked" line: the policy *layer* that asked, the
    saved approvals that already cover part of the command (*covered* ``[(description, scope)]``
    with scope ``'session'`` = this chat only, ``'permanent'`` = this profile's Always, vs the
    *pending* rest), and this profile's nearest saved rule that did not match. Read-only: it
    changes no grant and offers no broader one."""
    parts = [t(f"approval.why.{layer}")]
    if covered:
        labelled = "; ".join(f"{text} ({t(f'approval.why.scope_{scope}')})" for text, scope in covered)
        parts.append(t("approval.why.partial", covered=labelled, pending=pending))
    # The optional example is a single inline code span on Desktop and messaging cards.
    # Omit it rather than misquote a rule or let it introduce another line of prompt text.
    if near_rule and (near_rule := _displayable_rule(near_rule)):
        parts.append(t("approval.why.chained" if chained else "approval.why.near_rule", rule=near_rule))
    return " ".join(parts)
