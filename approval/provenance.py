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


def nearest_saved_rule(command: str, entries) -> str | None:
    """The first saved command rule (exact text or glob) of the asking profile written for the
    same program as *command*, or None. Only a rule that does not cover *command* reaches here:
    a covering one would have approved it before any prompt."""
    program = _program(command or "")
    if not program:
        return None
    for entry in sorted(e.strip() for e in entries if isinstance(e, str) and e.strip()):
        if _program(entry) == program:
            return entry
    return None


def prompt_reason(layer: str, *, pending: str, covered: list[str] | None = None,
                  near_rule: str | None = None, chained: bool = False) -> str:
    """The approval prompt's "why am I being asked" line: the policy *layer* that asked, the
    saved approval that already covers part of the command (*covered*, vs the *pending* rest),
    and the nearest saved rule that did not match. Read-only: it changes no grant and offers
    no broader one."""
    parts = [t(f"approval.why.{layer}")]
    if covered:
        parts.append(t("approval.why.partial", covered="; ".join(covered), pending=pending))
    if near_rule:
        parts.append(t("approval.why.chained" if chained else "approval.why.near_rule", rule=near_rule))
    return " ".join(parts)
