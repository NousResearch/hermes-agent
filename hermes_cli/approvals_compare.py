"""``hermes approvals compare`` — preview each approval mode against recent approval decisions.

Answers "what would my recent work have looked like under manual / smart / off?" without running
anything, asking a model, or changing config. Each recent decision (a terminal command that was
approved, denied, auto-approved or blocked, read from the profile's session store) is re-judged with
:func:`hermes_cli.approvals_test.evaluate_command`, the dry-run composition of the runtime guards, once
per candidate mode.

Outcomes per mode are ``run`` / ``ask`` / ``block`` / ``unknown``. ``unknown`` is the smart-mode case the
runtime hands to its model classifier: this preview never calls it, so it does not guess. Every row lands
in exactly one outcome per mode, so each mode's counts add up to the number of decisions.

The result is redacted: rows carry the matched rule's description and the recorded outcome, never the
command text, so a client can show it without displaying what ran.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Optional

from hermes_cli.approvals_suggest import (
    _USER_APPROVED_NOTE,
    _bare_call_id,
    _iter_terminal_calls,
    _shown_store,
    _store_target,
)

MODES = ("manual", "smart", "off")
OUTCOMES = ("run", "ask", "block", "unknown")
DEFAULT_LIMIT = 10
MAX_LIMIT = 50

# A dry-run verdict -> what a person would see, before the smart classifier is considered.
_VERDICT_OUTCOME = {
    "allow": "run", "ask-approval": "ask", "hardline-deny": "block",
    "user-deny": "block", "scan-incomplete-deny": "block",
}


def _recorded_outcome(content) -> Optional[str]:
    """What the runtime recorded for one terminal result: ``approved`` (a person, at the prompt),
    ``denied`` (a person), ``auto_approved`` (smart approval or a standing rule), ``blocked`` (a guard);
    None for a result that was not an approval decision (an ordinary run, a bad workdir)."""
    try:  # the tool's own JSON: hints and plugin notices are appended after it
        payload = json.JSONDecoder().raw_decode(content)[0]
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    note = payload.get("approval")
    if isinstance(note, str):
        if _USER_APPROVED_NOTE.fullmatch(note):
            return "approved"
        if note.startswith("Command was flagged (") and "auto-approved by" in note:
            return "auto_approved"
    error = payload.get("error")
    if payload.get("status") == "blocked" and isinstance(error, str):
        if error.startswith("BLOCKED: User denied"):
            return "denied"
        if error.startswith(("BLOCKED", "Command denied")):
            return "blocked"
    return None


def recent_decisions(db_path: Optional[Path] = None, limit: int = DEFAULT_LIMIT) -> list[tuple[str, str]]:
    """The newest ``limit`` ``(command, recorded outcome)`` approval decisions in the profile's store,
    oldest first. A call id two different commands share is skipped (no way to tell which call the
    result answered), as in ``approvals suggest``."""
    from persistence_assembly import open_persistence_reader
    path = _store_target(db_path)
    if path is None or limit <= 0:
        return []
    with open_persistence_reader(path) as store:
        commands: dict[tuple[str, str], str] = {}
        id_commands: dict[str, set] = {}
        for session_id, tool_call_id, command in _iter_terminal_calls(store.messages, 0.0):
            commands[(session_id, tool_call_id)] = command
            id_commands.setdefault(tool_call_id, set()).add(command)
        decisions: list[tuple[str, str]] = []
        seen = set()
        for session_id, tool_call_id, tool_name, content in store.messages.blocked_tool_result_payloads(since_ts=0.0):
            if tool_name != "terminal":
                continue
            key = (session_id, _bare_call_id(tool_call_id))
            command = commands.get(key)
            # A compaction can store one result twice; count it once.
            if command is None or key in seen or len(id_commands.get(key[1], ())) > 1:
                continue
            outcome = _recorded_outcome(content)
            if outcome is not None:
                seen.add(key)
                decisions.append((command, outcome))
    return decisions[-limit:]


def mode_outcome(verdict: dict, mode: str, command: str) -> str:
    """One mode's outcome for a dry-run verdict. Under smart, a command that would prompt goes to the
    model classifier first, which this preview never runs, so it is ``unknown``; a command the hardline
    scan could not read to the end is still asked (smart does not decide it)."""
    outcome = _VERDICT_OUTCOME[verdict["verdict"]]
    if mode == "smart" and outcome == "ask":
        from approval.detection.patterns import hardline_scan_incomplete
        if not hardline_scan_incomplete(command):
            return "unknown"
    return outcome


def compare_modes(decisions: list[tuple[str, str]], env_type: str = "local") -> dict:
    """Redacted per-mode comparison of ``decisions``: totals per mode (each adds up to ``total``) and one
    row per decision with its rule description and recorded outcome, no command text."""
    from hermes_cli.approvals_test import evaluate_command
    totals = {mode: Counter({o: 0 for o in OUTCOMES}) for mode in MODES}
    rows = []
    for command, recorded in decisions:
        outcomes, rule = {}, None
        for mode in MODES:
            verdict = evaluate_command(command, env_type=env_type, mode=mode)
            rule = rule or verdict.get("rule")
            outcomes[mode] = mode_outcome(verdict, mode, command)
            totals[mode][outcomes[mode]] += 1
        rows.append({"rule": rule, "recorded": recorded, "outcomes": outcomes})
    return {
        "total": len(rows),
        "env_type": env_type,
        "modes": {mode: dict(totals[mode]) for mode in MODES},
        "decisions": rows,
    }


def compare_recent(db_path: Optional[Path] = None, limit: int = DEFAULT_LIMIT, env_type: str = "local") -> dict:
    """The comparison for the profile's ``limit`` most recent approval decisions."""
    limit = max(1, min(int(limit), MAX_LIMIT))
    result = compare_modes(recent_decisions(db_path, limit), env_type=env_type)
    result["limit"] = limit
    return result


def _render_text(result: dict) -> None:
    total = result["total"]
    print(f"Approval modes against your last {total} approval decision(s) (nothing was run or changed):")
    if not total:
        return
    print(f"  {'mode':<8}" + "".join(f"{o:>9}" for o in OUTCOMES))
    for mode in MODES:
        counts = result["modes"][mode]
        print(f"  {mode:<8}" + "".join(f"{counts[o]:>9}" for o in OUTCOMES))
    print("\n  unknown = smart approval would ask its model classifier; this preview does not.")
    print("  Nothing changes until you pick a mode: `hermes config set approvals.mode <mode>` or `/approvals <mode>`.")


def compare_command(args) -> int:
    """Entry point for ``hermes approvals compare``."""
    db = getattr(args, "db", None)
    if _store_target(db) is None:
        print(f"Session database not found: {_shown_store(db)}")
        return 1
    result = compare_recent(db, limit=getattr(args, "limit", DEFAULT_LIMIT),
                            env_type=getattr(args, "env_type", None) or "local")
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2))
    else:
        _render_text(result)
    return 0
