"""``hermes approvals compare`` — preview each approval mode against recent approval decisions.

Answers "what would my recent work have looked like under manual / smart / off?" without running
anything, asking a model, or changing config. Each recent decision (a terminal command that was
approved, denied, auto-approved or blocked, read from the profile's session store) is re-judged with
:func:`hermes_cli.approvals_test.evaluate_command`, the dry-run composition of the runtime guards, once
per candidate mode.

Outcomes per mode are ``run`` / ``ask`` / ``block`` / ``unknown``. ``unknown`` is the smart-mode case the
runtime hands to its model classifier: this preview never calls it, so it does not guess. Every row lands
in exactly one outcome per mode, so each mode's counts add up to the number of decisions.

The result is redacted: rows (newest first) carry the matched built-in rule's description (a user's own
``approvals.deny`` glob is named only as such) and the recorded outcome, never the command text, so a
client can show it without displaying what ran.
"""

from __future__ import annotations

import json
import time
from collections import Counter, OrderedDict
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


# Real user refusals, as the command gate words them: the CLI prompt and a selected approval
# transport ("BLOCKED: User denied this command..."), and a gateway /deny ("BLOCKED: Command denied
# by user." + an optional reason). Every other BLOCKED result is a guard's or a missing answer's.
_USER_DENIED_PREFIXES = ("BLOCKED: User denied", "BLOCKED: Command denied by user.")
# A user's own approvals.deny globs are command text: rows name the rule kind, never the glob.
_USER_DENY_RULE = "approvals.deny rule"
# Newest-first windows (seconds back from now; None = all history). Each window is read only while
# fewer than ``limit`` decisions were found in the newer ones, so a large store is read once or twice.
_WINDOWS = (3600.0, 86400.0, 7 * 86400.0, 30 * 86400.0, 365 * 86400.0, None)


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
        if error.startswith(_USER_DENIED_PREFIXES):
            return "denied"
        if error.startswith(("BLOCKED", "Command denied")):
            return "blocked"
    return None


def _window_candidates(messages, since: float, taken: set, cap: int) -> tuple[OrderedDict, bool]:
    """Up to ``cap`` terminal decisions stored since ``since`` and not in ``taken``, keyed
    ``(session, bare call id)`` -> outcome, in store yield order; True when more were dropped. The store
    yields in no defined order; the latest-yielded rows are kept (insertion order on SQLite)."""
    found: OrderedDict = OrderedDict()
    saturated = False
    for session_id, tool_call_id, tool_name, content in messages.blocked_tool_result_payloads(since_ts=since):
        if tool_name != "terminal":
            continue
        key = (session_id, _bare_call_id(tool_call_id))
        # A compaction can store one result twice; count it once.
        if key in taken or key in found:
            continue
        outcome = _recorded_outcome(content)
        if outcome is None:
            continue
        found[key] = outcome
        if len(found) > cap:
            found.popitem(last=False)
            saturated = True
    return found, saturated


def _resolve_commands(messages, candidates) -> dict:
    """``key -> command`` for the candidates whose call id names exactly one command in the whole
    store (a call id two commands share cannot say which call a result answered, as in
    ``approvals suggest``). Memory is bounded by the candidates, not by the history."""
    ids = {call_id for _session, call_id in candidates}
    commands: dict = {}
    id_commands: dict = {}
    for session_id, tool_call_id, command in _iter_terminal_calls(messages, 0.0):
        if tool_call_id not in ids:
            continue
        id_commands.setdefault(tool_call_id, set()).add(command)
        if (session_id, tool_call_id) in candidates:
            commands[(session_id, tool_call_id)] = command
    return {key: cmd for key, cmd in commands.items() if len(id_commands[key[1]]) == 1}


def recent_decisions(db_path: Optional[Path] = None, limit: int = DEFAULT_LIMIT, *,
                     now: Optional[float] = None) -> list[tuple[str, str]]:
    """The newest ``limit`` ``(command, recorded outcome)`` approval decisions in the profile's store,
    newest first. Read-only and bounded: windows widen back from ``now`` only until ``limit`` decisions
    are found, and only candidate rows are held, so a multi-GB store costs memory in ``limit``."""
    from persistence_assembly import open_persistence_reader
    path = _store_target(db_path)
    if path is None or limit <= 0:
        return []
    now = time.time() if now is None else now
    decisions: list[tuple[str, str]] = []
    taken: set = set()
    with open_persistence_reader(path) as store:
        for span in _WINDOWS:
            since = 0.0 if span is None else now - span
            cap = 2 * limit
            while len(decisions) < limit:
                candidates, saturated = _window_candidates(store.messages, since, taken, cap)
                if not candidates:
                    break
                resolved = _resolve_commands(store.messages, candidates)
                taken.update(candidates)
                for key in reversed(candidates):  # newest first within the window
                    if key in resolved and len(decisions) < limit:
                        decisions.append((resolved[key], candidates[key]))
                if not saturated:
                    break
                cap *= 2  # older rows of this window remain: read past the ones just taken
            if len(decisions) >= limit:
                break
    return decisions


def _safe_rule(verdict: dict) -> Optional[str]:
    """The rule a row may show: a built-in guard description, or the rule kind for a user's own
    ``approvals.deny`` glob (its text is the user's command text)."""
    if verdict.get("verdict") == "user-deny":
        return _USER_DENY_RULE
    return verdict.get("rule")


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
            rule = rule or _safe_rule(verdict)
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
    result = compare_modes(recent_decisions(db_path, limit), env_type=env_type)  # newest first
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
