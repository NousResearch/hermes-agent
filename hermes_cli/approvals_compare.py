"""``hermes approvals compare`` — preview each approval mode against recent approval decisions.

Answers "what would my recent work have looked like under manual / smart / off?" without running
anything, asking a model, or changing config. Each recent decision (a terminal command that was
approved, denied, auto-approved or blocked, read from the profile's session store) is re-judged with
:func:`hermes_cli.approvals_test.evaluate_command`, the dry-run composition of the runtime guards, once
per decision.

Outcomes per mode are ``run`` / ``ask`` / ``block`` / ``unknown``. ``unknown`` is the smart-mode case the
runtime hands to its model classifier: this preview never calls it, so it does not guess. Every row lands
in exactly one outcome per mode, so each mode's counts add up to the number of decisions.

The result is redacted: rows (newest first) carry the matched built-in rule's description (a user's own
``approvals.deny`` glob is named only as such) and the recorded outcome, never the command text, so a
client can show it without displaying what ran.
"""

from __future__ import annotations

import json
from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from hermes_cli.config_store import without_config_backups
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


def _resolve_commands(messages, candidates, scanned: dict) -> dict:
    """``{(session_id, call_id): command}`` for the candidates whose call is unambiguous.

    A result answers a call in its own session, so ids are compared per session: ``call_0`` in two
    sessions is two calls, while one id two different commands share inside a session resolves to
    nothing. ``scanned`` caches each session's ``{call_id: command or None}`` across batches, so a
    session's history is read at most once however many batches ask about it."""
    fresh = list(dict.fromkeys(session for session, _call in candidates if session not in scanned))
    if fresh:
        for session in fresh:
            scanned[session] = {}
        narrowed = SimpleNamespace(terminal_tool_call_payloads=partial(
            messages.terminal_tool_call_payloads, session_ids=fresh))
        for session_id, call_id, command in _iter_terminal_calls(narrowed, 0.0):
            calls = scanned[session_id]
            if calls.setdefault(call_id, command) != command:
                calls[call_id] = None
    return {key: cmd for key in candidates if (cmd := scanned[key[0]].get(key[1])) is not None}


@without_config_backups()
def recent_decisions(db_path: Optional[Path] = None, limit: int = DEFAULT_LIMIT) -> list[tuple[str, str]]:
    """Stream by decision time, resolving fixed-size batches until enough distinct calls match."""
    from persistence_assembly import open_persistence_reader
    path = _store_target(db_path)
    if path is None or limit <= 0:
        return []
    decisions: dict = {}
    scanned: dict = {}
    # Non-WAL stores hold a non-reentrant mutex until the result stream closes.
    # Resolve the matching calls on a separate read-only connection.
    with open_persistence_reader(path) as store, open_persistence_reader(path) as calls:
        rows = store.messages.blocked_tool_result_payloads(since_ts=0.0, newest_first=True)
        try:
            while len(decisions) < limit:
                candidates: dict = {}
                for session_id, call_id, tool, content in rows:
                    if tool != "terminal":
                        continue
                    key = (session_id, _bare_call_id(call_id))
                    if key not in decisions and (outcome := _recorded_outcome(content)) is not None:
                        candidates.setdefault(key, outcome)
                    if len(candidates) >= 2 * limit:
                        break
                if not candidates:
                    break
                resolved = _resolve_commands(calls.messages, candidates, scanned)
                for key, recorded in candidates.items():
                    if key in resolved and len(decisions) < limit:
                        decisions[key] = (resolved[key], recorded)
        finally:
            if close := getattr(rows, "close", None):
                close()
    return list(decisions.values())


def _safe_rule(verdict: dict) -> Optional[str]:
    """The rule a row may show: a built-in guard description, or the rule kind for a user's own
    ``approvals.deny`` glob (its text is the user's command text)."""
    if verdict.get("verdict") == "user-deny":
        return _USER_DENY_RULE
    return verdict.get("rule")


def mode_outcome(verdict: dict, mode: str) -> str:
    """Only the prompt stage differs by mode. Unconditional floors apply to all three."""
    outcome = _VERDICT_OUTCOME[verdict["verdict"]]
    if outcome == "ask":
        if mode == "off":
            return "block" if verdict.get("incomplete") else "run"
        if mode == "smart" and not verdict.get("human_only"):
            return "unknown"
    return outcome


def compare_modes(decisions: list[tuple[str, str]], env_type: str = "local") -> dict:
    """Redacted per-mode comparison of ``decisions``: totals per mode (each adds up to ``total``) and one
    row per decision with its rule description and recorded outcome, no command text."""
    from hermes_cli.approvals_test import evaluate_command
    totals = {mode: Counter({o: 0 for o in OUTCOMES}) for mode in MODES}
    rows = []
    for command, recorded in decisions:
        verdict = evaluate_command(command, env_type=env_type, mode="manual", trace=False)
        outcomes, rule = {}, _safe_rule(verdict)
        for mode in MODES:
            outcomes[mode] = mode_outcome(verdict, mode)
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


@without_config_backups()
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
