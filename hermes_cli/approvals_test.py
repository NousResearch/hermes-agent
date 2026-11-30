"""``hermes approvals test`` — dry-run approval verdict for a command.

Answers "what would the approval system do with this command?" WITHOUT running it, prompting anyone,
or persisting anything. It composes the REAL runtime evaluators from ``tools.approval`` in the same
order the runtime guard (``check_all_command_guards``) applies them:

1. container-skip gate (isolated backends bypass all guards), 2. hardline blocklist (never
bypassable, fires before yolo/off), 3. sudo-stdin guard (unconditional), 4. user ``approvals.deny``
rules (fire before yolo/off), 5. yolo / ``approvals.mode: off`` bypass (which refuses a command
the hardline scan could not read to the end: only a human may approve that), 6. permanent
``command_allowlist`` (not for such a command), 7. dangerous-pattern detection (would prompt).
"""

from __future__ import annotations

import json

EXIT_ALLOW = 0
EXIT_USAGE = 1
EXIT_ASK = 2
EXIT_DENY = 3

_VERDICT_EXIT = {
    "allow": EXIT_ALLOW, "ask-approval": EXIT_ASK, "hardline-deny": EXIT_DENY,
    "user-deny": EXIT_DENY, "scan-incomplete-deny": EXIT_DENY,
}


_ALLOWLIST_REASONS = {
    "empty_command": "the command text is empty",
    "scan_incomplete": "the hardline scan could not read the whole command, so only a human "
                       "may approve it (the allowlist cannot pre-approve it)",
    "compound_command": "the command carries an unquoted shell operator, so the allowlist "
                        "shortcut never applies to it — split it into a single clean command",
    "no_matching_entry": "no entry in command_allowlist matches this command text",
}


def _allowlist_report(command: str) -> dict:
    """How ``command_allowlist`` treats *command*: the matched entry, or why it did not match.

    A refused command used to say only "no rule matched", leaving the operator to
    guess between an unquoted shell operator, an unreadable hardline scan and a
    genuinely absent entry. This names the reason.
    """
    from tools import approval_floors
    entry, reason = approval_floors._permanent_allowlist_match(command)
    return {
        "matched_entry": entry,
        "match_reason": reason,
        "explanation": _ALLOWLIST_REASONS.get(reason or "", ""),
    }


def evaluate_command(command: str, env_type: str = "local") -> dict:
    """Return the dry-run verdict for *command* on *env_type*.

    Pure composition of the runtime evaluators — no execution, prompt or persistence. The dict
    carries ``verdict``, ``exit_code``, ``rule``, ``detail`` and ``normalized_variants`` (the
    de-obfuscated forms the detectors actually evaluated).
    """
    from tools import approval
    from tools import approval_context, approval_detection, approval_floors
    # Sync config-persisted "always" patterns so the allowlist check below sees what the runtime
    # would see (load is read-only).
    try:
        approval.load_permanent_allowlist()
    except Exception:
        pass

    variants = list(approval_detection._command_detection_variants(command))

    def result(verdict: str, rule=None, detail: str = "") -> dict:
        return {
            "command": command, "env_type": env_type, "verdict": verdict,
            "exit_code": _VERDICT_EXIT[verdict], "rule": rule, "detail": detail,
            "normalized_variants": variants,
            "allowlist": _allowlist_report(command),
        }

    # 1. Isolated container backends skip every guard except the operator's approvals.deny
    #    (fires BEFORE the hardline floor at runtime).
    if approval._should_skip_container_guards(env_type):
        deny_pattern = approval_floors._match_user_deny_rule(command)
        if deny_pattern is not None:
            return result(
                "user-deny", rule=deny_pattern,
                detail="matches a user-defined approvals.deny rule in config.yaml "
                       "(blocked even in an isolated container, under --yolo / mode=off)",
            )
        return result(
            "allow",
            detail=(f"env_type '{env_type}' is an isolated container backend; "
                    "the runtime skips all command guards for it except approvals.deny"),
        )

    # 2. Hardline blocklist — never bypassable, even under yolo.
    is_hardline, hardline_desc = approval_detection.detect_hardline_command(command)
    if is_hardline:
        return result(
            "hardline-deny", rule=hardline_desc,
            detail="matches the hardline blocklist (never bypassable, "
                   "blocked even under --yolo / approvals.mode=off)",
        )

    # 3. Sudo stdin guard — unconditional, like the hardline floor.
    is_sudo_guess, sudo_desc = approval_detection._check_sudo_stdin_guard(command)
    if is_sudo_guess:
        return result("hardline-deny", rule=sudo_desc, detail="sudo stdin guard (unconditional block)")

    # 4. User-defined approvals.deny rules — fire before yolo/off.
    deny_pattern = approval_floors._match_user_deny_rule(command)
    if deny_pattern is not None:
        return result(
            "user-deny", rule=deny_pattern,
            detail="matches a user-defined approvals.deny rule in "
                   "config.yaml (blocked even under --yolo / mode=off)",
        )

    # 5. Yolo / approvals.mode=off bypass. A command the hardline scan could not finish is
    #    human-only, so the bypass refuses it instead (as the runtime does).
    unread = approval_detection.hardline_scan_incomplete(command)
    bypass = (approval._YOLO_MODE_FROZEN
              or approval.is_current_session_yolo_enabled()
              or approval_context._get_approval_mode() == "off")
    if unread and bypass:
        return result(
            "scan-incomplete-deny", rule=approval_detection._SCAN_INCOMPLETE_DESCRIPTION,
            detail="the hardline scan could not read the whole command, so only a human may approve "
                   "it; --yolo / approvals.mode: off (like cron/-q/unattended contexts) refuse it",
        )
    if (approval._YOLO_MODE_FROZEN
            or approval.is_current_session_yolo_enabled()
            or approval_context._get_approval_mode() == "off"):
        return result(
            "allow",
            detail="approval bypass active (--yolo or approvals.mode: off); "
                   "only hardline/deny rules would block",
        )

    # 6. Permanent command_allowlist (never for a command the hardline scan could not finish).
    allowlist_entry, _ = approval_floors._permanent_allowlist_match(command)
    if not unread and allowlist_entry is not None:
        return result("allow", detail="matches command_allowlist in config.yaml (permanently approved)")

    # 7. Dangerous-pattern detection → would prompt.
    is_dangerous, pattern_key, description = approval_detection.detect_dangerous_command(command)
    if is_dangerous and unread:
        return result(
            "ask-approval", rule=description,
            detail="the hardline scan could not read the whole command: the runtime asks a human "
                   "once (no session/always scope; smart approval does not decide it) and refuses it "
                   "where no human can answer (cron, -q, unattended platforms)",
        )
    if is_dangerous:
        return result(
            "ask-approval", rule=description,
            detail="matches a dangerous-command pattern; the runtime would "
                   f"raise an interactive approval prompt (pattern key: "
                   f"{pattern_key!r})",
        )

    return result("allow", detail="no guard matched; would run without a prompt")


def _render_text(verdict: dict) -> None:
    print(f"command : {verdict['command']}")
    print(f"env-type: {verdict['env_type']}")
    print(f"verdict : {verdict['verdict']}  (exit {verdict['exit_code']})")
    if verdict["rule"]:
        print(f"rule    : {verdict['rule']}")
    if verdict["detail"]:
        print(f"detail  : {verdict['detail']}")
    allowlist = verdict.get("allowlist") or {}
    if allowlist.get("matched_entry"):
        print(f"allowlist: matched entry {allowlist['matched_entry']!r}")
    elif allowlist.get("match_reason"):
        print(f"allowlist: not matched — {allowlist.get('explanation') or allowlist['match_reason']}")
    print("normalized trace (variants the detectors evaluated):")
    for v in verdict["normalized_variants"]:
        print(f"  - {v}")


def approvals_test_command(args) -> int:
    """Handle ``hermes approvals test <command...>``. Returns the exit code."""
    words = list(getattr(args, "command_words", None) or [])
    # argparse REMAINDER keeps a leading "--" separator; it is not part of the command.
    if words and words[0] == "--":
        words = words[1:]
    if not words:
        print("usage: hermes approvals test [--env-type TYPE] [--json] -- <command...>")
        return EXIT_USAGE

    verdict = evaluate_command(" ".join(words), env_type=getattr(args, "env_type", None) or "local")
    if getattr(args, "json", False):
        print(json.dumps(verdict, indent=2))
    else:
        _render_text(verdict)
    return verdict["exit_code"]
