"""``hermes approvals test`` — dry-run approval verdict for a command.

Answers "what would the approval system do with this command?" WITHOUT running it, prompting anyone,
or persisting anything. It composes the REAL runtime evaluators from ``approval.gate`` in the same
order the runtime guard (``check_all_command_guards``) applies them:

1. container-skip gate (isolated backends bypass all guards but ``approvals.deny``; a Docker backend
that bind-mounts host paths is not isolated), 2. hardline blocklist (never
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


def _docker_host_access(env_type: str) -> bool:
    """True when *env_type* is Docker and the configured Docker settings expose host paths (bind
    mounts, or the cwd mounted at /workspace): the runtime guard then takes the normal flow.

    Read from the Docker settings themselves, not from the active backend's resolved config, so
    ``--env-type docker`` answers for Docker even when the configured backend is another one."""
    if env_type != "docker":
        return False
    from tools.terminal_tool import (
        _docker_has_host_access, _ensure_terminal_env_bridged, _parse_env_var, _tenv_bool,
    )
    _ensure_terminal_env_bridged()
    try:
        volumes = _parse_env_var("TERMINAL_DOCKER_VOLUMES", "[]", json.loads, "valid JSON")
    except ValueError:
        return True  # unreadable mounts: never claim isolation the runtime could not confirm
    return _docker_has_host_access({
        "env_type": "docker", "docker_volumes": volumes,
        "docker_mount_cwd_to_workspace": _tenv_bool("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "false"),
    })


def _user_deny_detail(pattern: str, even: str) -> str:
    """Why a user-deny verdict fired: a matching rule, or rules that could not be read at all."""
    from approval import floors
    if pattern == floors._POLICY_UNVERIFIED_DESCRIPTION:
        return (f"the approvals.deny rules could not be read (config.yaml is unreadable, has a formatting error, or its "
                f"approvals section is malformed): every command is blocked {even} until it is fixed (`hermes config check`)")
    return f"matches a user-defined approvals.deny rule in config.yaml (blocked {even})"


def evaluate_command(command: str, env_type: str = "local", mode: str | None = None, *, trace: bool = True) -> dict:
    """Return the dry-run verdict for *command* on *env_type*.

    ``mode`` answers for that ``approvals.mode`` instead of the configured one (``approvals compare``
    derives all three outcomes from one manual pass without a normalized trace). Pure composition of the runtime evaluators — no execution, prompt or persistence. The dict
    carries ``verdict``, ``exit_code``, ``rule``, ``detail`` and ``normalized_variants`` (the
    de-obfuscated forms the detectors actually evaluated). Its config reads are side-effect free: a
    preview never initializes a cold profile or writes a config backup.
    """
    from hermes_cli.config_store import without_config_backups
    with without_config_backups():
        return _evaluate(command, env_type, mode, trace)


def _evaluate(command: str, env_type: str, mode: str | None, trace: bool) -> dict:
    from approval import gate as approval
    from approval import context as approval_context, floors as approval_floors
    from approval.detection import patterns as approval_detection
    # The gate already syncs allowlist deltas. A bulk reload would erase unsaved grants.
    variants = list(approval_detection._command_detection_variants(command)) if trace else []

    def result(verdict: str, rule=None, detail: str = "") -> dict:
        return {
            "command": command, "env_type": env_type, "verdict": verdict,
            "exit_code": _VERDICT_EXIT[verdict], "rule": rule, "detail": detail,
            "normalized_variants": variants,
        }

    # 1. Isolated container backends skip every guard except the operator's approvals.deny
    #    (fires BEFORE the hardline floor at runtime). A Docker backend that bind-mounts host paths
    #    is not isolated: read its mounts the way the terminal tool does before it calls the guards.
    if approval._should_skip_container_guards(env_type, has_host_access=_docker_host_access(env_type)):
        deny_pattern = approval_floors._match_user_deny_rule(command)
        if deny_pattern is not None:
            return result(
                "user-deny", rule=deny_pattern,
                detail=_user_deny_detail(deny_pattern, "even in an isolated container, under --yolo / mode=off"),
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

    from agent.runtime_self_protection import command_deletes_runtime
    if command_deletes_runtime(command):
        return result("hardline-deny", rule="runtime self-protection", detail="would delete the running interpreter or its environment")

    # 3. Sudo stdin guard — unconditional, like the hardline floor.
    is_sudo_guess, sudo_desc = approval_detection._check_sudo_stdin_guard(command)
    if is_sudo_guess:
        return result("hardline-deny", rule=sudo_desc, detail="sudo stdin guard (unconditional block)")

    # 4. User-defined approvals.deny rules — fire before yolo/off.
    deny_pattern = approval_floors._match_user_deny_rule(command)
    if deny_pattern is not None:
        return result(
            "user-deny", rule=deny_pattern, detail=_user_deny_detail(deny_pattern, "even under --yolo / mode=off"),
        )

    # 5. Yolo / approvals.mode=off bypass. A command the hardline scan could not finish is
    #    human-only, so the bypass refuses it instead (as the runtime does).
    unread = approval_detection.hardline_scan_incomplete(command)
    effective_mode = mode or approval_context._get_approval_mode()
    bypass = (approval._YOLO_MODE_FROZEN
              or approval.is_current_session_yolo_enabled()
              or effective_mode == "off")
    if unread and bypass:
        return result(
            "scan-incomplete-deny", rule=approval_detection._SCAN_INCOMPLETE_DESCRIPTION,
            detail="the hardline scan could not read the whole command, so only a human may approve "
                   "it; --yolo / approvals.mode: off (like cron/-q/unattended contexts) refuse it",
        )
    if bypass:
        return result(
            "allow",
            detail="approval bypass active (--yolo or approvals.mode: off); "
                   "only hardline/deny rules would block",
        )

    # 6. Permanent command_allowlist (never for a command the hardline scan could not finish).
    if not unread and approval_floors._command_matches_permanent_allowlist(command):
        return result("allow", detail="matches command_allowlist in config.yaml (permanently approved)")

    # 7. Dangerous-pattern detection → would prompt.
    pending = approval._pending_findings(approval._command_findings(command), approval._is_permanently_approved)
    if not pending:
        return result("allow", detail="no outstanding approval required")
    keys, description = pending
    if unread or approval_detection._SCAN_INCOMPLETE_DESCRIPTION in keys:
        return dict(result(
            "ask-approval", rule=description,
            detail="the hardline scan could not read the whole command: the runtime asks a human "
                   "once (no session/always scope; smart approval does not decide it) and refuses it "
                   "where no human can answer (cron, -q, unattended platforms)",
        ), human_only=True, incomplete=bool(unread))
    verdict = result("ask-approval", rule=description,
                     detail=f"matches a dangerous-command pattern; the runtime would raise an interactive approval prompt (pattern key: {keys[0]!r})")
    if not approval.SMART_MANUAL_ONLY_DESCRIPTIONS.isdisjoint(keys):
        verdict["human_only"] = True
    return verdict


def _render_text(verdict: dict) -> None:
    print(f"command : {verdict['command']}")
    print(f"env-type: {verdict['env_type']}")
    print(f"verdict : {verdict['verdict']}  (exit {verdict['exit_code']})")
    if verdict["rule"]:
        print(f"rule    : {verdict['rule']}")
    if verdict["detail"]:
        print(f"detail  : {verdict['detail']}")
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
