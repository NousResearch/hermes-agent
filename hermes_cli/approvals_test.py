"""``hermes approvals test`` — dry-run approval verdict for a command.

Answers "what would the approval system do with this command?" WITHOUT running it, prompting anyone,
or persisting anything. It composes the REAL runtime evaluators from ``approval.gate`` in the same
order the runtime guard (``check_all_command_guards``) applies them:

1. container-skip gate (isolated backends bypass all guards but ``approvals.deny``; a Docker backend
that bind-mounts host paths is not isolated), 2. hardline blocklist (never
bypassable, fires before yolo/off), 3. sudo-stdin guard (unconditional), 4. user ``approvals.deny``
rules (fire before yolo/off), 5. yolo / ``approvals.mode: off`` bypass (which refuses a command
the hardline scan could not read to the end: only a human may approve that; a command that erases,
formats or overwrites a disk still asks), 6. permanent ``command_allowlist`` (not for either),
7. dangerous-pattern detection (would prompt).
"""

from __future__ import annotations

import importlib
import json
import re
import shlex

EXIT_ALLOW = 0
EXIT_USAGE = 1
EXIT_ASK = 2
EXIT_DENY = 3

# A standalone argv word that is shell grammar, not argument data. The outer shell
# only hands these to us as separate words after quoting/escaping the target
# program's own syntax, so re-quoting them would hide the operator from the
# detectors. Keep metacharacters embedded in an ordinary word quoted: those are
# data. A complete target program with glued syntax belongs in one raw argument.
_SHELL_GRAMMAR_TOKENS = frozenset({
    ";", ";;", ";&", ";;&", "&", "&&", "|", "||", "|&",
    "(", ")", "{", "}", "[[", "]]", "((", "))", "!", "\n",
})
# Optional fd prefix and target, e.g. `2>`, `2>&1`, `0<&-`, plus `&>`/`&>>`.
_SHELL_REDIRECT_RE = re.compile(
    r"^(?:&>>?|(?:\d+)?(?:>>|<<-|<<<|<<|<>|<&|>&|>\||[<>])(?:\d+|-)?)$"
)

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


def evaluate_command(command: str, env_type: str = "local") -> dict:
    """Return the dry-run verdict for *command* on *env_type*.

    Pure composition of the runtime evaluators — no execution, prompt or persistence. The dict
    carries ``verdict``, ``exit_code``, ``rule``, ``detail`` and ``normalized_variants`` (the
    de-obfuscated forms the detectors actually evaluated).
    """
    from approval import gate as approval
    from approval import context as approval_context, floors as approval_floors
    from approval.detection import patterns as approval_detection
    from approval.detection.git_discard import CHECKOUT_DESCRIPTION, MIRROR_DESCRIPTION, SWITCH_DESCRIPTION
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
    bypass = (approval._YOLO_MODE_FROZEN
              or approval.is_current_session_yolo_enabled()
              or approval_context._get_approval_mode() == "off")
    if unread and bypass:
        return result(
            "scan-incomplete-deny", rule=approval_detection._SCAN_INCOMPLETE_DESCRIPTION,
            detail="the hardline scan could not read the whole command, so only a human may approve "
                   "it; --yolo / approvals.mode: off (like cron/-q/unattended contexts) refuse it",
        )
    wiped = approval.disk_wipe(command)
    if wiped:
        return result(
            "ask-approval", rule=": ".join(wiped),
            detail="erases a disk: the runtime asks a person every time, also under --yolo / approvals.mode: off "
                   "(no saved approval or command_allowlist entry covers it), and refuses it where nobody can "
                   "answer (cron, -q, unattended platforms)",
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
    is_dangerous, pattern_key, description = approval_detection.detect_dangerous_command(command)
    if is_dangerous and unread:
        return result(
            "ask-approval", rule=description,
            detail="the hardline scan could not read the whole command: the runtime asks a human "
                   "once (no session/always scope; smart approval does not decide it) and refuses it "
                   "where no human can answer (cron, -q, unattended platforms)",
        )
    if is_dangerous and pattern_key in (MIRROR_DESCRIPTION, CHECKOUT_DESCRIPTION, SWITCH_DESCRIPTION):  # refusals name their entry
        pending = approval._unapproved_findings(command, approval._is_permanently_approved)
        if pending is None:
            return result("allow", detail="a rule key in command_allowlist covers it (permanently approved)")
        pattern_key, description = pending[0][0], pending[1]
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
    print("normalized trace (variants the detectors evaluated):")
    for v in verdict["normalized_variants"]:
        print(f"  - {v}")


_TOOL_VERDICT_EXIT = {"allow": EXIT_ALLOW, "ask": EXIT_ASK, "deny": EXIT_DENY}


def _coerced_like_runtime(tool_name: str, call_args: dict) -> dict:
    """The runtime judges schema-coerced arguments (``tools.calls``), so the preview must too: a
    JSON-encoded array string becomes a list before any ``approvals.tools`` rule sees it."""
    from tools.arg_coercion import coerce_tool_args
    from tools.registry import registry

    if registry.get_schema(tool_name) is None:
        importlib.import_module("tools.schemas")  # loads built-in and plugin tools, as the agent does
    return coerce_tool_args(tool_name, call_args)


def _tool_test_command(args) -> int:
    """``hermes approvals test --tool NAME [--args JSON]``: preview the ``approvals.tools`` decision."""
    from approval.tool_policy import explain_tool_call

    try:
        raw_args = getattr(args, "tool_args", None)
        call_args = {} if raw_args is None else json.loads(raw_args)
    except json.JSONDecodeError as exc:
        print(f"--args must be a JSON object: {exc}")
        return EXIT_USAGE
    if not isinstance(call_args, dict):
        print("--args must be a JSON object, e.g. '{\"target\": \"telegram:123\"}'")
        return EXIT_USAGE
    if args.tool.startswith("mcp__"):
        importlib.import_module("tools.mcp.schema").load_cached_tool_names()
    verdict = explain_tool_call(args.tool, _coerced_like_runtime(args.tool, call_args))
    if getattr(args, "json", False):
        print(json.dumps(verdict, indent=2))
    else:
        print(f"tool    : {verdict['invocation']}")
        print(f"verdict : {verdict['verdict']}  (exit {_TOOL_VERDICT_EXIT[verdict['verdict']]})")
        if verdict["deciding_rules"]:
            print(f"rule    : {', '.join(verdict['deciding_rules'])}")
        print(f"detail  : {verdict['detail']}")
        print("matching approvals.tools rules (strictest wins: deny, then ask, then allow):")
        for row in verdict["matched"] or [{"rule": "(none)", "verb": "-"}]:
            print(f"  - {row['rule']}: {row['verb']}")
    return _TOOL_VERDICT_EXIT[verdict["verdict"]]


def _is_shell_grammar_token(word: str) -> bool:
    """True when *word* is itself shell syntax, so it must stay unquoted."""
    return word in _SHELL_GRAMMAR_TOKENS or _SHELL_REDIRECT_RE.fullmatch(word) is not None


def _reconstruct_command(words: list[str]) -> str:
    """Project shell-split argv back to a command string for the detectors."""
    if len(words) == 1:
        return words[0]
    return " ".join(
        word if _is_shell_grammar_token(word) else shlex.quote(word)
        for word in words
    )


def approvals_test_command(args) -> int:
    """Handle ``hermes approvals test <command...>``. Returns the exit code."""
    words = list(getattr(args, "command_words", None) or [])
    # argparse REMAINDER keeps a leading "--" separator; it is not part of the command.
    if words and words[0] == "--":
        words = words[1:]
    if getattr(args, "tool", None):
        if words:
            print("usage: pass either --tool NAME [--args JSON] or a command, not both")
            return EXIT_USAGE
        return _tool_test_command(args)
    if getattr(args, "tool_args", None) is not None:
        print("usage: --args needs --tool NAME (hermes approvals test --tool NAME --args JSON)")
        return EXIT_USAGE
    if not words:
        print("usage: hermes approvals test [--env-type TYPE] [--json] -- <command...>")
        return EXIT_USAGE

    # Re-quote shell-split words: the caller's shell already stripped their quoting, and
    # the detectors are quote-aware, so a bare space join would let quoted metacharacters
    # (; | $()) reach them as real operators and diverge from the runtime verdict.
    # Standalone shell grammar tokens (`;`, `|`, `&&`, redirects) stay unquoted so the
    # target's own syntax keeps its meaning; ordinary words use shlex.quote so embedded
    # metacharacters stay data. A single word is already the complete command string;
    # evaluate it verbatim.
    command = _reconstruct_command(words)
    verdict = evaluate_command(command, env_type=getattr(args, "env_type", None) or "local")
    if getattr(args, "json", False):
        print(json.dumps(verdict, indent=2))
    else:
        _render_text(verdict)
    return verdict["exit_code"]
