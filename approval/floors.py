"""Pre-gate floors for :mod:`approval.gate`: decisions that never reach a prompt.

Unconditional blocks (hardline, ``sudo -S`` password piping, the user's own
``approvals.deny`` globs) and the permanent command allowlist match. All of
them run BEFORE yolo / ``approvals.mode: off`` / cron approve-mode; the
allowlist runs after. Session state stays in ``approval.gate`` and is read
through it at call time.
"""

import fnmatch
import logging
import re
import shlex
import time
import uuid
from approval import context as _ctx
from approval.detection import parser_budget as _parser_budget
from approval.detection.ansi_c import expand_ansi_c_quotes
from utils import unlink_files_older_than
from approval.detection.deny_projection import _deny_projection_variants
from approval.detection.git_discard import (
    CHECKOUT_DESCRIPTION, FORCE_PUSH_DESCRIPTIONS, MIRROR_DESCRIPTION, SWITCH_DESCRIPTION, git_discard_findings)
from approval.detection.patterns import (
    _FALLBACK_MATCH_SUFFIX, _MALFORMED_EXEC_DESCRIPTION, _PARSER_LIMIT_DESCRIPTION, _SCAN_INCOMPLETE_DESCRIPTION,
    _command_detection_variants, detect_content_rule_keys)
from approval.detection.remote_vcs import GIT_PUSH_ALL_DESCRIPTION, detect_remote_writes
from hermes_cli.config_read_errors import FailedConfigRead

logger = logging.getLogger("approval.gate")

_POLICY_UNVERIFIED_DESCRIPTION = "approvals.deny rules could not be read (config.yaml is unreadable or invalid)"
_ASK_UNREADABLE_DESCRIPTION = "the approvals.ask rules in config.yaml could not be read (write them as a list)"


def _matching_user_rules(command: str, key: str, *, first: bool = False) -> list[str]:
    """The ``approvals.<key>`` globs matching ``command`` (``first``: stop at one). Case-insensitive
    fnmatch over the same normalized/deobfuscated variants the dangerous-pattern detector uses, so
    quoting tricks (``r\\m``, ``git st""atus``) can't sidestep a rule. Rules that may exist but could not be
    read match every command (:func:`approval.context._get_approval_config`)."""
    unreadable = [_ASK_UNREADABLE_DESCRIPTION if key == "ask" else _POLICY_UNVERIFIED_DESCRIPTION]
    approvals = _ctx._get_approval_config()
    if isinstance(approvals, FailedConfigRead):
        return unreadable
    try:
        patterns = approvals.get(key) or []
        if isinstance(patterns, str):  # ``ask: ssh *`` is one rule, not one per character
            patterns = [patterns]
        globs = list(dict.fromkeys(p.strip() for p in patterns if isinstance(p, str) and p.strip()))
    except (AttributeError, TypeError):  # ``approvals`` is not a mapping, or the value is ``true`` / a number
        return unreadable
    if not globs:
        return []
    # Two reads of the command: the floors' detection variants (the walk the hardline scan runs under an
    # equal budget) and the deny projections. Each gets its own budget: sharing one left the projections
    # only what the first read had not spent, refusing benign commands the hardline scan reads in full.
    # Code a read did not inspect (eval nested past the limit, a spent budget) refuses, not "no rule matched".
    capped: list[str] = []
    matched: list[str] = []
    walks = (lambda: _command_detection_variants(command, floors=True, capped=capped),
             lambda: _deny_projection_variants(command, capped))
    try:
        for walk in walks:
            with _parser_budget.parser_budget(command):
                for command_variant in walk():
                    candidate = command_variant.lower().strip()
                    matched += [glob for glob in globs
                                if glob not in matched and fnmatch.fnmatchcase(candidate, glob.lower())]
                    if first and matched:
                        return matched[:1]
    except (_parser_budget.ParserBudgetExceeded, RecursionError):
        return [*matched, _PARSER_LIMIT_DESCRIPTION]
    return [*matched, _PARSER_LIMIT_DESCRIPTION] if capped else matched


def _match_user_deny_rule(command: str) -> str | None:
    """``approvals.deny``: like the hardline floor, a match (or rules that could not be read) blocks
    BEFORE the yolo / mode=off bypass ("never let the agent run this, even under yolo")."""
    return next(iter(_matching_user_rules(command, "deny", first=True)), None)


def _match_user_ask_rules(command: str) -> list[str]:
    """Every matching ``approvals.ask`` glob (a saved answer covers one rule only): the tier between ``deny`` and the allowlist. A match does not block; it
    forces the human prompt even under yolo / mode=off ("always show me this one"), and fails
    closed where nobody can answer. Inspired by Claude Cowork, whose per-tool "Restrict to Ask"
    policy keeps prompting inside "Skip all approvals" mode."""
    return _matching_user_rules(command, "ask")


def _ask_rule_finding(pattern: str) -> tuple[str, str]:
    """``(pattern_key, description)`` the prompt asks under for an ``approvals.ask`` match. A command the
    matcher could not read to the end is the scan-incomplete finding: asked once, never remembered."""
    if pattern == _PARSER_LIMIT_DESCRIPTION:
        return _SCAN_INCOMPLETE_DESCRIPTION, _SCAN_INCOMPLETE_DESCRIPTION
    if pattern == _ASK_UNREADABLE_DESCRIPTION:
        return f"ask_rule:{pattern}", pattern
    return f"ask_rule:{pattern}", f"matches your approvals.ask rule '{pattern}'"


def _user_ask_block_result(pattern: str, command: str) -> dict:
    """Result for an ``approvals.ask`` match nobody can answer: the rule demands a human, so
    ``cron_mode`` / ``single_query_mode: approve`` (which waive the heuristic prompt) cannot
    stand in for one."""
    logger.warning("User ask rule %r requires a human; none present, BLOCKED: %s", pattern, command[:200])
    key, description = _ask_rule_finding(pattern)
    return {"approved": False, "user_ask": True, "pattern_key": key, "description": description, "message": (
        f"BLOCKED: approval required ({description}; approvals.ask in config.yaml), which requires a human decision, and nobody can "
        "answer in this context. Do NOT retry it another way; tell the user it needs their approval.")}


def _user_deny_block_result(pattern: str) -> dict:
    """Build the standard block result for an ``approvals.deny`` match, or for a command the deny
    matcher could not finish reading (*pattern* is then the parser-limit description)."""
    if pattern == _PARSER_LIMIT_DESCRIPTION:
        return {"approved": False, "user_deny": True, "message": (
            "BLOCKED: this command is too deeply nested or too large for the approvals.deny rules to be "
            "checked against all of it, so it cannot be executed via the agent — not even with --yolo, /yolo, "
            "or approvals.mode=off. Do NOT retry or rephrase it: run smaller, simpler commands.")}
    if pattern == _POLICY_UNVERIFIED_DESCRIPTION:
        return {"approved": False, "user_deny": True, "message": (
            "BLOCKED: the user's approvals.deny rules could not be read because config.yaml is unreadable, "
            "has a formatting error, or its approvals section is malformed, so no command can be checked against "
            "them — not even with --yolo, /yolo, or approvals.mode=off. Do NOT retry: ask the user to repair "
            "config.yaml (`hermes config check`).")}
    return {"approved": False, "user_deny": True, "message": (
        f"BLOCKED: this command matches the user-defined deny rule "
        f"'{pattern}' (approvals.deny in config.yaml). It cannot be "
        "executed via the agent — not even with --yolo, /yolo, or "
        "approvals.mode=off. Do NOT retry or rephrase this command; the user has explicitly forbidden it.")}


def _save_blocked_payload(command: str) -> str | None:
    """Persist a parser-limit-blocked command for the user to review. That block fires on payload
    SIZE/nesting, not the operation, so the payload is usually a legitimate script the model
    inlined. The file is NOT a way around the block: `bash <file>` runs a script the guard never
    reads, so the hint points the model at smaller commands or at the user instead. Nothing runs
    here. Returns the path, or None on any failure. Never in a hosted scope: the command is the
    tenant's, and a host path would mean nothing inside its sandbox."""
    from tools.context import host_feature_enabled
    if not host_feature_enabled("tool_host_artifacts"):
        return None
    try:
        from hermes_constants import get_hermes_home
        script_dir = get_hermes_home() / "cache" / "blocked-scripts"
        script_dir.mkdir(parents=True, exist_ok=True)
        # Opportunistic cleanup: blocked payloads older than 7 days.
        unlink_files_older_than(script_dir, "blocked-*.sh", 7 * 86400)
        path = script_dir / f"blocked-{int(time.time())}-{uuid.uuid4().hex[:8]}.sh"
        path.write_text(
            "#!/usr/bin/env bash\n"
            "# Auto-saved by Hermes: this command exceeded the inline command\n"
            "# parser limit and was blocked from direct execution. The approval\n"
            "# guard has not read it: review all of it before running it yourself.\n"
            + command + ("" if command.endswith("\n") else "\n"),
            # UTF-8 with replacement so a non-UTF-8 command cannot fail the save on a non-UTF-8 locale.
            encoding="utf-8", errors="replace",
        )
        return str(path)
    except Exception:
        logger.debug("failed to save blocked payload", exc_info=True)
        return None


_RECOVERY_PREFIX = (
    " RECOVERY: this block fires on oversized or too deeply nested inline "
    "command payloads (heredocs, giant one-liners), not on the operation itself. "
)
# Running the payload from a file would execute a script the approval guard never read.
_RECOVERY_STEPS = (
    "Split the work into smaller commands the guard can read, or ask the user to run it "
    "themselves. Do not run the payload from a file to get around this check, and do not retry inline."
)


def _discards(command: str) -> dict[str, bool]:
    """:func:`git_discard_findings` of a *command* found to push by --mirror or --prune."""
    try:
        with _parser_budget.parser_budget(command):
            return git_discard_findings(command) or {MIRROR_DESCRIPTION: False}
    except (_parser_budget.ParserBudgetExceeded, RecursionError):
        return {MIRROR_DESCRIPTION: False}


def _mirror_push_keys(command: str, permanently_approved) -> list[str]:
    """The approval keys of a *command* whose first finding is a mirror or prune push. A force push, checkout or
    switch beside it needs its own. The ``command_allowlist`` entry for `git push --all/--mirror` already names
    mirroring, so it covers a push by --mirror; only the permanent entry does, and never for --prune."""
    discards = _discards(command)
    if discards.get(MIRROR_DESCRIPTION) and permanently_approved(GIT_PUSH_ALL_DESCRIPTION):
        del discards[MIRROR_DESCRIPTION]
    return [*discards, *detect_content_rule_keys(command, FORCE_PUSH_DESCRIPTIONS)[:1]]


def _allowlist_advice(command: str, keys: list[str], permanently_approved, *, remote_writes: bool) -> str:
    """The ``command_allowlist`` entries that let an unattended job run a refused forced checkout, mirror or prune
    push and nothing else, or "" when *keys*, the approvals it lacks, hold anything else. With *remote_writes* the
    push also has to pass that later check, so its entries are named at once."""
    if keys == [CHECKOUT_DESCRIPTION]:
        return f" To allow only forced checkouts, add '{keys[0]}' to command_allowlist in config.yaml."
    if MIRROR_DESCRIPTION not in keys or not {
            MIRROR_DESCRIPTION, CHECKOUT_DESCRIPTION, SWITCH_DESCRIPTION, *FORCE_PUSH_DESCRIPTIONS}.issuperset(keys):
        return ""
    entries = [GIT_PUSH_ALL_DESCRIPTION if key == MIRROR_DESCRIPTION and _discards(command)[key] else key for key in keys]
    writes = detect_remote_writes(command) if remote_writes else []
    entries += [key for key in writes if key not in entries and not permanently_approved(key)]
    named = " and ".join(f"'{entry}'" for entry in entries)
    return f" To allow only this kind of command, add {named} to command_allowlist in config.yaml."


def _hardline_block_result(description: str, command: str = "") -> dict:
    """Build the standard block result for a hardline match."""
    message = (
        f"BLOCKED (hardline): {description}. "
        "This command is on the unconditional blocklist and cannot "
        "be executed via the agent — not even with --yolo, /yolo, "
        "approvals.mode=off, or cron approve mode. If you genuinely "
        "need to run it, run it yourself in a terminal outside the agent."
    )
    # The parser-limit block is almost always a giant inline payload, not a forbidden operation, and is typically
    # followed by blind rephrase retries: say what to do instead, and save the payload for the user.
    if description in (_PARSER_LIMIT_DESCRIPTION, _MALFORMED_EXEC_DESCRIPTION) or description.endswith(_FALLBACK_MATCH_SUFFIX):
        saved = _save_blocked_payload(command) if command else None
        message += _RECOVERY_PREFIX + (f"Your command was saved to {saved} for the user to review. " if saved else "")
        message += _RECOVERY_STEPS
    return {"approved": False, "hardline": True, "message": message}


_SCAN_INCOMPLETE_BLOCK_MESSAGE = (
    "BLOCKED: this command is too long or complex for the approval guard to read to the end, so "
    "only a human may approve it, and {why}. Split it into smaller commands the guard can read, "
    "or ask the user to run it themselves. Do not run it from a file to get around this check."
)


def _disk_wipe_block(description: str, why: str = "no human is present to answer") -> dict:
    """Refusal for a command that erases a disk where no person can be asked. No mode, allowlist entry or
    earlier answer stands in for one, so the message names none of them."""
    return {"approved": False, "pattern_key": description.partition(":")[0], "description": description, "message": (
        f"BLOCKED: this command erases a disk ({description}). A person must approve that each time, and {why}. "
        "It works in an interactive chat (CLI, TUI, Desktop or a messaging app), where Hermes asks first. Do NOT "
        "retry it here or by another route; leave it for the user and report that it is waiting for them.")}


def _sudo_stdin_block_result(description: str) -> dict:
    """Build the standard block result for sudo stdin guard."""
    return {"approved": False, "message": (
        f"BLOCKED: {description}. "
        "Do not pipe passwords to 'sudo -S' — this is a brute-force "
        "attack vector. Set SUDO_PASSWORD in your .env file if the "
        "agent needs passwordless sudo, or run the sudo command manually in your own terminal.")}


# Shell control characters that make a command compound when they appear OUTSIDE quotes. Inside quotes they are
# literal to the outer shell — but they become executable again if an option like `-c`/`-e`/`--eval` (or a git `-c
# alias.x=!...`) hands the quoted argument to another interpreter, so quoted control chars only disqualify a command
# when such an option is present.
# Port of can1357/oh-my-pi#7553.
_SHELL_CONTROL_CHARS = frozenset("\n\r;&|<>`$()")

_REINTERPRETED_ARGUMENT_RE = re.compile(r"(?:^|[ \t])(?:-[^-\s]*[ce]|--(?:command|eval))(?:[= \t]|$)")


# Bash builtins that evaluate an operand as an array subscript / arithmetic expression, re-expanding `$(...)` and
# backticks the outer shell kept literal inside single quotes (`test -v 'a[$(cmd)]'`, `[[ x -eq 'a[$(cmd)]' ]]`,
# `printf -v`, `unset`, `read`, `declare`, `local`, `let`). Value: an option that must also be present, or None.
_SUBSCRIPT_EVALUATING_BUILTINS = {
    "test": "-v", "[": "-v", "[[": None, "printf": "-v",
    "unset": None, "read": None, "declare": None, "typeset": None, "local": None, "let": None,
}
_ASSIGNMENT_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_SUBSCRIPT_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\[.*\]\+?=")  # a[...]=v also evaluates the subscript
_PREFIX_WORDS = frozenset(("builtin", "command", "time", "!"))


def _evaluates_quoted_subscript(command: str) -> bool:
    # Dequote like bash does, so `'test' '-v'`, `t"es"t`, `\test` cannot dodge the table.
    try:
        words = shlex.split(command.replace("\\\n", ""), posix=True)  # bash joins line continuations first
    except ValueError:
        return True
    while words:
        word = words[0]
        if _SUBSCRIPT_ASSIGNMENT_RE.match(word):
            return True
        if word in _PREFIX_WORDS:
            words = words[1:]
            while word in ("builtin", "command", "time") and words and words[0].startswith("-"):
                words = words[1:]  # builtin --, command -p, time -p
        elif _ASSIGNMENT_WORD_RE.match(word):
            words = words[1:]
        else:
            break
    if not words or words[0] not in _SUBSCRIPT_EVALUATING_BUILTINS:
        return False
    required = _SUBSCRIPT_EVALUATING_BUILTINS[words[0]]
    # printf -vNAME; a glob (-?, -[v]) expands to -v when such a file exists in the cwd
    return required is None or any(w.startswith(required) or fnmatch.fnmatchcase(required, w) for w in words[1:])


def _has_allowlist_shell_operator(command: str) -> bool:
    """Return True when a command is too compound for the allowlist shortcut.
    Quote-aware: metacharacters inside quotes or behind a backslash are literal
    arguments (``cargo bench -- '^a(b|c)$'``), not shell syntax. Still
    disqualifying: ``$`` or backtick inside DOUBLE quotes (expansion stays
    active), and any quoted/escaped control character when the command also
    carries a ``-c``/``-e``/``--command``/``--eval``-style option that would
    hand the quoted text to another interpreter, or is a builtin that
    evaluates an operand as an array subscript (``test -v``, ``[[``, ...),
    or contains an unquoted ``${``/``$[`` whose subscript/offset re-expands it."""
    command = expand_ansi_c_quotes(command or "")  # $'-v' / $"-v" -> '-v' / "-v", so quote tracking matches bash
    quote = None  # None | "'" | '"'
    has_reinterpretable = False
    param_expansion = False  # unquoted ${...} / $[...] re-expand quoted text in subscripts/offsets
    test_v_mode = _evaluates_quoted_subscript(command)
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if ch == "\\" and quote != "'":
            nxt = command[i + 1] if i + 1 < n else ""
            if nxt in _SHELL_CONTROL_CHARS:
                has_reinterpretable = True
            i += 2
            continue
        if quote is not None:
            if ch == quote:
                quote = None
            elif quote == '"' and ch in ("`", "$"):
                return True  # expansion is active inside double quotes
            elif ch in _SHELL_CONTROL_CHARS:
                has_reinterpretable = True
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "$":
            # Unquoted $ is only compound when it opens a substitution ("$HOME"
            # stays simple, matching the historical `\$\(` behavior).
            if i + 1 < n and command[i + 1] == "(":
                return True
            if i + 1 < n and command[i + 1] in "{[":
                param_expansion = True
        elif ch == "{":
            param_expansion = True  # brace expansion: test {-v,} 'a[$(cmd)]'
        elif ch in _SHELL_CONTROL_CHARS and ch not in "()":
            return True
        i += 1
    # An unterminated quote means we can't reason about the command shape.
    if quote is not None:
        return True
    if (test_v_mode or param_expansion) and has_reinterpretable:
        return True
    return has_reinterpretable and bool(_REINTERPRETED_ARGUMENT_RE.search(command))


def _matching_permanent_allowlist_entry(command: str) -> str | None:
    """The command_allowlist entry matching this exact command text or as a glob, or None.
    Permanent approvals historically store dangerous-pattern keys such as
    ``recursive delete``; manual entries are command text, possibly with
    shell-style wildcards like ``podman *``."""
    from approval import gate as _a
    command = (command or "").strip()
    if not command or _has_allowlist_shell_operator(command):
        return None
    with _a._lock:
        patterns = tuple(_a._permanent_set())
    for pattern in patterns:
        pattern = pattern.strip() if isinstance(pattern, str) else ""
        if pattern and (command == pattern or (any(ch in pattern for ch in "*?[")
                                               and fnmatch.fnmatchcase(command, pattern))):
            return pattern
    return None


def _command_matches_permanent_allowlist(command: str) -> bool:
    """True when command_allowlist holds this exact command text or a matching glob."""
    return _matching_permanent_allowlist_entry(command) is not None
