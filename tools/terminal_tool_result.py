"""Foreground result post-processing for the terminal tool (cwd dual-write,
sudo handling, transform hook, truncation, ANSI strip, redaction, exit-code
notes/hints, spill redaction, verification evidence) + exit-code tables. Lazy
``tools.terminal_tool`` lookups keep the origin's monkeypatch points authoritative.
"""

import json
import logging
import os
import re
import signal
from contextlib import contextmanager
from functools import partial
from typing import Any, Optional

from agent.redaction.as_read import strip_codes
from tools.clean_truncation import truncate_middle
from tools.user_device.routes import current_machine_shell

logger = logging.getLogger("tools.terminal_tool")


@contextmanager
def _quiet(label: str):
    """Best-effort block: swallow any exception, logging it at DEBUG."""
    try:
        yield
    except Exception:
        logger.debug("%s failed", label, exc_info=True)


# Signal-death notes keyed by signum, used for both ``-signum`` (subprocess)
# and ``128+signum`` (shell) encodings. Curated, not exhaustive, so a
# legitimate application exit code is never mislabeled; 130/SIGINT is owned
# by the executor's interrupt-marker path and excluded.
_SIGNAL_EXIT_NOTES: dict[int, str] = {
    3:  "SIGQUIT (quit from keyboard)",
    4:  "SIGILL (illegal instruction — corrupt binary or wrong architecture)",
    6:  "SIGABRT (abort — assertion failure, fatal runtime error, or glibc abort)",
    7:  "SIGBUS (bus error — misaligned or unmapped memory access)",
    8:  "SIGFPE (fatal arithmetic error, e.g. integer division by zero)",
    9:  "SIGKILL — often the kernel OOM killer on memory exhaustion, or an explicit kill -9",
    11: "SIGSEGV (segmentation fault — the program crashed)",
    13: "SIGPIPE (wrote to a closed pipe — e.g. output piped to a reader that exited)",
    15: "SIGTERM (terminated — kill/timeout or shutdown requested it to stop)",
    24: "SIGXCPU (CPU time limit exceeded)",
    25: "SIGXFSZ (file size limit exceeded)",
}


def _interpret_signal_exit(exit_code: int) -> str | None:
    """Note for a signal-termination exit code, or None. Negative codes are
    definite (subprocess semantics); 128+signum is the shell convention and a
    program *can* exit 139 itself, so those notes hedge with "usually"."""
    if exit_code < 0:
        signum = -exit_code
        if signum == 2:  # SIGINT — executor's interrupt-marker path owns it
            return None
        if note := _SIGNAL_EXIT_NOTES.get(signum):
            return f"Command terminated by signal {signum}: {note}"
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = f"signal {signum}"
        return f"Command terminated by {name} (signal {signum})"
    if exit_code > 128 and (note := _SIGNAL_EXIT_NOTES.get(exit_code - 128)):
        return (f"Exit code {exit_code} usually means the command was "
                f"terminated by signal {exit_code - 128}: {note}")
    return None


# Informational non-zero exit codes per base command.
_EXIT_CODE_SEMANTICS: dict[str, dict[int, str]] = {
    **{key: {1: "No matches found (not an error)"} for key in ("grep", "egrep", "fgrep", "rg", "ag", "ack")},
    **{key: {1: "Files differ (expected, not an error)"} for key in ("diff", "colordiff")},
    **{key: {1: "Condition evaluated to false (expected, not an error)"} for key in ("test", "[")},
    "find": {1: "Some directories were inaccessible (partial results may still be valid)"},
    "curl": {6: "Could not resolve host", 7: "Failed to connect to host",
             22: "HTTP response code indicated error (e.g. 404, 500)", 28: "Operation timed out"},
    "git": {1: "Non-zero exit (often normal — e.g. 'git diff' returns 1 when files differ)"},
}

# Model-facing warning attached when the backend replaced its container/sandbox
# mid-command (out-of-band removal, terminal sandbox state). Persistent-filesystem
# state was restored, but background processes and anything outside the synced
# paths are gone (ported from lobehub/lobehub#19329).
_ENV_RECREATED_NOTE = (
    "The execution environment was recreated while running this command "
    "(the previous container/sandbox was gone). Persistent files were restored "
    "where the backend supports it, but background processes and any files "
    "outside persisted paths from earlier commands may be lost — verify state "
    "before relying on prior work."
)


def _cwd_fallback_note(fallback: Any, ran: str = "command") -> str | None:
    """Model-facing notice that the working directory was gone and the command (or whatever *ran*
    names: ``execute_code`` passes ``script``) ran elsewhere."""
    if not isinstance(fallback, dict) or not fallback.get("used"):
        return None
    # A script is told what moves the next script on every surface: its kernel keeps an
    # os.chdir(), while a terminal `cd` does not reach scripts in every kind of session.
    remedy = ("use absolute paths, or `os.chdir()` to the intended directory in the script" if ran == "script"
              else "`cd` to the intended directory explicitly")
    return (
        f"Working directory {fallback.get('requested')} no longer exists or is not accessible; "
        f"this {ran} ran in {fallback['used']} instead, so relative paths resolved there. "
        f"Check where you are before anything destructive and {remedy}."
    )


def _interpret_exit_code(command: str, exit_code: int) -> str | None:
    """Note for a non-zero exit code that is informational rather than an
    error (grep=1 "no matches", diff=1 "files differ", signal deaths), so the
    model doesn't burn turns investigating it. None when 0 or a real error."""
    if exit_code == 0:
        return None
    if (signal_note := _interpret_signal_exit(exit_code)) is not None:
        # Signal terminations (ported from Kilo-Org/kilocode#12698, adapted to Python semantics). Two shapes
        # reach the model: * negative codes — subprocess.Popen reports a signal-killed process as
        # ``-signum`` (definite signal death), and * 128+signum — the conventional shell encoding when bash
        # reports a signal-killed child (heuristic: a program *can* ``exit 139``, so these notes say
        # "usually"). Without a note the model sees a bare ``exit_code=-9`` or ``137`` and burns turns
        # re-running or mis-diagnosing (137 = OOM kill is the big one). 130/SIGINT is deliberately absent:
        # the executor has bespoke interrupt-marker handling for rc=130.
        return signal_note
    # The last command of a pipeline/chain determines the exit code; base
    # command = its first word that isn't a VAR=val assignment, basename'd.
    segments = re.split(r'\s*(?:\|\||&&|[|;])\s*', command)
    last_segment = (segments[-1] if segments else command).strip()
    base_cmd = next((w.split("/")[-1] for w in last_segment.split()
                     if "=" not in w or w.startswith("-")), "")
    return _EXIT_CODE_SEMANTICS.get(base_cmd, {}).get(exit_code)


def _sudo_annotations(command: str, output: str, env_type: str, raw_signals: list[str] | tuple[str, ...] = ()) -> tuple[str, bool, bool]:
    """Sudo failure handling -> (output, auth_failed, cache_cleared). *raw_signals* are sudo's messages
    the capture saw before masking (``SUDO_DIAGNOSTICS``): the masked *output* may no longer read as them."""
    import tools.terminal_tool as tt
    from terminal_backends.sudo import (
        _handle_sudo_failure, _invalidate_cached_sudo_on_auth_failure, _no_sudo_user,
        _sudo_wrong_password_failure,
    )
    from utils import env_var_enabled
    evidence = "\n".join([output, *raw_signals])
    output = _handle_sudo_failure(output, env_type, evidence)
    auth_failed = _sudo_wrong_password_failure(evidence)
    cache_cleared = _invalidate_cached_sudo_on_auth_failure(command, evidence)
    can_reprompt = cache_cleared and (
        tt._get_sudo_password_callback() is not None or env_var_enabled("HERMES_INTERACTIVE")
    ) and not _no_sudo_user()
    if can_reprompt:
        output += ("\n\n⚠️ Sudo authentication failed — cached password "
                   "cleared. You will be prompted again on the next sudo command.")
    return output, auth_failed, cache_cleared


def _apply_output_transform_hook(command, output, returncode, task_id, env_type) -> str:
    """Plugin output-transform seam (fail-open; first string result wins).
    Replacements are still subject to the output limit applied afterwards."""
    with _quiet("transform_terminal_output hook"):
        from hermes_cli.lifecycle import invoke_hook
        from approval.context import _approval_tool_call_id
        # Concurrent terminal calls in one turn must gate per call, not collapse into one;
        # an empty id is treated as "no identity" by the hook gate.
        results = invoke_hook("transform_terminal_output", command=command, output=output,
                              returncode=returncode, task_id=task_id or "", env_type=env_type,
                              tool_call_id=_approval_tool_call_id.get())
        output = next((r for r in results if isinstance(r, str)), output)
    return output


def _truncate_head_tail(output: str, hide=None, at_least: int = 0) -> str:
    from agent.redact import redact_terminal_output  # health: allow PLC0415 -- as on main: not loaded with this module
    from tools.results import terminal_output_limit  # health: allow PLC0415 -- loads model metadata; not needed to import the terminal tool
    return truncate_middle(output, max(terminal_output_limit(), at_least), hide or redact_terminal_output)


def _error_json(error: str, *, exit_code: int = -1, status: Optional[str] = None, **extra) -> str:
    """The terminal error envelope: ``output``/``exit_code``/``error`` (+ ``status``, extras)."""
    body: dict[str, Any] = {"output": "", "exit_code": exit_code, "error": error}
    if status is not None:
        body["status"] = status
    body.update(extra)
    return json.dumps(body, ensure_ascii=False)


def _stopped_before_start() -> str:
    """Result for an approved command that an explicit stop reached before it started."""
    return _error_json("The command did not run: a stop was requested before it started.",
                       exit_code=130, status="interrupted", executed=False)


def _failure_hint(command: str, returncode: int, output: str, exit_note) -> Optional[str]:
    """Recovery hints for well-known failure shapes (tools/terminal_hints.py);
    on rc=0, warn when a pipeline tail / `|| echo` may mask an upstream
    failure and the output carries strong failure indicators (advisory only)."""
    with _quiet("failure hint"):
        from tools import terminal_hints
        if returncode == 0:
            return terminal_hints.annotate_masked_success(command, output)
        if not exit_note:
            return terminal_hints.annotate_failure(command, returncode, output)
    return None


def _redact_spill(source, command, env):
    """The saved output with its secrets hidden, or None when it could not be read. Consumes *source*."""
    # health: allow PLC0415 -- Only overflow needs the capture backend. Importing it at tool discovery loads model metadata and credentials.
    from tools.terminal_output_artifacts import redact_capture

    with _quiet("terminal output redaction"):
        markers = tuple(getattr(env, name, "") for name in ("_cwd_marker", "_pipe_marker", "_cwd_fallback_marker"))
        return redact_capture(source, command, markers)
    return None


def _publish_spill(redacted, total_chars) -> list[tuple[str, Any]]:
    from tools.terminal_output_artifacts import save_terminal_output  # health: allow PLC0415 -- see _redact_spill

    with _quiet("terminal artifact publication"):
        if redacted is not None:
            artifact = save_terminal_output(redacted, total_chars)
            note = (
                "Output exceeded the capture window. Read the redacted artifact with read_file "
                f"using {artifact['uri']} and an offset, or a smaller limit, to page through it."
            )
            if artifact["capture_capped"]:
                note += " The capture was capped. Only a prefix was saved. The missing output cannot be read from this artifact."
                return [("output_total_chars", total_chars), ("output_artifact", artifact),
                        ("full_output_capped", True), ("truncation_note", note)]
            return [("output_total_chars", total_chars), ("output_artifact", artifact),
                    ("truncation_note", note)]
    return [("output_total_chars", total_chars),
            ("truncation_note", "Output exceeded the capture window and the redacted artifact could not be saved.")]


def _verification_evidence(command, cwd, session_id, returncode, output, pipeline_status=None) -> Optional[dict]:
    with _quiet("verification evidence recording"):
        from agent.verification_evidence import record_terminal_result
        evidence = record_terminal_result(command=command, cwd=cwd, session_id=session_id,
                                          exit_code=returncode, output=output,
                                          pipeline_status=pipeline_status)
        if evidence:
            return {k: evidence.get(k) for k in ("status", "kind", "scope", "canonical_command")}
    return None


def _shown_output(output: str, hide, at_least: int = 0) -> str:
    """*output* cut to the window, with ANSI and secrets removed."""
    output = _truncate_head_tail(output, hide, at_least)
    # Strip ANSI so the model never copies escapes into file writes, then
    # redact secrets; redact_terminal_output is command-aware (env-dump
    # commands get the KEY=value pass, source/config dumps skip it).
    output = strip_codes(output, hide)
    # For source/config dumps (MAX_TOKENS=100, "apiKey": "x" fixtures, postgresql:// f-string templates) the
    # ENV/JSON/template passes are skipped to avoid false positives (code_file=True). But for env-dump
    # commands (env/printenv/set/export/declare) the output IS a KEY=value credential dump, so
    # redact_terminal_output runs the ENV pass (code_file=False) to mask opaque tokens with no vendor
    # prefix. Real prefixes, auth headers, JWTs, private keys are masked in both modes. See issue #43025.
    return hide(output.strip()) if output else ""


def model_facing_output(command: str, output: str, returncode: Optional[int], effective_task_id: str,
                        env_type: str, *, at_least: int = 0) -> str:
    """Hook, head/tail window, ANSI strip and secret redaction for command output the model sees.

    Shared by a completed foreground result and one yielded to the background mid-run
    (``returncode`` None, as the background-process seam passes it), so a secret printed before
    a yield is masked exactly as it is in a completed result (#160036). ``at_least`` widens the
    window to an output already cut once: a mask can be longer than its secret, and that is no
    reason to cut again.
    """
    from agent.redact import redact_terminal_output  # health: allow PLC0415 -- as on main: not loaded with this module
    hide = partial(redact_terminal_output, command=command)
    transformed = _apply_output_transform_hook(command, output, returncode, effective_task_id, env_type)
    return _shown_output(transformed, hide, at_least)


def yielded_output(command: str, result: dict, effective_task_id: str, env_type: str) -> str:
    """What a command handed to the background mid-run had printed, as the model sees it. The wait already cut
    it to the window and left out any secret at a cut, so it is not cut again; there is no exit status yet."""
    so_far = result.get("output", "")
    return model_facing_output(command, so_far, None, effective_task_id, env_type, at_least=len(so_far))


def finalize_foreground_result(
    *, command: str, result: dict, env: Any, env_type: str, effective_task_id: str,
    task_id: Optional[str], session_id: Optional[str], session_key: str,
    workdir: Optional[str], command_cwd: Optional[str], approval_note: Optional[str],
) -> str:
    """Turn a raw ``env.execute`` result into the tool's JSON result string."""
    from tools.terminal_tool import record_session_cwd

    # Record the cwd this command finished in as THIS session's durable cwd —
    # only when the command actually reported it (an interrupted/killed command
    # emits no marker, and env.cwd then holds another session's directory), and
    # never for a transient per-command ``workdir`` (would hijack the session cwd
    # for every later command). Prefer the result's own cwd; env.cwd is shared
    # mutable compat state kept as fallback for third-party providers.
    observed_cwd = None
    if (result or {}).get("cwd_observed") and (result or {}).get("cwd_accepted", True):
        observed_cwd = (result or {}).get("cwd") or getattr(env, "cwd", None)
    if not workdir and observed_cwd:
        shell = current_machine_shell.get()
        if shell and shell.env_task == task_id:
            shell.record_cwd(session_key, observed_cwd)
        else:
            record_session_cwd(session_key, observed_cwd)

    from agent.redact import redact_terminal_output  # health: allow PLC0415 -- as on main: not loaded with this module
    hide = partial(redact_terminal_output, command=command)
    output = result.get("output", "")
    returncode = result.get("returncode", 0)
    # The capture window cut the raw output; what is left of a secret at a cut no longer looks like one.
    spill_source = result.pop("_terminal_capture", None) or result.get("full_output_path")
    saved = _redact_spill(spill_source, command, env) if spill_source else None
    cut_length = 0
    if (cut := result.get("cut")) and not (saved and saved.clean):
        output = cut.sealed(output, hide)
        cut_length = len(output)  # a mask can be longer than its secret: not a reason to cut again
    output, sudo_auth_failed, sudo_cache_cleared = _sudo_annotations(command, output, env_type, result.get("raw_signals", ()))
    transformed = _apply_output_transform_hook(command, output, returncode, effective_task_id, env_type)
    # A plugin's replacement owns the result: the original is not saved.
    spill = _publish_spill(saved, result.get("output_total_chars")) if spill_source and transformed == output else []
    output = _shown_output(transformed, hide, cut_length)

    exit_note = _interpret_exit_code(command, returncode)
    failure_hint = _failure_hint(command, returncode, output, exit_note)
    # cwd echo when the command changed directory (gated on the observation
    # flag so an interrupted command can't echo another session's cwd).
    changed_cwd = None
    with _quiet("cwd comparison"):
        if observed_cwd and command_cwd and os.path.realpath(str(observed_cwd)) != os.path.realpath(str(command_cwd)):
            changed_cwd = str(observed_cwd)
    # rc=130 is an interrupt only with the executor's marker — a command can
    # legitimately `exit 130` itself. An interrupted approved run keeps the
    # audit note but must never imply success.
    if approval_note and returncode == 130 and "[Command interrupted]" in output:
        approval_note = approval_note.rstrip(".") + ", then interrupted."

    result_dict = {"output": output, "exit_code": returncode, "error": None}
    # Optional fields in observable JSON key order; None means "omit". Spill
    # metadata is present only when output overflowed the capture window.
    optional_fields: list[tuple[str, Any]] = [
        ("cwd", changed_cwd),
        ("environment_recreated", _ENV_RECREATED_NOTE if result.get("environment_recreated") else None),
        ("cwd_fallback", _cwd_fallback_note(result.get("cwd_fallback"))),
        *spill,
        ("verification_evidence", _verification_evidence(
            command, command_cwd, session_id or task_id or effective_task_id or "default",
            returncode, output, result.get("pipeline_status"))),
        ("approval", approval_note or None),
        ("exit_code_meaning", exit_note or None),
        ("hint", failure_hint or None),
        ("sudo_auth_failed", True if sudo_auth_failed else None),
        ("sudo_cache_cleared", True if sudo_cache_cleared else None),
    ]
    for key, value in optional_fields:
        if value is not None:
            result_dict[key] = value
    return json.dumps(result_dict, ensure_ascii=False)
