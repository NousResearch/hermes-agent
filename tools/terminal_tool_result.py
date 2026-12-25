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
from pathlib import Path
from typing import Any, Optional

from agent.redaction.as_read import strip_codes
from agent.redaction.cut import SPILL_CAP_NOTICE
from terminal_backends.credential_files import to_agent_visible_cache_path
from tools.clean_truncation import capped_spill, truncate_middle
from tools.terminal_hints import failure_lines
from tools.user_device.routes import current_machine_shell
from utils.text import strip_ansi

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


def _spill_path_for_reader(path: str, redacted: str, env) -> str | None:
    """Where ``read_file`` opens the spill. A remote machine or container cannot see the host's file, so it gets
    a copy of this command's masked output and nothing else from the host cache; None when that write failed."""
    from terminal_backends.environment import BaseEnvironment  # health: allow PLC0415 -- backends import tools
    from tools.results import _resolve_storage_dir, _write_to_sandbox  # health: allow PLC0415 -- as in _truncate_head_tail

    if not isinstance(env, BaseEnvironment) or env.uses_host_filesystem:
        return path
    remote_path = f"{_resolve_storage_dir(env)}/{Path(path).name}"
    try:
        return remote_path if _write_to_sandbox(redacted, remote_path, env, env.run_housekeeping) else None
    except Exception:  # health: allow BLE001 -- the command finished: a lost connection must not lose its result
        logger.warning("Could not save the full output where the command ran", exc_info=True)
        return None


# Terminal redaction intentionally preserves some mid-sentence assignments as
# source text. Don't promote those lines from the omitted part of a log.
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"""(?:password|passwd|passphrase|secret|token|api[_-]?key|credential|auth)['"]?\s*[:=]""",
    re.IGNORECASE,
)


def _hidden_failure(redacted: str, preview: str) -> str | None:
    """Only promote a missing diagnostic. Scrub assignments and URLs before clipping."""
    from agent import redact  # health: allow PLC0415 -- as on main: not loaded with this module
    if not redact._redact_enabled():
        return None
    # ``Unexpected token: punc`` reads as an assignment, so try the next diagnostic instead of giving up.
    line = next((x for x in failure_lines(redacted) if not _CREDENTIAL_ASSIGNMENT.search(x)), None)
    if not line or line in preview:
        return None
    excerpt = redact.redact_sensitive_text(
        line, force=True, redact_url_credentials=True
    )[:480]
    return excerpt if excerpt and excerpt not in preview else None


def _first_failure(transformed: str, output: str, spill: str | None, clipped: bool, hide) -> str | None:
    """The first diagnostic *output* does not show. *spill* is the saved output, already redacted, or None when
    a plugin replaced it: never undo that substitution by surfacing a line from the original."""
    with _quiet("hidden terminal failure"):
        if spill:
            return _hidden_failure(spill, output)
        # Bound the extra full-text redaction for unbounded plugin results.
        if clipped and len(transformed) <= 1_000_000:
            return _hidden_failure(hide(strip_codes(transformed, hide)), output)
    return None


def _redact_spill_file(path, total_chars, hide, after="", capped: bool = False,
                       env=None) -> tuple[list[tuple[str, Any]], bool, str]:
    """``(result fields, whether the whole output holds no secret, the redacted output)``. The spill handle
    lets the model read the omitted middle instead of
    re-running. The collector wrote it raw; redact it with the same pass so no
    secret persists unmasked on disk. On failure drop the handle (and file)."""
    if not path:
        return [], False, ""
    clean = False
    try:
        from utils.spill_safety import write_text_exclusive
        whole = Path(path).read_text(encoding="utf-8-sig", errors="replace")
        raw_spill = capped_spill(whole, after, SPILL_CAP_NOTICE, hide)
        redacted = hide(strip_codes(raw_spill, hide))
        clean = redacted == strip_ansi(raw_spill) and not after and len(whole) >= (total_chars or 0)
        # lstat-checked unlink + exclusive create: the redacted copy can't
        # be diverted through a symlink planted since the collector's write.
        write_text_exclusive(Path(path), redacted, private=True, overwrite=True, errors="replace")
    except Exception:
        logger.debug("spill redaction failed; dropping spill handle", exc_info=True)
        with _quiet("spill unlink"):
            Path(path).unlink()
        return [], False, ""
    if to_agent_visible_cache_path(path, host_spill=True):
        path = _spill_path_for_reader(path, redacted, env)
    else:
        path = None
    if not path:
        return [("output_total_chars", total_chars), ("truncation_note",
                "Output exceeded the capture window (head+tail shown). Full output unavailable in this sandbox.")], clean, redacted
    if capped:
        # The spill file hit its hard cap (or an I/O failure truncated it):
        # it holds only a prefix of the stream, not the full output (#109757).
        note = ("Output exceeded the capture window and the saved spill file hit its "
                f"hard cap, so it holds only a capped prefix of the {total_chars:,}-char "
                f"stream: {path} — treat it as partial output when searching it with "
                "search_files or paging it with read_file.")
        return [("output_total_chars", total_chars), ("full_output_path", path),
                ("full_output_capped", True), ("truncation_note", note)], clean, redacted
    note = ("Output exceeded the capture window (head+tail shown). "
            f"Full output ({total_chars:,} chars) saved to {path} — search it with "
            "search_files or page it with read_file instead of re-running the command.")
    return [("output_total_chars", total_chars), ("full_output_path", path), ("truncation_note", note)], clean, redacted


def _verification_evidence(command, cwd, session_id, returncode, output, pipeline_status=None) -> Optional[dict]:
    with _quiet("verification evidence recording"):
        from agent.verification_evidence import record_terminal_result
        evidence = record_terminal_result(command=command, cwd=cwd, session_id=session_id,
                                          exit_code=returncode, output=output,
                                          pipeline_status=pipeline_status)
        if evidence:
            return {k: evidence.get(k) for k in ("status", "kind", "scope", "canonical_command")}
    return None


def _shown_output(output: str, hide, at_least: int = 0) -> tuple[str, bool]:
    """``(output cut to the window with ANSI and secrets removed, whether the window cut it)``."""
    whole = output
    output = _truncate_head_tail(output, hide, at_least)
    clipped = output != whole
    # Strip ANSI so the model never copies escapes into file writes, then
    # redact secrets; redact_terminal_output is command-aware (env-dump
    # commands get the KEY=value pass, source/config dumps skip it).
    output = strip_codes(output, hide)
    # For source/config dumps (MAX_TOKENS=100, "apiKey": "x" fixtures, postgresql:// f-string templates) the
    # ENV/JSON/template passes are skipped to avoid false positives (code_file=True). But for env-dump
    # commands (env/printenv/set/export/declare) the output IS a KEY=value credential dump, so
    # redact_terminal_output runs the ENV pass (code_file=False) to mask opaque tokens with no vendor
    # prefix. Real prefixes, auth headers, JWTs, private keys are masked in both modes. See issue #43025.
    return (hide(output.strip()) if output else ""), clipped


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
    return _shown_output(transformed, hide, at_least)[0]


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
    spill_fields, no_secret, spill = _redact_spill_file(
        result.get("full_output_path"), result.get("output_total_chars"), hide,
        result["cut"].after_spill if result.get("cut") else "",
        capped=bool(result.get("full_output_capped")), env=env)
    cut_length = 0
    if (cut := result.get("cut")) and not no_secret:
        output = cut.sealed(output, hide)
        cut_length = len(output)  # a mask can be longer than its secret: not a reason to cut again
    output, sudo_auth_failed, sudo_cache_cleared = _sudo_annotations(command, output, env_type, result.get("raw_signals", ()))
    transformed = _apply_output_transform_hook(command, output, returncode, effective_task_id, env_type)
    use_spill = transformed == output
    output, clipped = _shown_output(transformed, hide, cut_length)

    exit_note = _interpret_exit_code(command, returncode)
    first_failure = None
    if returncode and not exit_note:
        first_failure = _first_failure(transformed, output, spill if use_spill else None, clipped, hide)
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
        *spill_fields,
        ("first_failure", first_failure),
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
