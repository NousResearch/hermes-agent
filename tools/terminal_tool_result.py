"""Foreground result post-processing for the terminal tool (cwd dual-write,
sudo handling, transform hook, truncation, ANSI strip, redaction, exit-code
notes/hints, spill redaction, verification evidence) + exit-code tables. Lazy
``tools.terminal_tool`` lookups keep the origin's monkeypatch points authoritative.
"""

import json
import logging
import os
import re
import shutil
import signal
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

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

# Exit codes that *may* be an OOM kill. ``-9``/``137`` is SIGKILL from subprocess vs the
# shell convention; a pipeline, ``timeout`` or a wrapper ``sh -c`` can also collapse the
# report to ``1`` with nothing but the shell's "Killed"/"Terminated" line (or no output at
# all), which is why those shapes are candidates too. Candidates are only turned into a
# claim after a cgroup verdict (tools/cgroup_oom.py) confirms it — the tables above stay
# the honest "probably a signal death" note for everything else.
_OOM_CANDIDATE_EXIT_CODES = frozenset({-9, 137})
_OOM_COLLAPSED_NOTE_RE = re.compile(
    # Shell notices come in two shapes: bare (``Killed`` / ``Terminated`` alone) and
    # the shell's job notice, which always names the death-causing pid before the verb
    # and may append the command line it was running:
    #   /bin/bash: line 3: 12345 Killed  ./heavy
    #   bash: line 1:  9412 Killed                  node --max-old-space-size=100 build.js
    # Trailing text is only tolerated when the pid form matched, so prose such as
    # "Killed process 123 while writing the report to disk" is never a candidate.
    r"(?:^|\n)\s*(?:[\w./-]+:\s*)?(?:line \d+:\s*)?"
    r"(?:\d+\s+(?:Killed|Terminated)(?:\s+\S[^\n]*)?|(?:Killed|Terminated)\s*)$"
)
_OOM_COLLAPSED_MAX_CHARS = 200

_OOM_CONFIRMED_NOTE = (
    "Command was killed by a cgroup OOM (its cgroup hit MemoryMax/MemorySwapMax, "
    "{evidence}). This is resource exhaustion, NOT a logic error in the command: do NOT "
    "re-run it unchanged — an identical run will be killed again. Reduce the footprint "
    "(targeted test subset, --max-old-space-size, streaming/chunked input)"
)
# Background processes run in scopes bound by the same per-worker MemoryMax as
# foreground commands (``process_registry._worker_memory_max_bytes``), so
# terminal(background=true) is deliberately NOT offered as an escape: it only moves
# the kill. A host-provided ``heavy-run`` wrapper (runs the command with a larger,
# admission-controlled memory budget) is mentioned only when it is on PATH.
_OOM_HEAVY_RUN_HINT = (
    ", or re-run it through `heavy-run -- <command>` (larger memory budget on this host)"
)
_OOM_SAME_CAP_NOTE = (
    ". terminal(background=true) does not raise the limit: background processes get "
    "the same per-worker memory cap."
)


def _oom_confirmed_note(evidence: str) -> str:
    """Build the confirmed-OOM note; offers ``heavy-run`` only when it resolves on PATH."""
    note = _OOM_CONFIRMED_NOTE.format(evidence=evidence)
    if shutil.which("heavy-run"):
        note += _OOM_HEAVY_RUN_HINT
    return note + _OOM_SAME_CAP_NOTE


def _looks_like_oom_exit(returncode: int, output: str) -> bool:
    """Cheap pre-filter: could this exit be a cgroup OOM kill? Never a claim on its own."""
    if returncode in _OOM_CANDIDATE_EXIT_CODES:
        return True
    if returncode != 1:
        return False
    stripped = (output or "").strip()
    if not stripped:
        return True
    if len(stripped) > _OOM_COLLAPSED_MAX_CHARS:
        return False
    return _OOM_COLLAPSED_NOTE_RE.search(stripped) is not None


def _confirmed_oom_note(returncode: int, output: str, result: dict, env: Any) -> Optional[str]:
    """Replacement exit note when a cgroup OOM kill is *confirmed*, else None.

    The probe is recorded before the spawn by LocalEnvironment (unit name for the
    scoped path, ``memory.events`` counter baseline for the unscoped one). Backends
    that record nothing — docker, ssh, daytona — simply return None and keep the
    generic SIGKILL note: no evidence, no stronger claim.
    """
    if not _looks_like_oom_exit(returncode, output):
        return None
    with _quiet("cgroup oom confirmation"):
        from tools.cgroup_oom import confirm_cgroup_oom
        probe = result.get("cgroup_oom_probe")
        if probe is None:
            probe = getattr(env, "_cgroup_oom_probe", None)
        confirmed, evidence = confirm_cgroup_oom(probe)
        if confirmed:
            return _oom_confirmed_note(evidence)
    return None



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


def _sudo_annotations(command: str, output: str, env_type: str) -> tuple[str, bool, bool]:
    """Sudo failure handling -> (output, auth_failed, cache_cleared)."""
    import tools.terminal_tool as tt
    from tools.terminal_tool_sudo import (
        _handle_sudo_failure, _invalidate_cached_sudo_on_auth_failure, _no_sudo_user,
        _sudo_wrong_password_failure,
    )
    from utils import env_var_enabled
    output = _handle_sudo_failure(output, env_type)
    auth_failed = _sudo_wrong_password_failure(output)
    cache_cleared = _invalidate_cached_sudo_on_auth_failure(command, output)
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
        from tools.approval_context import _approval_tool_call_id
        # Concurrent terminal calls in one turn must gate per call, not collapse into one;
        # an empty id is treated as "no identity" by the hook gate.
        results = invoke_hook("transform_terminal_output", command=command, output=output,
                              returncode=returncode, task_id=task_id or "", env_type=env_type,
                              tool_call_id=_approval_tool_call_id.get())
        output = next((r for r in results if isinstance(r, str)), output)
    return output


def _truncate_head_tail(output: str) -> str:
    from tools.tool_output_limits import get_max_bytes
    from tools.tool_output_truncate import truncate_head_tail
    return truncate_head_tail(output, get_max_bytes())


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


def _redact_spill_file(path, total_chars, command) -> list[tuple[str, Any]]:
    """Spill handle so the model can read the omitted middle instead of
    re-running. The collector wrote it raw; redact it with the same pass so no
    secret persists unmasked on disk. On failure drop the handle (and file)."""
    if not path:
        return []
    try:
        from agent.redact import redact_terminal_output
        from tools.ansi_strip import strip_ansi
        from tools.spill_safety import write_text_exclusive
        raw_spill = Path(path).read_text(encoding="utf-8-sig", errors="replace")
        # lstat-checked unlink + exclusive create: the redacted copy can't
        # be diverted through a symlink planted since the collector's write.
        write_text_exclusive(Path(path), redact_terminal_output(strip_ansi(raw_spill), command),
                             private=True, overwrite=True, errors="replace")
    except Exception:
        logger.debug("spill redaction failed; dropping spill handle", exc_info=True)
        with _quiet("spill unlink"):
            Path(path).unlink()
        return []
    note = ("Output exceeded the capture window (head+tail shown). "
            f"Full output ({total_chars:,} chars) saved to {path} — search it with "
            "search_files or page it with read_file instead of re-running the command.")
    return [("output_total_chars", total_chars), ("full_output_path", path), ("truncation_note", note)]


def _verification_evidence(command, cwd, session_id, returncode, output, pipeline_status=None) -> Optional[dict]:
    with _quiet("verification evidence recording"):
        from agent.verification_evidence import record_terminal_result
        evidence = record_terminal_result(command=command, cwd=cwd, session_id=session_id,
                                          exit_code=returncode, output=output,
                                          pipeline_status=pipeline_status)
        if evidence:
            return {k: evidence.get(k) for k in ("status", "kind", "scope", "canonical_command")}
    return None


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
    if (result or {}).get("cwd_observed"):
        observed_cwd = (result or {}).get("cwd") or getattr(env, "cwd", None)
    if not workdir and observed_cwd:
        record_session_cwd(session_key, observed_cwd)

    output = result.get("output", "")
    returncode = result.get("returncode", 0)
    output, sudo_auth_failed, sudo_cache_cleared = _sudo_annotations(command, output, env_type)
    output = _apply_output_transform_hook(command, output, returncode, effective_task_id, env_type)
    output = _truncate_head_tail(output)
    # Strip ANSI so the model never copies escapes into file writes, then
    # redact secrets; redact_terminal_output is command-aware (env-dump
    # commands get the KEY=value pass, source/config dumps skip it).
    from agent.redact import redact_terminal_output
    from tools.ansi_strip import strip_ansi
    output = strip_ansi(output)
    # For source/config dumps (MAX_TOKENS=100, "apiKey": "x" fixtures, postgresql:// f-string templates) the
    # ENV/JSON/template passes are skipped to avoid false positives (code_file=True). But for env-dump
    # commands (env/printenv/set/export/declare) the output IS a KEY=value credential dump, so
    # redact_terminal_output runs the ENV pass (code_file=False) to mask opaque tokens with no vendor
    # prefix. Real prefixes, auth headers, JWTs, private keys are masked in both modes. See issue #43025.
    output = redact_terminal_output(output.strip(), command) if output else ""

    exit_note = _interpret_exit_code(command, returncode)
    # A confirmed cgroup OOM rewrites the note: the generic SIGKILL text ("often the
    # kernel OOM killer, or an explicit kill -9") is a maybe, and a model that reads it
    # as maybe re-runs the same command. Only confirmed evidence upgrades it.
    oom_note = _confirmed_oom_note(returncode, output, result, env)
    if oom_note:
        exit_note = oom_note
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
        *_redact_spill_file(result.get("full_output_path"), result.get("output_total_chars"), command),
        ("verification_evidence", _verification_evidence(
            command, command_cwd, session_id or task_id or effective_task_id or "default",
            returncode, output, result.get("pipeline_status"))),
        ("approval", approval_note or None),
        ("exit_code_meaning", exit_note or None),
        ("oom_killed", True if oom_note else None),
        ("hint", failure_hint or None),
        ("sudo_auth_failed", True if sudo_auth_failed else None),
        ("sudo_cache_cleared", True if sudo_cache_cleared else None),
    ]
    for key, value in optional_fields:
        if value is not None:
            result_dict[key] = value
    return json.dumps(result_dict, ensure_ascii=False)
