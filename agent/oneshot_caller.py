"""The caller tag a finite (oneshot) session row records for its creator.

Cost accounting groups a session's spend by its ``title``, then its ``source``. A oneshot row is
never auto-titled (the auto-title call is skipped for it) and its source is the same ``oneshot``
for every run, so hundreds of script runs collapsed into one anonymous bucket and the largest
zero-output leak could not be named. Every new oneshot row records this tag in its ``caller``
column at creation: ``--caller`` or ``HERMES_ONESHOT_CALLER`` when the caller names itself, else a
deterministic label from the invoking context (a cron run, the nearest parent process's script,
or the terminal).

The tag is a dedicated column, never the title: ``sessions.title`` is unique among non-NULL rows
and repeated caller tags are the point.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Mapping, Optional

# Long enough to name a script plus an argument, short enough for one stored label.
MAX_CALLER_CHARS = 120

_SCRIPT_SUFFIXES = (".py", ".sh", ".bash", ".zsh", ".fish", ".js", ".mjs", ".cjs", ".ts", ".rb", ".pl")
_SHELL_NAMES = frozenset({"sh", "bash", "zsh", "fish", "dash", "ksh", "tcsh", "csh", "pwsh", "powershell", "cmd"})
_CALLER_ENV = "HERMES_ONESHOT_CALLER"


def clean_caller_tag(value: Any) -> Optional[str]:
    """One-line, length-bounded form of *value*; ``None`` when nothing printable remains."""
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split())
    if not cleaned:
        return None
    return cleaned[:MAX_CALLER_CHARS]


def _parent_caller_label(max_depth: int = 3) -> str:
    """The nearest ancestor that looks like a script or a program (never a shell), or ``""``.

    A terminal launch usually sits under ``/bin/sh -c``, so one level alone names the shell; the
    walk skips shells and picks the first script file in any ancestor's command line, else the
    first non-shell program name. No pids or timestamps: the same context yields the same tag.
    """
    try:
        import psutil
    except Exception:  # health: allow BLE001 -- psutil is an optional import
        return ""
    try:
        process = psutil.Process()
    except Exception:  # health: allow BLE001 -- psutil raises per-platform variants
        return ""
    program = ""
    for _ in range(max_depth):
        try:
            process = process.parent()
        except Exception:  # health: allow BLE001 -- psutil walk ends at the init process
            break
        if process is None:
            break
        try:
            cmdline = process.cmdline() or []
        except Exception:  # health: allow BLE001 -- a denied or vanished process has no cmdline
            cmdline = []
        for token in cmdline:
            name = os.path.basename(str(token).strip())
            if not name or name.startswith("-"):
                continue
            if name.lower().endswith(_SCRIPT_SUFFIXES):
                return f"script:{name}"
        try:
            name = os.path.basename(str(process.name() or "").strip())
        except Exception:  # health: allow BLE001 -- a denied or vanished process has no name
            name = ""
        if name and name.lower() not in _SHELL_NAMES and not program:
            program = f"proc:{name}"
    return program


def resolve_oneshot_caller(explicit: Optional[str] = None,
                           *, environ: Optional[Mapping[str, str]] = None) -> str:
    """A non-empty caller tag for a new oneshot row: explicit flag, env, cron, parent, terminal."""
    env = os.environ if environ is None else environ
    for candidate in (explicit, env.get(_CALLER_ENV)):
        cleaned = clean_caller_tag(candidate)
        if cleaned:
            return cleaned
    if str(env.get("HERMES_CRON_SESSION") or "").strip() == "1":
        return "cron"
    parent = _parent_caller_label()
    if parent:
        return parent
    try:
        interactive = bool(sys.stdin.isatty())
    except Exception:  # health: allow BLE001 -- a closed or redirected stdin is not fatal
        interactive = False
    return "terminal" if interactive else "cli"


def session_row_caller(source: Optional[str]) -> Optional[str]:
    """The ``sessions.caller`` tag a new row of *source* is created with.

    Only a oneshot row records one. Any other surface keeps its provenance in its own title and
    source, and a caller tag there would overwrite the user's conversation name.
    """
    from agent.session_source import ONESHOT_SOURCE

    if source != ONESHOT_SOURCE:
        return None
    return resolve_oneshot_caller()
