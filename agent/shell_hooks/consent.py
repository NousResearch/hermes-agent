"""First-use consent: the per-profile allowlist of ``(event, command)`` pairs, the TTY prompt, the
opt-in channels (``--accept-hooks`` / ``HERMES_ACCEPT_HOOKS`` / ``hooks_auto_accept``) and the
script facts ``hermes hooks`` reports."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import threading
from contextlib import ExitStack, contextmanager, suppress
from datetime import UTC, datetime
from itertools import dropwhile
from pathlib import Path
from typing import Any, Iterator, Optional

from hermes_cli._subprocess_compat import split_command_line

try:
    import fcntl  # POSIX only; Windows falls back to best-effort without flock.
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

from hermes_cli.profile_env import is_process_home
from hermes_constants import get_hermes_home, hermes_home_key
from hermes_platform.resolver import locate_command
from utils import atomic_json_write

from agent.shell_hooks.spec import ShellHookSpec
from agent.shell_hooks.wire import _utc_now_iso

logger = logging.getLogger(__name__)

ALLOWLIST_FILENAME = "shell-hooks-allowlist.json"

_TRUTHY = {"1", "true", "yes", "on"}

# Non-POSIX fallback for allowlist read-modify-write; separate from _registered_lock so an allowlist
# write never waits on (or nests inside) a registry update.
_allowlist_write_lock = threading.Lock()

_process_accept = False

# Homes this process registered hooks for itself (the profiles a gateway serves). Its own opt-ins speak for these
# and for its own home, never for a routed home that is only armed on delivery (``arm_routed_home``).
_process_consent_homes: set[str] = set()

# (allowlist path, event, command, reason) of changed scripts already warned about in this process.
_change_logged: set[tuple[str, str, str, str]] = set()


def _entry_matches(e: Any, event: Optional[str], command: str) -> bool:
    return isinstance(e, dict) and (event is None or e.get("event") == event) and e.get("command") == command


def _approved_pairs(approvals: list[Any]) -> set[tuple[str, str]]:
    return {(e["event"], e["command"]) for e in approvals
            if isinstance(e, dict) and isinstance(e.get("event"), str) and isinstance(e.get("command"), str)}


def allowlisted_pairs() -> set[tuple[str, str]]:
    return _approved_pairs(load_allowlist()["approvals"])


def _consented(spec: ShellHookSpec, accept: bool, allowed: set[tuple[str, str]], *, prompt: bool) -> bool:
    """Allowlisted, or approved now (opt-in, or a TTY prompt when ``prompt``; recorded); ``allowed``
    caches one read."""
    pair = (spec.event, spec.command)
    if pair in allowed:
        if (accept or prompt) and (changed := script_change_since_approval(allowlist_entry_for(*pair), spec.command)):
            # An opt-in or a yes refreshes the pin; a no keeps the hook wired, and its callback refuses the
            # changed bytes (a fail_closed guard blocks instead of vanishing).
            _prompt_and_record(spec.event, spec.command, accept_hooks=accept, wakes=spec.async_rewake, changed=changed)
        return True
    if not (accept or prompt):
        return False
    if not _prompt_and_record(spec.event, spec.command, accept_hooks=accept, wakes=spec.async_rewake):
        return False
    allowed.add(pair)
    return True


def allowlist_path() -> Path:
    """Path to the per-user shell-hook allowlist file."""
    return get_hermes_home() / ALLOWLIST_FILENAME


def _read_allowlist() -> tuple[dict[str, Any], bool]:
    """``(allowlist, readable)``: the parsed allowlist (an empty skeleton when absent or broken) and
    whether it could be trusted; a missing file is readable (nothing approved yet), an unreadable or
    malformed one is not."""
    try:
        raw = json.loads(allowlist_path().read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {"approvals": []}, True
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return {"approvals": []}, False
    if not isinstance(raw, dict):
        return {"approvals": []}, False
    readable = isinstance(raw.get("approvals"), list)
    if not readable:
        raw["approvals"] = []
    return raw, readable


def load_allowlist() -> dict[str, Any]:
    """Return the parsed allowlist, or an empty skeleton if absent."""
    return _read_allowlist()[0]


def save_allowlist(data: dict[str, Any]) -> None:
    """Atomic write; on OSError log and carry on (the approval is not saved)."""
    p = allowlist_path()
    try:
        atomic_json_write(p, data, sort_keys=True, mode=0o600)
    except OSError as exc:
        logger.warning("Failed to persist shell hook allowlist to %s: %s. The approval holds for this process "
                       "only (a gateway keeps a launch's --accept-hooks until it restarts); a gateway session "
                       "opened from a CLI prompt skips the hook, and the next run re-prompts.", p, exc)


@contextmanager
def _locked_update_approvals() -> Iterator[dict[str, Any]]:
    """Serialise allowlist read-modify-write across processes via a sibling flock file."""
    p = allowlist_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        if fcntl is None:  # pragma: no cover — non-POSIX fallback
            stack.enter_context(_allowlist_write_lock)
        else:
            lock_fh = stack.enter_context(open(p.with_suffix(p.suffix + ".lock"), "a+", encoding="utf-8"))  # windows-footgun: ok (write/append mode, not a read)
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            stack.callback(_flock_unlock, lock_fh)
        data = load_allowlist()
        yield data
        save_allowlist(data)


def _flock_unlock(lock_fh: Any) -> None:
    with suppress(OSError):
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _prompt_and_record(event: str, command: str, *, accept_hooks: bool, wakes: bool = False,
                       changed: Optional[str] = None) -> bool:
    """Approve an unseen ``(event, command)`` pair, or one whose script ``changed`` since its approval;
    True iff granted and recorded."""
    if accept_hooks:
        save_opt_in_approval(event, command)
        logger.info("shell hook auto-approved via --accept-hooks / env / config: %s -> %s", event, command)
        return True
    if not sys.stdin.isatty():
        return False
    from hermes_cli.cli_typeahead import ask_startup_question
    header = (f"\n⚠ A shell hook you approved earlier changed ({changed}).\n\n" if changed else
              "\n⚠ Hermes is about to register a shell hook that will run a\n  command on your behalf.\n\n")
    print(
        header +
        f"    Event:   {event}\n    Command: {command}\n"
        + ("    Mode:    async_rewake (runs in the background and can start\n"
           "             a new turn in this session when it exits 2)\n" if wakes else "")
        + "\n  Commands run with your full user credentials.  Only approve\n  commands you trust."
    )
    try:
        answer = ask_startup_question("Allow this hook to run? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()  # keep the terminal tidy after ^C
        return False
    if answer in {"y", "yes"}:
        record_approval(event, command)
    return answer in {"y", "yes"}


def record_approval(event: str, command: str) -> None:
    entry = {"event": event, "command": command, "approved_at": _utc_now_iso(),
             "script_mtime_at_approval": script_mtime_iso(command), "script_hash_at_approval": script_content_hash(command)}
    with _locked_update_approvals() as data:
        data["approvals"] = [e for e in data.get("approvals", []) if not _entry_matches(e, event, command)] + [entry]


def save_opt_in_approval(event: str, command: str) -> None:
    """Save an approval an opt-in gives. The opt-in registers the hook in this process either way, so a failure
    (the lock file, a command with a NUL byte, a time stamp out of range) must not stop the other hooks."""
    try:
        record_approval(event, command)
    except (OSError, ValueError, OverflowError) as exc:
        logger.warning("shell hook approval for %s (%s) could not be saved in %s: %s. Processes without the opt-in, "
                       "such as workers, do not run the hook until it is.", event, command, allowlist_path(), exc)


def revoke(command: str) -> int:
    """Remove every allowlist entry for ``command``; returns the count. A gateway unregisters it at its
    next allowlist check (``sync_from_config``, about every 30 s) unless an opt-in approves every hook; other live
    processes keep it until restart, for the approved script bytes only."""
    with _locked_update_approvals() as data:
        before = len(data.get("approvals", []))
        data["approvals"] = [e for e in data.get("approvals", []) if not _entry_matches(e, None, command)]
        return before - len(data["approvals"])

_SCRIPT_EXTENSIONS: tuple[str, ...] = (".sh", ".bash", ".zsh", ".fish", ".py", ".pyw", ".rb", ".pl", ".lua", ".js", ".mjs", ".cjs", ".ts")


# Programs that run a file named in their arguments; any other program is itself what runs.
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish"})
_INTERPRETERS = frozenset({"python", "pythonw", "py", "pypy", "node", "deno", "bun", "tsx", "ts-node", "ruby", "perl",
                           "lua", "php", "rscript", "osascript", "pwsh", "powershell"})
# Programs that start another command, and the arguments of theirs that can come before it.
_LAUNCHERS = frozenset({"env", "nohup", "nice", "timeout", "time", "sudo", "uv"})
_LAUNCHER_ARG_RE = re.compile(r"-|\w+=|[\d.]+[smhd]?$|run$")


def _command_script_path(command: str) -> str:
    """A guess at the script, and the file whose mtime approvals from before content pinning recorded: first
    token with a script extension, else the first path-like token, else the first token."""
    try:
        parts = split_command_line(command) or [command]
    except ValueError:
        return command
    return (next((p for p in parts if p.lower().endswith(_SCRIPT_EXTENSIONS)), None)
            or next((p for p in parts if "/" in p or p.startswith("~")), None) or parts[0])


def _resolve_effective_accept(cfg: dict[str, Any], accept_hooks_arg: bool) -> bool:
    """Any truthy opt-in channel wins: explicit arg, this process's --accept-hooks, HERMES_ACCEPT_HOOKS,
    hooks_auto_accept."""
    from utils import env_var_enabled
    if accept_hooks_arg or _process_accept or env_var_enabled("HERMES_ACCEPT_HOOKS"):
        return True
    return _config_accept(cfg)


def _config_accept(cfg: dict[str, Any]) -> bool:
    cfg_val = cfg.get("hooks_auto_accept", False)
    return cfg_val if isinstance(cfg_val, bool) else isinstance(cfg_val, str) and cfg_val.strip().lower() in _TRUTHY


def accept_for_process() -> None:
    """This process's own ``--accept-hooks`` (``hermes gateway run --accept-hooks``): an opt-in in
    force for its lifetime, as ``HERMES_ACCEPT_HOOKS`` would be, without exporting that variable to
    every tool subprocess."""
    global _process_accept
    _process_accept = True


def allowlist_entry_for(event: str, command: str) -> Optional[dict[str, Any]]:
    """Return the allowlist record for this pair, if any."""
    return next((e for e in load_allowlist().get("approvals", []) if _entry_matches(e, event, command)), None)


def _program_name(token: str) -> str:
    """``/usr/bin/python3.12`` -> ``python``."""
    return re.split(r"[\\/]", token)[-1].lower().removesuffix(".exe").rstrip("0123456789.")


def _locate_program(token: str) -> str:
    """The file ``Popen`` runs for argv[0]: a bare name comes from PATH, not from the working directory."""
    if "/" in token or os.sep in token or token.startswith("~"):
        return os.path.expanduser(token)
    found = locate_command(token).command
    return found[0] if found else token


def _script_operand(args: list[str], inline_flags: str) -> Optional[str]:
    """The script an interpreter runs: its first argument that is a file; ``""`` when a flag such as ``-c``
    or ``-m`` hands it the code instead; ``None`` when no argument is a file."""
    for arg, following in zip(args, [*args[1:], ""]):
        if not arg.startswith("-"):
            if os.path.isfile(os.path.expanduser(arg)):
                return arg
        elif (re.fullmatch(rf"-[A-Za-z]*[{inline_flags}]", arg) and not following.startswith("-")
              and not os.path.isfile(os.path.expanduser(following))):
            return ""
    return None


def _executed_file(command: str) -> str:
    """The file whose bytes ``command`` runs, which its approval covers: the program, or the script when the
    program is an interpreter. Never a file it only reads or writes (``tee -a audit.log``)."""
    guess = os.path.expanduser(_command_script_path(command))
    try:
        parts = split_command_line(command)
    except ValueError:
        return guess
    launched = False
    while len(parts) > 1 and _program_name(parts[0]) in _LAUNCHERS:
        parts, launched = list(dropwhile(_LAUNCHER_ARG_RE.match, parts[1:])), True
    if not parts:
        return guess
    name = _program_name(parts[0])
    if len(parts) > 1 and (name in _SHELLS or name in _INTERPRETERS):
        script = _script_operand(parts[1:], "c" if name in _SHELLS else "cme")
        if script is None:
            return guess  # no such script: name the missing one, not the interpreter
        if script:
            return os.path.expanduser(script)
    program = _locate_program(parts[0])
    return guess if launched and not os.path.isfile(program) else program


def script_mtime_iso(command: str) -> Optional[str]:
    """ISO-8601 mtime of the file ``command`` runs, or ``None`` if missing."""
    try:
        mtime = os.path.getmtime(_executed_file(command))
    except OSError:
        return None
    return datetime.fromtimestamp(mtime, tz=UTC).isoformat().replace("+00:00", "Z")


def script_content_hash(command: str) -> Optional[str]:
    """SHA-256 hex digest of the file ``command`` runs, or ``None`` if missing or unreadable."""
    try:
        return hashlib.sha256(Path(_executed_file(command)).read_bytes()).hexdigest()
    except OSError:
        return None


def script_change_since_approval(entry: Optional[dict[str, Any]], command: str) -> Optional[str]:
    """Why the script ``command`` runs no longer matches what ``entry`` approved, or ``None``. An entry
    with no hash key (approved before pinning) counts as changed only when the mtime it recorded moved;
    a ``None`` hash (approved while unreadable) counts as changed once the script reads."""
    if not isinstance(entry, dict):
        return None
    if "script_hash_at_approval" not in entry:
        recorded = os.path.expanduser(_command_script_path(command))
        if os.path.realpath(recorded) != os.path.realpath(_executed_file(command)):
            return None  # the mtime is some other file's, such as the log a hook appends to
        mtime_at, mtime_now = entry.get("script_mtime_at_approval"), script_mtime_iso(command)
        moved = isinstance(mtime_at, str) and mtime_now is not None and mtime_now != mtime_at
        return "script modified since approval" if moved else None
    pinned, current = entry.get("script_hash_at_approval"), script_content_hash(command)
    if current == pinned:
        return None
    return "script unreadable since approval" if current is None else "script content changed since approval"


def _unapproved_change(spec: ShellHookSpec, entry: Optional[dict[str, Any]], *, saved: bool) -> Optional[str]:
    """Fire-time check: the reason this hook's script is not the approved one, else ``None``. ``entry`` is the
    last allowlist entry this wired hook had; ``saved`` is False once it is gone (revoked, or the allowlist
    is unreadable): it still says which bytes were approved, but nothing is written back. Consent that never
    had an entry (an opt-in, a launch's --accept-hooks) has no bytes to compare."""
    if entry is None:
        return None
    reason = script_change_since_approval(entry, spec.command)
    if reason is None:
        if saved and "script_hash_at_approval" not in entry:
            _pin_hash(spec.event, spec.command)  # an approval from before pinning, unchanged since: pin it now
        return None
    if _opt_in_in_force():  # hooks_auto_accept / --accept-hooks approve every hook, the changed one too
        if saved:
            save_opt_in_approval(spec.event, spec.command)
        return None
    once = (str(allowlist_path()), spec.event, spec.command, reason)
    if once not in _change_logged:
        _change_logged.add(once)
        logger.warning("shell hook %s -> %s: %s — not run until approved again (`hermes hooks doctor`; "
                       "`hermes hooks revoke` then approve at a CLI prompt, or --accept-hooks).",
                       spec.event, spec.command, reason)
    return reason


def _pin_hash(event: str, command: str) -> None:
    digest = script_content_hash(command)
    if digest is None:
        return
    with _locked_update_approvals() as data:
        for e in data.get("approvals", []):
            if _entry_matches(e, event, command) and "script_hash_at_approval" not in e:
                e["script_hash_at_approval"] = digest


def _opt_in_in_force() -> bool:
    from hermes_cli.config import load_config  # lazy: avoids import cycle
    cfg = load_config()
    return _accept_in_force(cfg if isinstance(cfg, dict) else {})


def _accept_in_force(cfg: dict[str, Any]) -> bool:
    """The opt-ins that count for the active home: ``--accept-hooks`` / ``HERMES_ACCEPT_HOOKS`` of a process
    started for another profile are not this profile's consent; its own ``hooks_auto_accept`` is."""
    return _resolve_effective_accept(cfg, False) if _process_opt_in_counts() else _config_accept(cfg)


def _process_opt_in_counts() -> bool:
    home = get_hermes_home()
    return is_process_home(home) or hermes_home_key(home) in _process_consent_homes


def script_is_executable(command: str) -> bool:
    """Runnable as configured: a bare script needs X_OK, an interpreter-prefixed one only R_OK (as ``spawn_hook`` does)."""
    path = _executed_file(command)
    try:
        argv = split_command_line(command) if os.path.isfile(path) else None
    except ValueError:
        return False
    return bool(argv) and os.access(path, os.X_OK if _locate_program(argv[0]) == path else os.R_OK)
