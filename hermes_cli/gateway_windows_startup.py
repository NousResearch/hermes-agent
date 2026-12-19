"""The Windows Startup-folder login item: the small ``.vbs`` in the user's Startup folder that runs
``<home>\\gateway-service\\<task>.vbs`` at logon when ``schtasks`` refused to register the task.

That launcher waits for the gateway and quits with its exit code. A gateway asks to be started again
by exiting 75 (``GATEWAY_SERVICE_RESTART_EXIT_CODE``: the loop-liveness watchdog, a lost host lock,
a dependency or runtime change), and systemd, s6 and launchd all relaunch it. The Startup folder has
no supervisor, so the entry is one (#156780). It only waits, sleeps and launches; every decision is
Hermes's own, asked once per launch through ``<task>.decide.vbs`` (``hermes gateway
relaunch-decision``, :func:`decide`), which is rendered and repaired with the gateway launchers:

* **A stop wins.** The entry reads the stop generation once, at logon, and passes it in.
  ``hermes gateway stop`` bumps it (:func:`cancel_pending_relaunches`) under the same lock the
  decision holds, so a stop at any point after logon refuses every later launch. The entry passes
  the record's raw first line and Hermes parses both copies with one rule (:func:`_parse_generation`);
  at logon a damaged or unreadable copy launches, so only a real bump stops. A stop replaces a
  damaged record.
* **Only an explicit stop suppresses what main did.** An answer other than launch, wait or stop (a
  broken or missing decision launcher, a crash, a lock that cannot be created) gets the logon its
  one launch with no relaunches, and ends the entry after a 75, as main's one-shot entry did.
* **An update owns the install.** ``update_lock.judge_marker`` judges the update marker. At logon
  a live update makes the entry wait and ask again; after a 75 (``pause-for-update`` drains to 75
  too) the gateway is left to the update, which relaunches it after the swap.
* **Rolling cap.** At most :data:`RESTARTS_PER_HOUR` relaunches in any hour, shared by every logon
  and every entry, in ``<task>.relaunches`` under that lock (atomic replace). A row recorded this
  boot (same boot id, :func:`_boot_id`) ages by the monotonic clock, so moving the wall clock cannot
  reset it. A ledger that exists but cannot be parsed (empty, non-finite) counts as the cap reached
  until it is a window old; an absent one is empty.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import subprocess
import time
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path

logger = logging.getLogger(__name__)

#: Relaunches the entry grants an exit 75 within any rolling hour before it gives up.
RESTARTS_PER_HOUR = 5
#: Pause before each relaunch, so a gateway that exits 75 at once does not spin.
RESTART_DELAY_MS = 15_000
#: How long a logon waits for a live update (marker.ps1's release wait), and how often it asks.
UPDATE_WAIT_SECONDS = 7200
UPDATE_POLL_MS = 2_000
#: ``relaunch-decision`` exit codes. :data:`WAIT_BASE` plus the record's fingerprint (24 bits) is a
#: wait. Anything else (a crash, a usage error, :data:`UNAVAILABLE`) is no answer: one launch at logon
#: without relaunches, none after a 75.
LAUNCH, STOP, UNAVAILABLE = 10, 12, 13
WAIT_BASE = 1 << 24
_WINDOW = 3600.0


def update_marker_for(target: str | Path) -> Path:
    """The ``.hermes-update-in-progress`` marker an update of the home *target* belongs to writes:
    ``update_lock.update_marker_path`` of that home, i.e. its profile-tree ROOT. *target* sits in
    ``<home>\\gateway-service``."""
    from hermes_cli.update_lock import MARKER_NAME
    from hermes_constants import get_default_hermes_root

    return get_default_hermes_root(home=os.path.dirname(os.path.dirname(str(target)))) / MARKER_NAME


@contextlib.contextmanager
def _locked(script_path: Path) -> Iterator[None]:
    """The OS-owned lock every decision and every stop takes (the kernel drops it with the process)."""
    lock = script_path.with_suffix(".relaunch-lock")
    with open(lock, "ab+") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)  # retries for ~10 s, then raises OSError
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield


def _replace(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="ascii", newline="")  # the rows end CRLF already; no translation
    os.replace(tmp, path)


def _parse_generation(text: str) -> str | None:
    """The one rule for a stop generation, applied to the record and to the entry's copy of it: the
    first line (up to CR or LF, at most 64 characters) without surrounding blanks and tabs, a decimal
    of at most 18 digits. ``""`` is no record yet; None is a damaged one."""
    first = text[:64].replace("\r", "\n").split("\n", 1)[0].strip(" \t")
    return first if 0 < len(first) <= 18 and first.isascii() and first.isdigit() else None


def _generation(script_path: Path) -> str | None:
    """The record's generation (:func:`_parse_generation`), or None when it cannot be read."""
    try:
        raw = script_path.with_suffix(".relaunch-generation").read_bytes()[:64]
    except FileNotFoundError:
        return ""
    except OSError:
        return None
    return _parse_generation(raw.decode("latin-1")) if raw else None


def _entry_generation(argument: str) -> str | None:
    """The entry's copy: ``""`` when it found no record, ``=<first line>`` as read (older entries
    passed the validated digits alone)."""
    if not argument:
        return ""
    return _parse_generation(argument.removeprefix("="))


def cancel_pending_relaunches(script_path: Path) -> None:
    """Bump the stop generation every later decision compares (a damaged record is replaced). Best
    effort: a stop never fails over its supervisor's bookkeeping."""
    try:
        with _locked(script_path):
            current = _generation(script_path)
            _replace(script_path.with_suffix(".relaunch-generation"),
                     f"{int(current) + 1 if current and len(current) < 18 else 1}\r\n")  # damaged: replaced
    except Exception as exc:  # health: allow BLE001 -- the stop that called this must go on draining
        print(f"⚠ Could not cancel the login item's pending gateway relaunch: {exc}")


def cancel_login_item_relaunches() -> None:
    """``hermes gateway stop``'s optional step: cancel the login item's pending relaunch. Nothing in
    it (the entry lookup, the launcher path, the record) may keep the stop from draining PIDs."""
    try:
        from hermes_cli import gateway_windows

        if gateway_windows.is_startup_entry_installed():
            cancel_pending_relaunches(gateway_windows.get_task_script_path())
    except Exception as exc:  # health: allow BLE001 -- the stop goes on to drain the gateway's PIDs
        logger.warning("Could not cancel the login item's pending gateway relaunch: %s", exc)
        with contextlib.suppress(Exception):
            print(f"⚠ Could not cancel the login item's pending gateway relaunch: {exc}")


def _update_running(marker: Path) -> bool:
    from hermes_cli import update_lock

    try:
        raw = marker.read_bytes()
    except FileNotFoundError:
        return False
    except OSError:
        return True  # held by its writer: busy, not dead
    if not raw:  # a claim being written
        with contextlib.suppress(OSError):
            return time.time() - marker.stat().st_mtime < update_lock.EMPTY_MARKER_GRACE_SECONDS
        return False
    return update_lock.judge_marker(raw)[0] in ("live", "ours")


def _boot_id() -> str:
    """This boot's identity, independent of the wall clock: Windows' BootId counter, Linux's boot_id;
    else the boot epoch rounded to ten minutes."""
    if os.name == "nt":
        import winreg

        with contextlib.suppress(OSError), winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, (
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management\PrefetchParameters")) as key:
            return f"b{winreg.QueryValueEx(key, 'BootId')[0]}"
    with contextlib.suppress(OSError):
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    return f"e{round((time.time() - time.monotonic()) / 600)}"


def _ledger_rows(ledger: Path, wall: float) -> list[tuple[float, float, str]] | None:
    """The rows ``wall monotonic boot``; None when history exists but cannot be used (the cap is then
    reached until the file is a window old)."""
    try:
        text = ledger.read_bytes().decode("ascii")
        rows = [(float(w), float(m), b) for w, m, b in (line.split() for line in text.splitlines())]
        if not rows or not all(math.isfinite(w) and math.isfinite(m) for w, m, _ in rows):
            raise ValueError("empty or non-finite")
        return rows
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        with contextlib.suppress(OSError):
            if wall - ledger.stat().st_mtime >= _WINDOW:
                return []
        return None


def _grant_relaunch(ledger: Path) -> bool:
    """Record a relaunch in the rolling hour, or refuse at the cap. A row from this boot ages by the
    monotonic clock, any other by the wall clock."""
    wall, mono, boot = time.time(), time.monotonic(), _boot_id()
    rows = _ledger_rows(ledger, wall)
    if rows is None:
        return False
    recent = [(w, m, b) for w, m, b in rows if (mono - m if b == boot and m <= mono else wall - w) < _WINDOW]
    if len(recent) >= RESTARTS_PER_HOUR:
        return False
    _replace(ledger, "".join(f"{w:.3f} {m:.3f} {b}\r\n" for w, m, b in [*recent, (wall, mono, boot)]))
    return True


def _record_bytes(script_path: Path) -> bytes:
    """The record's first 64 bytes, or a sentinel (starting NUL) when it is absent or unreadable."""
    try:
        return script_path.with_suffix(".relaunch-generation").read_bytes()[:64]
    except FileNotFoundError:
        return b"\0absent"
    except OSError:
        return b"\0unreadable"


def _fingerprint(script_path: Path) -> int:
    """The record as this question saw it (24 bits), whatever its state: a later wait compares it."""
    return zlib.crc32(_record_bytes(script_path)) & 0xFFFFFF


def _changed_since(script_path: Path, seen: int) -> bool:
    """Whether the record now reads differently from *seen*. One that cannot be read now (absent,
    unreadable) is no evidence: a stop always leaves a readable record."""
    raw = _record_bytes(script_path)
    return not raw.startswith(b"\0") and zlib.crc32(raw) & 0xFFFFFF != seen


def decide(script_path: Path, generation: str, phase: str) -> int:
    """:data:`LAUNCH`, a wait (:data:`WAIT_BASE` + fingerprint) or :data:`STOP` for the entry chaining
    *script_path*'s launcher. *phase* is ``logon`` (the logon's first question), ``wait:<fingerprint>``
    (asking again while an update holds the install) or ``relaunch`` (after an exit 75).

    At logon only a real bump (both copies readable, and different) is a stop: damage on either side
    launches, as main did. During the wait the record is compared with what the first question saw,
    never with the entry's copy, so only a stop since then (which rewrites even a damaged record)
    stops; a record that cannot be read now keeps the wait going. After a 75 any difference stops."""
    target = script_path.with_suffix(".vbs")
    try:
        waiting = int(phase.removeprefix("wait:")) if phase.startswith("wait:") else None
        with _locked(script_path):
            current, passed = _generation(script_path), _entry_generation(generation)
            if waiting is not None:
                bumped = _changed_since(script_path, waiting)
            else:
                bumped = current != passed and (phase != "logon" or None not in (current, passed))
            if bumped or not target.exists():
                return STOP
            if _update_running(update_marker_for(target)):
                if phase == "relaunch":
                    return STOP
                return WAIT_BASE + (waiting if waiting is not None else _fingerprint(script_path))
            if phase != "relaunch":
                return LAUNCH
            return LAUNCH if _grant_relaunch(script_path.with_suffix(".relaunches")) else STOP
    except (OSError, ValueError):  # no lock, no ledger, no phase: no answer, never a stop main would not make
        return UNAVAILABLE


def cmd_relaunch_decision(args) -> None:
    """``hermes gateway relaunch-decision <launcher.vbs> g<generation> <phase>``: the login item's one
    question about the launcher it chains (the ``g`` keeps an empty generation a real argument)."""
    raise SystemExit(decide(Path(args.script), args.generation.removeprefix("g"), args.phase))


def decision_launcher_path(script_path: Path) -> Path:
    """``<task>.decide.vbs``: rendered with the gateway launchers (same interpreter, env, alias guard),
    so every repair of them repairs it too; the login item carries no interpreter of its own."""
    return script_path.with_name(script_path.stem + ".decide.vbs")


def build_decision_launcher(settings: tuple[str, str, str, str], quote: Callable[[str], str]) -> str:
    """``wscript <task>.decide.vbs <launcher.vbs> <gen> <phase>`` quits with :func:`decide`'s answer,
    or 0 (no answer) when the Store alias is gone."""
    from hermes_cli import gateway_windows as w
    from hermes_cli.gateway_windows_store import logon_program

    python_path, working_dir, hermes_home, profile_arg = settings
    python_exe, venv_dir, extra = w._resolve_detached_python(python_path)
    program = logon_program(python_exe)
    argv = [*program.argv, *(profile_arg.split() if profile_arg else []), "gateway", "relaunch-decision"]
    env = [("HERMES_HOME", hermes_home), *w._GATEWAY_ENV, ("VIRTUAL_ENV", w._preserve_hermes_home_path(venv_dir)),
           ("PYTHONPATH", os.pathsep.join(w._launcher_pythonpath_entries(extra)))]
    lines = [
        "' Hermes gateway login item: asks Hermes whether to launch the gateway",
        "Option Explicit",
        "Dim sh, env",
        'Set sh = CreateObject("WScript.Shell")',
        'Set env = sh.Environment("PROCESS")',
        *[f"env.Item({quote(k)}) = {quote(v)}" for k, v in env],
        f"sh.CurrentDirectory = {quote(working_dir)}",
        *program.vbs_guard(),
        f'WScript.Quit sh.Run({quote(subprocess.list2cmdline(argv))} & " """ & WScript.Arguments(0) & """ ""g" & '
        'WScript.Arguments(1) & """ " & WScript.Arguments(2), 0, True)',
    ]
    return "\r\n".join(lines) + "\r\n"


def build_startup_launcher(script_path: Path, description: str, quote: Callable[[str], str]) -> str:
    """The Startup-folder ``.vbs`` (CRLF-terminated): wait for the launcher, ask, sleep, launch.
    Quits silently if the target is gone so a stale entry doesn't error on every login."""
    from gateway.restart import GATEWAY_SERVICE_RESTART_EXIT_CODE

    target = str(script_path.with_suffix(".vbs"))
    generation = quote(str(script_path.with_suffix(".relaunch-generation")))
    lines = [
        f"' {description}",
        "Option Explicit",
        "Dim fso, sh, target, decider, gen, phase, decision, code, waited, retry, i",
        # Migration and ownership discovery read the chained launcher from this exact line (and every
        # quoted launcher path in the entry, so the decision launcher's is derived, not spelled).
        f"target = {quote(target)}",
        'decider = Left(target, Len(target) - 4) & ".decide.vbs"',  # decision_launcher_path
        'Set fso = CreateObject("Scripting.FileSystemObject")',
        "If Not fso.FileExists(target) Then WScript.Quit 0",
        'Set sh = CreateObject("WScript.Shell")',
        # The stop generation as of this logon, passed raw ("=<first line>", "" when there is no
        # record) for Hermes to parse with the same rule as the record (_entry_generation).
        'gen = ""',
        f'If fso.FolderExists({generation}) Then',
        '  gen = "=?"',  # a record that is a directory: damaged, as Hermes reads it
        f"ElseIf fso.FileExists({generation}) Then",
        "  On Error Resume Next",
        "  gen = Null",
        f"  gen = fso.OpenTextFile({generation}, 1).Read(64)",
        '  If Err.Number <> 0 Or IsNull(gen) Then gen = "?"',
        "  On Error GoTo 0",
        "  i = InStr(Replace(gen, vbCr, vbLf), vbLf)",
        "  If i > 0 Then gen = Left(gen, i - 1)",
        '  gen = "=" & Replace(gen, Chr(34), "?")',
        "End If",
        'phase = "logon"',
        "code = 0",
        "waited = 0",
        "retry = True",
        "Do",
        # No decision launcher (written by an older install, or not at all): no answer.
        "  If Not fso.FileExists(decider) Then",
        "    decision = 0",
        "  Else",
        # Batch mode: a script error must never raise a dialog that holds the logon.
        '    decision = sh.Run("wscript.exe //B //Nologo """ & decider & """ """ & target & """ """ & gen & """ " & '
        "phase, 0, True)",
        "  End If",
        f"  If decision >= {WAIT_BASE} And waited < {UPDATE_WAIT_SECONDS * 1000} Then",
        f"    WScript.Sleep {UPDATE_POLL_MS}",
        f'    phase = "wait:" & (decision - {WAIT_BASE})',  # the record as the first question saw it
        f"    waited = waited + {UPDATE_POLL_MS}",
        f"  ElseIf decision = {STOP} Then",
        "    Exit Do",
        f'  ElseIf decision <> {LAUNCH} And phase = "relaunch" Then',
        "    Exit Do",  # no answer after a 75: main's entry never relaunched either
        "  Else",
        # No answer at logon (or an update outlasting the wait): main's one launch, no relaunches.
        f"    If decision <> {LAUNCH} Then retry = False",
        # Window style 0, bWaitOnReturn True: the launcher quits with the gateway's (mapped) code.
        f"    code = sh.Run({quote(subprocess.list2cmdline(['wscript.exe', target]))}, 0, True)",
        f"    If code <> {GATEWAY_SERVICE_RESTART_EXIT_CODE} Or Not retry Then Exit Do",
        '    phase = "relaunch"',
        f"    WScript.Sleep {RESTART_DELAY_MS}",
        "  End If",
        "Loop",
        "WScript.Quit code",
    ]
    return "\r\n".join(lines) + "\r\n"
