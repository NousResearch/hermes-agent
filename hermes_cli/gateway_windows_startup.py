"""The Windows Startup-folder login item's relaunch policy.

The Startup folder holds ``<task>.lnk``, which runs ``gateway_windows_launcher.py
--startup <home>\\gateway-service\\<task>.launcher.json`` via the GUI-subsystem
launcher (``pythonw.exe -I`` or the per-package MSIX ``hermes-gateway.exe`` alias)
when ``schtasks`` refused to register the task.

That launcher waits for the gateway and quits with its mapped exit code. A gateway
asks to be started again by exiting 75 (``GATEWAY_SERVICE_RESTART_EXIT_CODE``: the
loop-liveness watchdog, a lost host lock, a dependency or runtime change), and
systemd, s6 and launchd all relaunch it. The Startup folder has no supervisor, so
the launcher loop acts as one (#156780). It only waits, sleeps and launches; every
decision is Hermes's own, asked once per launch through ``hermes gateway
relaunch-decision`` (:func:`decide`):

* **A stop wins.** The entry reads the stop generation once, at logon, and passes it in.
  ``hermes gateway stop`` bumps it (:func:`cancel_pending_relaunches`) under the same lock the
  decision holds, so a stop at any point after logon refuses every later launch. A stop only ever
  increments it, so at logon (the first question and every poll while an update holds the install)
  Hermes stops only when two successful reads show it increased: the entry's copy, the value carried
  from earlier polls and this read, parsed with one rule (:func:`_parse_generation`). A read that is
  absent, unreadable or damaged is ignored; without two successful reads the logon launches. After a
  75 the comparison is strict. A stop replaces a damaged record.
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
import time
from collections.abc import Iterator
from pathlib import Path

from hermes_cli.gateway_windows_launcher import LAUNCHER_SUFFIX, task_base_path

logger = logging.getLogger(__name__)

#: Relaunches the entry grants an exit 75 within any rolling hour before it gives up.
RESTARTS_PER_HOUR = 5
#: Pause before each relaunch, so a gateway that exits 75 at once does not spin.
RESTART_DELAY_MS = 15_000
#: How long a logon waits for a live update (marker.ps1's release wait), and how often it asks.
UPDATE_WAIT_SECONDS = 7200
UPDATE_POLL_MS = 2_000
#: ``relaunch-decision`` exit codes. A wait is :data:`WAIT` when no generation has been read yet, else
#: :data:`WAIT_KNOWN` plus the lowest generation read so far, which the entry passes back as
#: ``wait:<n>``. Anything else (a crash, a usage error, :data:`UNAVAILABLE`) is no answer: one launch
#: at logon without relaunches, none after a 75.
LAUNCH, WAIT, STOP, UNAVAILABLE = 10, 11, 12, 13
WAIT_KNOWN = 1 << 20
_KNOWN_MAX = (1 << 30) - WAIT_KNOWN  # a larger generation is not carried (it is read again instead)
_WINDOW = 3600.0


def update_marker_for(target: str | Path) -> Path:
    """The ``.hermes-update-in-progress`` marker an update of the home *target* belongs to writes:
    ``update_lock.update_marker_path`` of that home, i.e. its profile-tree ROOT. *target* sits in
    ``<home>\\gateway-service``."""
    from hermes_cli.update_lock import MARKER_NAME
    from hermes_constants import get_default_hermes_root

    return get_default_hermes_root(home=os.path.dirname(os.path.dirname(str(target)))) / MARKER_NAME


def _base(script_path: Path) -> Path:
    return Path(task_base_path(str(script_path)))


def _sidecar(script_path: Path, suffix: str) -> Path:
    base = _base(script_path)
    return base.with_name(base.name + suffix)


def legacy_decision_launcher_path(script_path: Path) -> Path:
    """Pre-GUI-launcher ``<task>.decide.vbs``, kept only for cleanup of older installs."""
    return _sidecar(script_path, ".decide.vbs")


@contextlib.contextmanager
def _locked(script_path: Path) -> Iterator[None]:
    """The OS-owned lock every decision and every stop takes (the kernel drops it with the process)."""
    lock = _sidecar(script_path, ".relaunch-lock")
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
        raw = _sidecar(script_path, ".relaunch-generation").read_bytes()[:64]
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
            _replace(_sidecar(script_path, ".relaunch-generation"),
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


def _logon_answer(current: str | None, earlier: list[str | None]) -> tuple[bool, int | None]:
    """``(stop, lowest)`` for a logon question: stop only when this successful read exceeds an earlier
    successful one (a stop only ever increments the record); unknown reads count for nothing.
    *lowest* is the lowest successful read so far, carried to the next poll."""
    known = [int(v) for v in earlier if v] + ([int(current)] if current else [])
    stop = bool(current) and any(int(current) > int(v) for v in earlier if v)
    return stop, min(known) if known else None


def decide(script_path: Path, generation: str, phase: str) -> int:
    """:data:`LAUNCH`, a wait or :data:`STOP` for the entry chaining *script_path*'s launcher. *phase*
    is ``logon`` (the logon's first question), ``wait:<n>`` / ``wait:`` (asking again while an update
    holds the install, with the lowest generation read so far, or none) or ``relaunch`` (after an
    exit 75: any difference from the entry's copy stops)."""
    spec = _sidecar(script_path, LAUNCHER_SUFFIX)
    legacy_vbs = _sidecar(script_path, ".vbs")
    # Accept a legacy .vbs caller still running across an upgrade.
    if script_path.suffix.lower() == ".vbs":
        target = legacy_vbs if legacy_vbs.exists() else spec
    else:
        target = spec if spec.exists() else legacy_vbs
    try:
        carried = phase.removeprefix("wait:") if phase.startswith("wait:") else None
        if carried and not carried.isdigit():
            raise ValueError(phase)
        with _locked(script_path):
            current, passed = _generation(script_path), _entry_generation(generation)
            lowest = None
            if phase == "relaunch":
                bumped = current != passed
            elif phase == "logon" or carried is not None:
                bumped, lowest = _logon_answer(current, [passed, carried])
            else:
                raise ValueError(phase)
            if bumped or not target.exists():
                return STOP
            if _update_running(update_marker_for(target)):
                if phase == "relaunch":
                    return STOP
                return WAIT_KNOWN + lowest if lowest is not None and lowest <= _KNOWN_MAX else WAIT
            if phase != "relaunch":
                return LAUNCH
            return LAUNCH if _grant_relaunch(_sidecar(script_path, ".relaunches")) else STOP
    except (OSError, ValueError):  # no lock, no ledger, no phase: no answer, never a stop main would not make
        return UNAVAILABLE


def cmd_relaunch_decision(args) -> None:
    """``hermes gateway relaunch-decision <launcher> g<generation> <phase>``: the login item's one
    question about the launcher it chains (the ``g`` keeps an empty generation a real argument)."""
    raise SystemExit(decide(Path(args.script), args.generation.removeprefix("g"), args.phase))
