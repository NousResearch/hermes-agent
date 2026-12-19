"""Ask the gateways that run from this MSIX package to drain and exit before the package is replaced.

Windows replaces a package only once nothing runs from it: registering the new version fails with
ERROR_PACKAGES_IN_USE (0x80073D02) while a process from the old package's folder is alive. The
desktop app starts its gateway with ``gateway ensure`` from the payload inside the package, and that
gateway outlives the app by design, so an in-app update could never finish while it ran.

This sends each such gateway the same ``pause-for-update`` request ``hermes update`` sends on
Windows: restart when idle, so in-flight turns, cron runs and messaging drain instead of being
killed, and the gateway then exits by its own graceful path. Nothing supervises a desktop-started
gateway, so it stays down; the new version's first launch starts it again (``gateway ensure``).

The relaunch waiter (``apps/desktop/scripts/update-relaunch-waiter.ps1``) reads the record this writes,
gives the paused gateways their drain window, and only stops what is still running after it.

Run with the BUNDLED payload python, by the desktop app, before it quits for the update:

    python.exe -P -m hermes_cli.windows_package_update_gateways pause --owner-pid <pid> --record <file> [--wait-seconds <s>]
    python.exe -P -m hermes_cli.windows_package_update_gateways cancel --record <file>

``cancel`` undoes a pause when the update fails before the app quits, and starts again a gateway
whose stop had already begun. Both print one JSON line and exit 0; a gateway that does not answer is
reported, never stopped here.
"""

from __future__ import annotations

import argparse
import json
import ntpath
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from hermes_platform.resolver.windows_package import package_full_name


@dataclass(frozen=True)
class PackageGateway:
    pid: int
    profile: str
    home: Path


def package_gateways(processes: Iterable, own_package: str, exe_of: Callable[[int], str | None],
                     environ: Mapping[str, str]) -> list[PackageGateway]:
    """The profile gateways whose executable lies in ``own_package``'s folder. A gateway of another
    install (a CLI checkout sharing this Hermes home) does not hold this package and keeps running."""
    selected = []
    for proc in processes:
        exe = exe_of(int(proc.pid))
        if exe and package_full_name(exe, environ) == own_package:
            selected.append(PackageGateway(int(proc.pid), str(proc.profile), Path(proc.path)))
    return selected


def _process_exe(pid: int) -> str | None:
    import psutil

    try:
        return psutil.Process(pid).exe()
    except (psutil.Error, OSError):
        return None


def _process_started(pid: int) -> float | None:
    """When ``pid`` started: with the pid it names one process, since Windows reuses pids."""
    import psutil

    try:
        return psutil.Process(pid).create_time()
    except (psutil.Error, OSError):
        return None


def _gateway_mode(home: Path, pid: int) -> tuple[bool, bool]:
    """Whether gateway ``pid`` runs ``--sessions-only`` and ``--idle-exit`` (its PID record's argv), so
    a restart brings it back as it was, not as a full gateway with messaging and cron."""
    from gateway.run_sessions_only import running_gateway_is_sessions_only
    from gateway.status import _read_pid_record

    record = _read_pid_record(home / "gateway.pid")
    argv = record.get("argv") if isinstance(record, dict) and record.get("pid") == pid else None
    return running_gateway_is_sessions_only(home, pid), isinstance(argv, list) and "--idle-exit" in argv


def _package_processes(own_package: str, owner_pid: int) -> list[dict]:
    """The processes still running from ``own_package``'s folder, other than the app (``owner_pid``'s
    executable) and this helper: what Windows refuses to replace the package under, the rule the
    relaunch waiter's Wait-PackageRelease applies. Whatever started them, a profile scan cannot hide one."""
    import psutil

    skip = {os.getpid(), *(parent.pid for parent in psutil.Process().parents())}
    owner_exe = _process_exe(owner_pid)
    found = []
    for proc in psutil.process_iter():
        exe = None if proc.pid in skip else _process_exe(proc.pid)
        if exe and exe != owner_exe and package_full_name(exe, os.environ) == own_package:
            found.append({"pid": proc.pid, "exe": ntpath.basename(exe)})
    return found


def _wait_for_release(own_package: str, owner_pid: int, wait_seconds: float) -> list[dict]:
    """Wait up to ``wait_seconds`` for every other process of this package to exit; what is left."""
    deadline = time.monotonic() + wait_seconds
    while (remaining := _package_processes(own_package, owner_pid)) and time.monotonic() < deadline:
        time.sleep(0.5)
    return remaining


def pause(owner_pid: int, record: Path, *, wait_seconds: float = 0.0) -> dict:
    """Pause every gateway of this package and record the ones that accepted for the waiter.

    ``wait_seconds`` is for a Store update, which installs before the app quits and so before the
    waiter can release the package: wait that long for the paused gateways (and anything else of
    this package) to exit, and report ``all_exited``. Nothing is stopped: work still running at the
    deadline fails the update, and the caller's cancel lets those gateways keep serving.
    """
    from gateway.control_socket import pause_gateway_for_update
    from hermes_cli.gateway import find_profile_gateway_processes
    from utils import atomic_json_write

    record.unlink(missing_ok=True)  # an earlier attempt's record names gateways this one never paused
    own_package = package_full_name(sys.executable, os.environ)
    if own_package is None:
        return {"package": None, "gateways": [], **({"all_exited": False} if wait_seconds > 0 else {})}
    entries = []
    result = {"owner_pid": owner_pid, "package": own_package, "gateways": entries}
    for gateway in package_gateways(find_profile_gateway_processes(), own_package, _process_exe, os.environ):
        # Read before the pause: a gateway that then exits takes its PID record with it.
        sessions_only, idle_exit = _gateway_mode(gateway.home, gateway.pid)
        ack = pause_gateway_for_update(gateway.home)
        accepted = bool(ack and (ack.get("pausing") or ack.get("already_stopping")))
        entries.append({
            "pid": gateway.pid, "started": _process_started(gateway.pid),
            "profile": gateway.profile, "home": str(gateway.home), "paused": accepted,
            "sessions_only": sessions_only, "idle_exit": idle_exit,
            # Units are named by count only: their goals and commands are user content.
            "waiting_on": len(ack.get("waiting_on") or []) if accepted else 0,
        })
        # Desktop can time out the helper during the next profile's socket call.
        if accepted:
            atomic_json_write(record, result, ensure_ascii=True)
    if wait_seconds > 0:
        result["remaining"] = _wait_for_release(own_package, owner_pid, wait_seconds)
        result["all_exited"] = not result["remaining"]
    return result


# A gateway whose stop had begun when the update failed: how long it may take to exit, then how long
# the restart may take. Desktop's own restore cannot cover it: with a remote primary it never ensures
# the local gateway, and it ensures no other profile's.
_EXIT_WAIT_SECONDS = 15.0
_RESTART_TIMEOUT_SECONDS = 30.0


def _restart_exited(pid: int, started: float | None, home: Path, *, idle_exit: bool = False,
                    sessions_only: bool = False) -> bool:
    """Start a gateway the failed update already stopped again, once it has gone (``gateway ensure``).

    The pid counts as the recorded gateway only while its start time still matches: a reused pid
    is another process, so the gateway has already gone.
    """
    import psutil
    from hermes_cli.gateway_runtime import ensure_gateway_runtime

    try:
        proc = psutil.Process(pid)
        if started is None or abs(proc.create_time() - started) < 1.0:
            proc.wait(timeout=_EXIT_WAIT_SECONDS)
    except psutil.NoSuchProcess:
        pass
    except psutil.TimeoutExpired:
        return False
    return ensure_gateway_runtime(home, timeout=_RESTART_TIMEOUT_SECONDS, idle_exit=idle_exit,
                                  sessions_only=sessions_only).state == "ready"


def cancel(record: Path) -> dict:
    """Let the gateways a failed update paused keep serving, and start again the ones whose stop had
    already begun. The record stays until every one is settled: it is all that names them."""
    from gateway.control_socket import cancel_gateway_update_pause

    try:
        recorded = json.loads(record.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {"gateways": []}
    # Every paused gateway hears the cancel before any wait or restart: one still draining could
    # otherwise finish and exit while an earlier one's stop is waited on.
    paused = [entry for entry in recorded.get("gateways") or [] if entry.get("paused")]
    acks = [cancel_gateway_update_pause(Path(entry["home"])) for entry in paused]
    outcomes = []
    for entry, ack in zip(paused, acks):
        outcome = {"pid": entry.get("pid"), "cancelled": bool(ack and ack.get("cancelled"))}
        if ack and ack.get("plan_restored"):
            outcome["plan_restored"] = True  # back on a restart it had planned; it handles that itself
        elif not outcome["cancelled"]:
            outcome["restarted"] = _restart_exited(
                int(entry["pid"]), entry.get("started"), Path(entry["home"]),
                idle_exit=bool(entry.get("idle_exit")), sessions_only=bool(entry.get("sessions_only")))
        outcomes.append(outcome)
    record.unlink(missing_ok=True)
    return {"gateways": outcomes}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="windows_package_update_gateways")
    verbs = parser.add_subparsers(dest="verb", required=True)
    pause_verb = verbs.add_parser("pause")
    pause_verb.add_argument("--owner-pid", type=int, required=True)
    pause_verb.add_argument("--record", type=Path, required=True)
    pause_verb.add_argument("--wait-seconds", type=float, default=0.0)
    cancel_verb = verbs.add_parser("cancel")
    cancel_verb.add_argument("--record", type=Path, required=True)
    args = parser.parse_args(argv)
    result = (pause(args.owner_pid, args.record, wait_seconds=args.wait_seconds) if args.verb == "pause"
              else cancel(args.record))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
