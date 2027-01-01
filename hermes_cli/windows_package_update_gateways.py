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
    python.exe -P -m hermes_cli.windows_package_update_gateways active-work

``active-work`` names what those gateways are doing, for the app to show before it quits. ``cancel``
undoes a pause when the update fails before the app quits, and starts again a gateway whose stop had
already begun. Each prints one JSON line and exits 0; a gateway that does not answer is reported, never
stopped here.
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

from hermes_platform.resolver.windows_package import package_full_name, package_member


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
        if exe and (package_full_name(exe, environ) or "").casefold() == own_package.casefold():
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


def _member_key(exe: str | None) -> tuple[str, str] | None:
    """``(package, member)`` of an executable, the same for every spelling of one file."""
    location = package_member(exe, os.environ) if exe else None
    return (location[1].casefold(), location[2].casefold()) if location else None


def _package_processes(own_package: str, owner_pid: int) -> list[dict]:
    """The processes still running from ``own_package``'s folder, other than the app (``owner_pid``'s
    executable) and this helper: what Windows refuses to replace the package under, the rule the
    relaunch waiter's Wait-PackageRelease applies. Whatever started them, a profile scan cannot hide one.

    On Windows psutil reads every process's executable through ``NtQuerySystemInformation``
    (``SystemProcessIdInformation``), which opens no process handle, so an elevated process or another
    account's is seen like any other. Package full names compare without case, as Windows does."""
    import psutil

    # A venv redirector between us and Desktop exits with this helper. A bundled CLI or
    # gateway that launched Desktop does not. If the chain is incomplete, assume no redirector.
    skip = {os.getpid(), owner_pid}
    parents = [parent.pid for parent in psutil.Process().parents()]
    if owner_pid in parents:
        skip.update(parents[:parents.index(owner_pid)])
    owner = _member_key(_process_exe(owner_pid))
    package = own_package.casefold()
    found = []
    for pid in psutil.pids():
        if pid in skip:
            continue
        try:
            # A fresh object each poll: psutil caches exe() per object, so process_iter's reused
            # objects would report a process that has since exited (a zombie) as still running.
            proc = psutil.Process(pid)
        except (psutil.Error, OSError):
            continue
        try:
            key = _member_key(proc.exe())
        except (psutil.Error, OSError):  # gone, or PID 0
            continue
        if key and key != owner and key[0] == package:
            found.append({"pid": proc.pid, "exe": ntpath.basename(key[1])})
    return found


def _wait_for_release(own_package: str, owner_pid: int, wait_seconds: float) -> list[dict]:
    """Wait up to ``wait_seconds`` for every other process of this package to exit; what is left."""
    deadline = time.monotonic() + wait_seconds
    while (remaining := _package_processes(own_package, owner_pid)) and time.monotonic() < deadline:
        time.sleep(0.5)
    return remaining


def _pause_gateway(gateway: PackageGateway, record: Path, result: dict) -> None:
    from gateway.control_socket import UPDATE_PAUSE_CLIENT_TIMEOUT, pause_gateway_for_update, query_gateway_control_checked
    from utils import atomic_json_write

    # An idle gateway can exit (and its PID be reused) before the reply reaches us.
    started = _process_started(gateway.pid)
    sessions_only, idle_exit = _gateway_mode(gateway.home, gateway.pid)
    entry = {"pid": gateway.pid, "started": started, "profile": gateway.profile, "home": str(gateway.home),
             "paused": False, "sessions_only": sessions_only, "idle_exit": idle_exit, "waiting_on": 0}
    result["gateways"].append(entry)
    fence = result.get("fence")
    if fence is None:
        # The handler waits up to UPDATE_PAUSE_HANDLER_WAIT_SECONDS for a busy loop: a client
        # that gave up first would miss a pause the gateway still accepts, and nothing could undo it.
        ack = pause_gateway_for_update(gateway.home, timeout=UPDATE_PAUSE_CLIENT_TIMEOUT)
    else:
        if started is None:
            return  # no safe target; the package scan still counts any live process
        # Desktop may kill this helper mid-call, or the reply may be lost. Record the intent
        # before sending, but never tell the relaunch waiter an unconfirmed pause was accepted.
        entry["store_pause"] = fence
        atomic_json_write(record, result, ensure_ascii=True)
        ack, reached = query_gateway_control_checked(
            gateway.home, "pause-for-update", timeout=UPDATE_PAUSE_CLIENT_TIMEOUT,
            params={"store_pause": fence, "pid": gateway.pid, "started": started})
        if reached and ack is None:
            return  # only this attempt's cancel may undo an ambiguous delivery
    if ack and (ack.get("pausing") or ack.get("already_stopping")):
        entry["paused"] = True
        entry["waiting_on"] = len(ack.get("waiting_on") or [])  # never record user content
    else:
        entry.pop("store_pause", None)
    if fence is not None or entry["paused"]:
        atomic_json_write(record, result, ensure_ascii=True)


def pause(owner_pid: int, record: Path, *, wait_seconds: float = 0.0) -> dict:
    """Pause every gateway of this package and record the ones that accepted for the waiter.

    ``wait_seconds`` is for a Store update, which installs before the app quits and so before the
    waiter can release the package: wait that long for the paused gateways (and anything else of
    this package) to exit, and report ``all_exited``. Nothing is stopped: work still running at the
    deadline fails the update, and the caller's cancel lets those gateways keep serving.

    The install also needs the paused gateways to stay down, so first the app (``owner_pid``) claims
    the update marker: the Startup login item then does not relaunch a gateway that exited 75 for
    the pause, and ``gateway ensure`` does not start one. The claim ends when the app quits after
    the install, or at ``cancel``.
    """
    from hermes_cli.gateway import find_profile_gateway_processes
    from hermes_cli.update_lock import claim_marker_for, withdraw_marker_claim
    from utils import atomic_json_write

    started = time.monotonic()  # the wait counts from here: Desktop's timeout covers the pauses too
    record.unlink(missing_ok=True)  # an earlier attempt's record names gateways this one never paused
    own_package = package_full_name(sys.executable, os.environ)
    if own_package is None:
        return {"package": None, "gateways": [], **({"all_exited": False} if wait_seconds > 0 else {})}
    entries = []
    result = {"owner_pid": owner_pid, "package": own_package, "gateways": entries}
    if wait_seconds > 0:
        # Without our own claim nothing keeps the drained gateways down during the install: another
        # update holds the marker, or it cannot be written. Pause nothing and fail the update.
        if (fence := claim_marker_for(owner_pid)) is None:
            return {**result, "all_exited": False, "error": "update_marker_unavailable"}
        result["fence"] = fence.decode("latin-1")
        try:
            atomic_json_write(record, result, ensure_ascii=True)  # cancel withdraws it even if we time out
        except OSError:
            withdraw_marker_claim(fence)
            raise
    for gateway in package_gateways(find_profile_gateway_processes(), own_package, _process_exe, os.environ):
        _pause_gateway(gateway, record, result)
    if wait_seconds > 0:
        result["remaining"] = _wait_for_release(own_package, owner_pid, started + wait_seconds - time.monotonic())
        result["all_exited"] = not result["remaining"]
    return result


# A gateway whose stop had begun when the update failed: how long it may take to exit, then how long
# the restart may take. Desktop's own restore cannot cover it: with a remote primary it never ensures
# the local gateway, and it ensures no other profile's.
_EXIT_WAIT_SECONDS = 15.0
_RESTART_TIMEOUT_SECONDS = 30.0
# Desktop stops this command after five seconds, Python's start included. A busy gateway can answer late.
_ACTIVE_WORK_SECONDS = 5.0
# Kept back with several gateways, to report the ones that answered when another does not.
_ACTIVE_WORK_REPORT_SECONDS = 0.5


def active_work() -> dict:
    """What the gateways ``pause`` would wait for are doing now. Only asks: nothing is paused or started."""
    from hermes_cli.gateway import find_profile_gateway_processes
    from hermes_cli.web_routers.update_wait import collect_gateway_active_work

    own_package = package_full_name(sys.executable, os.environ)
    if own_package is None:
        return {"active_work": []}
    gateways = package_gateways(find_profile_gateway_processes(), own_package, _process_exe, os.environ)
    spent = time.time() - (_process_started(os.getpid()) or time.time())
    left = _ACTIVE_WORK_SECONDS - spent - (_ACTIVE_WORK_REPORT_SECONDS if len(gateways) > 1 else 0)
    return {"active_work": collect_gateway_active_work([gateway.home for gateway in gateways], timeout=max(1.0, left))}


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
        if started is None or proc.create_time() == started:
            proc.wait(timeout=_EXIT_WAIT_SECONDS)
    except psutil.NoSuchProcess:
        pass
    except (psutil.Error, OSError):
        return False
    return ensure_gateway_runtime(home, timeout=_RESTART_TIMEOUT_SECONDS, idle_exit=idle_exit,
                                  sessions_only=sessions_only, replace_existing=False).state == "ready"


def _cancel_gateway(entry: dict) -> dict | None:
    from gateway.control_socket import UPDATE_PAUSE_CLIENT_TIMEOUT, cancel_gateway_update_pause, query_gateway_control

    home = Path(entry["home"])
    if "store_pause" not in entry:
        return cancel_gateway_update_pause(home, timeout=UPDATE_PAUSE_CLIENT_TIMEOUT)
    if _process_started(entry["pid"]) != entry["started"]:
        return None  # already gone or unknown; never cancel a replacement's restart
    return query_gateway_control(home, "cancel-update-pause", params={"store_pause": entry["store_pause"]},
                                 timeout=UPDATE_PAUSE_CLIENT_TIMEOUT)


def cancel(record: Path) -> dict:
    """Let the gateways a failed update paused keep serving, and start again the ones whose stop had
    already begun. The record stays until every one is settled: it is all that names them."""
    from hermes_cli.update_lock import marker_holds, withdraw_marker_claim
    from utils import atomic_json_write

    try:
        recorded = json.loads(record.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {"gateways": []}  # nothing was paused, or an earlier cancel settled it all
    except (OSError, ValueError):
        # Unreadable: what it names (the marker, a stopped gateway) may still stand.
        return {"gateways": [], "error": "record_unreadable", "marker_withdrawn": False}
    fence_left = None
    if isinstance(fence := recorded.pop("fence", None), str):
        # First: while the pause's update marker stands, ``gateway ensure`` starts nothing.
        body = fence.encode("latin-1", "replace")
        if not withdraw_marker_claim(body) and marker_holds(body):
            fence_left = fence  # still ours: keep it in the record so a later cancel withdraws it
    # Every paused gateway hears the cancel before any wait or restart: one still draining could
    # otherwise finish and exit while an earlier one's stop is waited on.
    paused = [entry for entry in recorded.get("gateways") or [] if entry.get("paused") or "store_pause" in entry]
    acks = [_cancel_gateway(entry) for entry in paused]
    outcomes, unsettled = [], []
    for entry, ack in zip(paused, acks):
        outcome = {"pid": entry.get("pid"), "cancelled": bool(ack and ack.get("cancelled"))}
        if ack and ack.get("plan_restored"):
            outcome["plan_restored"] = True  # back on a restart it had planned; it handles that itself
        elif not outcome["cancelled"] and not (ack and ack.get("not_paused")):
            outcome["restarted"] = _restart_exited(
                int(entry["pid"]), entry.get("started"), Path(entry["home"]),
                idle_exit=bool(entry.get("idle_exit")), sessions_only=bool(entry.get("sessions_only")))
            if not outcome["restarted"]:
                unsettled.append(entry)
        outcomes.append(outcome)
    if unsettled or fence_left:
        kept = {**recorded, "gateways": unsettled, **({"fence": fence_left} if fence_left else {})}
        atomic_json_write(record, kept, ensure_ascii=True)
    else:
        record.unlink(missing_ok=True)
    return {"gateways": outcomes, **({"marker_withdrawn": False} if fence_left else {})}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="windows_package_update_gateways")
    verbs = parser.add_subparsers(dest="verb", required=True)
    pause_verb = verbs.add_parser("pause")
    pause_verb.add_argument("--owner-pid", type=int, required=True)
    pause_verb.add_argument("--record", type=Path, required=True)
    pause_verb.add_argument("--wait-seconds", type=float, default=0.0)
    cancel_verb = verbs.add_parser("cancel")
    cancel_verb.add_argument("--record", type=Path, required=True)
    verbs.add_parser("active-work")
    args = parser.parse_args(argv)
    if args.verb == "active-work":
        result = active_work()
    else:
        result = (pause(args.owner_pid, args.record, wait_seconds=args.wait_seconds) if args.verb == "pause"
                  else cancel(args.record))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
