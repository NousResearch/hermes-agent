"""Positive serve replacement evidence and narrow pre-cleanup dashboard recovery (#176406)."""

import time
from pathlib import Path

from hermes_cli import process_identity as identity
from hermes_constants import hermes_home_key


def capture_local_dashboard(entry: dict) -> bool:
    """Remember the known launch shape, not an executable or the ledger's truncated argv."""
    if (entry.get("isolated") or entry.get("profile") not in (None, "", "default")
            or entry.get("hermes_home") != hermes_home_key() or entry.get("host") != "127.0.0.1"
            or entry.get("port") != 9119 or entry.get("spawner_pid")):
        return False
    try:
        import psutil
    except ImportError:
        return False
    try:
        proc = psutil.Process(entry["pid"])
        argv = proc.cmdline()
        return (identity.process_birth(proc) == entry.get("create_time") and proc.is_running()
                and argv[-3:] == ["dashboard", "--no-open", "--skip-build"])
    except (OSError, psutil.Error):
        return False


def missing_before_cleanup(plan) -> list:
    """Never second-guess a cleanup decision or relaunch a supervised backend."""
    return [r for r in getattr(plan, "runtimes", ()) or ()
            if r.kind == "dashboard" and r.supervisor == "manual-serve" and r.profile == "default"
            and r.detail.get("local_headless_dashboard") is True
            and r.detail.get("hermes_home") == hermes_home_key()
            and r.detail.get("host") == "127.0.0.1" and r.detail.get("port") == 9119
            and r.pid and r.detail.get("create_time")
            and identity._pid_alive_matches(r.pid, r.detail["create_time"]) is False]


def recover_missing(candidates, failed) -> None:
    if len(candidates) != 1 or candidates[0].pid in failed:
        return
    from hermes_cli._launchers import runtime_command
    from hermes_cli._startup_fast import project_root_str
    from hermes_cli.main_dashboard import _dashboard_listening, _respawn_dashboard_processes

    if _dashboard_listening("127.0.0.1", 9119):
        return
    command = runtime_command(Path(project_root_str()), ["dashboard", "--no-open", "--skip-build",
                                                       "--host", "127.0.0.1", "--port", "9119"])
    if _respawn_dashboard_processes([command]):
        failed.add(candidates[0].pid)
        print("  ⚠ Relaunch with `hermes dashboard --no-open --skip-build`.")


def lost_serves(plan, stale, failed, *, wait=5.0) -> set[int]:
    """Planned manual serves that are gone with no verified successor at their endpoint.

    Only a manual process with a recorded endpoint can be judged. A supervisor or the Desktop app
    owns bringing its own backend back, possibly on another port. Registration happens after bind,
    so one shared grace period covers startup without multiplying the wait by the fleet size.
    """
    if stale is None:
        return set()
    rows = [r for r in getattr(plan, "runtimes", ()) or () if r.kind in ("serve", "dashboard")]
    pending = [r for r in rows if r.supervisor == "manual-serve" and r.pid
               and r.pid not in stale and r.pid not in failed
               and r.detail.get("host") and r.detail.get("port")]
    from hermes_cli.main_dashboard import _dashboard_listening

    def endpoint(r):
        return r.kind, r.profile, r.detail.get("host"), r.detail.get("port"), r.detail.get("hermes_home")

    old = {(r.pid, r.detail.get("create_time")) for r in rows}
    endpoints = [endpoint(r) for r in rows]
    deadline = time.monotonic() + wait
    lost = {r.pid for r in pending}
    while lost:
        live = identity.ledger_entries(verified_only=True)
        for r in pending:
            if r.pid not in lost or endpoints.count(endpoint(r)) != 1:
                continue  # Never credit two planned processes with one replacement.
            for e in live:
                # The plan is collected before the checkout moves, so the first update that installs
                # this check has rows without a home. Those match on the endpoint alone.
                if ((e["pid"], e.get("create_time")) not in old and e.get("create_time")
                        and e.get("purpose") == r.kind and (e.get("profile") or "default") == r.profile
                        and e.get("host") == r.detail["host"] and e.get("port") == r.detail["port"]
                        and r.detail.get("hermes_home") in (None, e.get("hermes_home"))
                        and _dashboard_listening(e["host"], e["port"])):
                    lost.discard(r.pid)
                    break
        if not lost or time.monotonic() >= deadline:
            break
        time.sleep(0.2)
    return lost


def report_lost(plan, lost) -> None:
    for r in getattr(plan, "runtimes", ()) or ():
        if r.pid in lost:
            print(f"  ⚠ Could not verify a replacement for {r.kind} [{r.profile}] "
                  f"pid {r.pid}; check its owner or relaunch `hermes {r.kind}`.")
