"""Live processes of a source install at the first bundled launch (#125437 facet V).

A first bundled launch over a running source install left the old install in charge: its dashboard kept
serving the old layout, and its update kept rewriting the checkout the switch reads.

Identity is never inferred from a command line. The switch signals only a process the old install's OWN
records name: a dashboard (or headless serve) is its entry in the machine spawn ledger, which every
standalone `hermes dashboard` / `hermes serve` writes for itself after binding (``web_server`` →
``process_identity.register_self``: pid, exact create time, install id of its checkout, home). It must still
have exactly that create time and run as this user. Gateways keep their own pid records
(``service_handoff``); a running update is the holder of the checkout's updater lock (``inspect``). A process
with no record is left alone, as on main. A launcher waiting on a recorded process (Windows' distlib
``hermes.exe``, a venv redirector) exits by itself once that process is stopped, so it is never signalled.
"""

from __future__ import annotations

from contextlib import suppress
import os
from pathlib import Path

from hermes_cli.bundle_migration._paths import _profile_homes
from hermes_cli.bundle_migration.launchers import _PID_LOOKUP_ERRORS, _psutil


def _owner(proc) -> str | None:
    with suppress(*_PID_LOOKUP_ERRORS):
        return proc.username()
    return None


def _mine(pid: int) -> bool:
    if _psutil is None:
        return False
    with suppress(*_PID_LOOKUP_ERRORS):
        mine = _owner(_psutil.Process())
        return mine is not None and _owner(_psutil.Process(pid)) == mine
    return False


def _home_keys(hermes_home: Path) -> set[str]:
    from hermes_constants import hermes_home_key

    keys = set()
    for home in (hermes_home, *(h for _, h in _profile_homes(hermes_home))):
        with suppress(OSError, ValueError):
            keys.add(hermes_home_key(home))
    return keys


def recorded_source_backends(source_root: Path, hermes_home: Path) -> dict[int, float]:
    """``pid -> create time`` of the old install's live dashboards / serves for *hermes_home* and its
    profiles, as their own spawn-ledger entries name them (exact pid and create time, this user)."""
    from hermes_cli.process_identity import install_id, ledger_entries

    want, homes = install_id(source_root), _home_keys(hermes_home)
    found: dict[int, float] = {}
    with suppress(Exception):  # an unreadable ledger names nothing: whatever runs is then refused, not killed
        for entry in ledger_entries(all_installs=True, verified_only=True):
            pid, born = entry.get("pid"), entry.get("create_time")
            if (entry.get("install") == want and entry.get("purpose") in ("dashboard", "serve")
                    and entry.get("hermes_home") in homes and isinstance(pid, int) and isinstance(born, float)
                    and pid != os.getpid() and _mine(pid)):
                found[pid] = born
    return found


_STOP_WAIT_S = 8.0


def _ps():
    """psutil, which every caller here already checked is importable."""
    if _psutil is None:
        raise OSError("psutil is not available")
    return _psutil


def _born(proc) -> float:
    from hermes_cli.process_identity import process_birth

    return process_birth(proc)


def _exited(proc, born: float) -> bool:
    """The recorded process is gone: no such PID, a zombie awaiting its parent, or another process on it."""
    ps = _ps()
    try:
        return proc.status() == ps.STATUS_ZOMBIE or _born(proc) != born
    except ps.NoSuchProcess:
        return True
    except _PID_LOOKUP_ERRORS:
        return False


def _wait_exited(proc, born: float, seconds: float) -> bool:
    import time

    deadline = time.monotonic() + seconds
    while not _exited(proc, born):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def stop_source_dashboards(
    pids: tuple[int, ...],
    source_root: Path,
    hermes_home: Path,
    warnings: list[str],
    *,
    expected_start_times: dict[int, float],
    platform: str | None = None,
) -> list[int]:
    """Stop the old install's recorded dashboards; the PIDs confirmed gone.

    Right before the signal each PID must still be named by the old install's own ledger entry with the exact
    create time found at discovery, and run as this user; it is then signalled alone (never its tree). A PID
    whose record or create time changed is not touched. One that will not exit is reported."""
    if _psutil is None:
        warnings.append("Cannot inspect processes (psutil missing); the previous install's dashboard was left running.")
        return []
    current = recorded_source_backends(source_root, hermes_home)
    gone: list[int] = []
    for pid in pids:
        born = expected_start_times.get(pid)
        if born is None or current.get(pid) != born:
            with suppress(*_PID_LOOKUP_ERRORS):
                proc = _psutil.Process(pid)
                if born is not None and _exited(proc, born):
                    gone.append(pid)
                    continue
            if pid not in gone and born is not None and not _psutil.pid_exists(pid):
                gone.append(pid)
                continue
            warnings.append(f"Source dashboard PID {pid} is no longer the one its record named; left running.")
            continue
        try:
            proc = _psutil.Process(pid)
            if _born(proc) != born or not _mine(pid):
                warnings.append(f"Source dashboard PID {pid} changed identity; left running.")
                continue
            proc.terminate()
            if not _wait_exited(proc, born, _STOP_WAIT_S):
                proc.kill()
        except _psutil.NoSuchProcess:
            gone.append(pid)
            continue
        except _PID_LOOKUP_ERRORS as exc:
            warnings.append(f"Could not stop source dashboard PID {pid}: {exc}")
            continue
        if _wait_exited(proc, born, _STOP_WAIT_S):
            gone.append(pid)
        else:
            warnings.append(f"Source dashboard PID {pid} did not exit.")
    return gone
