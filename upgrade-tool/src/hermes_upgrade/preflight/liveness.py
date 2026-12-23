"""Read-only snapshot of known Hermes holders, not a fence against later starts.

0.20.0: gateway.pid + lifetime lock (v2026.8.3:gateway/status.py:42,569-580), session
registry (hermes_cli/active_sessions.py:122-126,205), tick mutex/epoch (cron/jobs.py:868),
worker ledger (cron/executions.py:46), compute host (tui_gateway/host_supervisor.py:371).
0.20.1 adds SSH backend claims (v2026.8.13:hermes_cli/dashboard_procs.py:530); 0.20.5
adds spawn ledger (v2026.8.19:hermes_cli/process_identity.py:13). 0.20.6 adds the control
socket (v2026.8.27:gateway/control_socket.py:23), 0.21.0 DB heartbeats
(v2026.8.31:hermes_state_common.py:531),
0.21.1 dashboard client mtime (v2026.9.7:gateway/scale_to_zero.py:43), and 0.21.3 lifecycle birth
(v2026.9.14:gateway/lifecycle_ledger.py:236). 0.21.4 adds per-user
role files (v2026.9.21:gateway/host_rendezvous.py:97-113,194); 0.21.6 adds startTime,
PID-bearing ticker, generation leases and checkout lock (v0.21.6:gateway/host_rendezvous.py:113,
cron/jobs.py:1266, hermes_cli/runtime_state.py:139, hermes_cli/update_lock.py:14-19).
0.22.0/.1 omit bootEpoch; 0.22.2 and 0.22.3+ can include it (v0.22.2:gateway/host_rendezvous.py:297-342;
v1.0.2:gateway/host_rendezvous.py:118-127). Never infer a data version from the publisher.
"""

import os
import re
import sqlite3
import stat
from collections.abc import Collection, Iterator
from fnmatch import fnmatchcase
from pathlib import Path

from hermes_upgrade.engine.home import Installation
from hermes_upgrade.preflight import locks, records, stores
from hermes_upgrade.preflight.problem import Problem

_RECORDS = (
    "gateway.pid",
    "gateway_state.json",
    "runtime/active_sessions.json",
    "processes.json",
    "state/gateway.lifecycle.json",
    "state/gateway.heartbeat",
    "state/dashboard_clients.heartbeat",
    "gateway.sock",
    "gateway.sock.path",
    "state/dashboard-compute-host.json",
    "spawn-ledger.json",
    "desktop-ssh/*/backend.lock.json",
    "cron/ticker_heartbeat",
    "cron/ticker_last_success",
    "cron/executions.db",
    ".hermes-update-in-progress",
    "installs/*/bootstrap/*.json.lock",
)
_LOCKS = (
    "gateway.lock",
    "runtime/active_sessions.lock",
    "cron/.tick.lock",
    "cron/.jobs.lock",
    "cron/.fire-*.lock",
    "auth.lock",
    ".backup.lock",
    ".checkpoints.lock",
    "checkpoints/.*.lock",
    "cron/*.repair.lock",
    "cron/*.auto-maintenance.lock",
    "spawn-ledger.json.lock",
    "processes.json.lock",
    ".hermes-update-in-progress.lock",
    "installs/*/.install.lock",
    "installs/*/locks/install.lock",
    "installs/*/leases/*/*/*",
    "installs/*/environments/*/.leases/*",
    "installs/*/pm-runtime/generations/*/.leases/*",
    "*.repair.lock",
    "*.auto-maintenance.lock",
)


def _paths(base: Path, pattern: str) -> Iterator[Path]:
    """Expand only known directory levels; unlike Path.glob, do not swallow access failures."""
    part, _, rest = pattern.partition("/")
    try:
        names = sorted(base.iterdir()) if "*" in part else [base / part]
    except FileNotFoundError:
        return
    for p in names:
        if not fnmatchcase(p.name, part):
            continue
        if rest:
            yield from _paths(p, rest)
        else:
            try:
                p.lstat()
            except FileNotFoundError:
                continue
            yield p


def _problem(code: str, message: str, path: Path) -> Problem:
    return Problem(code, message, (str(path),), "--assume-stopped")


def _unknown(path: Path, exc: Exception) -> Problem:
    return _problem(
        "liveness-inconclusive", f"Verify that Hermes is stopped: cannot interpret {path} ({exc}).", path
    )


def _inspect(path: Path, lock: bool, installation: Installation, probe_dir: Path | None) -> Problem | None:
    try:
        if lock:
            if locks.held(path):
                return _problem("lock-held", f"Stop the process holding {path}.", path)
        elif not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("not a regular record")
        elif records.active(path, installation, probe_dir=probe_dir):
            return _problem("hermes-active", f"Stop the Hermes process indicated by {path}.", path)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
        sqlite3.Error,
    ) as exc:
        return _unknown(path, exc)
    return None


def _checkout_locks(root: Path) -> Iterator[Path]:
    checkouts = {root, root / "hermes-agent"}
    for stamp in _paths(root, "installs/*/inputs/.project-root"):
        if not stat.S_ISREG(stamp.stat().st_mode):
            raise ValueError(f"not a regular checkout pointer: {stamp}")
        checkout = Path(stamp.read_text(encoding="utf-8-sig").strip())
        if not checkout.is_absolute():
            raise ValueError(f"invalid checkout pointer: {stamp}")
        checkouts.add(checkout)
    for checkout in sorted(checkouts):
        yield from _paths(checkout, ".hermes-update.lock")
        for git in _paths(checkout, ".git"):
            if stat.S_ISREG(git.stat().st_mode):
                prefix, sep, target = git.read_text().strip().partition(": ")
                if prefix != "gitdir" or not sep:
                    raise ValueError(f"invalid worktree pointer: {git}")
                git = (checkout / target).resolve()
            for common in _paths(git, "commondir"):
                git = (git / common.read_text().strip()).resolve(strict=True)
            yield from _paths(git, "hermes-update.lock")


def _rendezvous() -> Path:
    override = os.getenv("HERMES_GATEWAY_LOCK_DIR")
    if override:
        return Path(override).absolute()
    state = Path(os.getenv("XDG_STATE_HOME", ""))
    if not state.is_absolute():
        state = Path.home() / ".local/state"
    return state / "hermes/gateway-locks"


def check(installation: Installation, *, probe_dir: Path | None = None,
          skip_unreadable_directories: bool = False, sealed: Collection[Path] = ()) -> list[Problem]:
    """Report active or inconclusive evidence for this installation without changing any record or lock.

    An unreadable place is inconclusive. ``sealed`` (directories the upgrade journal itself made
    unreadable and that are still exactly as it left them) exempts only the store scan: a known
    record or lock path inside a seal stays inconclusive (R14a-3), because the seal's mode says
    nothing about a descriptor a process opened before the seal - an already-held lock stays held.
    Only a caller that has opened the seals for inspection (rollback) can see such a path.
    """
    results: list[Problem] = []
    candidates: set[tuple[Path, bool]] = set()
    for home in installation.homes:
        for lock, patterns in ((False, _RECORDS), (True, _LOCKS)):
            for pattern in patterns:
                try:
                    candidates.update((p, lock) for p in _paths(home.path, pattern))
                except OSError as exc:
                    if skip_unreadable_directories and isinstance(exc, PermissionError):
                        continue
                    results.append(_unknown(Path(exc.filename or home.path), exc))
    try:
        candidates.update((p, True) for p in _checkout_locks(installation.root))
    except (OSError, ValueError) as exc:
        if not (skip_unreadable_directories and isinstance(exc, PermissionError)):
            results.append(_unknown(installation.root, exc))
    directory = _rendezvous()
    try:
        for path in _paths(directory, "*"):
            if path.stem in {"host-gateway", "host-serve", "host-desktop-serve"} and path.suffix in {
                ".lock",
                ".json",
            }:
                candidates.add((path, path.suffix == ".lock"))
            elif re.fullmatch(r".+-[0-9a-f]{16}\.lock", path.name):
                candidates.add((path, False))
    except OSError as exc:
        results.append(_unknown(directory, exc))
    ledgers = {home.path / rel for home in installation.homes for rel in ('state.db', 'cron/executions.db')}
    for path, lock in sorted(candidates):
        if path not in ledgers and (problem := _inspect(path, lock, installation, probe_dir)):
            results.append(problem)
    for path, problems in stores.scan(installation, skip_unreadable_directories=skip_unreadable_directories,
                                      sealed=sealed):
        results.extend(problems)
        if not problems and path in ledgers and (problem := _inspect(path, False, installation, probe_dir)):
            results.append(problem)
    return results
