"""Per-HERMES_HOME migration locking and durable pending-service retry state."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
import time

from hermes_cli.bundle_migration._paths import _norm_path_key
from hermes_cli.bundle_migration.models import SourceServiceRef

_PENDING_REREGISTER_FILENAME = ".bundle-migration-pending-services.json"
_MIGRATION_LOCK_FILENAME = ".bundle-migration.lock"

_HOME_LOCKS_GUARD = threading.Lock()
_HOME_LOCKS: dict[str, tuple[threading.RLock, threading.local]] = {}


def _lock_entry_for_home(hermes_home: Path) -> tuple[threading.RLock, threading.local]:
    key = _norm_path_key(hermes_home)
    with _HOME_LOCKS_GUARD:
        entry = _HOME_LOCKS.get(key)
        if entry is None:
            entry = (threading.RLock(), threading.local())
            _HOME_LOCKS[key] = entry
        return entry


def pending_reregister_path(hermes_home: Path) -> Path:
    return hermes_home / _PENDING_REREGISTER_FILENAME


def migration_lock_path(hermes_home: Path) -> Path:
    return hermes_home / _MIGRATION_LOCK_FILENAME


@contextmanager
def bundle_migration_lock(hermes_home: Path, *, timeout_seconds: float = 30.0) -> Iterator[None]:
    """Serialize bundle migration and pending-service updates per *hermes_home* across threads and processes."""
    from hermes_cli.auth import _file_lock

    rlock, holder = _lock_entry_for_home(hermes_home)
    timeout = max(0.05, float(timeout_seconds))
    deadline = time.monotonic() + timeout
    timeout_msg = f"Timed out waiting for bundle migration lock ({hermes_home})"
    if not rlock.acquire(timeout=timeout):
        raise TimeoutError(timeout_msg)
    try:
        remaining = max(0.05, deadline - time.monotonic())
        with _file_lock(migration_lock_path(hermes_home), holder, remaining, timeout_msg):
            yield
    finally:
        rlock.release()


def load_pending_reregister_services(hermes_home: Path) -> list[SourceServiceRef]:
    """Return gateway service profiles whose bundled re-registration previously failed and must be retried."""
    path = pending_reregister_path(hermes_home)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    if not isinstance(raw, list):
        return []
    from hermes_constants import PROFILE_ID_RE

    refs: list[SourceServiceRef] = []
    seen: set[tuple[str, bool]] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        profile = str(entry.get("profile") or "default").strip() or "default"
        if profile != "default" and not PROFILE_ID_RE.match(profile):
            continue
        is_system = bool(entry.get("is_system", False))
        key = (profile, is_system)
        if key in seen:
            continue
        seen.add(key)
        suffix = ":system" if is_system else ""
        refs.append(
            SourceServiceRef(
                kind="pending_reregister",
                profile=profile,
                identifier=f"pending-gateway:{profile}{suffix}",
                path=str(path),
                hermes_home=str(hermes_home),
            )
        )
    return refs


def _write_pending_unlocked(hermes_home: Path, pending: list[tuple[str, bool]]) -> bool:
    path = pending_reregister_path(hermes_home)
    deduped = list(dict.fromkeys((str(p or "default"), bool(is_sys)) for p, is_sys in pending))
    if not deduped:
        try:
            path.unlink(missing_ok=True)
            return True
        except OSError:
            return False
    payload = [{"profile": prof, "is_system": is_sys} for prof, is_sys in deduped]
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def save_pending_reregister_services(hermes_home: Path, pending: list[tuple[str, bool]]) -> bool:
    """Persist failed/in-flight bundled gateway re-registrations atomically under the per-home lock."""
    try:
        with bundle_migration_lock(hermes_home):
            return _write_pending_unlocked(hermes_home, pending)
    except (OSError, TimeoutError):
        return False


def _pending_pairs(hermes_home: Path) -> list[tuple[str, bool]]:
    return [
        (ref.profile, ref.identifier.endswith(":system"))
        for ref in load_pending_reregister_services(hermes_home)
    ]


def record_pending_reregister_service(hermes_home: Path, entry: tuple[str, bool]) -> tuple[bool, bool]:
    """Durably record one gateway re-registration obligation before deleting its old unit.

    Returns ``(persisted_ok, already_present)``.
    """
    try:
        with bundle_migration_lock(hermes_home):
            existing = _pending_pairs(hermes_home)
            if entry in existing:
                return True, True
            return _write_pending_unlocked(hermes_home, [*existing, entry]), False
    except (OSError, TimeoutError):
        return False, False


def clear_pending_reregister_service(hermes_home: Path, entry: tuple[str, bool]) -> bool:
    """Remove one completed (or rolled-back) obligation from the pending retry marker."""
    try:
        with bundle_migration_lock(hermes_home):
            existing = _pending_pairs(hermes_home)
            remaining = [item for item in existing if item != entry]
            if len(remaining) == len(existing):
                return True
            return _write_pending_unlocked(hermes_home, remaining)
    except (OSError, TimeoutError):
        return False
