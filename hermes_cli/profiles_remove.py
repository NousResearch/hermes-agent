"""Profile directory removal: wait out the live owner, then rmtree with a short retry.

Also the hosted-room safety gate: a profile whose ``state.db`` is the authority for
live group chats must not be deleted silently — the rooms, their event logs and the
Desktop's group mirror all live inside the directory being removed, so one delete
destroys them for every member on every machine.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import time

# A multiplexer answers a delete's rescan ``pending`` after 5 s and keeps tearing the profile down;
# its gateway.lock reservation is released last, once the profile's writers are gone.
OWNER_RELEASE_WAIT_SECONDS = 60.0


def delete_incomplete_message(canon: str, profile_dir: Path | None) -> str | None:
    """The one refusal every surface gives for a profile whose delete did not finish
    (``named_profile_delete_incomplete``), else None."""
    from hermes_constants import named_profile_delete_incomplete
    if profile_dir is None or not named_profile_delete_incomplete(profile_dir):
        return None
    return (f"Deletion of profile '{canon}' did not finish: {profile_dir} still holds its files. "
            f"Keep it with `hermes profile rename {canon} <new-name>`, or finish deleting it with "
            f"`hermes profile delete {canon}`.")


def unfinished_deletes() -> list[tuple[str, Path]]:
    """``(name, dir)`` per profile whose delete did not finish: hidden from ``list_profiles`` (it
    is tombstoned), but its files are still there, so no profile listing may hide it."""
    from hermes_cli.profiles import _iter_named_profile_dirs
    return [(d.name, d) for d in _iter_named_profile_dirs(incomplete_only=True)]


def delete_failed_error(canon: str, profile_dir: Path, error: Exception) -> RuntimeError:
    """A delete whose rmtree was refused or failed; names the state it left and how to finish."""
    # delete_profile recorded the delete as incomplete before its rmtree, so files it left (even with
    # their identity files already gone) are never mistaken for a shell re-made after a finished delete.
    left = delete_incomplete_message(canon, profile_dir)
    return RuntimeError(f"Could not remove profile directory {profile_dir}: {error}" + (f". {left}" if left else ""))


def release_held_by_this_process(profile_dir: Path) -> None:
    """Let go of what this process (the Desktop's serve) holds of a profile about to be removed."""
    # The Desktop serve process routes its agent/errors logs for every profile through one
    # QueueListener. On Windows those ConcurrentRotatingFileHandler instances retain their
    # ``.__*.lock`` files until explicitly closed, so rmtree otherwise fails with WinError 32.
    with contextlib.suppress(Exception):
        from hermes_logging import release_profile_log_handlers
        _released_logs = release_profile_log_handlers(profile_dir)
        if _released_logs:
            print(f"✓ Released {_released_logs} profile log handler(s) held by this process")

    # The profile's plugin host (``plugins.isolation: host``) runs with the profile home as its
    # working directory, so on Windows the final rmdir fails with WinError 32 while it runs (#159497).
    with contextlib.suppress(Exception):
        from hermes_cli.plugins import shutdown_plugin_host_for_home
        if shutdown_plugin_host_for_home(profile_dir):
            print("✓ Stopped this profile's plugin host")

    # And everything else this process remembers of it: plugins, their modules, parsed files.
    with contextlib.suppress(Exception):
        import home_retirement
        home_retirement.retire(profile_dir)
        home_retirement.release_soon(profile_dir)


def record_delete_finished(profile_dir: Path) -> None:
    """After a successful rmtree: a plain delete, so a shell a stale writer re-makes is replaceable.
    Rewrites the existing record only (no ``O_CREAT``): a same-name create in another process may already
    have cleared it, and recreating it would tombstone the new profile. Any other failure leaves the record
    ``incomplete``: a shell a stale writer re-makes then lists as delete incomplete, so say how to finish."""
    from hermes_constants import TOMBSTONE_DELETED, profile_tombstone_path
    try:
        fd = os.open(profile_tombstone_path(profile_dir), os.O_WRONLY | os.O_TRUNC)
        try:
            os.write(fd, TOMBSTONE_DELETED)
        finally:
            os.close(fd)
    except FileNotFoundError:
        pass  # cleared by a same-name create: the name is that profile's now
    except OSError as e:
        print(f"⚠ Could not record the delete of {profile_dir} as finished: {e}. If "
              f"'{profile_dir.name}' later lists as delete incomplete, finish it with "
              f"`hermes profile delete {profile_dir.name}`.")


def wait_profile_unowned(profile_dir: Path, *, timeout: float | None = None) -> bool:
    """True once no gateway runtime holds ``profile_dir``'s ``gateway.lock`` (taken and released
    through ``exclusive_maintenance``); False when it is still held after ``timeout`` seconds."""
    from gateway.runtime_ownership import OwnershipConflict, exclusive_maintenance
    deadline = time.monotonic() + (OWNER_RELEASE_WAIT_SECONDS if timeout is None else timeout)
    while True:
        try:
            with exclusive_maintenance([profile_dir]):
                return True
        except OwnershipConflict:
            pass
        except OSError:
            # A read-only copy (0555 home, 0444 lock) cannot host a reservation: probe it instead.
            if _lock_unheld_read_only(profile_dir / 'gateway.lock'):
                return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.25)


def _lock_unheld_read_only(path: Path) -> bool:
    """A missing lock, or one our own flock through a read-only descriptor wins, has no holder."""
    if os.name == 'nt':
        return False  # a sharing violation there is a live holder
    import fcntl
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | os.O_NONBLOCK)
    except FileNotFoundError:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _rmtree_make_writable(func, path, exc):
    """onexc/onerror handler: add +w on PermissionError so rmtree can proceed. Covers NixOS-
    style read-only copies where the path itself (0444) or its parent (0555) isn't writable."""
    # onexc(func, path, exc_instance) on 3.12+; onerror(func, path, exc_info_tuple) on 3.11.
    if isinstance(exc, tuple):
        exc = exc[1]
    if not isinstance(exc, PermissionError):
        raise exc
    for target in (path, os.path.dirname(path)):  # parent needed for unlink/rmdir
        if target:
            with contextlib.suppress(OSError):
                os.chmod(target, os.stat(target).st_mode | stat.S_IWUSR)
    func(path)


class ProfileOwnsRoomsError(RuntimeError):
    """A delete was refused because the profile is the authority for live hosted rooms.

    Deleting the profile directory would destroy those rooms for every member on
    every machine — the room records, their event logs and the Desktop's group
    mirror all live inside the directory. Subclasses ``RuntimeError`` so the CLI's
    existing fatal-error handling keeps working; carries the rooms for surfaces
    that can list them (the dashboard's 409).
    """

    def __init__(self, canon: str, profile_dir: Path, rooms: list[dict]):
        self.profile = canon
        self.path = profile_dir
        self.rooms = rooms
        names = ", ".join(str(room.get("name") or str(room.get("room_id"))[:8]) for room in rooms)
        super().__init__(
            f"Profile '{canon}' is the host for {len(rooms)} group chat(s): {names}. "
            f"Deleting it removes them for every member. Disband them first, or re-run with "
            f"--force-with-rooms (the room logs are exported beside the tombstone before "
            f"anything is removed).")


def print_delete_summary(canon: str, profile_dir: Path, gw_running: bool, wrapper_path,
                         rooms: list[dict] | None = None) -> None:
    """Show what ``delete_profile`` is about to remove. Live hosted rooms lead the
    list: they are the only thing in the directory whose loss hits other machines.

    Lived in ``hermes_cli.profiles`` until the room gate grew past that file's
    line cap; the config readers it calls stay lazily imported to keep this
    module importable before ``profiles`` finishes loading.
    """
    from hermes_cli.profiles import _count_skills, _read_config_model, _read_distribution_meta
    model, provider = _read_config_model(profile_dir)
    skill_count = _count_skills(profile_dir)
    dist_name, dist_version, dist_source = _read_distribution_meta(profile_dir)
    print(f"\nProfile: {canon}")
    print(f"Path:    {profile_dir}")
    if model:
        print(f"Model:   {model}" + (f" ({provider})" if provider else ""))
    if skill_count:
        print(f"Skills:  {skill_count}")
    if dist_name:
        print(f"Distribution: {dist_name}@{dist_version or '?'}")
        if dist_source:
            print(f"Installed from: {dist_source}")
    print("\nThis will permanently delete:")
    print("  • All config, API keys, memories, sessions, skills, cron jobs")
    for room in rooms or ():
        label = str(room.get("name") or str(room.get("room_id"))[:8])
        print(f"  • Group chat '{label}' — for every member, on every machine")
    if wrapper_path is not None:
        print(f"  • Command alias ({wrapper_path})")
    if gw_running:
        print("  ⚠ Gateway is running — it will be stopped.")


def live_rooms_in_profile(profile_dir: Path) -> list[dict]:
    """Non-disbanded hosted rooms in this profile's own store (placement ``profile``).

    Read-only and best-effort by design: a missing store, an unreadable database
    or a runtime whose schema predates the hosted-room tables all mean "no
    rooms" — a delete must never fail because its safety check could not run.
    Goes through the storage layer's read-only reader, never raw SQL.
    """
    import logging

    from persistence_assembly import open_persistence_reader
    try:
        with open_persistence_reader(profile_dir) as store:
            return list(store.hosted_rooms.list_rooms(placement="profile"))
    except Exception:
        logging.getLogger(__name__).exception(
            "Room scan of %s failed; treating the profile as hosting no rooms", profile_dir)
        return []


def export_profile_rooms(profile_dir: Path, rooms: list[dict]) -> Path:
    """Dump every live room and its full event log beside the profile, under
    ``<profiles>/.deleted/``, before the directory is removed.

    The delete's whole point is that it is irreversible; the rooms it takes down
    are not, so the logs travel to the one place that survives the rmtree — the
    tombstone directory ``profile delete`` already maintains. A failed export
    raises: proceeding without it would repeat the silent loss this exists to
    prevent. Reads go through the storage layer's read-only reader, page by
    page within its replay budget.
    """
    from persistence_assembly import open_persistence_reader
    dest_dir = profile_dir.parent / ".deleted"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{profile_dir.name}-rooms-{time.strftime('%Y%m%d-%H%M%S')}.json"
    events: list[dict] = []
    with open_persistence_reader(profile_dir) as store:
        repository = store.hosted_rooms
        for room in rooms:
            cursor = 0
            while True:
                page = repository.read_events(
                    placement="profile", room_id=room["room_id"],
                    since_seq=cursor, limit=1000)
                events.extend(page["events"])
                if not page["has_more"]:
                    break
                cursor = page["cursor"]
    dest.write_text(json.dumps({
        "profile": profile_dir.name,
        "exported_at": time.time(),
        "rooms": rooms,
        "events": events,
    }, indent=1), encoding="utf-8")
    return dest


def _rmtree_with_retry(profile_dir: Path, onexc_handler) -> None:
    """``shutil.rmtree`` with a short retry loop: a just-terminated process can leave in-flight
    writes (SQLite -wal/-shm checkpoints, sandbox temp files) landing after rmtree walked
    past a directory — ENOTEMPTY on POSIX, transient PermissionError on Windows."""
    attempts = 3
    last_exc: OSError | None = None
    for attempt in range(attempts):
        try:
            try:
                shutil.rmtree(profile_dir, onexc=onexc_handler)
            except TypeError:  # ``onexc`` is 3.12+; 3.11 has ``onerror``
                shutil.rmtree(profile_dir, onerror=onexc_handler)
            return
        except OSError as e:
            last_exc = e
            if not profile_dir.exists():
                return
            if attempt < attempts - 1:
                time.sleep(0.3 * (attempt + 1))
    if last_exc is not None:
        raise last_exc
