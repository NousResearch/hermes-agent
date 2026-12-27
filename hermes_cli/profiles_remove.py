"""Profile directory removal: wait out the live owner, then rmtree with a short retry."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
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


# ── Delete preview: what a profile delete would remove, per category, before anything goes ──

def _default_kept_entries() -> frozenset[str]:
    """Root entries of the default home that are the install, its runtime or other profiles, not
    the default profile's own data (a ``profile delete`` never removes them)."""
    from hermes_cli.home_data_layout import HOST_MANAGED_ROOT_DIRS, PM_RUNTIME_ROOT_DIRS
    return frozenset({"hermes-agent", ".worktrees", "profiles", "bin", "node_modules", ".hermes-runtime", "node"}
                     ) | PM_RUNTIME_ROOT_DIRS | HOST_MANAGED_ROOT_DIRS
_CATEGORY_ROOTS = {
    "sessions": ("state.db", "state.db-wal", "state.db-shm", "sessions", "response_store.db", "response_store.db-wal",
                 "response_store.db-shm", "hermes_state.db", ".hermes_history"),
    "memory": ("memories", "memory_store.db", "memory_store.db-wal", "memory_store.db-shm"),
    "skills": ("skills",),
    "cron": ("cron",),
    "logs": ("logs", "errors.log"),
}
INVENTORY_CATEGORIES = ("sessions", "memory", "skills", "credentials", "cron", "logs", "other")


@dataclass
class InventoryCategory:
    name: str
    paths: list[str] = field(default_factory=list)  # top-level entries, relative to the profile home
    files: int = 0
    size: int | None = 0                            # None = at least one entry could not be measured
    links: int = 0                                   # symlinks: the link goes, its target stays
    items: int | None = None                         # sessions / jobs / skills, when readable
    item_label: str = ""


@dataclass
class DeleteInventory:
    home: Path
    categories: dict[str, InventoryCategory]
    kept: list[str]  # entries in the home this delete leaves alone (install, other profiles)
    memory_provider: str | None


def _categorize(name: str) -> str:
    from hermes_cli.profiles import profile_path_is_private  # profiles imports this module
    if profile_path_is_private((name,)):
        return "credentials"
    for category, roots in _CATEGORY_ROOTS.items():
        if name in roots or (category == "logs" and name.endswith(".log")):
            return category
    return "other"


def _measure(entry: Path, cat: InventoryCategory) -> None:
    """Add *entry*'s files and bytes to *cat* without following symlinks; any unreadable
    node makes the category size unknown rather than silently smaller."""
    stack = [entry]
    while stack:
        node = stack.pop()
        try:
            st = node.lstat()
        except OSError:
            cat.size = None
            continue
        if stat.S_ISLNK(st.st_mode):
            cat.links += 1
        elif stat.S_ISDIR(st.st_mode):
            try:
                stack.extend(node.iterdir())
            except OSError:
                cat.size = None
        else:
            cat.files += 1
            if cat.size is not None:
                cat.size += st.st_size


def _count_rows(db: Path, table: str) -> int | None:
    if not db.is_file():
        return 0
    # Without a -wal sidecar the file is the whole database: open it immutable, since even a mode=ro
    # open of a WAL database creates -wal/-shm files and a preview must leave the profile untouched.
    mode = "mode=ro" if db.with_name(db.name + "-wal").exists() else "immutable=1"
    try:
        with contextlib.closing(sqlite3.connect(f"{db.as_uri()}?{mode}", uri=True, timeout=1)) as conn:
            return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    except (sqlite3.Error, ValueError):
        return None


def _count_cron_jobs(home: Path) -> int | None:
    jobs_file = home / "cron" / "jobs.json"
    if not jobs_file.is_file():
        return 0
    try:
        data = json.loads(jobs_file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    jobs = data.get("jobs") if isinstance(data, dict) else data
    return len(jobs) if isinstance(jobs, list) else None


def _count_skill_dirs(home: Path) -> int | None:
    try:
        return sum(1 for _ in (home / "skills").rglob("SKILL.md"))
    except OSError:
        return None


def _memory_provider(home: Path) -> str | None:
    import hermes_yaml
    from hermes_cli.config import read_user_config_raw
    try:
        cfg = read_user_config_raw(home / "config.yaml")
    except (OSError, ValueError, hermes_yaml.YAMLError):  # a broken config must not block the preview
        return None
    provider = (cfg.get("memory") or {}).get("provider") if isinstance(cfg, dict) else None
    return str(provider) if provider else None


def build_delete_inventory(home: Path, *, is_default: bool = False) -> DeleteInventory:
    """Read-only inventory of *home*, grouped by category. Deletes and writes nothing."""
    cats = {name: InventoryCategory(name) for name in INVENTORY_CATEGORIES}
    kept: list[str] = []
    try:
        entries = sorted(home.iterdir(), key=lambda e: e.name)
    except OSError:
        entries = []
        for cat in cats.values():
            cat.size = None
    kept_names = _default_kept_entries() if is_default else frozenset()
    for entry in entries:
        if entry.name in kept_names:
            kept.append(entry.name)
            continue
        cat = cats[_categorize(entry.name)]
        cat.paths.append(entry.name + ("/" if entry.is_dir() and not entry.is_symlink() else ""))
        _measure(entry, cat)
    cats["sessions"].items, cats["sessions"].item_label = _count_rows(home / "state.db", "sessions"), "sessions"
    cats["cron"].items, cats["cron"].item_label = _count_cron_jobs(home), "jobs"
    cats["skills"].items, cats["skills"].item_label = _count_skill_dirs(home), "skills"
    return DeleteInventory(home, cats, kept, _memory_provider(home))


def _human_size(size: int | None) -> str:
    if size is None:
        return "size unknown"
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def format_delete_inventory(inv: DeleteInventory) -> list[str]:
    lines = [f"Contents of {inv.home} (paths relative to it):"]
    for cat in inv.categories.values():
        if not cat.paths:
            lines.append(f"  {cat.name:<12} nothing")
            continue
        count = f"{cat.files} file{'s' if cat.files != 1 else ''}"
        if cat.item_label:
            count = f"{'unknown' if cat.items is None else cat.items} {cat.item_label}, " + count
        shown = ", ".join(cat.paths[:4]) + (f", +{len(cat.paths) - 4} more" if len(cat.paths) > 4 else "")
        lines.append(f"  {cat.name:<12} {count}, {_human_size(cat.size)}  [{shown}]")
        if cat.links:
            lines.append(f"  {'':<12} {cat.links} symlink(s): the link is removed, its target is not")
    if inv.kept:
        lines.append(f"  Not part of this profile, kept (install, runtime, other profiles): {', '.join(inv.kept)}")
    remote = "provider-side conversation history"
    if inv.memory_provider and inv.memory_provider not in {"builtin", "holographic"}:
        remote += f", data held by the '{inv.memory_provider}' memory provider"
    lines.append(f"  Not removed by a local delete: {remote}, copies you exported elsewhere.")
    return lines


def print_delete_summary(canon: str, profile_dir: Path, gw_running: bool, wrapper_path: Path | None) -> None:
    """Show what ``delete_profile`` is about to remove (also its ``--dry-run`` output)."""
    from hermes_cli.profiles import _read_config_model, _read_distribution_meta
    model, provider = _read_config_model(profile_dir)
    dist_name, dist_version, dist_source = _read_distribution_meta(profile_dir)
    print(f"\nProfile: {canon}")
    print(f"Path:    {profile_dir}")
    if model:
        print(f"Model:   {model}" + (f" ({provider})" if provider else ""))
    if dist_name:
        print(f"Distribution: {dist_name}@{dist_version or '?'}")
        if dist_source:
            print(f"Installed from: {dist_source}")
    print("\nThis will permanently delete:")
    print("\n".join(format_delete_inventory(build_delete_inventory(profile_dir))))
    if wrapper_path is not None:
        print(f"  • Command alias ({wrapper_path})")
    if gw_running:
        print("  ⚠ Gateway is running — it will be stopped.")


def print_default_delete_preview(home: Path) -> Path:
    """Dry-run view of the default home; the default profile itself is never deleted by a profile delete."""
    print("\n".join(format_delete_inventory(build_delete_inventory(home, is_default=True))))
    print("\nDry run: nothing was deleted. The default profile is removed only by `hermes uninstall --full`.")
    return home
