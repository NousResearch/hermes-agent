"""Point-in-time copies of ``config.yaml``: one directory, one naming scheme, bounded count.

Every writer that wants a "before" copy of the user's config (setup wizard, corrupt-file
snapshot, model migrations) goes through :func:`backup_config`. Copies live in
``<HERMES_HOME>/backups/config/`` — ``backups/`` is already excluded from full backups, so they
never nest — as ``config.yaml.<reason>.<YYYYMMDD-HHMMSS>``. A copy identical to the newest one
for the same reason is skipped, and only the newest ``keep`` per reason survive, so repeated
``hermes setup`` runs or a gateway restarting against broken YAML cannot litter the home dir.
"""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_KEEP = 5
_LARGE_BACKUP_MIN_BYTES = 1024
_SHRINK_ANCHOR_KEYS = frozenset({"model", "plugins", "delegation"})

# Names earlier code wrote next to config.yaml (setup wizard, corrupt snapshot, xai migration).
# Moved into the backups dir on first use so they stop accumulating in the home root; hand-named
# copies (``config.yaml.bak-my-note``) are the user's and are never touched.
_LEGACY_SIBLING_GLOBS = ("config.yaml.bak.[0-9]*", "config.yaml.corrupt.*.bak", "config.yaml.bak-pre-migrate-*")


def backups_dir(config_path: Path) -> Path:
    from hermes_cli.home_layout import HomeLayout

    return HomeLayout.for_home(config_path.parent).config_backups_dir


def list_config_backups(config_path: Path, reason: Optional[str] = None) -> list[Path]:
    """Existing backups, newest first; filtered to one *reason* when given."""
    root = backups_dir(config_path)
    if not root.is_dir():
        return []
    prefix = f"{config_path.name}.{reason}." if reason else f"{config_path.name}."
    return sorted((p for p in root.iterdir() if p.is_file() and p.name.startswith(prefix)),
                  key=lambda p: p.name, reverse=True)


def backup_config(config_path: Path, reason: str, *, keep: int = DEFAULT_KEEP) -> Optional[Path]:
    """Copy *config_path* to the backups dir; return the new path, or None when skipped/failed.

    Skips when the file is missing/empty, or when the newest backup for *reason* already holds
    identical bytes. Never raises: a failed backup must not block the write it precedes.
    Skipped entirely for a config backend without file tooling (no local copies, D2).
    """
    from hermes_cli.config_backend import supports_file_tooling
    if not supports_file_tooling():
        return None
    try:
        if not config_path.is_file() or config_path.stat().st_size == 0:  # config-reader: ok — file tooling, gated above
            return None
        root = backups_dir(config_path)
        root.mkdir(parents=True, exist_ok=True)
        _sweep_legacy_siblings(config_path, root)
        # Copies written before backups were secured kept their source's (often 0644) mode, and a
        # reason that never fires again never rotates them out. Drop only the world bits, as for
        # config.yaml writes: a shared-group home may keep its backups group-readable on purpose.
        from hermes_cli.config_backend import drop_other_access
        # Every file here, not only this one's: routine backups never name .env.
        for old in root.iterdir():
            if not old.is_symlink() and old.is_file():
                drop_other_access(old, in_containers=True)
        existing = list_config_backups(config_path, reason)
        # Not filecmp.cmp: its process-wide cache keys on (size, mtime), so an equal-size edit
        # within one mtime tick of an earlier comparison is reported identical and never backed up.
        # Sizes first: two files of different size differ, and a planted large copy must not be
        # read whole just to be ruled out. A stat failure lands in the OSError handler below.
        if (existing and config_path.stat().st_size == existing[0].stat().st_size  # config-reader: ok — file tooling, gated above
                and config_path.read_bytes() == existing[0].read_bytes()):  # config-reader: ok — file tooling, gated above
            return None
        dest = root / f"{config_path.name}.{reason}.{time.strftime('%Y%m%d-%H%M%S')}"
        if dest.is_symlink() or dest.exists():  # never write through a planted link
            return None
        shutil.copy2(config_path, dest)  # config-reader: ok — file tooling, gated above
        # copy2 carries the source mode over, so a config.yaml left 0644 by an editor would yield a
        # world-readable copy of the user's credentials. Apply the same owner-only policy as config.yaml.
        secure_backup_file(dest)
        _prune_backups([dest, *existing], reason, keep)
        return dest
    except OSError as exc:
        logger.warning("Could not back up %s (%s): %s", config_path, reason, exc)
        return None


def secure_backup_file(path: Path) -> None:
    """Owner-only, as ``config._secure_file``. That one leaves containers alone because the live file
    may be shared with another service user; a backup only loses its world bits there (#157943)."""
    from hermes_cli.config import _secure_file
    from hermes_cli.config_backend import drop_other_access
    _secure_file(path)
    drop_other_access(path, in_containers=True)


def restore_backup_file(backup: Path, original: Path) -> None:
    """Put *backup*'s bytes back. In a container a live file keeps its own mode: the backup's may be
    narrower than the one the other service user reads it through."""
    from hermes_constants import _container_or_chmod_skipped
    keep_mode = original.exists() and _container_or_chmod_skipped()
    (shutil.copyfile if keep_mode else shutil.copy2)(backup, original)


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _prune_backups(backups: list[Path], reason: str, keep: int) -> None:
    """Keep the newest *keep* backups; for ``good``, spare one older large copy if a shrink
    clobber would otherwise rotate the last full-size config out of the ring buffer."""
    stale = backups[keep:]
    if not stale:
        return
    spared: Optional[Path] = None
    if reason == "good" and backups[:keep]:
        max_kept = max(_file_size(p) for p in backups[:keep])
        threshold = max(_LARGE_BACKUP_MIN_BYTES, max_kept * 2)
        qualifying = [p for p in stale if _file_size(p) >= threshold]
        spared = max(qualifying, key=lambda p: (_file_size(p), p.name)) if qualifying else None
    for path in stale:
        if path != spared:
            path.unlink(missing_ok=True)


def backup_before_shrink(
    config_path: Path, existing: dict, proposed: dict,
) -> Optional[Path]:
    """Snapshot *config_path* (reason ``pre-shrink``) before a write that drops most top-level
    sections or wipes anchor sections (``model``/``plugins``/``delegation``) from a populated file."""
    if not existing or _file_size(config_path) < _LARGE_BACKUP_MIN_BYTES:
        return None
    dropped = set(existing) - set(proposed)
    if not dropped:
        return None
    drops_anchor = bool(dropped & _SHRINK_ANCHOR_KEYS)
    drops_half = len(dropped) * 2 >= len(existing)
    if not (drops_anchor or drops_half):
        return None
    return backup_config(config_path, "pre-shrink")


def load_newest_good_backup(config_path: Path) -> Optional[dict]:
    """Parse the newest ``good`` backup (the file as it was at the last successful load).

    Returns the raw mapping, or None when there is no usable copy. Older ``good`` copies are not
    tried: a backup that fails to parse means the on-disk copy was damaged after the fact, and
    guessing further back would serve a config the user never saw as current.
    """
    from hermes_cli.config_backend import supports_file_tooling
    if not supports_file_tooling():
        return None
    newest = list_config_backups(config_path, "good")[:1]
    if not newest:
        return None
    try:
        from utils import fast_safe_load
        with newest[0].open(encoding="utf-8") as f:
            data = fast_safe_load(f)
    except Exception as exc:
        logger.warning("Last-known-good backup %s is unreadable: %s", newest[0], exc)
        return None
    return data if isinstance(data, dict) else None


def _sweep_legacy_siblings(config_path: Path, root: Path) -> None:
    from hermes_cli.config import _secure_file
    for pattern in _LEGACY_SIBLING_GLOBS:
        for old in config_path.parent.glob(pattern):
            if not old.is_file() or old.is_symlink():
                continue
            try:
                old.replace(root / old.name)
                _secure_file(root / old.name)  # pre-backups-dir copies were often written 0644
            except OSError as exc:
                logger.debug("Could not move legacy backup %s: %s", old, exc)
