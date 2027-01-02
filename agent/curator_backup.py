"""Curator snapshot + rollback. Before any mutating curator pass, ``~/.hermes/skills/`` is tar.gz'd under
``~/.hermes/skills/.curator_backups/<utc-iso>/`` with a ``manifest.json``. Rollback first snapshots the CURRENT tree (so it is
itself undoable), then extracts the chosen snapshot into place. Excluded: ``.curator_backups/``, ``.hub/`` (hub-managed), ``.git/``.
Included: skill dirs, ``.usage.json``, ``.archive/``, ``.curator_state`` (so rollback also restores last-run-at and the curator
doesn't re-fire), ``.bundled_manifest``, ``.curator_suppressed``. Each snapshot also copies ``~/.hermes/cron/jobs.json`` as
``cron-jobs.json``: the consolidation pass rewrites cron ``skills``/``skill`` references in place, so rollback restores those two
fields (only) — the rest is live state."""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import re
import shutil
import tarfile
from datetime import datetime, timezone, UTC
from itertools import chain, count
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, List, Optional, Set, Tuple

from hermes_constants import get_hermes_home
from pm.filesystem import is_junction
from agent.skill_utils import is_excluded_skill_path
from agent.curator import _read_config_section
from hermes_cli.sizefmt import format_bytes

logger = logging.getLogger(__name__)

DEFAULT_KEEP = 2

# Never rolled into a snapshot: .hub/ is owned by the skills hub (rolling it back breaks lockfile invariants); .curator_backups
# is the backup dir itself; .git is repository metadata — rolling it back breaks git tracking, and snapshots that include it grow
# with the full history (once backups are committed back, each snapshot contains the prior ones: 38MB of skills inflated to 24GB
# in weeks); .locks holds skill_manage's per-skill lock files — restoring them would swap a lock out from under a waiting
# writer. The tar filter in ``snapshot_skills`` applies the same set to nested paths, so a nested ``.git`` is skipped too.
# See #91449. ``.curator_ledger.jsonl`` is the append-only audit log and ``.archive/`` the recoverable store the curator
# promises never to delete: rolling either back to an older copy LOSES entries/skills, and both grow without bound (a 650MB
# ledger made every snapshot 820MB — and every archive step gunzips the newest snapshot in full, so a pass that pruned 57
# skills held the CLI prompt for 6 minutes).
_EXCLUDE_TOP_LEVEL = {".curator_backups", ".hub", ".locks", ".git", ".archive", ".curator_ledger.jsonl"}


def _excluded_member(ti: tarfile.TarInfo) -> bool:
    """Skip excluded names anywhere in the path, plus regeneratable DIRECTORIES (venv, node_modules,
    caches — a 1.3 GB torch venv inside one skill made every snapshot 349 MB, #107539). Directory
    parts only: a plain file that happens to be called ``venv`` is skill content."""
    from tools.skill_ledger import TRANSIENT_DIRS

    parts = Path(ti.name).parts
    dir_parts = parts if ti.isdir() else parts[:-1]
    return any(p in _EXCLUDE_TOP_LEVEL for p in parts) or any(p in TRANSIENT_DIRS for p in dir_parts)


# Windows reparse-point errors where the junction entry exists (lstat succeeds), but Windows
# refuses to follow it: 448 = ERROR_UNTRUSTED_MOUNT_POINT (RedirectionTrust policy),
# 1921 = ERROR_CANT_RESOLVE_FILENAME (unresolvable/looping mount point).
_UNFOLLOWABLE_JUNCTION_WINERRORS = frozenset({448, 1921})


def _skipped_junction_reason(path: Path) -> Optional[str]:
    """Return why *path* is an unfollowable Windows directory junction to skip, or None.

    Only missing-target errors (``FileNotFoundError`` / ``NotADirectoryError``) and Windows
    reparse-traversal refusals (e.g. ``WinError 448`` untrusted mount point) classify a junction
    as skippable; unrelated I/O errors (such as ``PermissionError`` / ``WinError 5``) return None
    so ``tarfile`` still fails loudly rather than swallowing them.
    """
    if not is_junction(path):
        return None
    try:
        os.stat(path)
        return None
    except (FileNotFoundError, NotADirectoryError):
        return "dangling_junction"
    except OSError as e:
        winerr = getattr(e, "winerror", None)
        if winerr == 448:
            return "untrusted_junction"
        if winerr in _UNFOLLOWABLE_JUNCTION_WINERRORS:
            return "unfollowable_junction"
        return None


def _read_junction_target(path: Path) -> str:
    try:
        return os.readlink(path)
    except OSError:
        return ""

# Snapshot id: UTC ISO with colons replaced by dashes (Windows-safe filename); optional ``-NN`` suffix for same-second snapshots.
_ID_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z(-\d{2})?$")

CRON_JOBS_FILENAME = "cron-jobs.json"
_ARCHIVE_NAME = "skills.tar.gz"
_STAGING_PREFIX = ".rollback-staging-"
_UNRESTORED_PREFIX = ".rollback-unrestored-"  # retained staging; outside _STAGING_PREFIX so _prune_old keeps it


def _skills_dir() -> Path:
    return get_hermes_home() / "skills"


def _backups_dir() -> Path:
    return _skills_dir() / ".curator_backups"


def _jobs_list(parsed: Any) -> Optional[list]:
    """jobs.json is ``{"jobs": [...], "updated_at": ...}``; also accept a bare list for forward compat. None otherwise."""
    parsed = parsed.get("jobs") if isinstance(parsed, dict) else parsed
    return parsed if isinstance(parsed, list) else None


def _backup_cron_jobs_into(dest: Path) -> dict[str, Any]:
    """Copy the live ``~/.hermes/cron/jobs.json`` into ``dest`` as ``cron-jobs.json``. Never raises: a missing/unreadable
    file yields ``backed_up=False`` plus a reason, and the snapshot proceeds."""
    src = get_hermes_home() / "cron" / "jobs.json"
    info: dict[str, Any] = {"backed_up": False, "jobs_count": 0}
    if not src.exists():
        return {**info, "reason": "no cron/jobs.json present"}
    try:
        # utf-8-sig, same dialect as cron/jobs.load_jobs: a Windows-editor BOM would otherwise break json.loads
        # AND be written into the backup.
        raw = src.read_text(encoding="utf-8-sig")
    except OSError as e:
        logger.debug("Failed to read cron/jobs.json for backup: %s", e)
        return {**info, "reason": f"read error: {e}"}
    try:  # jobs_count is a diagnostic only — an unparseable file is still stored raw.
        info["jobs_count"] = len(_jobs_list(json.loads(raw)) or [])
    except (json.JSONDecodeError, TypeError):
        info["parse_warning"] = "jobs.json was not valid JSON at snapshot time"
    try:
        (dest / CRON_JOBS_FILENAME).write_text(raw, encoding="utf-8")
    except OSError as e:
        logger.debug("Failed to write cron backup file: %s", e)
        return {**info, "reason": f"write error: {e}"}
    return {**info, "backed_up": True}


def _utc_id(now: Optional[datetime] = None) -> str:
    """UTC ISO-ish filesystem-safe timestamp: ``2026-05-01T13-05-42Z``."""
    s = (datetime.now(UTC) if now is None else now).replace(microsecond=0).isoformat()
    return s.removesuffix("+00:00").replace(":", "-") + "Z"


def _load_config() -> dict[str, Any]:
    return _read_config_section("curator", "backup", label="curator backup", log=logger)


def is_enabled() -> bool:
    """Default ON — the whole point of the backup is safety by default."""
    return bool(_load_config().get("enabled", True))


def get_keep() -> int:
    try:
        return max(1, int(_load_config().get("keep", DEFAULT_KEEP)))
    except (TypeError, ValueError):
        return DEFAULT_KEEP


# --- Snapshot ---
def _count_skill_files(base: Path) -> int:
    try:
        return sum(1 for p in base.rglob("SKILL.md") if not is_excluded_skill_path(p))
    except OSError:
        return 0


def _write_manifest(
    dest: Path,
    reason: str,
    archive_path: Path,
    skills_counted: int,
    cron_info: dict[str, Any],
    skipped_junctions: Optional[list[dict[str, str]]] = None,
) -> None:
    cron_jobs: dict[str, Any] = {"backed_up": bool(cron_info.get("backed_up", False)), "jobs_count": int(cron_info.get("jobs_count", 0))}
    if not cron_info.get("backed_up"):
        cron_jobs["reason"] = cron_info.get("reason", "not captured")
    if cron_info.get("parse_warning"):
        cron_jobs["parse_warning"] = cron_info["parse_warning"]
    manifest: dict[str, Any] = {"id": dest.name, "reason": reason, "created_at": datetime.now(UTC).isoformat(), "archive": archive_path.name,
                                "archive_bytes": archive_path.stat().st_size, "skill_files": skills_counted, "cron_jobs": cron_jobs}
    if skipped_junctions:
        manifest["skipped_junctions"] = skipped_junctions
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def format_skipped_junctions_warning(snapshot_dir: Path) -> Optional[str]:
    """Return a one-line restore-coverage warning when *snapshot_dir* skipped unfollowable junctions."""
    skipped = _read_manifest(snapshot_dir).get("skipped_junctions")
    if not isinstance(skipped, list) or not skipped:
        return None
    valid = [
        item for item in skipped
        if isinstance(item, dict) and isinstance(item.get("path"), str) and item["path"]
    ]
    if not valid:
        return None
    paths = [item["path"] for item in valid]
    all_dangling = all(item.get("reason", "dangling_junction") == "dangling_junction" for item in valid)
    kind = "dangling" if all_dangling else "unfollowable"
    return f"skipped {len(paths)} {kind} junction(s) (not covered by restore): " + ", ".join(paths)


def _mkdir(path: Path, what: str, *, exist_ok: bool) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=exist_ok)
        return True
    except OSError as e:
        logger.debug("Failed to create %s %s: %s", what, path, e)
        return False


_DIR_FSYNC_UNSUPPORTED = frozenset({errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP})


def _sync_snapshot(dest: Path) -> None:
    """Flush the snapshot's files, then its directory entries up to ``skills/``, before older snapshots are pruned.

    Without it a crash after the prune can leave the only surviving snapshot with a zeroed archive tail. Raises
    ``OSError`` on a real I/O error so the caller drops the snapshot and prunes nothing; a filesystem with no
    directory fsync (EINVAL/ENOTSUP) is not an error, and Windows cannot open directories at all.
    """
    for path in dest.iterdir():
        fd = os.open(path, os.O_RDWR)  # Windows _commit rejects a read-only fd
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    if os.name == "nt":
        return
    for directory in (dest, dest.parent, dest.parent.parent):  # snapshot, .curator_backups/ (may be new), skills/
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        except OSError as e:
            if e.errno not in _DIR_FSYNC_UNSUPPORTED:
                raise
        finally:
            os.close(fd)


def snapshot_skills(reason: str = "manual", *, protect_ids: Optional[set[str]] = None) -> Optional[Path]:
    """Create a tar.gz snapshot of ``~/.hermes/skills/`` and prune old ones. Returns the snapshot dir, or None when
    skipped (disabled, skills dir missing, IO error) — logged at debug so the curator never aborts a pass over a
    backup failure. ``protect_ids`` survive the prune step (rollback protects its target)."""
    if not is_enabled():
        logger.debug("Curator backup disabled by config; skipping snapshot")
        return None
    skills, backups = _skills_dir(), _backups_dir()
    if not skills.exists():
        logger.debug("No ~/.hermes/skills/ directory — nothing to back up")
        return None
    if not _mkdir(backups, "backups dir", exist_ok=True):
        return None

    base_id = _utc_id()  # Two curator runs in the same second must not clobber each other: -NN suffix.
    snap_id = next(i for i in chain([base_id], (f"{base_id}-{n:02d}" for n in count(1))) if not (backups / i).exists())
    dest = backups / snap_id
    if not _mkdir(dest, "snapshot dir", exist_ok=False):
        return None

    archive = dest / _ARCHIVE_NAME
    skipped_junctions: list[dict[str, str]] = []

    def _snapshot_filter(ti: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
        if _excluded_member(ti):
            return None
        if ti.isdir():
            member_path = skills.joinpath(*PurePosixPath(ti.name).parts)
            skip_reason = _skipped_junction_reason(member_path)
            if skip_reason is not None:
                target = _read_junction_target(member_path)
                record: dict[str, str] = {"path": ti.name, "reason": skip_reason}
                if target:
                    record["target"] = target
                skipped_junctions.append(record)
                if skip_reason == "untrusted_junction":
                    detail = f"WinError 448; target: {target}" if target else "WinError 448"
                    kind = "untrusted"
                elif skip_reason == "dangling_junction":
                    detail = f"missing target: {target}" if target else "target missing"
                    kind = "dangling"
                else:
                    detail = f"unresolvable target: {target}" if target else "unresolvable target"
                    kind = "unfollowable"
                logger.warning(
                    "Curator snapshot skipped %s directory junction %r (%s); "
                    "it will not be covered by rollback",
                    kind,
                    ti.name,
                    detail,
                )
                return None
        return ti

    try:
        with tarfile.open(archive, "w:gz", compresslevel=6) as tf:
            for entry in sorted(skills.iterdir()):
                if entry.name not in _EXCLUDE_TOP_LEVEL:
                    # arcname relative to skills/ so extraction drops back in cleanly; the filter excludes nested paths too.
                    tf.add(str(entry), arcname=entry.name, recursive=True, filter=_snapshot_filter)
        # Cron capture is additive and never fails the snapshot; the manifest records whether it happened so rollback can say "no cron data".
        _write_manifest(
            dest,
            reason,
            archive,
            _count_skill_files(skills),
            _backup_cron_jobs_into(dest),
            skipped_junctions=skipped_junctions,
        )
        _sync_snapshot(dest)
    except (OSError, tarfile.TarError) as e:
        logger.debug("Curator snapshot failed: %s", e, exc_info=True)
        shutil.rmtree(dest, ignore_errors=True)  # clean up partial snapshot
        return None

    # A same-second id reuse after a prune (`...Z` next to a surviving `...Z-02`) sorts BELOW its sibling;
    # the snapshot just written must never be its own prune victim.
    _prune_old(keep=get_keep(), protect=(protect_ids or set()) | {snap_id})
    if skipped_junctions:
        all_dangling = all(item.get("reason") == "dangling_junction" for item in skipped_junctions)
        kind = "dangling" if all_dangling else "unfollowable"
        logger.warning(
            "Curator snapshot %s (%s) completed with partial restore coverage: "
            "skipped %d %s junction(s): %s",
            snap_id,
            reason,
            len(skipped_junctions),
            kind,
            ", ".join(item["path"] for item in skipped_junctions),
        )
    logger.info("Curator snapshot created: %s (%s)", snap_id, reason)
    return dest


def prune_old_snapshots() -> list[str]:
    """Apply ``curator.backup.keep`` without taking a new snapshot (the prune-only curator pass)."""
    return _prune_old(keep=get_keep())


def _prune_old(keep: int, protect: Optional[set[str]] = None) -> list[str]:
    """Delete regular snapshots beyond the newest *keep*; returns deleted ids. Ids in *protect* are never deleted —
    rollback() uses this so the mandatory pre-rollback safety snapshot cannot evict the snapshot being restored.
    Stale ``.rollback-staging-*`` dirs (crashed rollback) are cleaned up on every call; ``.rollback-unrestored-*`` is kept on purpose."""
    protect = protect or set()
    backups = _backups_dir()
    if not backups.exists():
        return []
    dirs = [c for c in backups.iterdir() if c.is_dir()]
    # Newest first (lexicographic works because the id is UTC ISO).
    entries = sorted((c for c in dirs if _ID_RE.match(c.name)), key=lambda c: c.name, reverse=True)
    doomed = [(p, "prune") for p in entries[keep:] if p.name not in protect]
    doomed += [(p, "clean stale staging dir") for p in dirs if p.name.startswith(_STAGING_PREFIX)]
    deleted: list[str] = []
    for path, what in doomed:
        try:
            shutil.rmtree(path)
            if what == "prune":
                deleted.append(path.name)
        except OSError as e:
            logger.debug("Failed to %s %s: %s", what, path, e)
    return deleted


# --- List + rollback ---
def _read_manifest(snap_dir: Path) -> dict[str, Any]:
    try:
        return json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}


def _is_restorable(child: Path) -> bool:
    """A real snapshot dir with a tarball (excludes ``.rollback-staging-*`` and retained ``.rollback-unrestored-*``)."""
    return bool(child.is_dir() and _ID_RE.match(child.name) and (child / _ARCHIVE_NAME).exists())


def _restorable_snapshots() -> list[Path]:
    """Restorable snapshot dirs, newest first."""
    backups = _backups_dir()
    return [c for c in sorted(backups.iterdir(), reverse=True) if _is_restorable(c)] if backups.exists() else []


def list_backups() -> list[dict[str, Any]]:
    """All restorable snapshots (manifest dicts), newest first."""
    out: list[dict[str, Any]] = []
    for child in _restorable_snapshots():
        mf = {"id": child.name, "path": str(child), **_read_manifest(child)}
        try:
            mf.setdefault("archive_bytes", (child / _ARCHIVE_NAME).stat().st_size)
        except OSError:
            mf.setdefault("archive_bytes", 0)
        out.append(mf)
    return out


def _resolve_backup(backup_id: Optional[str]) -> Optional[Path]:
    """Path of the requested backup (newest if *backup_id* is None); None if no match."""
    if backup_id:
        target = _backups_dir() / backup_id
        return target if _ID_RE.match(backup_id) and _is_restorable(target) else None
    return next(iter(_restorable_snapshots()), None)


def _restore_cron_skill_links(snapshot_dir: Path) -> dict[str, Any]:
    """Reconcile backed-up cron skill links into the live ``cron/jobs.json``. Only ``skills``/``skill`` are restored,
    and only on jobs that still exist live (by ``id``) — everything else is live state. Backup-only jobs are skipped
    and reported; live-only jobs untouched. Never raises; writes through ``cron.jobs`` under the scheduler's lock so
    we don't race tick()."""
    report: dict[str, Any] = {"attempted": False, "restored": [], "skipped_missing": [], "unchanged": 0, "error": None}
    backup_file = snapshot_dir / CRON_JOBS_FILENAME
    if not backup_file.exists():
        return {**report, "error": f"snapshot has no {CRON_JOBS_FILENAME}"}
    try:
        backup_jobs = _jobs_list(json.loads(backup_file.read_text(encoding="utf-8-sig")))
    except (OSError, json.JSONDecodeError) as e:
        return {**report, "error": f"failed to load backed-up jobs: {e}"}
    if backup_jobs is None:
        return {**report, "error": "backed-up cron-jobs.json has no jobs list"}

    # Backed-up skill state keyed by job id (legacy single + modern list field).
    backup_by_id: dict[str, dict[str, Any]] = {
        job["id"]: {"skills": job.get("skills"), "skill": job.get("skill"), "name": job.get("name") or job["id"]}
        for job in backup_jobs if isinstance(job, dict) and isinstance(job.get("id"), str) and job.get("id")
    }
    if not backup_by_id:
        return {**report, "attempted": True}  # we tried but there was nothing to do
    try:
        from cron.jobs import load_jobs, save_jobs, _jobs_lock
    except ImportError as e:
        return {**report, "error": f"cron module unavailable: {e}"}

    report["attempted"] = True
    try:
        with _jobs_lock():
            live_jobs = load_jobs()
            changed, live_ids = False, set()
            for live in live_jobs:
                jid = live.get("id") if isinstance(live, dict) else None
                if not isinstance(jid, str) or not jid:
                    continue
                live_ids.add(jid)
                backup = backup_by_id.get(jid)
                if backup is None:  # live job didn't exist at snapshot time
                    continue
                cur = {"skills": live.get("skills"), "skill": live.get("skill")}
                bkp = {"skills": backup.get("skills"), "skill": backup.get("skill")}
                if cur == bkp:
                    report["unchanged"] += 1
                    continue
                for key, value in bkp.items():  # Restore, preserving absence (don't add a key the backup lacked).
                    if value is None:
                        live.pop(key, None)
                    else:
                        live[key] = value
                report["restored"].append({"job_id": jid, "job_name": backup.get("name") or jid, "from": cur, "to": bkp})
                changed = True

            # Jobs in backup but not live = user deleted them after the snapshot.
            report["skipped_missing"] = [{"job_id": jid, "job_name": b.get("name") or jid}
                                         for jid, b in backup_by_id.items() if jid not in live_ids]
            if changed:
                save_jobs(live_jobs)
    except Exception as e:
        logger.debug("Cron skill-link restore failed: %s", e, exc_info=True)
        report["error"] = f"restore failed mid-flight: {e}"
    return report


def _remove_entry(entry: Path) -> None:
    if entry.is_dir() and not entry.is_symlink():
        shutil.rmtree(entry)
    elif entry.exists() or entry.is_symlink():
        entry.unlink()


def _restore_excluded_subtrees(staged: Path, skills: Path) -> list[str]:
    """Move excluded entries (nested ``.git``/``.hub``/...) from *staged* back under *skills* after a successful extract.
    Snapshots never contain these, so the staged copy of the live tree is the only source. ``.git`` may be a dir or a file
    (submodule / worktree ``gitdir:`` pointer) — both are moved. Best-effort and conditional: an entry is carried only when
    its parent skill dir was restored and nothing sits at the target. If the target snapshot predates the skill, the entry
    is dropped with the staging dir rather than left orphaned; the safety snapshot excludes these paths too, so not undoable.
    Returns entries whose move failed, so their only surviving copies stay staged for recovery."""
    from tools.skill_ledger import TRANSIENT_DIRS

    failed: list[str] = []
    for dirpath, dirnames, filenames in os.walk(staged):
        carried = [Path(dirpath) / n for n in filenames if n in _EXCLUDE_TOP_LEVEL]
        carried += [Path(dirpath) / n for n in dirnames if n in _EXCLUDE_TOP_LEVEL or n in TRANSIENT_DIRS]
        for src in carried:
            dest = skills / src.relative_to(staged)
            if dest.parent.is_dir() and not dest.exists():
                try:
                    shutil.move(str(src), str(dest))
                except OSError as e:
                    failed.append(str(src.relative_to(staged)))
                    logger.debug("Could not restore excluded entry %s: %s", src, e)
        dirnames[:] = [d for d in dirnames if d not in _EXCLUDE_TOP_LEVEL and d not in TRANSIENT_DIRS]
    return failed


def _safe_relative_parts(raw_path: Any) -> Optional[tuple[str, ...]]:
    """Validate a manifest-recorded relative POSIX path and return its parts, or None if unsafe."""
    if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path or "\\" in raw_path:
        return None
    if raw_path.startswith("/") or PureWindowsPath(raw_path).anchor:
        return None
    parts = PurePosixPath(raw_path).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return None
    if parts[0] in _EXCLUDE_TOP_LEVEL:
        return None
    return parts


def _is_real_dir_chain(root: Path, rel_parts: tuple[str, ...]) -> bool:
    """Return True iff every directory along *root / rel_parts* exists as a real directory
    without traversing any symlink or Windows junction."""
    cur = root
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink() or is_junction(cur) or not cur.is_dir():
            return False
    return True


def _restore_skipped_junctions(staged: Path, skills: Path, *snapshots: Path) -> list[str]:
    """Carry skipped Windows junctions recorded in *snapshots* back from *staged* into *skills*.

    Because snapshots omit dangling/unfollowable junctions, deleting *staged* after extraction
    would otherwise destroy the live junction entry (even if its target later returns). Uses
    ``os.rename`` so only the reparse point is moved without ever falling back to ``copytree``.
    Returns relative POSIX paths whose move failed so *staged* is retained for recovery.
    """
    seen: set[tuple[str, ...]] = set()
    ordered: list[tuple[str, ...]] = []
    for snap in snapshots:
        skipped = _read_manifest(snap).get("skipped_junctions")
        if not isinstance(skipped, list):
            continue
        for item in skipped:
            if not isinstance(item, dict):
                continue
            parts = _safe_relative_parts(item.get("path"))
            if parts is None:
                logger.warning(
                    "Ignoring unsafe skipped_junctions path %r in snapshot %s",
                    item.get("path"),
                    snap.name,
                )
                continue
            if parts not in seen:
                seen.add(parts)
                ordered.append(parts)

    failed: list[str] = []
    for parts in ordered:
        parent_parts = parts[:-1]
        if not _is_real_dir_chain(staged, parent_parts):
            continue
        src = staged.joinpath(*parts)
        if not is_junction(src):
            continue
        if not _is_real_dir_chain(skills, parent_parts):
            continue
        dest = skills.joinpath(*parts)
        if os.path.lexists(dest):
            continue
        try:
            os.rename(src, dest)
        except OSError as e:
            rel_posix = "/".join(parts)
            failed.append(rel_posix)
            logger.debug("Could not restore skipped junction %s: %s", src, e)
    return failed


def _retain_staging(staged: Path, unrestored: list[str], reason: str) -> tuple[bool, str, None]:
    """Keep a staging dir that still holds the only copy of *unrestored* entries and build rollback()'s failure result.
    The dir is renamed out of the prunable prefix (unique suffix on a same-second collision). If the rename fails, the
    original path is reported so recovery never raises out of rollback()."""
    base = _UNRESTORED_PREFIX + staged.name[len(_STAGING_PREFIX):]
    kept, n = staged.with_name(base), 1
    while kept.exists():
        kept, n = staged.with_name(f"{base}-{n}"), n + 1
    note = ""
    try:
        staged.rename(kept)
    except OSError as e:
        logger.warning("Could not retain rollback staging dir %s: %s", staged, e)
        kept, note = staged, f" (rename failed: {e}; move it before the next curator run or it will be pruned)"
    return (False, f"{reason} - could not restore {', '.join(sorted(unrestored))}; staged copies kept at {kept}{note}", None)


def _unstage(moved: list[tuple[Path, Path]]) -> list[str]:
    """Move staged entries back to their original paths; returns names that could not be restored. ``shutil.move``
    moves *into* an existing destination dir, so partial-extract debris would bury the real skill
    (``skills/foo/foo/``) — clear each original path first. The staged copy is authoritative."""
    failed: list[str] = []
    for orig, dest in moved:
        try:
            _remove_entry(orig)
            shutil.move(str(dest), str(orig))
        except OSError:
            failed.append(orig.name)
    return failed


def _cron_summary(cron_report: dict[str, Any]) -> Optional[str]:
    if not cron_report.get("attempted"):
        return None
    if cron_report.get("error"):
        return f"cron links: error — {cron_report['error']}"
    # (attempted with nothing matched — empty snapshot or no overlapping ids — says nothing)
    parts = [f"{n} {label}" for n, label in (
        (len(cron_report.get("restored") or []), "job(s) had skill links restored"),
        (len(cron_report.get("skipped_missing") or []), "backed-up job(s) no longer exist (skipped)"),
        (cron_report.get("unchanged", 0), "already matched"),
    ) if n]
    return "cron links: " + ", ".join(parts) if parts else None


def rollback(backup_id: Optional[str] = None) -> tuple[bool, str, Optional[Path]]:
    """Restore ``~/.hermes/skills/`` from a snapshot (explicit id or newest): safety-snapshot the CURRENT tree; stage
    current top-level entries; extract; on failure move staged entries back. Returns ``(ok, message, snapshot_path)``."""
    target = _resolve_backup(backup_id)
    if target is None:
        return (False, "no matching backup found" + (f" for id '{backup_id}'" if backup_id else "")
                + " (use `hermes curator rollback --list` to see available snapshots)", None)
    archive = target / _ARCHIVE_NAME
    if not archive.exists():
        return (False, f"snapshot {target.name} has no skills.tar.gz — corrupted?", None)

    skills, backups = _skills_dir(), _backups_dir()
    backups.mkdir(parents=True, exist_ok=True)  # parents=True also creates skills/

    # Safety snapshot FIRST; bail if it fails, else a failed extract could leave the user with no skills. Protect the target from its prune.
    try:
        safety_snapshot = snapshot_skills(reason=f"pre-rollback to {target.name}", protect_ids={target.name})
    except Exception as e:
        return (False, f"pre-rollback safety snapshot failed: {e}", None)
    if safety_snapshot is None:
        return (False, "pre-rollback safety snapshot failed; backups may be disabled "
                "or unavailable, and current skills were not changed", None)

    # Stage current entries so the extract lands in an empty tree; the safety snapshot above (not staging) is the user-facing undo handle.
    staged = backups / f"{_STAGING_PREFIX}{_utc_id()}"
    try:
        staged.mkdir(parents=True, exist_ok=False)
    except OSError as e:
        return (False, f"failed to create staging dir: {e}", None)

    moved: list[tuple[Path, Path]] = []
    try:
        for entry in list(skills.iterdir()):
            if entry.name not in _EXCLUDE_TOP_LEVEL:
                shutil.move(str(entry), str(staged / entry.name))
                moved.append((entry, staged / entry.name))
    except OSError as e:
        unrestored = _unstage(moved)
        if unrestored:
            return _retain_staging(staged, unrestored, f"failed to stage current skills: {e}")
        shutil.rmtree(staged, ignore_errors=True)
        return (False, f"failed to stage current skills: {e}", None)

    try:
        with tarfile.open(archive, "r:gz") as tf:
            # Reject absolute paths (POSIX or Windows: drive, UNC, root) and ".." defensively; interpreters with tar
            # filters also get filter='data'.
            for member in tf.getmembers():
                if member.name.startswith("/") or PureWindowsPath(member.name).anchor or ".." in Path(member.name).parts:
                    raise tarfile.TarError(f"refusing to extract unsafe path: {member.name!r}")
            try:
                tf.extractall(str(skills), filter="data")  # type: ignore[call-arg]
            except TypeError:
                # Python 3.11.0-3.11.3 has no filter kwarg; unfiltered extraction would follow a link member out of skills/, so
                # only regular files and directories are allowed here (stricter than 'data', which permits in-tree links).
                for member in tf.getmembers():
                    if not (member.isfile() or member.isdir()):
                        raise tarfile.TarError(f"refusing to extract non-file member: {member.name!r}")
                tf.extractall(str(skills))  # noqa: S202 -- members validated above: regular files and dirs only, no absolute (POSIX or Windows) or .. paths
    except (OSError, tarfile.TarError) as e:
        # A partial extract can leave entries the original tree never had; drop those first or the "restored" tree is skills + a slice of snapshot.
        keep = _EXCLUDE_TOP_LEVEL | {orig.name for orig, _ in moved}
        for entry in [e for e in skills.iterdir() if e.name not in keep]:
            with contextlib.suppress(OSError):
                _remove_entry(entry)
        unrestored = _unstage(moved)
        if unrestored:  # Don't claim a clean restore; keep the staging dir for hand recovery.
            return _retain_staging(staged, unrestored, f"snapshot extract failed: {e}")
        shutil.rmtree(staged, ignore_errors=True)
        return (False, f"snapshot extract failed (state restored): {e}", None)

    # Snapshots never contain excluded subtrees (nested ``.git``, ``.hub``, ...) or skipped junctions, so carry them
    # over from the staged live tree (top-level ``.git`` is never staged). Then staging is done; the undo handle is
    # the safety snapshot.
    unrestored_excluded = _restore_excluded_subtrees(staged, skills)
    unrestored_junctions = _restore_skipped_junctions(staged, skills, target, safety_snapshot)
    unrestored = unrestored_excluded + unrestored_junctions
    if unrestored:
        what = (
            "skipped junctions"
            if unrestored_junctions and not unrestored_excluded
            else "excluded entries"
        )
        return _retain_staging(staged, unrestored, f"snapshot extracted but {what} were not carried over")
    shutil.rmtree(staged, ignore_errors=True)

    # Cron reconciliation failures don't fail the rollback — the skills tree (the main guarantee) is already restored.
    cron_report = _restore_cron_skill_links(target)
    logger.info("Curator rollback: restored from %s (cron_report=%s)", target.name, cron_report)
    return (True, "; ".join(filter(None, [f"restored from snapshot {target.name}", _cron_summary(cron_report)])), target)


# --- Human-readable summary for CLI ---
def summarize_backups() -> str:
    rows = list_backups()
    if not rows:
        return "No curator snapshots yet."
    header = f"{'id':<24}  {'reason':<40}  {'skills':>6}  {'size':>8}"
    return "\n".join([header, "─" * len(header)] + [
        f"{r.get('id','?'):<24}  {(r.get('reason','?') or '?')[:40]:<40}  "
        f"{r.get('skill_files', 0):>6}  {format_bytes(int(r.get('archive_bytes', 0))):>8}" for r in rows])
