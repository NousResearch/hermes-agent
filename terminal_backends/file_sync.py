"""Shared file sync manager for remote execution backends.

Tracks local file changes via mtime+size, detects deletions, and syncs to
remote environments transactionally.  Used by SSH, Modal, and Daytona.
Docker uses bind mounts (live host FS view) and doesn't need this.
"""

import hashlib
import logging
import os
import posixpath
import shlex
import shutil
import signal
import stat
import tarfile
import tempfile
import threading
import time

try:
    import fcntl
except ImportError:
    fcntl = None  # Windows — file locking skipped
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import psutil

from agent.skill_utils import EXCLUDED_SKILL_DIRS
from hermes_constants import get_hermes_home
from terminal_backends.environment import _file_mtime_key
from terminal_backends.teardown_scope import profile_home_scope, teardown_in_progress
from utils import mtime_is_racy

logger = logging.getLogger(__name__)

# Tests patch these module-level aliases instead of ``time.sleep`` /
# ``time.monotonic``: patching attributes on the shared ``time`` module object
# leaks into unrelated threads when tests share a process and inflates retry
# call counts.
_sleep = time.sleep
_monotonic = time.monotonic

_SYNC_INTERVAL_SECONDS = 5.0
_FORCE_SYNC_ENV = "HERMES_FORCE_FILE_SYNC"
# Matched case-insensitively: on a case-insensitive host filesystem ``.GIT/config`` lands in ``.git/``.
_EXCLUDED_SKILL_NAMES = frozenset(name.casefold() for name in EXCLUDED_SKILL_DIRS)
# Synced-state key no stat result equals (see _plan_sync): forces a content check next sync.
_RACY_SYNC_KEY = (-1, -1, -1, -1)

# Transport callbacks provided by each backend
UploadFn = Callable[[str, str], None]  # (host_path, remote_path) -> raises on failure
BulkUploadFn = Callable[[list[tuple[str, str]]], None]  # [(host_path, remote_path), ...] -> raises on failure
BulkDownloadFn = Callable[[Path], None]  # (dest_tar_path) -> writes tar archive, raises on failure
DeleteFn = Callable[[list[str]], None]  # (remote_paths) -> raises on failure


@dataclass(frozen=True)
class SyncEntry:
    """One file to sync: *host_path* uploads to *remote_path*. *skill_path* is the file's POSIX path
    inside its skill root for a skills-upload entry and None for credential and cache files: recorded
    at enumeration so sync-back never re-derives provenance from path shapes or from skill roots
    re-read after the snapshot. Transports still receive plain ``(host_path, remote_path)`` pairs."""

    host_path: str
    remote_path: str
    skill_path: str | None = None


GetFilesFn = Callable[[], list[SyncEntry]]

_SYNC_BACK_MAX_RETRIES = 3
_SYNC_BACK_BACKOFF = (2, 4, 8)  # seconds between retries
_SYNC_BACK_MAX_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB — refuse to extract larger tars
_SYNC_BACK_MAX_BYTES_KEY = "sync_back_max_bytes"  # config.yaml terminal.<key>
_SYNC_BACK_TEMP_PREFIX = "hermes-sync-back-"
# A sync-back temp entry (the downloaded tar or the extraction staging dir) is only leaked by
# a hard kill (SIGKILL/OOM/power loss — the ``finally`` never runs). Entry names embed the
# owning PID, so a dead owner's entry is reclaimed at once; the age cutoff covers the rest
# (live or recycled PIDs, pre-ownership names, Windows where a PID cannot be probed). The
# download is bounded by a 120 s subprocess timeout, so a live transfer is minutes old at
# most; the old 6 h window let a crash loop pile up tens of GB before anything was reclaimed.
_SYNC_BACK_STALE_SECONDS = 30 * 60


def _sync_back_max_bytes() -> int:
    """Extraction cap; config.yaml ``terminal.sync_back_max_bytes`` overrides it for trees that
    legitimately exceed 2 GiB (a skipped extraction silently discards the whole download)."""
    from hermes_cli.config import load_config

    raw = ((load_config() or {}).get("terminal") or {}).get(_SYNC_BACK_MAX_BYTES_KEY)
    if raw is not None:
        try:
            return int(raw)
        except (TypeError, ValueError):
            logger.warning("sync_back: ignoring non-integer terminal.%s=%r", _SYNC_BACK_MAX_BYTES_KEY, raw)
    return _SYNC_BACK_MAX_BYTES


def _sync_back_temp_prefix() -> str:
    """Temp prefix embedding the owning PID so the stale sweep can tell a hard-killed
    process's leftovers from another live gateway's in-flight transfer without guessing
    from mtime (a staging dir's mtime does not move while content streams into it)."""
    return f"{_SYNC_BACK_TEMP_PREFIX}{os.getpid()}-"


def _temp_entry_owner_alive(name: str) -> bool:
    """Whether the process that created a sync-back temp entry may still be running.
    Names without a PID count as alive: the age cutoff applies."""
    pid_part = name[len(_SYNC_BACK_TEMP_PREFIX):].split("-", 1)[0]
    if not pid_part.isdigit():
        return True
    return psutil.pid_exists(int(pid_part))


def _cleanup_stale_sync_back_temp(temp_dir: Path | None = None) -> int:
    """Remove sync-back tars and staging dirs left behind by a hard-killed process.

    Only entries carrying this module's prefix are touched: at once when their owner PID
    is dead, otherwise only past ``_SYNC_BACK_STALE_SECONDS``. Returns the number of
    entries removed; a permission error or a race with another sync-back must not prevent
    the current one.
    """
    directory = temp_dir or Path(tempfile.gettempdir())
    cutoff = time.time() - _SYNC_BACK_STALE_SECONDS
    removed = 0
    try:
        candidates = list(directory.glob(f"{_SYNC_BACK_TEMP_PREFIX}*"))
    except OSError:
        logger.debug("sync_back: could not scan temporary directory %s", directory)
        return 0
    for candidate in candidates:
        try:
            if candidate.is_symlink():
                continue
            if _temp_entry_owner_alive(candidate.name) and candidate.lstat().st_mtime >= cutoff:
                continue
            if candidate.is_dir():
                shutil.rmtree(candidate)
            else:
                candidate.unlink()
            removed += 1
            logger.debug("sync_back: removed stale temporary entry %s", candidate)
        except OSError:
            logger.debug("sync_back: could not remove stale temporary entry %s", candidate)
    return removed


def _extractable_members(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    """The regular-file and directory members of a sync-back tar, plus hard links to a regular-file
    member accepted earlier (how ``tar`` stores a second name of a hard-linked file). Symlinks, other
    hard links, devices and FIFOs are never extracted: a link in staging would make the hash and copy
    read the file it points at, so the ``data`` filter's link checks are not the only thing keeping
    host files out of the copy. With no symlink extracted, a kept hard link can only name a staged file."""
    members: list[tarfile.TarInfo] = []
    regular_names: set[str] = set()
    for member in tar.getmembers():
        if member.isfile():
            regular_names.add(member.name)
        elif not (member.isdir() or (member.islnk() and member.linkname in regular_names)):
            continue
        members.append(member)
    skipped = len(tar.getmembers()) - len(members)
    if skipped:
        logger.warning("sync_back: not extracting %d link or special tar member(s)", skipped)
    return members


def iter_sync_files(container_base: str = "/root/.hermes") -> list[SyncEntry]:
    """Enumerate every file to sync to a remote. Credential paths are
    remapped from the hardcoded /root/.hermes to *container_base* (remote home may differ)."""
    # Late import: credential_files pulls in agent modules (circular at module level).
    from terminal_backends.credential_files import get_credential_file_mounts, iter_cache_files, iter_skills_files

    files = [
        SyncEntry(entry["host_path"], entry["container_path"].replace("/root/.hermes", container_base, 1))
        for entry in get_credential_file_mounts()]
    files += [
        SyncEntry(entry["host_path"], entry["container_path"], entry["skill_path"])
        for entry in iter_skills_files(container_base=container_base)]
    files += [
        SyncEntry(entry["host_path"], entry["container_path"])
        for entry in iter_cache_files(container_base=container_base)]
    return files


def _is_pruned_skill_path(skill_path: str | None) -> bool:
    """True when a skill file's *skill_path* passes through or is named like an ``EXCLUDED_SKILL_DIRS``
    entry. The upload prunes those trees, so the remote copy was never the host's: writing it back
    would plant host state such as a skill's ``.git/config``. The last component counts (a regular
    ``.git`` file is a gitdir pointer) and names compare by Unicode casefold, so ``.GIT`` on a
    case-insensitive host is caught. Cache and attachment mappings (no *skill_path*) keep every name."""
    return skill_path is not None and any(part.casefold() in _EXCLUDED_SKILL_NAMES for part in skill_path.split("/"))


def _resolve_host_path_str(host_path: str) -> str:
    """Canonical string form of a host path (``resolve()`` falling back to ``expanduser()``)."""
    try:
        return str(Path(host_path).expanduser().resolve())
    except OSError:
        return str(Path(host_path).expanduser())


def _credential_host_paths() -> set[str]:
    """Return credential files that are upload-only for remote sandboxes."""
    try:
        from terminal_backends.credential_files import get_credential_file_mounts
        mounts = get_credential_file_mounts()
    except Exception:
        return set()
    return {
        _resolve_host_path_str(entry["host_path"])
        for entry in mounts if isinstance(entry, dict) and entry.get("host_path")}


def quoted_rm_command(remote_paths: list[str]) -> str:
    """Build a shell ``rm -f`` command for a batch of remote paths."""
    return "rm -f " + " ".join(shlex.quote(p) for p in remote_paths)


def quoted_mkdir_command(dirs: list[str]) -> str:
    """Build a shell ``mkdir -p`` command for a batch of directories."""
    return "mkdir -p " + " ".join(shlex.quote(d) for d in dirs)


def unique_parent_dirs(files: list[tuple[str, str]]) -> list[str]:
    """Extract sorted unique parent directories from (host, remote) pairs."""
    return sorted({posixpath.dirname(remote) for _, remote in files})


# Host-authored tool-result archive directories: uploaded for sandbox read-only access
# (see ``tools/results.py`` and ``credential_files._CACHE_DIRS``), never authored remotely.
# Excluding them avoids downloading gigabytes of archived outputs and prevents aged-out or
# retired remote copies from resurrecting host files on sync-back.
_SYNC_BACK_EXCLUDED_SUBDIRS = ("cache/pruned", "cache/spillover")


def sync_back_tar_excludes(rel_base: str) -> str:
    """Shell-quoted ``tar --exclude=...`` flags shared by remote sync-back downloads."""
    base = rel_base.rstrip("/")
    patterns = ("*.sock", *(f"{base}/{sub}" if base else sub for sub in _SYNC_BACK_EXCLUDED_SUBDIRS))
    return " ".join(f"--exclude={shlex.quote(p)}" for p in patterns)


@dataclass(frozen=True)
class _SyncBackIndex:
    """Precomputed lookup tables for one sync-back pass (avoids O(N*M) scans and resolve() calls)."""

    by_remote_path: dict[str, SyncEntry]
    writable_by_remote_dir: dict[str, tuple[int, SyncEntry]]
    mapped_dirs: frozenset[Path]
    resolved_mapped_dirs: dict[Path, Path]
    upload_only_dirs: frozenset[Path]
    resolved_parents: dict[str, Path]
    parent_upload_only: dict[str, bool]


def _is_under_any(path: Path, dirs: frozenset[Path]) -> bool:
    return any(path.is_relative_to(d) for d in dirs)


def _resolve_with_parent_cache(host_path: str, resolved_parents: dict[str, Path]) -> Path:
    """Resolve *host_path* using a per-pass cache of resolved parent directories."""
    if os.name == "nt":
        return Path(_resolve_host_path_str(host_path))
    expanded = os.path.expanduser(host_path)
    parent_str, name = os.path.split(expanded)
    if name in ("", ".", ".."):
        return Path(_resolve_host_path_str(host_path))
    parent_key = parent_str or "."
    resolved_parent = resolved_parents.get(parent_key)
    if resolved_parent is None:
        resolved_parent = Path(_resolve_host_path_str(parent_key))
        resolved_parents[parent_key] = resolved_parent
    try:
        if os.path.islink(expanded):
            return Path(_resolve_host_path_str(host_path))
    except OSError:
        return Path(_resolve_host_path_str(host_path))
    return resolved_parent / name


def _parent_is_upload_only(
    host_path: str, upload_only_dirs: frozenset[Path],
    resolved_parents: dict[str, Path], parent_upload_only: dict[str, bool],
) -> bool:
    if not upload_only_dirs or os.name == "nt":
        return False
    expanded = os.path.expanduser(host_path)
    parent_str, name = os.path.split(expanded)
    if name in ("", ".", ".."):
        return False
    parent_key = parent_str or "."
    cached = parent_upload_only.get(parent_key)
    if cached is not None:
        return cached
    resolved_parent = resolved_parents.get(parent_key)
    if resolved_parent is None:
        resolved_parent = Path(_resolve_host_path_str(parent_key))
        resolved_parents[parent_key] = resolved_parent
    flag = _is_under_any(resolved_parent, upload_only_dirs)
    parent_upload_only[parent_key] = flag
    return flag


def _build_sync_back_index(
    file_mapping: list[SyncEntry], upload_only_host_paths: set[str], upload_only_dirs: frozenset[Path],
) -> _SyncBackIndex:
    """Build O(1)/O(depth) lookup tables once per sync-back pass."""
    by_remote_path: dict[str, SyncEntry] = {}
    writable_by_remote_dir: dict[str, tuple[int, SyncEntry]] = {}
    mapped_dir_set: set[Path] = set()
    resolved_parents: dict[str, Path] = {}
    parent_upload_only: dict[str, bool] = {}
    check_upload_only = bool(upload_only_host_paths or upload_only_dirs)
    for idx, entry in enumerate(file_mapping):
        by_remote_path.setdefault(entry.remote_path, entry)
        if check_upload_only:
            if _parent_is_upload_only(entry.host_path, upload_only_dirs, resolved_parents, parent_upload_only):
                continue
            resolved = _resolve_with_parent_cache(entry.host_path, resolved_parents)
            if str(resolved) in upload_only_host_paths or (upload_only_dirs and _is_under_any(resolved, upload_only_dirs)):
                continue
        writable_by_remote_dir.setdefault(posixpath.dirname(entry.remote_path), (idx, entry))
        mapped_dir_set.add(Path(entry.host_path).parent)
    mapped_dirs = frozenset(mapped_dir_set)
    resolved_mapped_dirs = {d: Path(_resolve_host_path_str(str(d))) for d in mapped_dirs}
    return _SyncBackIndex(
        by_remote_path, writable_by_remote_dir, mapped_dirs, resolved_mapped_dirs,
        upload_only_dirs, resolved_parents, parent_upload_only)


def _is_upload_only_indexed(host_path: str, upload_only_host_paths: set[str], index: _SyncBackIndex) -> bool:
    if not upload_only_host_paths and not index.upload_only_dirs:
        return False
    if _parent_is_upload_only(host_path, index.upload_only_dirs, index.resolved_parents, index.parent_upload_only):
        return True
    resolved = _resolve_with_parent_cache(host_path, index.resolved_parents)
    if str(resolved) in upload_only_host_paths:
        return True
    return bool(index.upload_only_dirs) and _is_under_any(resolved, index.upload_only_dirs)


def _infer_host_path_indexed(
    remote_path: str, writable_by_remote_dir: dict[str, tuple[int, SyncEntry]],
) -> SyncEntry | None:
    """O(depth) prefix lookup preserving file_mapping order for a new remote file."""
    if not writable_by_remote_dir:
        return None
    best: tuple[int, str, SyncEntry] | None = None
    idx = remote_path.find("/")
    while idx != -1:
        prefix = remote_path[:idx]
        hit = writable_by_remote_dir.get(prefix)
        if hit is not None and (best is None or hit[0] < best[0]):
            best = (hit[0], prefix, hit[1])
        idx = remote_path.find("/", idx + 1)
    if best is None:
        return None
    _, remote_dir, entry = best
    relative = remote_path[len(remote_dir) + 1:]
    skill_path = (None if entry.skill_path is None
                  else posixpath.join(posixpath.dirname(entry.skill_path), relative))
    return SyncEntry(str(Path(entry.host_path).parent / relative), remote_path, skill_path)


def _sha256_file(path: str) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class FileSyncManager:
    """Tracks local file changes and syncs to a remote environment. Backends supply transport
    callbacks (upload, delete) and a file-source callable; the manager handles mtime-based
    change detection, deletion tracking, rate limiting, and transactional state."""

    def __init__(
        self,
        get_files_fn: GetFilesFn,
        upload_fn: UploadFn,
        delete_fn: DeleteFn,
        sync_interval: float = _SYNC_INTERVAL_SECONDS,
        bulk_upload_fn: BulkUploadFn | None = None,
        bulk_download_fn: BulkDownloadFn | None = None):
        self._get_files_fn = get_files_fn
        self._upload_fn = upload_fn
        self._bulk_upload_fn = bulk_upload_fn
        self._bulk_download_fn = bulk_download_fn
        self._delete_fn = delete_fn
        # The owning profile's home, recorded now because sync_back usually runs from the
        # inactive-env reaper thread, which has no profile scope: unbound, get_hermes_home()
        # there is the launch (default) profile and its skills tree receives the sync-back.
        self._hermes_home = get_hermes_home()
        self._transaction_lock = threading.Lock()
        self._skip_warned = False  # one WARNING per outage, not one per rate-limited call
        self._synced_files: dict[str, tuple[int, int, int, int]] = {}  # remote_path -> file_signature
        self._pushed_hashes: dict[str, str] = {}  # remote_path -> sha256 hex digest
        self._upload_only_host_paths: set[str] = set()
        self._sync_back_home: Path | None = None
        self._last_sync_time: float = 0.0  # monotonic; 0 ensures first sync runs
        self._sync_interval = sync_interval

    def sync(self, *, force: bool = False) -> None:
        """Run a sync cycle: upload changed files, delete removed files. Rate-limited to once
        per ``sync_interval`` unless *force* or ``HERMES_FORCE_FILE_SYNC=1``. Transactional:
        state is committed only if ALL operations succeed; on failure it rolls back so the
        next cycle retries everything. Skipped (returning normally) while the owning profile's
        config is unavailable: another profile's files are never uploaded in its place."""
        # teardown_in_progress: GC inside sync() must hand off instead of running another env's
        # sync_back() inline while this thread holds _transaction_lock.
        with teardown_in_progress(), self._transaction_lock, self._owner_scope() as in_owner:
            if in_owner:
                self._skip_warned = False
                self._sync_transaction(force=force)
            elif not self._skip_warned:
                self._skip_warned = True
                logger.warning("file_sync: skipping sync for profile %s while its config is unavailable; "
                               "it retries before the next command", self._hermes_home)

    def _current_files(self) -> list[SyncEntry]:
        """Snapshot of *get_files_fn*. A bare ``(host, remote)`` pair is refused: it cannot say whether
        it came from a skill tree, and reading it as "not a skill" would let sync-back write the
        trees the upload prunes."""
        files = list(self._get_files_fn())
        stray = next((entry for entry in files if not isinstance(entry, SyncEntry)), None)
        if stray is not None:
            raise TypeError(f"get_files_fn must return SyncEntry records, got {type(stray).__name__}")
        return files

    def _owner_scope(self, *, teardown: bool = False):
        """Resolve get_files_fn, config and lock paths against the owning profile."""
        return profile_home_scope(self._hermes_home, teardown=teardown)

    def _sync_transaction(self, *, force: bool = False) -> None:
        """Execute one sync cycle while holding the per-manager lock."""
        if (
            not force
            and not os.environ.get(_FORCE_SYNC_ENV)
            and _monotonic() - self._last_sync_time < self._sync_interval):
            return

        current_files = self._current_files()
        self._upload_only_host_paths.update(_credential_host_paths())
        prev_files = dict(self._synced_files)
        prev_hashes = dict(self._pushed_hashes)
        try:
            # Planning reads files too (content check against the pushed hash): a file removed
            # or unreadable after its stat fails the cycle here like a staging read, so the
            # caller's command still runs and the next cycle retries.
            to_upload, new_files, to_delete = self._plan_sync(current_files)

            if not to_upload and not to_delete:
                self._synced_files = new_files  # content-confirmed keys, nothing to push
                self._last_sync_time = _monotonic()
                return

            # Hash and upload the same bytes: the original may be saved while
            # the transport is reading it or waiting for remote acknowledgement.
            with tempfile.TemporaryDirectory(prefix="hermes-sync-push-") as staging:
                staged_files = []
                pushed_hashes = {}
                for index, (host_path, remote_path) in enumerate(to_upload):
                    staged_path = os.path.join(staging, str(index))
                    shutil.copy2(host_path, staged_path)
                    pushed_hashes[remote_path] = _sha256_file(staged_path)
                    staged_files.append((staged_path, remote_path))
                self._push(staged_files, to_delete)
            # Commit (all succeeded).
            self._pushed_hashes.update(pushed_hashes)
            for p in to_delete:
                new_files.pop(p, None)
                self._pushed_hashes.pop(p, None)
            self._synced_files = new_files
            self._last_sync_time = _monotonic()
        except Exception as exc:
            self._synced_files = prev_files
            self._pushed_hashes = prev_hashes
            # Do NOT advance _last_sync_time: bumping the rate-limit clock on failure would
            # suppress the retry for up to _sync_interval, contradicting the retry contract.
            logger.warning("file_sync: sync failed, rolled back state: %s", exc)

    def _plan_sync(
        self, current_files: list[SyncEntry]
    ) -> tuple[list[tuple[str, str]], dict[str, tuple[int, int, int, int]], list[str]]:
        """Diff *current_files* against synced state -> ``(to_upload, new_synced_state, to_delete)``."""
        to_upload: list[tuple[str, str]] = []
        new_files = dict(self._synced_files)
        for entry in current_files:
            host_path, remote_path = entry.host_path, entry.remote_path
            file_key = _file_mtime_key(host_path)
            if file_key is None or self._synced_files.get(remote_path) == file_key:
                continue
            # A key whose mtime is still inside the racy window is recorded as never-matching: a
            # same-size rewrite in the same coarse tick would keep every stat field (ctime ticks
            # just as coarsely). The next sync then confirms the bytes against the pushed hash.
            recorded_key = _RACY_SYNC_KEY if mtime_is_racy(file_key[0]) else file_key
            new_files[remote_path] = recorded_key
            pushed_hash = self._pushed_hashes.get(remote_path)
            if pushed_hash is not None and _sha256_file(host_path) == pushed_hash:
                continue  # the remote already holds these bytes
            to_upload.append((host_path, remote_path))
        current_remote_paths = {entry.remote_path for entry in current_files}
        to_delete = [p for p in self._synced_files if p not in current_remote_paths]
        return to_upload, new_files, to_delete

    def _push(self, to_upload: list[tuple[str, str]], to_delete: list[str]) -> None:
        """Run the transport calls for one cycle (bulk upload when available)."""
        if to_upload:
            logger.debug("file_sync: uploading %d file(s)", len(to_upload))
        if to_delete:
            logger.debug("file_sync: deleting %d stale remote file(s)", len(to_delete))
        if to_upload and self._bulk_upload_fn is not None:
            self._bulk_upload_fn(to_upload)
            logger.debug("file_sync: bulk-uploaded %d file(s)", len(to_upload))
        else:
            for host_path, remote_path in to_upload:
                self._upload_fn(host_path, remote_path)
                logger.debug("file_sync: uploaded %s -> %s", host_path, remote_path)
        if to_delete:
            self._delete_fn(to_delete)
            logger.debug("file_sync: deleted %s", to_delete)

    # --- Sync-back: pull remote changes to host on teardown ---
    def sync_back(self, hermes_home: Path | None = None) -> None:
        """Pull remote changes back to the host: download the remote ``.hermes/`` as a tar and
        apply only files whose SHA-256 differs from what was pushed. SIGINT is deferred until
        complete; concurrent gateway sandboxes are serialized via a file lock."""
        # teardown_in_progress: enter before locking or binding profile scope so any GC pass
        # inside sync-back sees the teardown state (#158591).
        with teardown_in_progress(), self._transaction_lock, self._owner_scope(teardown=True):
            # The home in effect (the owner's once bound): the same home get_files_fn maps into.
            self._sync_back_transaction(hermes_home=hermes_home or get_hermes_home())

    def _sync_back_transaction(self, hermes_home: Path | None = None) -> None:
        """Execute sync-back (with retries) against a stable snapshot of manager state."""
        if self._bulk_download_fn is None:
            return

        # Nothing was ever committed (initial push failed or never ran): skip
        # to avoid retry storms against an uninitialized remote .hermes/.
        if not self._pushed_hashes and not self._synced_files:
            logger.debug("sync_back: no prior push state — skipping")
            return

        active_home = hermes_home or get_hermes_home()
        lock_path = active_home / ".sync.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        prev_home = self._sync_back_home
        self._sync_back_home = active_home
        try:
            last_exc: Exception | None = None
            for attempt in range(_SYNC_BACK_MAX_RETRIES):
                try:
                    self._sync_back_once(lock_path)
                    return
                except Exception as exc:
                    last_exc = exc
                    if attempt < _SYNC_BACK_MAX_RETRIES - 1:
                        delay = _SYNC_BACK_BACKOFF[attempt]
                        logger.warning("sync_back: attempt %d failed (%s), retrying in %ds", attempt + 1, exc, delay)
                        _sleep(delay)

            logger.warning("sync_back: all %d attempts failed: %s", _SYNC_BACK_MAX_RETRIES, last_exc)
        finally:
            self._sync_back_home = prev_home

    def _sync_back_once(self, lock_path: Path) -> None:
        """Single sync-back attempt with SIGINT protection and file lock."""
        # signal.signal() only works from the main thread; gateway cleanup()
        # may run from a worker thread — skip SIGINT deferral there.
        on_main_thread = threading.current_thread() is threading.main_thread()

        deferred_sigint: list[object] = []
        original_handler = None
        if on_main_thread:
            original_handler = signal.getsignal(signal.SIGINT)

            def _defer_sigint(signum, frame):
                deferred_sigint.append((signum, frame))
                logger.debug("sync_back: SIGINT deferred until sync completes")

            signal.signal(signal.SIGINT, _defer_sigint)
        try:
            self._sync_back_locked(lock_path)
        finally:
            if on_main_thread and original_handler is not None:
                signal.signal(signal.SIGINT, original_handler)
                if deferred_sigint:
                    # Re-deliver the deferred Ctrl+C to the restored handler. ``os.kill(os.getpid(),
                    # SIGINT)`` is NOT graceful on Windows (routes to TerminateProcess, hard-killing
                    # the CLI); ``raise_signal`` invokes the handler everywhere.
                    signal.raise_signal(signal.SIGINT)

    def _sync_back_locked(self, lock_path: Path) -> None:
        """Sync-back under file lock (serializes concurrent gateways)."""
        if fcntl is None:
            # Windows: no flock — run without serialization
            self._sync_back_impl()
            return
        lock_fd = open(lock_path, "w", encoding="utf-8")
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            self._sync_back_impl()
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            lock_fd.close()

    def _sync_back_impl(self) -> None:
        """Download, diff, and apply remote changes to host."""
        if self._bulk_download_fn is None:
            raise RuntimeError("_sync_back_impl called without bulk_download_fn")
        try:
            file_mapping = self._current_files()
        except Exception:
            file_mapping = []
        _cleanup_stale_sync_back_temp()
        # mkstemp + close: NamedTemporaryFile holds an exclusive handle on Windows.
        fd, tar_path = tempfile.mkstemp(prefix=_sync_back_temp_prefix(), suffix=".tar")
        os.close(fd)
        try:
            self._bulk_download_fn(Path(tar_path))
            try:
                tar_size = os.path.getsize(tar_path)
            except OSError:
                tar_size = 0
            max_bytes = _sync_back_max_bytes()
            if tar_size > max_bytes:
                logger.warning(
                    "sync_back: remote tar is %d bytes (cap %d, override with terminal.%s) — skipping extraction",
                    tar_size, max_bytes, _SYNC_BACK_MAX_BYTES_KEY)
                return
            with tempfile.TemporaryDirectory(prefix=_sync_back_temp_prefix()) as staging:
                with tarfile.open(tar_path) as tar:
                    tar.extractall(staging, members=_extractable_members(tar), filter="data")
                upload_only = self._upload_only_host_paths | _credential_host_paths()
                active_home = self._sync_back_home or get_hermes_home()
                upload_only_dirs = frozenset(
                    Path(_resolve_host_path_str(str(active_home / sub))) for sub in _SYNC_BACK_EXCLUDED_SUBDIRS)
                index = _build_sync_back_index(file_mapping, upload_only, upload_only_dirs)
                applied = 0
                for dirpath, _dirnames, filenames in os.walk(staging):
                    for fname in filenames:
                        staged_file = os.path.join(dirpath, fname)
                        if not stat.S_ISREG(os.lstat(staged_file).st_mode):
                            logger.debug("sync_back: skipping %s (not a regular file)", staged_file)
                            continue
                        remote_path = "/" + Path(os.path.relpath(staged_file, staging)).as_posix()
                        applied += self._apply_staged_file(
                            staged_file, remote_path, file_mapping, upload_only, index.mapped_dirs, index=index)
                if applied:
                    logger.info("sync_back: applied %d changed file(s)", applied)
                else:
                    logger.debug("sync_back: no remote changes detected")
        finally:
            try:
                os.unlink(tar_path)
            except OSError:
                pass

    def _apply_staged_file(
        self, staged_file: str, remote_path: str, file_mapping: list[SyncEntry], upload_only_host_paths: set[str],
        mapped_dirs: frozenset[Path], *, index: _SyncBackIndex | None = None,
    ) -> int:
        """Copy one extracted remote file onto the host if it changed since push. Returns 1 if
        applied, 0 if skipped (unchanged, unmapped, or upload-only). A host file modified since
        push is overwritten with the remote version (last-write-wins) with a warning."""
        pushed_hash = self._pushed_hashes.get(remote_path)
        if pushed_hash is not None and _sha256_file(staged_file) == pushed_hash:
            return 0  # unchanged from push

        if index is not None:
            destination = (index.by_remote_path.get(remote_path)
                           or _infer_host_path_indexed(remote_path, index.writable_by_remote_dir))
            resolved_mapped_dirs = index.resolved_mapped_dirs
        else:
            destination = (self._resolve_host_path(remote_path, file_mapping)
                           or self._infer_host_path(remote_path, file_mapping, upload_only_host_paths=upload_only_host_paths))
            resolved_mapped_dirs = None
        if destination is None:
            logger.debug("sync_back: skipping %s (no host mapping)", remote_path)
            return 0
        host_path = destination.host_path

        if _is_pruned_skill_path(destination.skill_path):
            logger.debug("sync_back: skipping %s (a skill tree the upload prunes)", remote_path)
            return 0
        is_upload_only = (_is_upload_only_indexed(host_path, upload_only_host_paths, index)
                          if index is not None
                          else self._is_upload_only_host_path(host_path, upload_only_host_paths))
        if is_upload_only:
            logger.debug("sync_back: skipping upload-only file %s", remote_path)
            return 0
        if not self._stays_in_mapped_dir(host_path, mapped_dirs, resolved_mapped_dirs):
            logger.warning("sync_back: skipping %s (host path %s leaves its mapped directory)", remote_path, host_path)
            return 0
        if os.path.isdir(host_path):
            logger.warning("sync_back: skipping %s (host path %s is a directory)", remote_path, host_path)
            return 0

        if pushed_hash is not None and os.path.exists(host_path) and _sha256_file(host_path) != pushed_hash:
            logger.warning(
                "sync_back: conflict on %s — host modified "
                "since push, remote also changed. Applying remote version (last-write-wins).",
                remote_path)

        os.makedirs(os.path.dirname(host_path), exist_ok=True)
        shutil.copy2(staged_file, host_path)
        return 1

    def _resolve_host_path(self, remote_path: str, file_mapping: list[SyncEntry] | None = None) -> SyncEntry | None:
        """The mapping entry for a known remote path."""
        return next((entry for entry in file_mapping or [] if entry.remote_path == remote_path), None)

    def _infer_host_path(self, remote_path: str, file_mapping: list[SyncEntry] | None = None, *,
                         upload_only_host_paths: set[str] | None = None) -> SyncEntry | None:
        """Infer an entry for a new remote file by matching path prefixes: an existing entry whose
        remote parent directory prefixes *remote_path* gets the same substitution
        (``/root/.hermes/skills/b.md`` -> ``~/.hermes/skills/b.md``), and a skill entry's
        ``skill_path`` the same relative tail."""
        upload_only_host_paths = upload_only_host_paths or set()
        for entry in file_mapping or []:
            if self._is_upload_only_host_path(entry.host_path, upload_only_host_paths):
                continue
            remote_dir = posixpath.dirname(entry.remote_path)  # remote paths are POSIX even on a Windows host
            if remote_path.startswith(remote_dir + "/"):
                relative = remote_path[len(remote_dir) + 1:]
                skill_path = (None if entry.skill_path is None
                              else posixpath.join(posixpath.dirname(entry.skill_path), relative))
                return SyncEntry(str(Path(entry.host_path).parent / relative), remote_path, skill_path)
        return None

    @staticmethod
    def _is_upload_only_host_path(
        host_path: str,
        upload_only_host_paths: set[str],
        upload_only_dirs: frozenset[Path] = frozenset(),
    ) -> bool:
        if not upload_only_host_paths and not upload_only_dirs:
            return False
        resolved = _resolve_host_path_str(host_path)
        if resolved in upload_only_host_paths:
            return True
        return bool(upload_only_dirs) and _is_under_any(Path(resolved), upload_only_dirs)

    @staticmethod
    def _stays_in_mapped_dir(
        host_path: str,
        mapped_dirs: frozenset[Path],
        resolved_mapped_dirs: dict[Path, Path] | None = None,
    ) -> bool:
        """True when *host_path*, with ``..`` and every symlink resolved (a directory on the way or
        the file itself), still lies under the *mapped_dirs* entry it sits in."""
        target = Path(host_path)
        anchor = next((parent for parent in target.parents if parent in mapped_dirs), None)
        if anchor is None:
            return False
        resolved_anchor = resolved_mapped_dirs.get(anchor) if resolved_mapped_dirs is not None else None
        return target.resolve().is_relative_to(resolved_anchor if resolved_anchor is not None else anchor.resolve())
