"""Files on disk: atomic writes and replaces, temp files, directory sync, cleanup, file mode and
owner, file signatures for caches, and the JSON and YAML file helpers."""

import errno
import hashlib
import json
import logging
import os
import random
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping
from contextlib import suppress
from io import StringIO
from pathlib import Path
from typing import Any

import hermes_yaml as yaml

if os.name != "nt":
    import fcntl

# Named for the package, not this module: log configs and log readers know the ``utils`` logger.
logger = logging.getLogger("utils")


def file_signature(st: os.stat_result) -> tuple[int, int, int, int]:
    """Change-detection key for a stat result: ``(st_mtime_ns, st_size, st_ino, st_ctime_ns)``.

    mtime + size alone miss a replacement that preserves both (``cp -p``, ``rsync -t``, a tar
    restore, a script pinning the timestamp with ``os.utime``). The inode changes on an atomic
    replace and ctime cannot be backdated from user space, so the pair catches those writers.
    On Windows ``st_ino`` may be 0 and ``st_ctime_ns`` is the creation time — both stable across
    an in-place rewrite, so the key degrades to mtime + size there rather than misfiring.
    """
    return (st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns)


# Filesystem timestamps tick coarsely (~4 ms; whole seconds on some filesystems), so a write in the
# same tick as a stat leaves the signature unchanged. A signature this fresh is "racily clean" (as in
# git's index) and must not be trusted as "nothing changed since".
RACY_MTIME_WINDOW_NS = 2_000_000_000


def mtime_is_racy(mtime_ns: int) -> bool:
    """True while ``mtime_ns`` is too recent to rule out a same-tick write after the stat."""
    return time.time_ns() - mtime_ns < RACY_MTIME_WINDOW_NS


def content_digest(data: bytes) -> str:
    """Short digest of ``data`` for cache keys (not a security primitive)."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def _file_digest(path: str | Path) -> str:
    """:func:`content_digest` of the file's bytes. A file that stats but cannot be read here
    (permission, removed since the stat, a directory) gets ``<ErrorName>``, which no hex digest
    matches: the key differs from any cached one, so the caller's own read runs and meets the error
    in its normal recovery, as it did when the key was stat-only and never opened the file."""
    try:
        with open(path, "rb") as f:
            return content_digest(f.read())
    except OSError as exc:
        return f"<{type(exc).__name__}>"


def racy_content_digest(path: str | Path, sig: tuple[int, int, int, int]) -> str:
    """``""`` once the :func:`file_signature` ``sig`` has settled; while it is racy, a digest of the
    file's bytes (:func:`_file_digest`, so it never raises). A cache keyed on a stat signature appends
    it, because two same-size in-place writes in one timestamp tick share mtime, ctime, size and inode
    (kernels without multigrain timestamps). Racy is judged on the later of mtime and ctime: userland
    can restore an older mtime after a write (``cp -p``, ``rsync --inplace -t``), never ctime. Read
    before the parse it guards: a write in between then costs one re-parse instead of pinning the
    older content."""
    if not mtime_is_racy(max(sig[0], sig[3])):
        return ""
    return _file_digest(path)


def file_cache_version(path: str | Path, st: os.stat_result | None = None, *,
                       always_digest: bool = False) -> tuple[Any, ...]:
    """Key for anything derived from a file's content: :func:`file_signature` plus a content digest.

    The digest is :func:`racy_content_digest` (empty once the file is 2 s old), which suits a cache
    re-validated on every read: a racily-stored entry costs one re-parse when the file settles.
    ``always_digest`` hashes on every call, for a signature stored and compared much later (a
    change detector whose false "changed" restarts something, or a "still the broken file" record),
    where the racy digest turning empty would read as a change. Raises ``OSError`` only from the
    stat (none given ``st``): a file that cannot be read gets the error's name as its digest
    (:func:`_file_digest`)."""
    sig = file_signature(Path(path).stat() if st is None else st)
    if always_digest:
        return (*sig, _file_digest(path))
    return (*sig, racy_content_digest(path, sig))


def preserve_file_mode(path: Path) -> int | None:
    """Permission bits of *path* if it exists, else ``None``."""
    try:
        return stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    except OSError:
        return None


def preserve_file_owner(path: Path) -> tuple[int, int] | None:
    """Owning ``(uid, gid)`` of *path* on POSIX, else ``None``."""
    try:
        st = path.stat() if os.name == "posix" else None
    except OSError:
        return None
    return (st.st_uid, st.st_gid) if st else None


def _restore_file_metadata(path: Path, owner: tuple[int, int] | None, mode: int | None) -> None:
    """Best-effort re-apply of uid/gid and permission bits after an atomic replace.

    Docker/NAS installs often run some commands as root on a volume owned by the runtime user;
    ``os.replace`` swaps in the temp file's owner, so privileged callers chown it back. ``mkstemp``
    creates 0o600 files; without re-applying *mode* the target would inherit that and break
    volume mounts relying on broader permissions.
    """
    if owner is not None and hasattr(os, "chown"):
        with suppress(OSError):
            os.chown(path, owner[0], owner[1])
    if mode is not None:
        with suppress(OSError):
            os.chmod(path, mode)


def default_new_file_mode() -> int | None:
    """The mode ``open(path, "w")`` gives a file it has to create (``0o666 & ~umask``); ``None``
    when the umask cannot be read or on non-POSIX hosts (Windows mode bits are synthesized).

    ``mkstemp`` always creates at 0600, so publishing a *new* non-secret file through a temp
    file would tighten it to owner-only — the Docker/NAS volume-mount hazard
    :func:`_restore_file_metadata` documents. The transient mask is 0o077: a thread that opens
    a file in the read window gets a tighter file, never a looser one.
    """
    if os.name != "posix":
        return None
    try:
        current = os.umask(0o077)
        os.umask(current)
    except OSError:
        return None
    return 0o666 & ~current


def restore_file_owner(path: Path, owner: tuple[int, int] | None) -> None:
    _restore_file_metadata(path, owner, None)


def restore_file_mode(path: Path, mode: int | None) -> None:
    _restore_file_metadata(path, None, mode)


_IS_WINDOWS = os.name == "nt"
# Windows rename failures possibly caused by another handle on the target. CPython opens files
# without FILE_SHARE_DELETE, so ``os.replace`` onto an open file is denied with 5 ERROR_ACCESS_DENIED
# (what a held *target* handle actually reports — measured: a plain reader yields 5, NOT 32),
# 32 ERROR_SHARING_VIOLATION (the *source* temp file is held) or 33 ERROR_LOCK_VIOLATION (byte-range
# lock on the target). Ambiguous (a real ACL denial is also 5), so recovery is bounded and a
# still-failing write is re-raised unchanged rather than classified up front.
_WINDOWS_CONTENDED_REPLACE_ERRORS = frozenset({5, 32, 33})
# Retry budget for the atomic rename. A rename that wins here keeps the write fully atomic, so the
# budget covers a realistic hold (desktop auth-init holds auth.json >100 ms): ~200 ms recovered
# atomically, ~310 ms worst case. The cap matters as much as the count — gateway_state.json is
# rewritten every turn, so a permanently-held target pays the full budget per write. Jittered so
# concurrent writers don't retry in lockstep.
_REPLACE_RETRY_ATTEMPTS = 4
_REPLACE_RETRY_BASE_DELAY_S = 0.02
_REPLACE_RETRY_MAX_DELAY_S = 0.1
_CROSS_DEVICE_ERRNOS = (errno.EXDEV, errno.EBUSY)


def _is_contended_windows_replace_error(exc: OSError) -> bool:
    """Candidate-only: winerror 5 also covers a genuine ACL denial."""
    return _IS_WINDOWS and getattr(exc, "winerror", None) in _WINDOWS_CONTENDED_REPLACE_ERRORS


def _replace_retry_delay(attempt: int) -> float:
    """Seconds to wait before contended-rename retry *attempt* (1-based).

    Exponential from the base, capped at the max, plus up to 50% jitter. ``SystemRandom`` draws
    from the OS, so concurrent writers (forked ones included) decorrelate without touching the
    global ``random`` state.
    """
    delay = min(_REPLACE_RETRY_BASE_DELAY_S * 2 ** (attempt - 1), _REPLACE_RETRY_MAX_DELAY_S)
    return delay + random.SystemRandom().uniform(0, 0.5 * delay)


def _rewrite_in_place(tmp_str: str, real_path: str) -> None:
    """Overwrite *real_path* through the existing file — last resort for a still-held target.

    Not atomic (a smaller window than a copy, not none), so it runs only after the rename has
    genuinely failed. Writing through the target also preserves its ACL, which ``os.replace``
    does not (the temp file's inherited ACL wins there).
    """
    with open(tmp_str, "rb") as src:
        data = src.read()
    fd = os.open(real_path, os.O_WRONLY | getattr(os, "O_BINARY", 0))
    try:
        written = 0
        while written < len(data):
            written += os.write(fd, data[written:])
        os.ftruncate(fd, len(data))
        with suppress(OSError):
            os.fsync(fd)
    finally:
        os.close(fd)
    os.unlink(tmp_str)


def _copy_fallback(tmp_str: str, real_path: str) -> None:
    """Copy/fsync/unlink fallback for cross-device and bind-mount renames."""
    shutil.copyfile(tmp_str, real_path)
    with suppress(OSError):
        shutil.copystat(tmp_str, real_path)
    with suppress(OSError), open(real_path, "rb") as f:
        os.fsync(f.fileno())
    os.unlink(tmp_str)


def atomic_replace(tmp_path: str | Path, target: str | Path) -> str:
    """Atomically move *tmp_path* onto *target*, preserving symlinks.

    Resolves a symlink first so ``os.replace`` writes the real file in place and the symlink
    survives. Otherwise identical to ``os.replace`` unless the rename fails with EXDEV/EBUSY
    (cross-device, bind-mount, busy file: copy/fsync/unlink immediately — these never clear on
    retry) or a Windows rename contended by another open handle (winerror 5/32/33: bounded retry,
    then in-place rewrite).
    """
    target_str = str(target)
    real_path = _publish_path(target_str)
    tmp_str = str(tmp_path)
    try:
        os.replace(tmp_str, real_path)
        return real_path
    except OSError as exc:
        contended = _is_contended_windows_replace_error(exc)
        if exc.errno not in _CROSS_DEVICE_ERRNOS and not contended:
            raise
        if contended:
            for attempt in range(1, _REPLACE_RETRY_ATTEMPTS + 1):
                time.sleep(_replace_retry_delay(attempt))
                try:
                    os.replace(tmp_str, real_path)
                    return real_path
                except OSError as retry_exc:
                    exc = retry_exc
                    if retry_exc.errno in _CROSS_DEVICE_ERRNOS:
                        contended = False  # not contention after all — stop burning the budget
                        break
                    if not _is_contended_windows_replace_error(retry_exc):
                        raise
        logger.debug("atomic_replace: %s -> %s failed with %s; falling back to %s", tmp_str, real_path,
                     getattr(exc, "winerror", None) or errno.errorcode.get(exc.errno or 0, exc.errno),
                     "in-place rewrite" if contended else "copy")
        # The rewrite re-raises its own error, so an ACL denial is reported as such, not as contention.
        (_rewrite_in_place if contended else _copy_fallback)(tmp_str, real_path)
    return real_path


def _publish_path(target_str: str) -> str:
    """The path :func:`atomic_replace` renames onto: a symlink's real file, else the target itself."""
    return os.path.realpath(target_str) if os.path.islink(target_str) else target_str


def mkstemp_beside(target: str | Path, **kw: Any) -> tuple[int, str]:
    """``tempfile.mkstemp`` in the directory :func:`atomic_replace` will rename into.

    A temp staged next to a symlink whose target lives on another filesystem turns the publish
    rename into EXDEV, and atomic_replace's copy fallback then rewrites the file in place (torn on
    a crash). Staging beside the resolved target keeps the rename atomic. If that directory is not
    writable to us (the file itself may still be), stage beside the link instead: the save keeps
    working through the non-atomic copy fallback, exactly as before.
    """
    target_str = str(target)
    link_dir = str(Path(target_str).parent)
    stage_dir = os.path.dirname(_publish_path(target_str)) or link_dir
    try:
        return tempfile.mkstemp(dir=stage_dir, **kw)
    except PermissionError:
        if stage_dir == link_dir:
            raise
        return tempfile.mkstemp(dir=link_dir, **kw)


def probe_atomic_write(path: str | Path, size: int = 0) -> None:
    """Raise the ``OSError`` an atomic write of *path* would hit creating its temp file, before anything is spent.

    Stages ``size`` bytes plus the current file's size (a full disk) through :func:`mkstemp_beside` with
    :func:`atomic_json_write`'s prefix, so it is the same create the write makes (an unwritable directory, read-only
    mount or full disk fails here), then removes it. *path* itself is never opened. A missing directory passes: the
    write creates it. A preflight, not a guarantee: the disk can still fill between the probe and the write.
    """
    path = Path(path)
    if not path.parent.is_dir():
        return
    remaining = (path.stat().st_size if path.exists() else 0) + size
    fd, temporary = mkstemp_beside(path, prefix=f".{path.stem}_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as staged:
            while remaining > 0:
                remaining -= staged.write(b"\0" * min(remaining, 65536))
            staged.flush()
            os.fsync(staged.fileno())
    finally:
        with suppress(OSError):
            os.unlink(temporary)


def fsync_directory(path: str | Path) -> None:
    """Best-effort fsync of a directory entry so a just-renamed file survives power loss.

    No-op on Windows (directories can't be opened with ``os.open``; the file fsync still applies)
    and on any OSError — durability of the directory entry is never worth failing a write that
    has already been replaced into place.
    """
    if os.name == "nt":
        return
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        with suppress(OSError):
            os.fsync(fd)
    finally:
        os.close(fd)


def publish_new_file(temporary: str | Path, path: str | Path) -> bool:
    """Move the complete, synced *temporary* to *path* unless a file is already there; False when
    one is, and the caller then reads that winner and removes *temporary*.

    The hard-link-free way to publish a file exactly once (Termux's Python has no ``os.link``;
    FAT, exFAT and some SMB shares refuse links): a reader only ever sees no file or the whole
    content, and racing first writers agree on one winner. Windows ``rename`` never replaces an
    existing file. POSIX ``rename`` does, so a sibling ``<name>.lock`` flock covers the check and
    the replace.
    """
    path = Path(path)
    if os.name == "nt":
        try:
            os.rename(temporary, path)
        except FileExistsError:
            return False
        return True
    fd = os.open(path.with_name(f"{path.name}.lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if path.exists():
            return False
        os.replace(temporary, path)
        fsync_directory(path.parent)
        return True
    finally:
        os.close(fd)  # closing the fd releases the flock


def unlink_files_older_than(directory: str | Path, pattern: str, max_age_seconds: float, *,
                            now: float | None = None) -> int:
    """Delete regular files in *directory* matching *pattern* whose mtime is more than
    *max_age_seconds* before *now* (default: the current time); return how many were removed.

    The one age-based cache sweep. Never raises: a missing directory, or an entry that cannot be
    stat'ed or unlinked, is skipped (the next sweep retries it).
    """
    cutoff = (time.time() if now is None else now) - max_age_seconds
    removed = 0
    with suppress(OSError):
        for path in Path(directory).glob(pattern):
            with suppress(OSError):
                info = path.stat()
                if stat.S_ISREG(info.st_mode) and info.st_mtime < cutoff:
                    path.unlink()
                    removed += 1
    return removed


def rmtree_readonly(path: str | Path, *, ignore_errors: bool = False) -> None:
    """``shutil.rmtree`` that can also delete read-only trees.

    ``shutil.rmtree`` stops at the first entry it cannot unlink.  Git marks
    loose object files read-only on Windows (``WinError 5``), and package
    installs (Nix store, deb/rpm) are copied ``r--r--r--`` into ``0555``
    directories on POSIX, where unlinking needs a writable *parent*.  Clear the
    write bit on the failing path and on its parent, then retry the exact
    operation that failed.  Only ``PermissionError`` is retried: every other
    failure keeps ``shutil.rmtree``'s semantics (and ``ignore_errors``).
    """

    def _on_error(func, fpath, exc_info):
        # ``onerror`` (3.11) passes ``exc_info``, ``onexc`` (3.12+) the exception.
        exc = exc_info[1] if isinstance(exc_info, tuple) else exc_info
        if not isinstance(exc, PermissionError):
            raise exc
        for candidate in (os.path.dirname(fpath), fpath):
            if candidate:
                with suppress(OSError):
                    os.chmod(candidate, os.stat(candidate).st_mode | stat.S_IWUSR | stat.S_IXUSR)
        func(fpath)

    try:
        try:
            shutil.rmtree(path, onexc=_on_error)
        except TypeError:  # ``onexc`` is 3.12+; 3.11 only knows ``onerror``
            shutil.rmtree(path, onerror=_on_error)
    except OSError:
        # ``ignore_errors`` still gets the read-only recovery; it only swallows
        # whatever is left after the retry.
        if not ignore_errors:
            raise


def _atomic_write(path: Path, write, *, prefix: str, encoding: str = "utf-8", mode: int | None = None,
                  preserve_owner: bool = True, binary: bool = False, fsync_dir: bool = False,
                  before_replace=None) -> None:
    """Temp file + fsync + :func:`atomic_replace`, then re-apply owner/mode.

    *write(f)* emits the payload into the open handle (text, or bytes when *binary*). The temp file
    is created by ``mkstemp`` — ``O_CREAT|O_EXCL`` at 0600 regardless of umask — so a secret is
    never readable at process umask, not even between create and chmod. *mode* is fchmod'd onto
    the temp fd BEFORE the replace so the target never transits through mkstemp's 0600 (fchmod is
    Unix-only; the post-replace chmod is the sole path on Windows). With no *mode* a NEW target
    gets what ``open(path, "w")`` would have given it (process umask) — the callers this replaced
    wrote at umask, and silently tightening every fresh cache/state file to 0600 breaks shared
    volume mounts; an existing target with no *mode* keeps mkstemp's bits, as before. *fsync_dir*
    also fsyncs the resolved target's parent so the rename itself is durable. The temp file is
    removed on any failure — ``BaseException`` on purpose, so KeyboardInterrupt / SystemExit still
    clean up.
    """
    # A profile delete leaves a tombstone beside its removed home.  Background
    # writers may retain that home in a context variable, so a plain mkdir here
    # would resurrect the profile before the write can fail.
    from hermes_constants import mkdir_under_hermes_home

    mkdir_under_hermes_home(path.parent)
    if mode is None and not path.exists():
        mode = default_new_file_mode()
    original_owner = preserve_file_owner(path) if preserve_owner else None
    fd, tmp_path = mkstemp_beside(path, prefix=prefix, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb" if binary else "w", encoding=None if binary else encoding) as f:
            if mode is not None and hasattr(os, "fchmod"):
                os.fchmod(f.fileno(), mode)
            write(f)
            f.flush()
            os.fsync(f.fileno())
        if before_replace is not None:
            before_replace()
        replaced = Path(atomic_replace(tmp_path, path))  # symlink-preserving actual destination
        _restore_file_metadata(replaced, original_owner, mode)
        if fsync_dir:
            fsync_directory(replaced.parent)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp_path)
        raise


def _mode_for_write(path: Path, create_mode: int | None, preserve: bool = True) -> int | None:
    """Existing permission bits of *path* (when *preserve*), else *create_mode* for a new file."""
    mode = preserve_file_mode(path) if preserve else None
    return mode if mode is not None or path.exists() else create_mode


def atomic_write_text(path: str | Path, content: str, *, encoding: str = "utf-8", tmp_prefix: str = ".tmp_",
                      preserve_mode: bool = False, create_mode: int | None = None, mode: int | None = None,
                      fsync_dir: bool = False, before_replace=None) -> None:
    """Write *content* to *path* via temp file + fsync + atomic rename.

    The target is never left partially written on crash/interrupt. Shared by every destructive
    file rewrite (memory store, skill manager, agent importer, ...). *mode* forces the final
    permission bits (secret files: ``0o600``) regardless of what exists; *create_mode* applies only
    when the target is new and *preserve_mode* carries an existing file's bits and owner across.
    *before_replace()* runs once the new file is ready; raising from it leaves the target alone.
    """
    path = Path(path)
    _atomic_write(path, lambda f: f.write(content), prefix=tmp_prefix, encoding=encoding,
                  mode=mode if mode is not None else _mode_for_write(path, create_mode, preserve=preserve_mode),
                  preserve_owner=preserve_mode, fsync_dir=fsync_dir, before_replace=before_replace)


def atomic_write_bytes(path: str | Path, content: bytes, *, tmp_prefix: str = ".tmp_",
                       mode: int | None = None, fsync_dir: bool = False, preserve_owner: bool = False) -> None:
    """Bytes variant of :func:`atomic_write_text` (encrypted blobs, key material). An existing
    target's mode is kept unless *mode* is given; *preserve_owner* also carries its owner across."""
    path = Path(path)
    _atomic_write(path, lambda f: f.write(content), prefix=tmp_prefix, binary=True, preserve_owner=preserve_owner,
                  mode=mode if mode is not None else preserve_file_mode(path), fsync_dir=fsync_dir)


def _dump_json(data: Any, f, *, indent: int | None, ensure_ascii: bool, dump_kwargs: dict) -> None:
    """``json.dump`` that survives surrogate-escaped strings.

    ``os.fsdecode`` of a non-UTF-8 filename/argv yields lone surrogates (``'\\udcff'``); a utf-8
    text handle rejects them with ``UnicodeEncodeError`` — a ValueError, which callers guarding
    ``except OSError`` never see. ``ensure_ascii=True`` escapes them as ``\\udcff`` and
    ``json.loads`` restores the identical str, so the retry round-trips; ``surrogateescape``
    would emit a raw 0xFF byte that the reader's utf-8 decode rejects. Serializing to a str first
    keeps the failure before any byte reaches the file, so no partial payload is left behind.
    """
    text = json.dumps(data, indent=indent, ensure_ascii=ensure_ascii, **dump_kwargs)
    try:
        f.write(text)
    except UnicodeEncodeError:
        f.write(json.dumps(data, indent=indent, ensure_ascii=True, **dump_kwargs))


def atomic_json_write(
    path: str | Path, data: Any, *, indent: int | None = 2, mode: int | None = None,
    ensure_ascii: bool = False, fsync_dir: bool = False, **dump_kwargs: Any,
) -> None:
    """Write JSON to *path* atomically (temp file + fsync + replace).

    Surrogate-escaped strings (non-UTF-8 argv/paths) are always persisted: the write falls back
    to ``ensure_ascii=True`` escapes for that payload only, so normal content keeps its raw UTF-8
    bytes. ``mode=0o600`` is the private-credential form: the temp file is 0600 from creation
    (mkstemp), so the payload is never umask-readable.
    """
    path = Path(path)
    _atomic_write(path, lambda f: _dump_json(data, f, indent=indent, ensure_ascii=ensure_ascii, dump_kwargs=dump_kwargs),
                  prefix=f".{path.stem}_", mode=mode if mode is not None else preserve_file_mode(path),
                  fsync_dir=fsync_dir)


def read_json_or_empty(path: str | Path) -> dict:
    """The JSON object at *path*, or ``{}`` when the file is missing, unreadable, malformed or
    not an object. The read half of every ``read → merge → atomic_json_write`` config store
    (memory-provider ``save_config``), so a corrupt sidecar degrades to defaults instead of
    taking the provider down."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))  # utf-8-sig: a Windows-editor BOM must not wipe the config
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def warn_if_credential_file_broadly_readable(path: str | Path, *, label: str = "", log: logging.Logger | None = None) -> bool:
    """Warn when a credential file is group/world-readable; True when a warning was emitted.

    Hand-made secret files (or ones older Hermes wrote without an explicit mode) commonly end up
    0o644 under the default umask; call this before loading any token/credential file. No-op on
    non-POSIX (Windows ACLs don't map onto group/other bits; st_mode there is synthesized), when
    the file is missing, or when permissions are already tight.
    """
    p = Path(path)
    try:
        file_mode = p.stat().st_mode
    except OSError:
        return False
    if os.name != "posix" or not (file_mode & (stat.S_IRGRP | stat.S_IROTH)):
        return False
    (log or logger).warning("%s%s is group/world-readable (mode 0%o) and contains secrets. Run: chmod 600 %s",
                            f"{label} " if label else "", p.name, stat.S_IMODE(file_mode), p)
    return True


def atomic_yaml_write(path: str | Path, data: Any, *, default_flow_style: bool = False, sort_keys: bool = False,
                      extra_content: str | None = None, create_mode: int | None = None) -> None:
    """Write YAML to *path* atomically (temp file + fsync + replace)."""
    path = Path(path)

    def _write(f) -> None:
        yaml.safe_dump(data, f, default_flow_style=default_flow_style, sort_keys=sort_keys)
        if extra_content:
            f.write(extra_content)

    _atomic_write(path, _write, prefix=f".{path.stem}_", mode=_mode_for_write(path, create_mode))


def _roundtrip_load(path: Path):
    """``(yaml_rt, CommentedMap)``: a ruamel round-trip loader keeping quotes/Unicode with 2-space
    indents, plus *path* loaded through it (empty map when missing/blank)."""
    from ruamel.yaml.comments import CommentedMap

    yaml_rt = yaml.roundtrip_yaml()
    data = yaml_rt.load(path.read_text(encoding="utf-8")) if path.exists() else None
    return yaml_rt, data if isinstance(data, CommentedMap) else CommentedMap(data or {})


def _is_block_text(value) -> bool:
    """Whether *value* is ``|`` or ``>`` text, which ends its own line: the comment token after it is
    whole lines, with no end-of-line part."""
    return getattr(value, "style", None) in ("|", ">")


def _is_alias(container, key) -> bool:
    """Whether *container[key]* is an alias (``*name``) pointing to an earlier anchor."""
    value = container[key]
    anchor = getattr(getattr(value, "anchor", None), "value", None)
    if not anchor:
        return False
    at = (container.lc.data or {}).get(key)
    if not at:
        return False
    if len(at) >= 4 and at[2] is not None and at[2] < at[0]:
        return True
    vlc = getattr(value, "lc", None)
    return bool(vlc is not None and vlc.line is not None and vlc.line < at[0])


def _is_block_collection(container, key) -> bool:
    """Whether *container[key]* has entries of its own to file a comment on. An inline ``[a]``/``{a: 1}``
    does not (the line would land inside the brackets), nor does an alias: its entries are the anchor's."""
    value = container[key]
    if not (isinstance(value, (dict, list)) and value and hasattr(value, "ca")) or value.fa.flow_style():
        return False
    return not _is_alias(container, key)


def _entry_tail(container, key):
    """``(node, key, slot)`` of the comment that ends *container[key]*: its deepest last entry.
    ruamel stores the lines that follow an entry (blank lines, the next section's banner, the
    next key's description) in that same token, after the entry's own end-of-line comment."""
    while _is_block_collection(container, key):
        container = container[key]
        key = next(reversed(container)) if isinstance(container, dict) else len(container) - 1
        if container.ca.end:  # the lines after it are filed on the list itself
            break
    return container, key, 2 if isinstance(container, dict) else 0


def _comment_token(text: str, column: int = 0):
    """Build a synthetic ``CommentToken`` whose mark implements ``StreamMark`` equality."""
    from ruamel.yaml.error import StreamMark
    from ruamel.yaml.tokens import CommentToken

    return CommentToken(text, StreamMark(None, 0, 0, column), None)


def _detach_shared_token(root, token) -> None:
    """Clear every reference to *token* under *root* (``ca.items``, ``ca.comment``, ``ca.end``),
    so taking or replacing a comment on an anchor never duplicates it onto aliases."""
    seen: set[int] = set()

    def _walk(node) -> None:
        if id(node) in seen:
            return
        seen.add(id(node))
        if hasattr(node, "ca"):
            for k, slots in list(node.ca.items.items()):
                if any(s is token for s in slots):
                    node.ca.items[k] = [None if s is token else s for s in slots]
            if node.ca.comment:
                for idx, s in enumerate(node.ca.comment):
                    if s is token:
                        node.ca.comment[idx] = None
            if node.ca.end:
                node.ca.end = [s for s in node.ca.end if s is not token]
        if isinstance(node, dict):
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)

    _walk(root)


def _comment_lines(tokens) -> str:
    """The text of whole-line comment *tokens*, as written."""
    return "".join(" " * token.column + token.value for token in tokens or ())


def _take_following(container, key, *, root=None) -> str:
    """Detach and return the lines after *container[key]*; its own end-of-line comment stays."""
    if _is_alias(container, key):
        return ""
    node, k, slot = _entry_tail(container, key)
    end = ""
    if node is not container and node.ca.end:
        # Keep an EOL comment on an empty last list item (`-  # note`), which sits on the item's line in ca.end.
        item_at = (node.lc.data or {}).get(k)
        item_line = item_at[0] if item_at else None
        kept, taken = [], []
        for tok in node.ca.end:
            mark = tok.start_mark
            if (
                not taken
                and item_line is not None
                and getattr(mark, "name", None) is not None
                and getattr(mark, "line", None) == item_line
            ):
                kept.append(tok)
            else:
                taken.append(tok)
        end, node.ca.end = _comment_lines(taken), kept
    slots = node.ca.items.get(k)
    token = slots[slot] if slots else None
    if token is None:
        return end
    own, _, rest = ("", "", _comment_lines([token])) if _is_block_text(node[k]) else token.value.partition("\n")
    if rest:
        _detach_shared_token(root if root is not None else container, token)
        if own.strip():
            slots = node.ca.items.setdefault(k, [None, None, None, None])
            slots[slot] = _comment_token(own + "\n", getattr(token.start_mark, "column", 0))
    return rest + end


def _give_following(container, key, rest: str) -> None:
    """Re-attach lines taken by :func:`_take_following` after *container[key]*."""
    if not rest:
        return
    if _is_alias(container, key):
        container.ca.end = (container.ca.end or []) + [_comment_token(rest)]
        return
    node, k, slot = _entry_tail(container, key)
    if node is not container and node.ca.end:
        node.ca.end.append(_comment_token(rest))
        return
    if isinstance(node, list) and getattr(getattr(node[k], "anchor", None), "value", None):
        target = container[key] if isinstance(container[key], list) and hasattr(container[key], "ca") else node
        target.ca.end = (target.ca.end or []) + [_comment_token(rest)]
        return
    slots = node.ca.items.setdefault(k, [None, None, None, None])
    token = slots[slot]
    if token is None:
        if not _is_block_text(node[k]):
            rest = "\n" + rest
        elif node[k].endswith("\n\n"):  # ``|+`` text takes in the blank lines after it
            rest = rest.lstrip("\n")
        slots[slot] = _comment_token(rest) if rest else None
    else:
        combined = token.value + ("" if token.value.endswith("\n") else "\n") + rest
        slots[slot] = _comment_token(combined, getattr(token.start_mark, "column", 0))


def _rt_remove(container, key, *, root=None) -> str:
    """Remove ``container[key]``; the lines around it move to the previous sibling, or to the next
    sibling's pre-key comment slot when removing the first key. ruamel files the lines *above* a key
    on the key itself when an inline, empty or null value precedes it."""
    rest = _take_following(container, key, root=root)
    keys = list(container) if isinstance(container, dict) else list(range(len(container)))
    idx = keys.index(key)
    del container[key]
    if isinstance(container, dict):
        slots = container.ca.items.pop(key, None)
        rest = _comment_lines(slots and slots[1]) + rest
    if not rest:
        return ""
    if isinstance(container, dict):
        target = None
        if idx > 0 and _is_alias(container, keys[idx - 1]) and idx + 1 < len(keys):
            target = keys[idx + 1]
        elif idx == 0 and container:
            target = next(iter(container))
        if target is not None:
            slots = container.ca.items.setdefault(target, [None, None, None, None])
            slots[1] = [_comment_token(rest)] + (slots[1] or [])
            return ""
    if idx > 0:
        _give_following(container, keys[idx - 1], rest)
        return ""
    return rest


def _clear_shared_alias_comments(container, key) -> None:
    """Detach ruamel's shared anchor comment slots from *container[key]* when an alias is replaced."""
    if not hasattr(container, "ca"):
        return
    slots = container.ca.items.get(key)
    if not slots:
        return
    if isinstance(container, dict):
        container.ca.items[key] = [slots[0], slots[1], None, None]
    elif isinstance(container, list):
        container.ca.items[key] = [None, slots[1], slots[2], slots[3]]


def _rt_assign(container, key, value, *, root=None) -> None:
    """``container[key] = value`` in a round-trip tree. The lines that *followed* the old value
    (or the old last key when appending a new key) are the next section's banner/description, so
    they move onto the new tail instead of being dropped or stranded inside an expanded
    collection. (Lines above an emptied value's entries are placed by the dump itself:
    ``hermes_yaml._move_comments_above_empty_values``.)"""
    tree = root if root is not None else container
    in_dict = isinstance(container, dict) and key in container
    is_alias = in_dict and _is_alias(container, key)
    is_anchor = in_dict and not is_alias and bool(getattr(getattr(container[key], "anchor", None), "value", None))
    if key in container or isinstance(container, list):
        rest = _take_following(container, key, root=tree)
    elif container:
        rest = _take_following(container, next(reversed(container)), root=tree)
    else:
        rest = ""
    if is_anchor:
        slots = container.ca.items.get(key)
        if slots and slots[2] is not None:
            tok = slots[2]
            _detach_shared_token(tree, tok)
            container.ca.items.setdefault(key, [None, None, None, None])[2] = _comment_token(
                tok.value, getattr(tok.start_mark, "column", 0)
            )
    if isinstance(value, (dict, list)) and not hasattr(value, "ca"):
        value = _rt_value(value)
    container[key] = value
    if is_alias:
        _clear_shared_alias_comments(container, key)
    _give_following(container, key, rest)


def _same_yaml_data(a: Any, b: Any) -> bool:
    """Deep data equality: strict about ``True`` vs ``1``, ``.nan`` equal to itself, ``!!pairs``
    tuples equal to the lists they reload as, and tagged scalars (``!!str 123``, ``!custom x``)
    compared by tag and value, since ruamel's ``TaggedScalar`` has no ``==`` of its own."""
    from ruamel.yaml.comments import TaggedScalar

    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_yaml_data(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_same_yaml_data, a, b))
    if isinstance(a, TaggedScalar) and isinstance(b, TaggedScalar):
        return str(a.tag) == str(b.tag) and a.value == b.value
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    return a == b and isinstance(a, bool) is isinstance(b, bool)


def _reads_back_as(text: str, config: Any) -> bool:
    """Whether *text* loads as *config*. Hermes' own reader (C parser, ~3 ms on the 2.4k-line
    example config) settles nearly every write; only a disagreement pays for the exact oracle,
    the round-trip loader that produced *config* (~80 ms), which alone keeps tags like ``!!str``."""
    with suppress(yaml.YAMLError):  # e.g. an application tag only the round-trip loader knows
        if _same_yaml_data(yaml.safe_load(text) or {}, config):
            return True
    return _same_yaml_data(yaml.roundtrip_yaml().load(text) or {}, config)


def _serialize_roundtrip_yaml(path: Path, yaml_rt, config, *, extra_content: str | None = None) -> str:
    """Serialize *config* via *yaml_rt* and verify it reloads with identical values."""
    out = StringIO()
    yaml_rt.dump(config, out)
    text = out.getvalue() + (extra_content or "")
    try:
        faithful = _reads_back_as(text, config)
        problem = "the rewritten YAML reads back as different values"
    except yaml.YAMLError as exc:  # its mark would point into the rewritten text, not the user's file
        faithful, problem = False, f"the rewritten YAML does not parse ({type(exc).__name__})"
    if not faithful:
        # health: allow HX018 -- the config writer's round-trip YAML path; it leaves utils when the YAML helpers get an owner
        from hermes_cli.config_read_errors import _refuse_overwrite
        raise _refuse_overwrite(path, "would have been rewritten incorrectly", ValueError(problem),
                                "Make this change by editing the file directly.")
    return text


def _roundtrip_dump(path: Path, yaml_rt, config, *, extra_content: str | None = None) -> None:
    """Dump *config* to *path*, but only once the text is proven to read back as *config*.

    The round-trip emitter's comment handling has written files that no longer parse (#148524)
    and files that parse as different values (two list items fused into one string). Either way
    the file is the user's only copy of their settings, so it is never replaced by text that does
    not reload as exactly the data being saved."""
    text = _serialize_roundtrip_yaml(path, yaml_rt, config, extra_content=extra_content)
    _atomic_write(path, lambda f: f.write(text), prefix=f".{path.stem}_", mode=preserve_file_mode(path))


def _apply_roundtrip_key_op(config, key_path: str, *, delete: bool, value: Any = None) -> bool:
    """Apply one dotted-key set or unset to *config* (a ruamel ``CommentedMap``) in place.

    Returns whether *config* was mutated (``False`` when unsetting a missing key/parent).
    When ``delete=False`` and ``value is None``, stores an explicit YAML ``null``.
    """
    from ruamel.yaml.comments import CommentedMap
    # Honor escaped dots and prefer existing literal dotted keys (model IDs like ``glm-5.3``) over
    # blind splitting — same navigation as ``hermes config set``'s ``_set_nested``; otherwise
    # /model + TUI persistence wrote ``glm-5: {'3': ...}`` phantom siblings.
    # See #91607.
    # health: allow HX018 -- the config writer's round-trip YAML path; it leaves utils when the YAML helpers get an owner
    from hermes_cli.config import _greedy_literal_match, _split_key_path

    current = config
    parent = parent_key = None
    moved = ""
    keys = _split_key_path(key_path)
    i = 0
    while True:
        remaining = keys[i:]
        seg, consumed = _greedy_literal_match(dict(current), remaining) or (remaining[0], 1)
        if i + consumed == len(keys):
            if delete:
                if seg not in current:
                    return False
                rest = _rt_remove(current, seg, root=config)
                if not current and parent is not None:
                    # Removing the last child empties the parent in place, which dumps as
                    # ``key:  # note`` / ``{}`` at column 0 (#148524); a fresh node keeps it valid.
                    _rt_assign(parent, parent_key, CommentedMap(), root=config)
                    _give_following(parent, parent_key, rest)
            else:
                if seg in current and _same_yaml_data(current[seg], value):
                    return False
                _rt_assign(current, seg, value, root=config)
                _give_following(current, seg, moved)
            return True
        next_value = current.get(seg)
        if not isinstance(next_value, CommentedMap) or not next_value:
            if delete:
                return False  # nothing to remove under a missing/scalar/empty parent
            if seg in current:
                moved += _take_following(current, seg, root=config)
            elif current:
                moved += _take_following(current, next(reversed(current)), root=config)
            next_value = CommentedMap()
            current[seg] = next_value
        parent, parent_key = current, seg
        current = next_value
        i += consumed


def atomic_roundtrip_yaml_patch(
    path: str | Path,
    *,
    set_keys: Mapping[str, Any] | None = None,
    unset_keys: Iterable[str] = (),
) -> None:
    """Apply a batch of dotted-key sets and unsets in ONE comment-preserving atomic YAML write.

    Unlike :func:`atomic_roundtrip_yaml_update`, ``None`` in *set_keys* writes an explicit YAML
    ``null``; keys in *unset_keys* are deleted. No-op batches (empty, all target values already
    equal, or delete-only against a missing file) skip rewriting the file so inode/mtime stay
    untouched and file watchers are not woken needlessly.
    """
    sets = dict(set_keys) if set_keys else {}
    unsets = tuple(unset_keys)
    if not sets and not unsets:
        return
    path = Path(path)
    if not sets and not path.exists():
        return
    from hermes_constants import mkdir_under_hermes_home

    mkdir_under_hermes_home(path.parent)
    yaml_rt, config = _roundtrip_load(path)
    changed = False
    for key_path, value in sets.items():
        changed = _apply_roundtrip_key_op(config, key_path, delete=False, value=value) or changed
    for key_path in unsets:
        changed = _apply_roundtrip_key_op(config, key_path, delete=True) or changed
    if not changed and path.exists():
        return
    _roundtrip_dump(path, yaml_rt, config)


def atomic_roundtrip_yaml_update(path: str | Path, key_path: str, value: Any) -> None:
    """Update one dotted YAML key while preserving comments, ordering, quoting and Unicode.

    Narrower than :func:`atomic_yaml_write` on purpose: for user-edited config files where a
    single setting mutation must not disturb the rest. Still writes via temp file + atomic replace.
    ``value=None`` removes the key (a ``key: null`` leftover reads as absent everywhere but
    litters the file and diverges from whole-document writers that drop the key).
    """
    if value is None:
        atomic_roundtrip_yaml_patch(path, unset_keys=(key_path,))
    else:
        atomic_roundtrip_yaml_patch(path, set_keys={key_path: value})


# ruamel's round-trip dumper resolves plain scalars under YAML 1.2, where only true/false/null are
# reserved — so a str like "off" or "yes" is emitted unquoted. Every other config reader here
# (PyYAML, yaml.safe_load sites) parses under YAML 1.1, where on/off/yes/no are booleans: an
# unquoted ``approvals.mode: off`` would silently round-trip back as ``False``.
_YAML11_AMBIGUOUS_WORDS = frozenset({"y", "n", "yes", "no", "true", "false", "on", "off", "null", "~"})


def _rt_value(value: Any) -> Any:
    """Plain Python value → ruamel node: YAML 1.1-ambiguous strings force-quoted at every depth
    (a bare ``off`` inside a list reads back as ``False`` just like one at the top level)."""
    from ruamel.yaml.comments import CommentedMap, CommentedSeq
    from ruamel.yaml.scalarstring import DoubleQuotedScalarString

    if isinstance(value, dict):
        node = CommentedMap()
        for k, v in value.items():
            node[k] = _rt_value(v)
        return node
    if isinstance(value, (list, tuple)):
        return CommentedSeq(_rt_value(v) for v in value)
    if isinstance(value, str) and value.lower() in _YAML11_AMBIGUOUS_WORDS:
        return DoubleQuotedScalarString(value)
    return value


def atomic_roundtrip_yaml_save(path: str | Path, new_state: dict, *,
                               extra_content_on_create: str | None = None) -> None:
    """Persist a full config-state dict while preserving comments and ordering.

    THE on-disk primitive for ``config.yaml`` (production callers reach it through
    ``hermes_cli.config.atomic_config_write`` or ``atomic_config_replace``): the document is
    loaded through ruamel round-trip mode and *new_state* is merged onto it, so comments, key order, quotes, blank
    lines and readable Unicode survive. Only nodes whose value actually changed are reassigned;
    an untouched scalar or list keeps its inline comments and formatting. Keys absent from
    *new_state* are deleted ("explicit absence": ``cfg.pop(k)`` + save removes ``k`` from disk).
    ``extra_content_on_create`` (commented example blocks) is appended only when the file is
    being created — re-appending it on every rewrite is how the stock boilerplate replaced
    users' own comments (#92554).
    """
    from ruamel.yaml.comments import CommentedMap, CommentedSeq
    # health: allow HX018 -- the config writer's round-trip YAML path; it leaves utils when the YAML helpers get an owner
    from hermes_cli.config import require_readable_config_before_write
    # health: allow HX018 -- the config writer's round-trip YAML path; it leaves utils when the YAML helpers get an owner
    from hermes_cli.config_read_errors import _refuse_empty_read_overwrite

    path = Path(path)
    from hermes_constants import mkdir_under_hermes_home

    mkdir_under_hermes_home(path.parent)
    require_readable_config_before_write(path)
    creating = not path.exists() or not path.read_text(encoding="utf-8").strip()
    yaml_rt, existing = _roundtrip_load(path)
    _refuse_empty_read_overwrite(path, new_state, existing, new_state)

    def _unchanged(current: Any, value: Any) -> bool:
        # ``True == 1`` in Python; a bool↔int flip is a real change for YAML readers.
        return current == value and isinstance(current, bool) is isinstance(value, bool)

    def _merge_seq(dst: CommentedSeq, src: list) -> None:
        # Element-wise so appending/editing one entry keeps the comments on its siblings.
        rest = _take_following(dst, len(dst) - 1, root=existing) if len(src) != len(dst) else ""
        for i, value in enumerate(src):
            if i < len(dst):
                _merge_item(dst, i, value)
            else:
                dst.append(_rt_value(value))
        del dst[len(src):]
        _give_following(dst, len(src) - 1, rest)

    # A full-state edit may give two references to one YAML anchor different
    # values. Keep the original with its comments for the later reference.
    anchors = {}

    def _merge_item(dst, key, value) -> None:
        current = dst[key]
        if isinstance(current, (CommentedMap, CommentedSeq)) and current.yaml_anchor():
            if id(current) not in anchors:
                anchors[id(current)] = value
            else:
                first = anchors[id(current)]
                if first is not value and not _same_yaml_data(first, value):
                    dst[key] = _rt_value(value)
                    _clear_shared_alias_comments(dst, key)
                    return
        # Merge in place only while the collection stays non-empty. ruamel keeps the comment ahead
        # of the first entry (``key:  # note``) on the node itself and dumps an emptied node as that
        # comment, a line break, then ``[]``/``{}`` at column 0 (#148524); an empty ``{}`` filled
        # in place stays flow-style around block entries. A fresh node dumps cleanly either way.
        if value and current and isinstance(value, dict) and isinstance(current, CommentedMap):
            _merge(current, value)
        elif value and current and isinstance(value, list) and isinstance(current, CommentedSeq):
            _merge_seq(current, value)
        elif not _unchanged(current, value):
            _rt_assign(dst, key, _rt_value(value), root=existing)
        # else: unchanged — keep the existing node and the comments/quoting attached to it

    def _merge(dst: CommentedMap, src: dict) -> None:
        for key, value in src.items():
            if key in dst:
                _merge_item(dst, key, value)
            else:
                _rt_assign(dst, key, _rt_value(value), root=existing)
        for key in [k for k in dst if k not in src]:
            _rt_remove(dst, key, root=existing)

    _merge(existing, new_state)
    _roundtrip_dump(path, yaml_rt, existing, extra_content=extra_content_on_create if creating else None)


def atomic_roundtrip_yaml_create_exclusive(path: str | Path, new_state: dict) -> bool:
    """Create *path* (following a symlink to its target) with *new_state* only if absent; return whether created."""
    from hermes_constants import mkdir_under_hermes_home
    from utils.atomic_rename import publish_file_exclusive

    path = Path(path)
    is_link = os.path.islink(path)
    dest = Path(_publish_path(str(path)))
    if not is_link:
        mkdir_under_hermes_home(dest.parent)
    yaml_rt = yaml.roundtrip_yaml()
    doc = _rt_value(new_state)
    text = _serialize_roundtrip_yaml(dest, yaml_rt, doc)
    fd, tmp_path = tempfile.mkstemp(dir=str(dest.parent), prefix=f".{dest.stem}_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        restore_file_mode(Path(tmp_path), default_new_file_mode())
        return publish_file_exclusive(tmp_path, str(dest))
    finally:
        with suppress(OSError):
            os.unlink(tmp_path)


def safe_json_loads(text: str, default: Any = None) -> Any:
    """Parse JSON, returning *default* on any parse error (a too-deeply nested body included)."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
        return default


def fast_safe_load(stream: Any) -> Any:
    """Use the shared safe reader (which selects ruamel's C parser when available)."""
    return yaml.safe_load(stream)


_YAML_FILE_CACHE: dict = {}
_YAML_FILE_CACHE_LOCK = threading.Lock()


def load_yaml_file_readonly(path: str | Path) -> Any:
    """``fast_safe_load`` of a file, re-parsed only when its :func:`file_cache_version` changes.

    Returns the cached object itself — callers must never mutate it. Parse errors propagate and
    are not cached; a missing file raises ``FileNotFoundError`` like ``open`` does."""
    path = Path(path)
    sig = file_cache_version(path)
    key = str(path)
    # Lock-free read: a single dict lookup is atomic under the GIL, and two racers parsing the same file
    # produce the same value for the same signature, so last-writer-wins is safe. Only the store locks, which
    # keeps the hot hit path (the gateway's watcher hits it ~590x/min) off a process-global mutex.
    cached = _YAML_FILE_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1]
    with open(path, encoding="utf-8") as f:
        data = fast_safe_load(f)
    with _YAML_FILE_CACHE_LOCK:
        _YAML_FILE_CACHE[key] = (sig, data)
    return data
