"""In-process write primitives for the local POSIX backend.

``write_file`` asked the backend shell three questions per write (pre-write probe, atomic write,
sha256 verification): three ``bash`` spawns, ~100 ms on a warm host before any real work.  On the
local POSIX backend the file is on this host, so ``ShellFileOperations`` answers them here instead,
under the same gate as the native read path (``_native_read_enabled``; ``HERMES_NATIVE_FILE_READ=0``
turns both off).  Semantics mirror the shell scripts they replace; anything they cannot answer
(a FIFO, a device, an unexpected error) returns None and the caller takes the shell path.
"""
import contextlib
import errno
import hashlib
import os
import secrets
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping, Optional, Sequence

from hermes_platform.host.filesystems import is_mount_point

_UTF8_BOM = b"\xef\xbb\xbf"
# What both write lanes say after a directory target's path.
DIRECTORY_TARGET_ERROR = "is a directory, not a file. Pass the path of a file inside it."
# What both write lanes say after the path of a file its owner made read-only.
READ_ONLY_TARGET_ERROR = ("is marked read-only and was not changed. If the user wants it edited, "
                          "make it writable with `chmod u+w` and try again.")
# The shell writer's temp ($tmp) already has the mode of the target ($t), so `cat` would fail on it and name the
# temp, not the file.
READ_ONLY_SHELL_CHECK = ("[ -O \"$t\" ] && [ ! -w \"$tmp\" ] && { printf 'Permission denied: %s %s' \"$t\" "
                         f"'{READ_ONLY_TARGET_ERROR}'; exit 1; }}; ")
# What both write lanes say when the target's folder takes no new file: the writer's temp is not the caller's path.
FOLDER_TARGET_ERROR = "no file can be created in its folder"
NO_TEMP_SHELL_ERROR = ("[ -n \"$tmp\" ] || { [ -w \"$d\" ] || printf 'Permission denied: '; "
                       f"printf '%s (%s %s)' \"$t\" '{FOLDER_TARGET_ERROR}' \"$d\"; exit 1; }}; ")
# A file this user may write can sit where nothing may replace it: a folder that takes no new file, or a file mounted on
# its own (`docker run -v f:/work/f`). The shell writer then stages the content in the temp folder and copies it over.
STAGE_ELSEWHERE_SHELL = ("[ -n \"$tmp\" ] || [ -w \"$d\" ] || [ ! -f \"$t\" ] || [ ! -w \"$t\" ] || "
                         "tmp=\"$(mktemp \"${TMPDIR:-/tmp}/.hermes-copy.XXXXXX\" 2>/dev/null || true)\"; ")
# In place only for a staged copy or a swap refused for these reasons (``_REFUSED``, in the C locale; the message also
# names files, so only its end is compared). The original is saved first: a copy that stops half-way must not lose it.
SWAP_SHELL = (
    'r=copy; case "${tmp##*/}" in .hermes-copy.*) ;; '
    '*) r="$(LC_ALL=C mv -f "$tmp" "$t" 2>&1)" && r= || r="${r:-$t could not be replaced}";; esac; '
    'case "$r" in "") ;; '
    'copy|*": Permission denied"|*": Operation not permitted"|*": Device or resource busy"|*": Resource busy"'
    '|*": Read-only file system") '
    '{ [ -f "$t" ] && [ -w "$t" ]; } || { printf "%s" "$r"; exit 1; }; '
    'old="$(mktemp "${TMPDIR:-/tmp}/.hermes-old.XXXXXX")"; '
    """trap 'rm -f "$tmp" "$old"' EXIT; """
    'cat "$t" > "$old"; '
    'if ! cat "$tmp" > "$t"; then if cat "$old" > "$t"; then printf "%s: write failed, original restored" "$t"; '
    """else trap 'rm -f "$tmp"' EXIT; printf "%s may be damaged, original saved at %s" "$t" "$old"; fi; exit 1; fi; """
    'rm -f "$tmp" "$old";; '
    '*) printf "%s" "$r"; exit 1;; esac; ')


def _open_regular(path: str) -> Optional[int]:
    """fd of ``path`` when it is a regular file; None when missing; raises ``_NotRegular`` otherwise.
    One lookup with O_NONBLOCK, judged by fstat: a FIFO swapped in never blocks this thread."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise _NotRegular(path)
    return fd


class _NotRegular(OSError):
    pass


def probe(path: str, want_text: bool) -> Optional[tuple[bool, Optional[bytes]]]:
    """``(has_bom, body)`` for a write target: ``body`` is the whole file when ``want_text`` else its
    first 4 KB (the line-ending sample); ``(False, None)`` when the file is missing; None = ask the shell."""
    try:
        fd = _open_regular(path)
        if fd is None:
            return False, None
        with open(fd, "rb") as fh:
            data = fh.read() if want_text else fh.read(4096)
    except OSError:
        return None
    return data.startswith(_UTF8_BOM), data


def read_capped(path: str, limit: int) -> Optional[bytes]:
    """Read in a child: closing even a hard link here could release our SQLite locks."""
    if not os.path.isabs(path):
        return None
    try:
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= limit:
            return None
        # One extra byte detects growth. Fall back to the backend on any size change.
        data = subprocess.check_output(
            ["/usr/bin/head", "-c", str(st.st_size + 1), "--", path],
            stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, env={"LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return data if len(data) == st.st_size else None


def write_refusal(path: str, moved: Sequence[str] = ()) -> Optional[str]:
    """Why ``atomic_write`` will not replace the file at ``path``, or None. ``moved``: the paths a patch moves it
    from first, oldest first. Its owner and mode are read there; the folder it ends up in decides the rest.

    Only the owner's own read-only mark counts. A file someone else owns (a container's leftover in the user's
    project) carries no such wish, so it is replaced wherever the folder lets this user replace it."""
    source = moved[0] if moved else path
    try:
        st, writable = os.stat(source), os.access(source, os.W_OK)
        me = os.geteuid()  # windows-footgun: ok (this writer runs on POSIX only)
        if st.st_uid == me and not writable and not st.st_mode & stat.S_IWUSR:
            return f"Permission denied: {source} {READ_ONLY_TARGET_ERROR}"
        if writable and not moved:
            return None
        # Asked here so a multi-file patch learns it before its first change, not from the failed rename.
        folders = [next(folder for folder in Path(entry_path(name)).parents if folder.is_dir())
                   for name in (*moved, path if moved else os.path.realpath(path))]
        parent = os.stat(folders[-1])
        copied = me != 0 and len({os.stat(folder).st_dev for folder in folders}) > 1  # `mv` leaves this user's copy
        if copied and not st.st_mode & stat.S_IWUSR:
            return f"Permission denied: {path} stays read-only after this move. Move it first, then `chmod u+w` it."
        created = folders[-1] != Path(entry_path(path if moved else os.path.realpath(path))).parent  # by the patch: this user's
        sticky = parent.st_mode & stat.S_ISVTX and not created and not copied and me not in (0, st.st_uid, parent.st_uid)
        read_only_mount = not writable and (st.st_uid == me or os.statvfs(source).f_flag & os.ST_RDONLY)
        if (sticky or read_only_mount or not os.access(folders[-1], os.W_OK | os.X_OK)
                or not moved and is_mount_point(os.path.realpath(path))):
            return f"{os.strerror(errno.EACCES)}: {path}"
    except OSError:
        pass  # missing, or in a folder this user cannot enter: the write itself reports it
    return None


def move_source_refusal(path: str) -> Optional[str]:
    """Moving an existing entry needs permission to remove it, independent of the later edit."""
    folder = os.path.dirname(entry_path(path))
    try:
        source = os.lstat(path)
        parent = os.stat(folder)
    except OSError:
        return None  # an earlier operation may be creating this entry
    sticky = parent.st_mode & stat.S_ISVTX and os.geteuid() not in (0, source.st_uid, parent.st_uid)  # windows-footgun: ok (POSIX native only)
    if sticky or not os.access(folder, os.W_OK | os.X_OK) or is_mount_point(entry_path(path)):
        return f"{os.strerror(errno.EACCES)}: {path}"
    return None


def entry_path(path: str) -> str:
    """The directory entry ``path`` names: links in its folder are followed, a link at ``path`` itself is not."""
    return os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))


def uses_changed_link(path: str, links: Mapping[str, bool]) -> bool:
    """Whether ``path`` is, lies below, or reaches its file through one of ``links``: the entries where a patch put a
    link (True) or took one away (False; what the patch puts there next is no longer that link)."""
    entry = entry_path(path)
    if entry in links:
        return links[entry]
    for _ in range(40):  # Linux follows no more links than this
        if entry in links or any(placed and entry.startswith(link + os.sep) for link, placed in links.items()):
            return True
        if not os.path.islink(entry):
            break
        entry = entry_path(os.path.join(os.path.dirname(entry), os.readlink(entry)))
    return False


_REFUSED = (errno.EACCES, errno.EPERM, errno.EBUSY, errno.EROFS)  # the file cannot be replaced; it may still be writable


def _overwrite(target: str, data: bytes) -> None:
    with open(target, "r+b") as fh:
        fh.write(data)
        fh.truncate()


def _write_in_place(target: str, data: bytes, refused: OSError) -> None:
    """Write into ``target`` itself when it cannot be replaced (``refused``) but this user may write it. Not atomic,
    so the old content is put back if the new one does not fit."""
    if refused.errno not in _REFUSED or not os.path.isfile(target) or not os.access(target, os.W_OK):
        raise refused
    old = Path(target).read_bytes()
    try:
        _overwrite(target, data)
    except OSError as e:
        try:
            _overwrite(target, old)
        except OSError:
            fd, saved = tempfile.mkstemp(prefix=".hermes-old.")
            with os.fdopen(fd, "wb") as fh:
                fh.write(old)
            raise OSError(e.errno, f"{e.strerror or e}; the file may be damaged, original saved at {saved}") from e
        raise


def atomic_write(path: str, data: bytes) -> Optional[str]:
    """Replace ``path`` with ``data`` atomically; None on success, else an error message.

    Same contract as the shell script: a symlink target is written through (the link survives),
    parent directories are created, the temp file lives in the target's directory so the rename is
    atomic, an existing target's mode is kept and a new one gets the umask default (``O_CREAT`` with
    0o666 applies the process umask itself), and the temp is removed on every failure.

    The temp holds its final mode before the first byte lands: an existing target's temp is created
    0o600 and ``fchmod``-ed to the target's mode, so a private file's new contents are never readable
    through a wider temp (the shell script's ``mktemp`` 0600 temp gave the same guarantee).

    A rename needs only the directory's permission, so a file its owner made read-only is refused first
    (``write_refusal``). The reverse, a writable file that cannot be replaced, is written in place."""
    target = os.path.realpath(path) if os.path.islink(path) else path
    if os.path.isdir(target):
        return f"{target} {DIRECTORY_TARGET_ERROR}"
    parent = os.path.dirname(target) or "."
    try:
        os.makedirs(parent, exist_ok=True)
        try:
            st = os.stat(target)
            mode: Optional[int] = stat.S_IMODE(st.st_mode)
            if st.st_uid != os.geteuid():  # windows-footgun: ok (this writer runs on POSIX only)
                mode |= stat.S_IWUSR  # the replacement is this user's own, and they never marked it read-only
        except FileNotFoundError:
            mode = None
        if refusal := write_refusal(target):
            return refusal
    except OSError as e:
        return f"{e.strerror or e}: {e.filename or target}"
    tmp = os.path.join(parent, f".hermes-tmp.{secrets.token_hex(6)}")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
                     0o666 if mode is None else 0o600)
    except OSError as e:
        try:
            return _write_in_place(target, data, e)
        except OSError as failed:
            return f"{failed.strerror or failed}: {target}" + (f" ({FOLDER_TARGET_ERROR} {parent})" if failed is e else "")
    try:
        if mode is not None:
            try:
                os.fchmod(fd, mode)  # before any content: the bytes never sit in a wider file
            except OSError:
                pass  # best effort, as in the shell script (the temp then stays 0o600)
        with open(fd, "wb") as fh:
            fh.write(data)
        try:
            os.replace(tmp, target)
        except OSError as e:
            _write_in_place(target, data, e)
            os.unlink(tmp)
    except OSError as e:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        return f"{e.strerror or e}: {e.filename or target}"
    return None


def sha256_of(path: str) -> Optional[str]:
    """Hex sha256 of the regular file at ``path``; None when it cannot be read natively."""
    try:
        fd = _open_regular(path)
        if fd is None:
            return None
        digest = hashlib.sha256()
        with open(fd, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


__all__ = ["DIRECTORY_TARGET_ERROR", "READ_ONLY_TARGET_ERROR", "atomic_write", "entry_path", "probe", "read_capped", "sha256_of", "uses_changed_link", "write_refusal"]
