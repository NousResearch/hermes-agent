"""Durable same-device filesystem operations."""

import hashlib
import os
import shutil
import stat
import sys
from pathlib import Path
from typing import BinaryIO


def chmod_durable(path: Path, mode: int) -> None:
    """Keep the descriptor open across a change that may revoke our own read access."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except PermissionError:
        # An owner may change permissions even when unable to open the entry.
        path.chmod(mode, follow_symlinks=False)
        if not os.access(path, os.R_OK):
            fsync_dir(path.parent)
            return
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if stat.S_IMODE(os.fstat(fd).st_mode) != mode:
            os.fchmod(fd, mode)
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_file(path: Path) -> None:
    """Flush data; Windows cannot flush read-only handles or open a read-only file for write."""
    try:
        handle = path.open('r+b' if os.name == 'nt' else 'rb')
    except PermissionError:
        if os.name == 'nt' and not os.access(path, os.W_OK):
            return
        raise
    with handle:
        os.fsync(handle.fileno())


def fsync_dir(path: Path) -> None:
    """Flush directory entries on platforms with directory descriptors."""
    if os.name != 'nt':
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def create_private_file(path: Path) -> None:
    """Set exact owner permissions even under a umask masking owner bits."""
    path.touch(mode=0o600, exist_ok=False)
    if os.name != 'nt':
        path.chmod(0o600)


def _mkdir_private(path: Path) -> None:
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        if not path.is_dir():
            raise
    else:
        if os.name != 'nt':
            path.chmod(0o700)
        fsync_dir(path.parent)


def mkdir(path: Path) -> None:
    """Durably create each missing ancestor, private to the current user."""
    if not path.is_dir():
        mkdir(path.parent)
        _mkdir_private(path)


def private_directory(path: Path, *, create: bool = True) -> None:
    """Check every engine-owned ancestor, but never impose modes on a user-data parent."""
    owned = False
    for part in (*reversed(path.parents), path):
        owned |= part.name.casefold() == '.upgrade' or part.name.casefold().startswith('.hermes-upgrade-')
        if not owned:
            continue
        try:
            st = part.lstat()
        except FileNotFoundError:
            if not create:
                return
            _mkdir_private(part)
            st = part.lstat()
        if not stat.S_ISDIR(st.st_mode) or (os.name != 'nt' and (
            st.st_uid != os.geteuid() or st.st_mode & 0o077
        )):
            raise PermissionError(f'not a private upgrade directory: {part}')


def sha256_file(path: Path) -> str:
    """Hash file bytes without loading the complete file into memory."""
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _read_block(stream: BinaryIO, src: Path) -> bytes:
    """A failed read names ``src``, as a failed open does; a failed write of the copy names nothing."""
    try:
        return stream.read(1024 * 1024)
    except OSError as exc:
        if exc.filename is None:
            exc.filename = os.fspath(src)
        raise


def copy_file(src: Path, dst: Path, *, writable: bool = False, fingerprint: bool = False,
              max_mode: int = 0o7777) -> str | None:
    """Durable independent copy. Optionally hash the pre-image during transfer."""
    mkdir(dst.parent)
    mode = stat.S_IMODE(src.stat().st_mode)
    if writable:
        mode |= stat.S_IWUSR
    mode &= max_mode
    digest = hashlib.sha256() if fingerprint else None
    with src.open('rb') as a, os.fdopen(os.open(dst, os.O_CREAT | os.O_EXCL | os.O_WRONLY |
                                                getattr(os, 'O_BINARY', 0), mode), 'wb') as b:
        if os.name != 'nt':
            os.fchmod(b.fileno(), mode)
        cloned = False
        if sys.platform.startswith('linux'):
            import fcntl

            try:
                fcntl.ioctl(b, 0x40049409, a.fileno())  # FICLONE
                cloned = True
            except OSError:
                pass
        # A reflink copies no userspace bytes. Hash the source once in that
        # case, otherwise hash each buffer we already have to transfer.
        while (digest is not None or not cloned) and (block := _read_block(a, src)):
            if digest is not None:
                digest.update(block)
            if not cloned:
                b.write(block)
        b.flush()
        if os.name != 'nt':
            os.fchmod(b.fileno(), mode)
        os.fsync(b.fileno())
    fsync_dir(dst.parent)
    return digest.hexdigest() if digest is not None else None


def copy_tree(src: Path, dst: Path) -> None:
    """Copy a directory pre-image without dereferencing any of its links."""
    mkdir(dst.parent)
    shutil.copytree(src, dst, symlinks=True, copy_function=lambda a, b: copy_file(Path(a), Path(b)))
    for directory, _, _ in dst.walk(top_down=False):
        fsync_dir(directory)
    fsync_dir(dst.parent)


def existing_parent(p: Path) -> Path:
    """Find the existing location that determines the device of a future entry."""
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def same_filesystem(a: Path, b: Path) -> bool:
    """Compare devices even when a destination's final components do not yet exist."""
    return existing_parent(a).stat().st_dev == existing_parent(b).stat().st_dev


def replace(src: Path, dst: Path) -> None:
    """Rename atomically and sync both affected directories; never emulate a cross-device rename."""
    mkdir(dst.parent)
    os.replace(src, dst)  # noqa: PTH105 -- the engine's specified rename primitive
    fsync_dir(dst.parent)
    if src.parent != dst.parent:
        fsync_dir(src.parent)


def _retry_readonly(path: Path, error: BaseException) -> None:
    """Windows only: retry unlink of a private, unshared read-only pre-image."""
    if not isinstance(error, PermissionError) or not any(
        p.name == '.upgrade' or p.name.startswith('.hermes-upgrade-') for p in path.parents
    ) or path.parent.resolve(strict=True) != path.parent:
        raise error
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & stat.S_IWUSR:
        raise error
    path.chmod(stat.S_IWRITE, follow_symlinks=False)
    path.unlink()


def discard_tree(path: Path) -> None:
    """Forced removal of later changes: also opens owner-restricted directories and unlinks
    sockets, FIFOs and devices. Never follows a link; entries of other owners still fail."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISDIR(info.st_mode):
        if os.name != 'nt':
            pending = [path]
            while pending:
                directory = pending.pop()
                mode = stat.S_IMODE(directory.lstat().st_mode)
                if mode & 0o700 != 0o700:
                    directory.chmod(mode | 0o700)
                pending.extend(p for p in directory.iterdir() if not p.is_symlink() and p.is_dir())
        remove_tree(path)
        return
    path.unlink()
    fsync_dir(path.parent)


def remove_tree(path: Path) -> None:
    """Durably remove a tree or a single entry; never follow its leaf symlink."""
    if path.is_symlink() or path.is_file():
        try:
            path.unlink()
        except PermissionError as exc:
            if os.name != 'nt':
                raise
            _retry_readonly(path, exc)
    elif path.is_dir():
        def retry(function, name, exc):
            if function is not os.unlink:
                raise exc
            _retry_readonly(Path(name), exc)

        shutil.rmtree(path, onexc=retry if os.name == 'nt' else None)
    else:
        return
    fsync_dir(path.parent)
