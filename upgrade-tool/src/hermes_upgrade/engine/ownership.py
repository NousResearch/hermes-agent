"""Ownership of installed entries, never of the work directories or pre-images."""

import errno
import os
import stat
import sys
from collections.abc import Callable
from pathlib import Path

from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.lib.fsx import fsync_dir, private_directory, remove_tree


def privileged() -> bool:
    """Whether the effective POSIX user has root privileges."""
    return os.name != 'nt' and os.geteuid() == 0


def stage_owners(ops: list) -> None:
    """Assign staged entries their final owner inside the workspace, before the commit intent;
    publication then only renames (the replay check in ``forward`` finds nothing to do)."""
    for op in ops:
        if op['kind'] in ('CREATE', 'REPLACE') and (owner := op.get('owner')):
            apply(Path(op['stage']), owner)


def owner_of(path: Path) -> tuple[int, int] | None:
    """Only a privileged POSIX invocation requests ownership changes."""
    if not privileged():
        return None
    info = path.lstat()
    return info.st_uid, info.st_gid


def apply(path: Path, owner: tuple[int, int]) -> None:
    """Set ownership durably and preserve set-id bits that chown can clear."""
    info = path.lstat()
    if (info.st_uid, info.st_gid) == tuple(owner):
        return
    flags = os.O_RDONLY | (os.O_DIRECTORY if stat.S_ISDIR(info.st_mode) else 0)
    fd = os.open(path, flags)
    try:
        os.chown(path, *owner)
        mode = stat.S_IMODE(info.st_mode)
        if stat.S_IMODE(os.fstat(fd).st_mode) != mode:
            os.fchmod(fd, mode)
        os.fsync(fd)
    finally:
        os.close(fd)


def _noreplace_function():
    """The platform's no-replacement rename, or None (looked up once)."""
    import ctypes

    try:
        libc = ctypes.CDLL(None, use_errno=True)
    except OSError:
        return None
    if sys.platform.startswith('linux') and hasattr(libc, 'renameat2'):
        at_fdcwd, rename_noreplace = -100, 1

        def call(src: bytes, dst: bytes) -> int:
            return libc.renameat2(at_fdcwd, src, at_fdcwd, dst, rename_noreplace)

        return call
    if sys.platform == 'darwin' and hasattr(libc, 'renamex_np'):
        rename_excl = 0x4

        def call(src: bytes, dst: bytes) -> int:
            return libc.renamex_np(src, dst, rename_excl)

        return call
    return None


_NOREPLACE: list = []


class NoReplaceUnavailable(UpgradeError):
    """The filesystem offers no exclusive (no-replacement) rename, so parents cannot be published safely."""


def rename_noreplace(src: Path, dst: Path) -> None:
    """Rename ``src`` to ``dst``; FileExistsError instead of replacing an entry that appeared there.

    POSIX rename(2) silently replaces an empty directory, so a directory another process created
    after any existence check would vanish. Windows rename never replaces. Linux and macOS use
    renameat2(RENAME_NOREPLACE) / renamex_np(RENAME_EXCL). Where neither exists, or the kernel or
    filesystem rejects the flag, publication is refused with NoReplaceUnavailable: a check followed
    by an ordinary rename is never used, because another process can create the directory between
    the two.
    """
    if os.name == 'nt':
        os.rename(src, dst)  # noqa: PTH104 -- never replaces an existing entry on Windows
        return
    if not _NOREPLACE:
        _NOREPLACE.append(_noreplace_function())
    function = _NOREPLACE[0]
    if function is None:
        raise NoReplaceUnavailable(f'no exclusive rename on this system; refusing to publish {dst}')
    import ctypes

    if function(os.fsencode(src), os.fsencode(dst)) == 0:
        return
    code = ctypes.get_errno()
    if code in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
        raise NoReplaceUnavailable(f'the filesystem of {dst} has no exclusive rename '
                                   f'({os.strerror(code)}); refusing to publish it')
    raise OSError(code, os.strerror(code), str(src), None, str(dst))  # EEXIST -> FileExistsError


def check_noreplace(probe: Path, target: Path) -> None:
    """Refuse before the commit intent where publishing parents would need a non-exclusive rename.

    ``probe`` is an engine-private, not yet existing path on the filesystem the missing parents of
    ``target`` will be published on; two directories are built there and one is renamed onto the other.
    """
    if os.name == 'nt':
        return
    remove_tree(probe)
    private_directory(probe)
    try:
        for name in ('a', 'b'):
            (probe / name).mkdir(mode=0o700)
            (probe / name).chmod(0o700)  # independent of the umask
        try:
            rename_noreplace(probe / 'a', probe / 'b')
        except FileExistsError:
            return
        except NoReplaceUnavailable as exc:
            raise NoReplaceUnavailable(
                f'cannot install the missing parent directories of {target}: its filesystem has no '
                'exclusive rename, and an ordinary rename could replace a directory another process '
                'creates at the same moment') from exc
        raise NoReplaceUnavailable(f'the no-replacement rename replaced a directory in {probe}')
    finally:
        remove_tree(probe)


def _in_place(path: Path, identity: list[int]) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISDIR(info.st_mode) and [info.st_dev, info.st_ino] == list(identity)


def install_parents(paths: list[str], owner: tuple[int, int] | None, scratch: Path,
                    record: Callable[[dict[str, list[int]]], None],
                    recorded: dict[str, list[int]] | None = None) -> None:
    """Install the missing write-ahead parents, never replacing or adopting another process's directory.

    ``paths`` lists the planned parents deepest first. The still-missing chain is built in the engine's
    private ``scratch`` (same filesystem; owned by ``owner`` when the invocation is privileged) and
    published with one no-replacement rename. Before each rename attempt ``record`` durably journals
    exactly the levels that rename would install (path -> [dev, ino]). A level that appeared in the
    meantime is kept as it is (never replaced, re-moded or re-owned) and the chain below it is
    published instead. When every attempt loses, an empty record follows: the newest record always
    names the parents this operation actually installed.

    ``recorded`` is the newest record of an earlier, interrupted invocation. When nothing is missing
    any more, its outcome was never journaled: the levels that still carry their recorded identity were
    published (the chain moved), the others never moved and another process's directory stands there;
    a settled record keeps only the former. Replay with levels still missing rebuilds the scratch chain
    and records again.
    """
    chain = [Path(value) for value in reversed(paths)]  # top first
    for path in chain:
        if path.resolve() != path:
            raise OSError(f'parent directory redirected: {path}')
    missing = [path for path in chain if not os.path.lexists(path)]
    if not missing:
        if recorded:
            settled = {name: identity for name, identity in recorded.items()
                       if _in_place(Path(name), identity)}
            if settled != recorded:
                record(settled)
        return
    remove_tree(scratch)
    private_directory(scratch)
    built = scratch
    identities: dict[str, list[int]] = {}
    for path in missing:
        built = built / path.name
        built.mkdir(mode=0o700)
        if os.name != 'nt':
            built.chmod(0o700)
        if owner is not None:
            apply(built, owner)
        fsync_dir(built.parent)
        info = built.lstat()
        identities[str(path)] = [info.st_dev, info.st_ino]
    source = scratch
    for level, path in enumerate(missing):
        source = source / path.name
        record({str(p): identities[str(p)] for p in missing[level:]})
        try:
            rename_noreplace(source, path)
        except FileExistsError:
            if stat.S_ISDIR(path.lstat().st_mode):
                continue  # another process's directory: keep it untouched, publish the rest below it
            raise
        fsync_dir(path.parent)
        break
    else:
        record({})  # every level lost to another process: this operation installed no parent
    remove_tree(scratch)


def restore_parents(paths: list[str], scratch: Path, record: Callable[[dict[str, list[int]]], None],
                    recorded: dict[str, list[int]] | None = None) -> None:
    """Undo side: recreate the missing ancestors a restore renames into, journaling what it made.

    Normally ``install_parents`` (write-ahead identities, exclusive rename). Where no exclusive rename
    exists the levels are made with mkdir, which never adopts an existing entry, and each identity is
    recorded right after; an interruption between the two leaves that empty directory in place
    rather than removing a directory of unknown origin.
    """
    try:
        install_parents(paths, None, scratch, record, recorded)
        return
    except NoReplaceUnavailable:
        remove_tree(scratch)
    made: dict[str, list[int]] = {}
    for value in reversed(paths):  # top first
        path = Path(value)
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            if stat.S_ISDIR(path.lstat().st_mode):
                continue  # another process's directory: used as it is, never recorded
            raise
        path.chmod(0o700)
        fsync_dir(path.parent)
        info = path.lstat()
        made[str(path)] = [info.st_dev, info.st_ino]
        record(dict(made))
    if not made:
        record({})
