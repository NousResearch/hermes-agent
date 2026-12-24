"""Installation discovery and the read/write boundary presented to steps."""

import codecs
import errno
import hashlib
import os
import re
import sqlite3
import stat
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import mkdtemp
from types import TracebackType
from typing import TYPE_CHECKING, Self

from hermes_upgrade.engine import access, dirmeta
from hermes_upgrade.engine.api import (
    EntryInfo,
    HomeView,
    ReadOnlyViewError,
    StoreCompanionError,
    StoreFamilyError,
    StoreLineage,
    UpgradeError,
    VerificationError,
)
from hermes_upgrade.engine.probes import outside
from hermes_upgrade.engine.stores import supported
from hermes_upgrade.lib.fsx import copy_file, private_directory, remove_tree, sha256_file

if TYPE_CHECKING:
    from hermes_upgrade.engine.staging import Overlay

SIDECARS = ("-wal", "-shm", "-journal")
# Whether SQLite resolves the links of a database path before it names the companions. Its unix VFS
# does (observed with 3.55.0 on Linux); its Windows VFS keeps them beside the link (observed with
# 3.50.4). Only linked_fault, View._name and the preflight ledger reader may ask.
RESOLVES_LINKS = os.name != 'nt'


class LinkedStoreError(UpgradeError, sqlite3.OperationalError):
    """A store reached through a link that must be left alone (``linked_fault``).

    Raised before the store is staged, probed or opened. It is the store's own failed opener, hence
    also an OperationalError: a pass that only gathers evidence treats it as an unreadable store.
    Where nothing handles it, the pair is refused before COMMIT_INTENT.
    """


class StoreUnreadableError(OSError):
    """An original SQLite family that could not be looked at or read (``original_read``).

    The type is given where the original is read. A failure of the tool's own copy of it keeps the type
    it has, whatever error code SQLite reports there.
    """


class StoreDeniedError(StoreUnreadableError, PermissionError):
    """``StoreUnreadableError`` for callers that tell a refused read from other errors."""


class StoreVanishedError(StoreUnreadableError, FileNotFoundError):
    """``StoreUnreadableError`` for callers that tell a missing file from other errors."""


# Failures of the tool's own process, whatever file they surface on.
_RESOURCES = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EROFS})


@contextmanager
def original_read(*paths: Path) -> Iterator[None]:
    """Raise ``StoreUnreadableError`` for an I/O error of this block, which only reads an original.

    ``paths``: the block also writes the tool's copy; only an error that names one of these originals
    counts (``copy_file`` names the file it could not read).
    """
    try:
        yield
    except StoreUnreadableError:
        raise
    except OSError as exc:
        named = isinstance(exc.filename, str | bytes) and Path(os.fsdecode(exc.filename)) in paths
        if exc.errno in _RESOURCES or (paths and not named):
            raise
        raise _unreadable(exc) from exc


def _unreadable(exc: OSError) -> StoreUnreadableError:
    kind = (StoreDeniedError if isinstance(exc, PermissionError) else
            StoreVanishedError if isinstance(exc, FileNotFoundError) else StoreUnreadableError)
    return (kind(*exc.args) if exc.errno is None else
            kind(exc.errno, exc.strerror, exc.filename, getattr(exc, 'winerror', None)))


def reserved(name: str) -> bool:
    """Hide engine workspaces even on case-insensitive filesystems."""
    return name.casefold() == ".upgrade" or name.casefold().startswith(".hermes-upgrade-")


def relative(rel: str, *, pattern: bool = False) -> PurePosixPath:
    """Validate migration input before following any actual filesystem links."""
    p = PurePosixPath(rel)
    if (
        p.is_absolute()
        or PureWindowsPath(rel).drive
        or "\\" in rel
        or ".." in p.parts
        or (not pattern and os.name == 'nt' and os.path.isreserved(rel))
        or any(reserved(n) for n in p.parts)
    ):
        raise ValueError(f"not a home-relative path: {rel!r}")
    return p


@dataclass(frozen=True, slots=True)
class Home:
    path: Path
    profile: str | None

    @property
    def id(self) -> str:
        """Stable logical id, independent of the installation location."""
        return "root" if self.profile is None else f"profile:{self.profile}"

    def resolve(self, rel: str) -> Path:
        """Follow original links, including external targets, except into reserved state."""
        p = (self.path / relative(rel)).resolve()
        if any(reserved(n) for n in p.parts):
            raise ValueError(f"reserved target: {rel!r}")
        return p


@dataclass(frozen=True, slots=True)
class Installation:
    root: Path
    homes: tuple[Home, ...]


def discover(root: Path) -> Installation:
    """Discover existing homes in deterministic root-first order without creating state."""
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    profiles = root / "profiles"
    homes = [Home(root, None)]
    if profiles.is_dir():
        homes.extend(
            Home(p.resolve(), p.name)
            for p in sorted(profiles.iterdir())
            if not reserved(p.name) and not any(reserved(n) for n in p.resolve().parts) and p.is_dir()
        )
    return Installation(root, tuple(homes))


@dataclass(frozen=True, slots=True)
class StoreFamily:
    """The visible main anchors all SQLite recovery members."""

    main: Path

    def member(self, suffix: str) -> Path:
        return self.main.with_name(self.main.name + suffix)

    def sidecars(self) -> Iterator[tuple[str, Path]]:
        for suffix in SIDECARS:
            path = self.member(suffix)
            if sidecar_size(path) is not None:
                yield suffix, path


class Probe(sqlite3.Connection):
    directory: Path | None = None

    def close(self) -> None:
        """Release SQLite handles before deleting the private copy (also on Windows)."""
        super().close()
        if self.directory is not None:
            remove_tree(self.directory)
            self.directory = None


def sidecar_size(path: Path) -> int | None:
    """Only a missing sidecar is absent; exists() also hides access and I/O errors."""
    try:
        path.lstat()
    except FileNotFoundError:
        return None
    # Follow real sidecars but do not mistake a dangling link for an absent entry.
    return path.stat().st_size


def _present(entry: Path) -> bool:
    """Whether SQLite's VFS reports a companion (``unixAccess``): a nonempty file or any other type.

    It follows a link there, so one to an empty or missing file, or a loop, is absent.
    """
    try:
        linked = stat.S_ISLNK(entry.lstat().st_mode)
    except FileNotFoundError:
        return False
    try:
        st = entry.stat()
    except OSError:
        if linked:
            return False
        raise  # Only a missing entry is absent; access and I/O errors are not.
    return not stat.S_ISREG(st.st_mode) or st.st_size > 0


def _vacant(main: Path) -> bool:
    """No database yet: SQLite creates one at an absent main and in an empty file alike."""
    try:
        st = main.stat()
    except (FileNotFoundError, NotADirectoryError):
        return True
    return stat.S_ISREG(st.st_mode) and st.st_size == 0


def wal_mode(main: Path, wal: Path) -> bool:
    """Whether SQLite opens ``-wal`` and ``-shm``: a WAL header or a nonempty ``-wal``.

    SQLite enters WAL mode when the main file's read version (header byte 19) is 2, or when a
    ``-wal`` exists that its VFS reports as present; the unix VFS reports a zero-length file as
    absent (``unixAccess``), so an empty ``-wal`` beside a rollback-header main is never opened.
    Companions of a rollback-mode store are neither copied nor removed: SQLite leaves them in
    place, and a mode-000 leftover does not stop the opener either. Beside an absent or empty main a
    nonempty ``-wal`` is never opened but unlinked (``remnants``): that store is not in WAL mode.
    """
    if _present(wal):
        return not _vacant(main)
    try:
        with main.open('rb') as f:
            return f.read(20)[19:20] == b'\x02'
    except FileNotFoundError:
        return False


def companion(main: Path, suffix: str) -> Path:
    """The ``-wal``/``-shm``/``-journal`` entry SQLite pairs with a main file.

    ``main`` is the canonical database. Where SQLite resolves links (``RESOLVES_LINKS``) the entries
    beside an alias are not its companions, and those of a main linked out of the home lie outside
    the home too; elsewhere it uses the entries beside the link, and ``linked_fault`` admits a linked
    store only if no name of it has any. The one derivation shared by the
    stage (``Overlay.store``), the read-only probe (``reader``) and the callers' refusals
    (``View.companion``): they classify the same entries.
    """
    return Path(f'{main}{suffix}')


def family_wal_mode(main: Path, lookup: Callable[[Path], Path | None]) -> bool:
    """``wal_mode`` of a canonical main as an overlay (``lookup``) shows it and its ``-wal``."""
    physical, wal = lookup(main), lookup(companion(main, '-wal'))
    if physical is None:
        return False
    return wal_mode(physical, wal if wal is not None else companion(physical, '-wal'))


def remnants(main: Path, lookup: Callable[[Path], Path | None]) -> dict[str, Path]:
    """The ``-journal`` and ``-wal`` SQLite unlinks, unread, at its first lock of an absent or empty main.

    They belonged to a deleted database (pager.c hasHotJournal, pagerOpenWalIfPresent). Only entries
    its VFS reports as present count: an empty ``-journal`` is opened by the first write instead, an
    empty ``-wal`` and any ``-shm`` only by a switch to WAL; otherwise SQLite never touches them. A
    link or another non-file is returned too: the caller refuses it, it is never removed.
    """
    physical = lookup(main)
    if physical is not None and not _vacant(physical):
        return {}
    entries = {suffix: lookup(companion(main, suffix)) for suffix in ('-journal', '-wal')}
    return {suffix: entry for suffix, entry in entries.items() if entry is not None and _present(entry)}


def idle_journal(journal: Path) -> bool:
    """Whether SQLite looks at a regular ``-journal`` and ignores it: empty, or finished (first byte 0).

    Such a journal is not hot. A WAL-mode store never uses it; a write in rollback mode writes into it.
    One that cannot be read is not idle: SQLite takes it for hot.
    """
    try:
        st = journal.lstat()
        if not stat.S_ISREG(st.st_mode):
            return False
        if st.st_size == 0:
            return True
        with journal.open('rb', buffering=0) as f:
            return f.read(1) == b'\0'
    except PermissionError:
        return False


def used_companions(main: Path, lookup: Callable[[Path], Path | None]) -> tuple[str, ...]:
    """The suffixes of the companions SQLite opens beside a main, as an overlay (``lookup``) shows them."""
    unread = remnants(main, lookup)
    wal = family_wal_mode(main, lookup)
    journal = lookup(companion(main, '-journal')) if wal else None
    idle = journal is not None and journal.exists(follow_symlinks=False) and idle_journal(journal)
    return tuple(suffix for suffix in (SIDECARS if wal else ('-journal',))
                 if suffix not in unread and not (idle and suffix == '-journal'))


@dataclass(frozen=True, slots=True)
class StoreName:
    """One name of a database: a home-relative store path and the file it leads to.

    ``links`` are the links that stand for the file itself, in order; ``linked`` also counts a linked
    or junctioned directory below the home. ``identity`` is ``None`` for an absent file; ``readable``
    is false when it could not be established. ``entry`` identifies the directory entry (two paths
    through a junction are one entry), ``nlink`` counts the entries of the file.
    """

    home: str
    rel: str
    main: Path
    links: tuple[Path, ...] = ()
    linked: bool = False
    identity: tuple[int, int] | None = None
    entry: tuple[int, int, str] | None = None
    nlink: int = 0
    readable: bool = True

    def same(self, other: StoreName) -> bool:
        """Whether both names lead to one file: the same final path or the same file identity."""
        return self.main == other.main or (self.identity is not None and self.identity == other.identity)


def _pending(entry: Path, *, empty: str | None = None) -> str | None:
    """Why a companion entry is not clean. Absent is clean; ``empty`` is the reason for an empty file."""
    try:
        st = entry.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError:
        return 'cannot be examined'
    if not stat.S_ISREG(st.st_mode):
        return 'is not a regular file'
    return 'is not empty' if st.st_size else empty


def _place(path: Path, owner: StoreName, asked: StoreName) -> str:
    """Where a companion lies, as the report of ``asked`` says it."""
    if path in owner.links:
        if owner is asked:
            return 'the link'
        return 'a link in another home' if owner.rel == asked.rel else f'the link {owner.home}: {owner.rel}'
    if owner is asked:
        return 'the database it names' if owner.links else 'the database'
    return f'its other name {owner.home}: {owner.rel}'


_CHANGES = '; it can hold changes that are not in the database, so nothing was changed'
_ADVICE = ('. Close Hermes, then open and close the database once or replace the link with the database '
           'itself, and run the upgrade again')


def linked_fault(name: StoreName, others: Sequence[StoreName], lookup: Callable[[Path], Path | None],
                 *, store: bool = True,
                 retained: Callable[[tuple[int, int]], int] = lambda identity: 0,
                 unobserved: Callable[[Path], bool] = lambda side: False) -> str | None:
    """Why a database with links or several names must be left alone, or ``None``.

    The one engine-wide rule (coordinator rulings on GWB-WIN-ALIAS-WAL and GWB-WIN-CROSS-NAME-WAL).
    ``others`` are the other supported store names, of any home, that lead to the same file.
    Replacing a main without the ``-wal`` or ``-journal`` that holds its committed changes destroys
    them; where that one lies depends on SQLite's VFS and on the name the database was opened by.

    Where SQLite resolves links, a ``-wal`` or ``-journal`` that is nonempty, not a regular file or
    cannot be examined, beside any link that leads to the database, refuses it under every name. The
    entries beside the database are the ones SQLite uses: the stage recovers them as for any store.

    Elsewhere (Windows) nothing is predicted. A database is shared when a name reaches it through a
    link or a junction, or when two names reach it. A shared one is admitted only if no companion of
    any kind, ``-shm`` included, exists beside any name, any link or the file itself; a cleanly
    closed database has none. More hard links than known entries (``retained`` counts the backups of
    this upgrade) mean a name nobody can examine, and an unreadable identity can hide one: both
    refuse. ``store=False`` is a document that nothing marks as a database; it has no such count.
    """
    known = (name, *others)
    if RESOLVES_LINKS:
        sides = [(link, n) for n in known for link in n.links]
        suffixes, empty, outcome = ('-wal', '-journal'), None, _CHANGES
    else:
        if store and not name.readable:
            return ('the file identity of the database cannot be read, so another name of it cannot be '
                    f'excluded; nothing was changed{_ADVICE}')
        sides = [(path, n) for n in known for path in (*n.links, n.main)] if others or name.linked else []
        suffixes, empty = SIDECARS, 'exists'
        outcome = f'; the database may not be closed cleanly, so nothing was changed{_ADVICE}'
    how = 'through a link' if any(n.linked for n in known) else 'under more than one name'
    seen = set()
    for path, owner in sides:
        if path in seen:
            continue
        seen.add(path)
        for suffix in suffixes:
            entry = lookup(side := companion(path, suffix))
            state = 'cannot be examined' if unobserved(side) else entry and _pending(entry, empty=empty)
            if state:
                return (f'the database is reached {how}, and {path.name}{suffix} beside '
                        f'{_place(path, owner, name)} {state}{outcome}')
    if store and not RESOLVES_LINKS and name.identity is not None:
        entries = len({n.entry for n in known if n.identity == name.identity})
        if name.nlink > entries and name.nlink > entries + retained(name.identity):
            return (f'the database has {name.nlink} hard links, and not all of them are known store names; '
                    f'one can have changes that are not in the database, so nothing was changed{_ADVICE}')
    return None


def regular_member(path: Path, label: str) -> Path | None:
    """A family member at its physical path: ``None`` when absent, else a regular file.

    SQLite opens a companion with O_NOFOLLOW: a link or another non-file fails the opener, so nothing
    is recovered through one.
    """
    try:
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    if not stat.S_ISREG(info.st_mode):
        raise StoreCompanionError(label)
    return path


def family_members(main: Path, label: str) -> dict[str, Path]:
    """The members SQLite uses beside a physical main (``used_companions``), by suffix."""
    return {suffix: member for suffix in used_companions(main, lambda p: p)
            if (member := regular_member(companion(main, suffix), label + suffix)) is not None}


def confine(conn: sqlite3.Connection) -> sqlite3.Connection:
    """No read connection may reach another file: ATTACH and VACUUM INTO need an attach slot."""
    conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    return conn


def _attach_guard(action: int, arg1: str | None, *_: object) -> int:
    # Plain VACUUM attaches its own temporary database under an empty name; every named
    # ATTACH (including VACUUM INTO) could reach an original or create a file.
    if action == sqlite3.SQLITE_ATTACH and arg1:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


class Confined(sqlite3.Connection):
    """A writable store connection that cannot reach another file; VACUUM still works.

    A step may install its own authorizer: it is chained behind the engine's attach guard.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.set_authorizer(None)

    def set_authorizer(self, authorizer_callback) -> None:
        if authorizer_callback is None:
            super().set_authorizer(_attach_guard)
            return

        def chained(action: int, *args: object) -> int:
            verdict = _attach_guard(action, *args)
            return verdict if verdict != sqlite3.SQLITE_OK else authorizer_callback(action, *args)

        super().set_authorizer(chained)


def recover_store(main: Path) -> None:
    """Fold the recovery sidecars beside a private copy into its main file.

    The one recovery both staging (``Overlay.store``) and ``View.store_digest`` run, so the image a
    step is given and the image admission hashed come from the same statements.
    """
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        db.execute('select count(*) from sqlite_schema').fetchone()
        if db.execute('pragma wal_checkpoint(TRUNCATE)').fetchone()[0]:
            raise VerificationError('busy WAL during stage recovery')


def recovered_digest(main: Path, sides: dict[str, Path], probe: Path) -> str:
    """SHA-256 of ``main`` after recovering ``sides`` on a private copy under ``probe``."""
    directory = Path(mkdtemp(dir=probe, prefix='hermes-upgrade-probe-'))
    try:
        if os.name != 'nt':
            directory.chmod(0o700)
        copy = directory / 'db'
        copy_file(main, copy, writable=True)
        for suffix, side in sides.items():
            copy_file(side, Path(f'{copy}{suffix}'), writable=True)
        recover_store(copy)
        return sha256_file(copy)
    finally:
        remove_tree(directory)


def reader(path: Path, probe: Path | None, *, installation: Installation | None = None,
           label: str | None = None, members: dict[str, Path] | None = None,
           snapshot: bool = False, private: bool = False) -> sqlite3.Connection:
    """Use external scratch for nontransactional probes; clean originals need none.

    ``snapshot`` always reads a private copy, so later writes to a staged store are not visible.
    ``private`` does so for an original, and reads every byte of the members it copies (a reflink alone
    reads none): once the copy is made, no failure can come from the original.
    """
    directory = conn = None
    label = label or path.name
    with nullcontext() if snapshot else original_read():
        if regular_member(path.resolve(), label) is None:
            raise FileNotFoundError(label)
        if members is None:
            members = family_members(path, label)
        recovered = snapshot or any(member.stat().st_size for suffix, member in members.items()
                                    if suffix != '-shm')
    if private and not recovered:
        members = {}  # an empty companion holds nothing to recover: the main is the whole store
    if recovered or private:
        if installation is not None:
            probe = outside(installation, probe)
        else:
            assert probe is not None
            private_directory(probe)
        directory = Path(mkdtemp(dir=probe, prefix='hermes-upgrade-probe-'))
    try:
        if directory:
            if os.name != 'nt':
                directory.chmod(0o700)
            for suffix, src in (('', path), *members.items()):
                copy_file(src, directory / ('db' + suffix), writable=True, fingerprint=private)
            path = directory / "db"
            with closing(sqlite3.connect(path, autocommit=True)) as recovery:
                recovery.execute("select count(*) from sqlite_schema").fetchone()
        uri = path.as_uri() + ("?mode=ro" if directory else "?mode=ro&immutable=1")
        conn = sqlite3.connect(uri, uri=True, autocommit=True, factory=Probe)
        conn.directory = directory
        confine(conn)
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA query_only=ON")
        return conn
    except BaseException:
        if conn is not None:
            conn.directory = None
            conn.close()  # Windows cannot delete a file SQLite still has open
        if directory:
            remove_tree(directory)
        raise


def _all(*answers: bool | None) -> bool | None:
    """Every operation must be allowed; one refusal decides, else one unknown does."""
    if False in answers:
        return False
    return None if None in answers else True


def _link_target(path: Path, *, windows: bool) -> Path:
    raw = os.readlink(path)  # noqa: PTH115 -- WindowsPath silently repairs literal slashes
    if windows and '/' in raw:
        # Only ENOENT means absence. An invalid reparse name or denied access
        # must surface unchanged, never authorize creating the normalized target.
        path.stat()
    return Path(raw)


def _windows_writable(path: Path, *, directory: bool) -> bool:
    """Ask Windows whether this process may open ``path`` for write, without opening it.

    A file needs no read-only attribute and GENERIC_READ|GENERIC_WRITE (what SQLite's read/write
    open requests); a directory needs FILE_ADD_FILE (a rollback journal is created beside the
    store). The rights come from AccessCheck of the path's owner, group, DACL and integrity label
    against an impersonation copy of the process token. Any failure to establish them is a refusal.
    """
    import ctypes
    from ctypes import wintypes as w

    class GenericMapping(ctypes.Structure):
        _fields_ = (("read", w.DWORD), ("write", w.DWORD), ("execute", w.DWORD), ("all", w.DWORD))

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel.GetFileAttributesW.argtypes = (w.LPCWSTR,)
    kernel.GetFileAttributesW.restype = w.DWORD
    kernel.GetCurrentProcess.restype = w.HANDLE
    kernel.CloseHandle.argtypes = (w.HANDLE,)
    security.GetFileSecurityW.argtypes = (
        w.LPCWSTR, w.DWORD, ctypes.c_void_p, w.DWORD, ctypes.POINTER(w.DWORD),
    )
    security.GetFileSecurityW.restype = w.BOOL
    security.OpenProcessToken.argtypes = (w.HANDLE, w.DWORD, ctypes.POINTER(w.HANDLE))
    security.OpenProcessToken.restype = w.BOOL
    security.DuplicateToken.argtypes = (w.HANDLE, ctypes.c_int, ctypes.POINTER(w.HANDLE))
    security.DuplicateToken.restype = w.BOOL
    security.MapGenericMask.argtypes = (ctypes.POINTER(w.DWORD), ctypes.POINTER(GenericMapping))
    security.MapGenericMask.restype = None
    security.AccessCheck.argtypes = (
        ctypes.c_void_p, w.HANDLE, w.DWORD, ctypes.POINTER(GenericMapping), ctypes.c_void_p,
        ctypes.POINTER(w.DWORD), ctypes.POINTER(w.DWORD), ctypes.POINTER(w.BOOL),
    )
    security.AccessCheck.restype = w.BOOL

    name = str(path)
    if not directory:
        attributes = kernel.GetFileAttributesW(name)
        if attributes == 0xFFFFFFFF or attributes & 0x1:  # INVALID_FILE_ATTRIBUTES, FILE_ATTRIBUTE_READONLY
            return False
    # OWNER | GROUP | DACL | LABEL security information; reading them needs READ_CONTROL only.
    wanted = 0x1 | 0x2 | 0x4 | 0x10
    size = w.DWORD()
    security.GetFileSecurityW(name, wanted, None, 0, ctypes.byref(size))
    if not size.value:
        return False
    descriptor = ctypes.create_string_buffer(size.value)
    if not security.GetFileSecurityW(name, wanted, descriptor, size, ctypes.byref(size)):
        return False
    token, impersonation = w.HANDLE(), w.HANDLE()
    # TOKEN_DUPLICATE | TOKEN_QUERY
    if not security.OpenProcessToken(kernel.GetCurrentProcess(), 0x2 | 0x8, ctypes.byref(token)):
        return False
    try:
        if not security.DuplicateToken(token, 2, ctypes.byref(impersonation)):  # SecurityImpersonation
            return False
        try:
            # FILE_GENERIC_READ, FILE_GENERIC_WRITE, FILE_GENERIC_EXECUTE, FILE_ALL_ACCESS
            mapping = GenericMapping(0x120089, 0x120116, 0x1200A0, 0x1F01FF)
            desired = w.DWORD(0x2 if directory else 0x80000000 | 0x40000000)  # FILE_ADD_FILE | GENERIC_RW
            security.MapGenericMask(ctypes.byref(desired), ctypes.byref(mapping))
            privileges = ctypes.create_string_buffer(1024)
            length, granted, status = w.DWORD(len(privileges)), w.DWORD(), w.BOOL()
            if not security.AccessCheck(
                descriptor, impersonation, desired, ctypes.byref(mapping), privileges,
                ctypes.byref(length), ctypes.byref(granted), ctypes.byref(status),
            ):
                return False
            return bool(status.value) and granted.value & desired.value == desired.value
        finally:
            kernel.CloseHandle(impersonation)
    finally:
        kernel.CloseHandle(token)


def _windows_unlinkable(path: Path) -> bool:
    """Ask Windows whether this process may delete the entry ``path`` itself, without deleting it.

    DeleteFileW (RemoveDirectoryW for a directory link) opens the entry for DELETE with backup
    intent and refuses a read-only one. The same open is made here and closed again: the filesystem
    itself grants DELETE from the entry's security descriptor, FILE_DELETE_CHILD from its
    directory's or an enabled restore privilege (an elevated service session), and reports another
    process's handle that does not share deletion. Opening for DELETE changes nothing. Any failure
    is a refusal.
    """
    import ctypes
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetFileAttributesW.argtypes = (w.LPCWSTR,)
    kernel.GetFileAttributesW.restype = w.DWORD
    kernel.CreateFileW.argtypes = (
        w.LPCWSTR, w.DWORD, w.DWORD, ctypes.c_void_p, w.DWORD, w.DWORD, w.HANDLE,
    )
    kernel.CreateFileW.restype = w.HANDLE
    kernel.CloseHandle.argtypes = (w.HANDLE,)

    name = str(path)
    attributes = kernel.GetFileAttributesW(name)  # Of the link itself, never its target.
    if attributes == 0xFFFFFFFF or attributes & 0x1:  # INVALID_FILE_ATTRIBUTES, FILE_ATTRIBUTE_READONLY
        return False
    # The entry itself; backup intent as DeleteFileW, also required to open a directory link.
    flags = 0x00200000 | 0x02000000  # FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS
    # DELETE; share read, write and delete; OPEN_EXISTING.
    handle = kernel.CreateFileW(name, 0x00010000, 0x7, None, 3, flags, None)
    if handle == ctypes.c_void_p(-1).value:
        return False
    kernel.CloseHandle(handle)
    return True


# BSD and macOS file flags that make unlink fail with EPERM, on the entry or on its directory.
_NO_UNLINK = stat.UF_IMMUTABLE | stat.UF_APPEND | stat.SF_IMMUTABLE | stat.SF_APPEND


_PROC = Path("/proc/self")


def _maybe_mounted(name: str) -> bool:
    """Whether an entry called ``name`` may be a mount point, whose unlink fails with EBUSY.

    The kernel refuses when the entry is a mount point anywhere in this mount namespace, also when
    it is reached through another mount of its directory, where neither statx nor its path shows
    it. So any mount point with this name counts. No readable mount table: it may be one.
    """
    if sys.platform == "darwin":  # mount(2) there accepts directories only.
        return False
    try:
        table = (_PROC / "mountinfo").read_bytes()
    except OSError:
        return True
    wanted = os.fsencode(name).lower()  # A case-insensitive directory lists its own spelling.
    for line in table.removesuffix(b"\n").split(b"\n"):
        fields = line.split(b" ")
        if len(fields) < 5:
            return True
        leaf = fields[4].rpartition(b"/")[2]
        if re.sub(rb"\\([0-7]{3})", lambda m: bytes([int(m[1], 8) & 0xFF]), leaf).lower() == wanted:
            return True
    return False


_OVERFLOW_UID = Path("/proc/sys/kernel/overflowuid")
_OVERFLOW_GID = Path("/proc/sys/kernel/overflowgid")


def _mapped(entry: os.stat_result) -> bool:
    """Whether this mount and user namespace are proved to map the entry's owner and group.

    Linux refuses to unlink or rename an entry with an unmapped ID (EOVERFLOW), whoever owns the
    directory, and shows such an ID as the overflow ID. An entry that really belongs to that ID
    looks the same, so it is not proved either.
    """
    if sys.platform == "darwin":  # No ID-mapped mounts and no user namespaces.
        return True
    try:
        return (entry.st_uid != int(_OVERFLOW_UID.read_bytes())
                and entry.st_gid != int(_OVERFLOW_GID.read_bytes()))
    except (OSError, ValueError):
        return False


def _owns(user: int, *owners: int) -> bool:
    """Whether the effective ``user`` is proved to be one of ``owners``.

    Linux shows every owner that this user namespace does not map as the overflow ID, so an equal
    overflow ID proves nothing, and neither does any ID while the overflow ID is unknown.
    """
    if user not in owners:
        return False
    if sys.platform == "darwin":  # No user namespaces, so no overflow ID.
        return True
    try:
        return user != int(_OVERFLOW_UID.read_bytes())
    except (OSError, ValueError):
        return False


def _posix_unlinkable(entry: os.stat_result, path: Path, pending: int | None, *,
                      repaired: bool = False) -> bool:
    """unlink(2) needs the directory: write and search, the sticky rule; a mapped entry, no mount.

    The kernel answers for the effective user (mode, ACL, privilege, read-only filesystem). A mode
    ``pending`` for the directory in this transaction must grant it too; it cannot grant it alone,
    unless the release makes that repair before it opens the store (``repaired``): the commit applies
    the bits a directory gains ahead of its renames (``Overlay.seal_modes``).
    """
    parent = path.parent
    holder = parent.stat()
    if (getattr(entry, "st_flags", 0) | getattr(holder, "st_flags", 0)) & _NO_UNLINK:
        return False
    if not _mapped(entry):
        return False
    user = os.geteuid()
    # Only ownership counts: a capability may not apply to this inode, so one is never consulted.
    if (holder.st_mode | (pending or 0)) & stat.S_ISVTX and not _owns(user, entry.st_uid, holder.st_uid):
        return False
    if _maybe_mounted(path.name):
        return False
    if pending is not None and user != 0:
        classes = (6,) if holder.st_uid == user else (0, 3, 6)
        if not any(pending >> bits & 3 == 3 for bits in classes):
            return False
        if repaired and holder.st_uid == user:
            return not os.statvfs(parent).f_flag & os.ST_RDONLY
    return os.access(parent, os.W_OK | os.X_OK, effective_ids=os.access in os.supports_effective_ids)


def removable(entry: Path, pending: int | None) -> bool:
    """Whether SQLite is proved able to unlink the original companion ``entry``: only a regular file.

    ``pending``: the mode a repair of its directory staged in this transaction. Reads nothing of the
    file and needs no access to it.
    """
    try:
        st = entry.lstat()
        if not stat.S_ISREG(st.st_mode):
            return False
        if os.name == 'nt':
            return _windows_unlinkable(entry)
        return _posix_unlinkable(st, entry, pending, repaired=True)
    except OSError:
        return False


class View:
    """A logical home; all path identity is canonicalized before addressing the shared overlay."""

    def __init__(
        self, home: Home, work: Path, overlay: Overlay | None = None, *, readonly: bool = True,
        installation: Installation | None = None, probe_dir: Path | None = None,
    ) -> None:
        self.installation = installation
        self.probe_dir = probe_dir
        self.home = home
        self.work = work
        self.overlay = overlay
        self.readonly = readonly
        self.readers: list[sqlite3.Connection] = []
        # The supported store names of all homes, examined at the first question of a plan (_group).
        self.names: dict[tuple[str, str], StoreName | None] = {} if overlay is None else overlay.names
        self.ended = False
        self.owner: View | None = None

    def retire(self) -> None:
        """The release pair ended: no new SQLite resources may be opened through this view."""
        self.close()
        self.ended = True

    def _require_live(self) -> None:
        if self.ended or (self.owner is not None and self.owner.ended):
            raise UpgradeError(f'view used after its release pair ended: {self.id}')

    def before(self) -> View:
        """Read the original entries and share this view's reader lifetime."""
        self._require_live()
        if self.overlay is None:
            return self
        installation = self.installation or Installation(self.work.parent, (self.home,))
        original = View(self.home, self.work, installation=installation, probe_dir=self.probe_dir)
        original.readers = self.readers
        original.owner = self
        return original

    @property
    def id(self) -> str:
        """Stable home identifier."""
        return self.home.id

    @property
    def profile(self) -> str | None:
        """Profile name, or None for the root."""
        return self.home.profile

    @property
    def is_root(self) -> bool:
        """Whether this view denotes the root home."""
        return self.profile is None

    def _resolve(self, rel: str, *, follow_leaf: bool = True) -> Path:
        """Interpret each link relative to its virtual parent, including after a directory MOVE."""
        return self._follow(self.home.path, rel, follow_leaf=follow_leaf)

    def _follow(self, here: Path, rel: str, *, follow_leaf: bool = True,
                links: list[Path] | None = None, through: list[Path] | None = None) -> Path:
        """``_resolve`` below any home.

        ``links`` collects every link that stands for the leaf itself; ``through`` every link and
        junction on the way. A junction is not resolved: both paths name the same entries.
        """
        todo = list(relative(rel).parts)
        hops = 0
        while todo:
            name = todo.pop(0)
            if name == "..":  # Only readlink(), never a caller, can introduce this component.
                here = here.parent
                continue
            if reserved(name):
                raise ValueError(f"reserved path: {rel!r}")
            child = here / name
            q = self.overlay.lookup(child) if self.overlay else child
            if through is not None and q is not None and (q.is_symlink() or q.is_junction()):
                through.append(child)
            if q is None or not q.is_symlink() or (not todo and not follow_leaf):
                here = child
                continue
            hops += 1
            if hops > 40:
                raise ValueError(f"symlink loop: {rel!r}")
            if links is not None and not todo:
                links.append(child)
            target = _link_target(q, windows=os.name == 'nt')
            if target.is_absolute():
                anchor = target.anchor
                target = target.relative_to(anchor)
                # Windows readlink returns the substitution path (extended drive
                # or UNC). Match discover()'s ordinary spelling so aliases share
                # a stage, without resolving any more links outside the overlay.
                if os.name == 'nt' and not self.home.path.drive.startswith('\\\\?\\'):
                    if anchor.startswith('\\\\?\\UNC\\'):
                        anchor = '\\\\' + anchor[8:]
                    elif anchor.startswith('\\\\?\\') and anchor.endswith(':\\'):
                        anchor = anchor[4:]
                here = Path(anchor)
            todo[:0] = target.parts
        return here

    def _store_path(self, rel: str, *, fenced: bool = False) -> Path:
        """``_resolve`` of a store. A target nothing can address (a loop, engine state) is out of scope.

        A store linked out of the home is an ordinary store; ``linked_store_fault`` decides which
        ones are left alone. ``fenced``: neither the store nor a link on the way may lie outside.
        """
        relative(rel)
        through: list[Path] = []
        try:
            path = self._follow(self.home.path, rel, through=through)
        except ValueError as exc:
            raise StoreFamilyError(rel, 'out-of-scope') from exc
        if fenced and not all(p.is_relative_to(self.home.path) for p in (path, *through)):
            raise StoreFamilyError(rel, 'out-of-scope')
        return path

    def _name(self, home: Home, rel: str) -> StoreName | None:
        """``rel`` of any home as a store name; ``None`` when nothing can address it (a loop).

        Judged on the original files: a staged copy has an identity of its own.
        """
        links: list[Path] = []
        through: list[Path] = []
        try:
            main = self._follow(home.path, rel, links=links, through=through)
        except (FileNotFoundError, ValueError):
            return None  # The operation itself fails the same way.
        except OSError:
            return None if RESOLVES_LINKS else StoreName(home.id, rel, home.path / rel, readable=False)
        name = StoreName(home.id, rel, main, tuple(links), bool(through))
        try:
            st = main.stat()
            parent = main.parent.stat()
        except (FileNotFoundError, NotADirectoryError):
            return name
        except (OSError, ValueError):
            return replace(name, readable=False)
        if not st.st_ino or not parent.st_ino:  # Windows could not open it, or the volume has no file ids
            return replace(name, readable=False)
        return replace(name, identity=(st.st_dev, st.st_ino),
                       entry=(parent.st_dev, parent.st_ino, os.path.normcase(main.name)),
                       nlink=st.st_nlink if stat.S_ISREG(st.st_mode) else 1)

    def _homes(self) -> tuple[Home, ...]:
        homes = (tuple(self.overlay.homes.values()) if self.overlay else
                 self.installation.homes if self.installation else ())
        return homes or (self.home,)

    def _group(self, rel: str, *, store: bool) -> tuple[StoreName, list[StoreName], bool] | None:
        """(this name, the other names of its file, whether it is a store).

        The supported names of all homes are examined once per plan (``names``, shared by its views);
        only the name asked for is examined again. ``store``: the caller opens ``rel`` as a database,
        so it is one even where the engine's list does not have it.
        """
        rel = relative(rel).as_posix()
        homes = self._homes()
        if not self.names:
            self.names.update({(home.id, os.path.normcase(r)): self._name(home, r)
                               for home in homes for r in supported(home.path)})
        if (name := self._name(self.home, rel)) is None:
            return None
        key = os.path.normcase(rel)
        own = self.home.id, key
        listed = store or own in self.names
        if listed:
            self.names[own] = name
        # The path of a profile's store spelled from the root home is the same name, not another one.
        paths = {home.id: home.path for home in homes if home.path != self.home.path}
        others = [n for k, n in self.names.items() if n is not None and k != own and n.same(name)
                  and not (n.home in paths and paths[n.home] / n.rel == self.home.path / rel)]
        # An unlisted path: the links to it from the same path of other homes.
        others += [n for home in homes
                   if home.id != self.home.id and (home.id, key) not in self.names
                   and (home.path / rel).is_symlink() and (n := self._name(home, rel)) and n.same(name)]
        return name, others, listed or bool(others)

    def _retained(self, identity: tuple[int, int]) -> int:
        """How many hard links of a file are backups of this upgrade (a name of it that was replaced)."""
        from hermes_upgrade.engine.journal import InstallationJournal

        try:
            records = (self.overlay.journal.records if self.overlay else
                       InstallationJournal(self.installation.root).records if self.installation else ())
        except (OSError, ValueError, UpgradeError):
            return 0
        count = 0
        for backup in {op['backup'] for r in records if r['type'] == 'COMMIT_INTENT'
                       for op in r['data']['operations'] if op['kind'] != 'EXTERNAL'}:
            try:
                st = Path(backup).lstat()
            except OSError:
                continue
            count += (st.st_dev, st.st_ino) == identity
        return count

    def _fault(self, rel: str, *, store: bool) -> str | None:
        if (group := self._group(rel, store=store)) is None:
            return None
        name, others, known = group
        return linked_fault(name, others, self.overlay.lookup if self.overlay else lambda p: p,
                            store=known, retained=self._retained,
                            unobserved=self.overlay.unobserved if self.overlay else lambda side: False)

    def linked_store_fault(self, rel: str) -> str | None:
        """Why the store ``rel`` must be left alone because of a link or another name (``linked_fault``).

        Every read or write of a store asks this first and raises LinkedStoreError. A pass with a
        member-local refusal asks it before opening and reports the member instead. The companions
        are examined on every call: one that appears after the plan refuses too.
        """
        return self._fault(rel, store=True)

    def admit_store(self, rel: str, *, store: bool = True) -> None:
        """Refuse a store before it is staged, probed or opened (``linked_store_fault``)."""
        if fault := self._fault(rel, store=store):
            raise LinkedStoreError(f'{self.id}: {rel}: {fault}')

    def location(self, rel: str = "") -> str:
        return str(self._resolve(rel))

    def info(self, rel: str = "", *, follow_symlinks: bool = True) -> EntryInfo | None:
        try:
            logical = self._resolve(rel, follow_leaf=follow_symlinks)
        except FileNotFoundError:
            return None
        return self._entry(logical)

    def companion(self, rel: str, suffix: str) -> EntryInfo | None:
        """The companion entry itself (never followed) of the database the store path ``rel`` names.

        ``store`` classifies the same entry (``companion``), also for a main linked out of the home.
        """
        main = self._database(rel)
        if main is None:
            return None
        side = companion(main, suffix)
        if self.overlay is not None and self.overlay.unobserved(side):
            raise OSError(errno.EIO, 'store companion could not be examined at staging', str(side))
        return self._entry(side)

    def store_directory(self, rel: str) -> EntryInfo | None:
        """The directory that holds the database ``rel`` names, where SQLite creates its companions."""
        main = self._database(rel)
        return None if main is None else self._entry(main.parent)

    def store_wal_mode(self, rel: str) -> bool:
        """Whether SQLite uses ``-wal``/``-shm`` for this store, as ``store`` decides it."""
        main = self._database(rel)
        if main is None:
            return False
        if self.overlay is None:
            return family_wal_mode(main, lambda p: p)
        if not self.readonly and (physical := self.overlay.lookup(main)) is not None:
            self.overlay.grant_read(physical, main, self.home)  # the decision reads the header
        return family_wal_mode(main, self.overlay.lookup)

    def store_remnants(self, rel: str) -> tuple[str, ...]:
        """The companions SQLite unlinks, unread, when it opens this absent or empty store."""
        main = self._database(rel)
        lookup = self.overlay.lookup if self.overlay else lambda p: p
        return () if main is None else tuple(remnants(main, lookup))

    def store_journal_idle(self, rel: str) -> bool:
        """Whether the store's regular ``-journal`` is empty or finished, so that no open plays it back."""
        main = self._database(rel)
        if main is None:
            return False
        journal = companion(main, '-journal')
        if self.overlay is not None:
            journal = self.overlay.lookup(journal)
        return journal is not None and idle_journal(journal)

    def companion_removable(self, rel: str, suffix: str) -> bool:
        """Whether SQLite is proved able to unlink that companion, as ``store`` decides it."""
        main = self._database(rel)
        if main is None:
            return False
        if self.overlay is None:
            return removable(companion(main, suffix), None)
        return self.overlay.removable(companion(main, suffix))

    def staged(self, rel: str) -> bool:
        """Whether what is at ``rel`` is this transaction's own: staged from an original, or created."""
        try:
            q = self.overlay.lookup(self._resolve(rel)) if self.overlay else None
        except (OSError, ValueError):
            return False  # a path nothing can follow: its links are originals
        return self.overlay is not None and q is not None and self.overlay.private(q)

    def own_failure(self, exc: Exception, rel: str) -> bool:
        """Whether a look at ``rel`` failed with ``exc`` on the tool's side, not on an original entry.

        That is a read grant the look started (its journal record, its chmod), or an entry of this
        transaction: the one the error names, else the one at ``rel``.
        """
        if self.overlay is None:
            return False
        if exc is self.overlay.grant_failure:
            return True
        name = getattr(exc, 'filename', None)
        if isinstance(name, str | bytes):
            return self.overlay.private(Path(os.fsdecode(name)))
        return self.staged(rel)

    def _database(self, rel: str) -> Path | None:
        """The canonical main of a store; ``None`` as in ``info``: a target nothing can address."""
        try:
            return self._resolve(rel)
        except FileNotFoundError:
            return None

    def _entry(self, logical: Path) -> EntryInfo | None:
        q = self.overlay.lookup(logical) if self.overlay else logical
        try:
            st = q.lstat() if q is not None else None
        except (FileNotFoundError, NotADirectoryError):
            if self.overlay and q in self.overlay.stages:
                raise  # this transaction staged it: a stage that is gone says nothing about the original
            st = None
        if st is None or q is None:
            if self.overlay and self.overlay.is_dir(logical):
                mode = self.overlay.mode(logical, 0o700) if os.name != 'nt' else None
                return EntryInfo('dir', mode, None, None, None, None, None, None, None, None, None, None)
            return None
        m = st.st_mode
        kind = ('dir' if stat.S_ISDIR(m) else 'file' if stat.S_ISREG(m) else
                'symlink' if stat.S_ISLNK(m) else 'other')
        unix = os.name != 'nt'
        mode = self.overlay.mode(logical, stat.S_IMODE(m)) if self.overlay else stat.S_IMODE(m)
        return EntryInfo(kind, mode if unix else None, st.st_uid if unix else None,
                         st.st_gid if unix else None, st.st_dev, st.st_ino or None, st.st_nlink or None,
                         st.st_size, st.st_mtime_ns, st.st_ctime_ns if unix else None,
                         os.readlink(q) if kind == 'symlink' else None,  # noqa: PTH115 -- literal link text
                         st.st_uid == os.geteuid() if unix else None)

    def opener_writable(self, rel: str = "") -> bool | None:
        """Whether the stored permissions let this account's own opener write the entry.

        A file: open it for write. A directory: create entries in it. ``None`` when the entry has no
        original (absent, or only created or removed in this transaction). The original is judged,
        never a staged copy. POSIX keeps the mode/ownership rule: the owner class when the effective
        user owns the entry, otherwise any class; privileges (root) are not counted. Windows has no
        mode, so it asks the OS: the read-only attribute of a file, then the access the process
        token is granted by the entry's security descriptor (AccessCheck). Never reads
        ``EntryInfo.mode``; opens nothing for write.
        """
        try:
            logical = self._resolve(rel)
        except FileNotFoundError:
            return None
        q = self.overlay.lookup(logical) if self.overlay else logical
        if q is None:
            return None
        if self.overlay is not None and q.is_relative_to(self.overlay.work):
            q = logical  # A staged copy's access is not the original's.
        try:
            st = q.stat()
        except (FileNotFoundError, NotADirectoryError):
            return None
        except PermissionError:
            return False
        directory = stat.S_ISDIR(st.st_mode)
        if os.name == 'nt':
            return _windows_writable(q, directory=directory)
        mode = stat.S_IMODE(st.st_mode)
        if self.overlay:
            mode = self.overlay.mode(logical, mode)
        required = 3 if directory else 2
        if st.st_uid == os.geteuid():
            return mode & (required << 6) == required << 6
        return any(mode & (required << bits) == required << bits for bits in (0, 3, 6))

    def unlinkable(self, rel: str) -> bool | None:
        """Whether this account is proved able to unlink the entry itself, never following its leaf link.

        ``True`` only for a regular file or a symbolic link. ``False`` whenever the proof is missing:
        a directory (a Windows junction included, which the engine cannot back up), another kind, a
        possible mount point, an unreadable fact. ``None`` when the entry has no original. The
        original is judged, never a staged copy. Deletes and changes nothing.
        """
        try:
            logical = self._resolve(rel, follow_leaf=False)
            q = self.overlay.lookup(logical) if self.overlay else logical
            if q is None:
                return None
            if self.overlay is not None and q.is_relative_to(self.overlay.work):
                q = logical  # A staged copy's access is not the original's.
            entry = q.lstat()
            if not (stat.S_ISREG(entry.st_mode) or stat.S_ISLNK(entry.st_mode)):
                return False
            if os.name == 'nt':
                return _windows_unlinkable(q)
            pending = self.overlay.modes.get(q.parent) if self.overlay else None
            return _posix_unlinkable(entry, q, pending[1]['after'] if pending else None)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError:
            return False

    def chmod(self, rel: str, mode: int) -> None:
        if self.readonly or self.overlay is None:
            raise ReadOnlyViewError(self.id)
        target = self._resolve(rel)
        if target == target.parent:
            raise ValueError('cannot chmod filesystem root')
        entry = self.info(rel)
        if entry is None:
            raise FileNotFoundError(rel)
        if entry.kind not in ('dir', 'file'):
            raise ValueError(f'not a file or directory: {rel}')
        self.admit_store(rel, store=False)
        if os.name != 'nt':
            if (entry.kind == 'file' and stat.S_IMODE(mode) & 0o600 != 0o600
                    and self.overlay.companion_main(target) is not None):
                raise self.overlay.family_error(target, self.home,
                                                'a SQLite companion must stay readable and writable')
            self.overlay.chmod(target, self.home, stat.S_IMODE(mode), entry)

    def may_chmod(self, rel: str) -> bool:
        """Whether the commit's check of a mode change (``Overlay.check_commit_access``) would pass."""
        if os.name == 'nt':
            return True
        try:
            physical = self._physical(self._resolve(rel))
            if physical is None:
                return True
            return (physical.lstat().st_uid == os.geteuid() or os.geteuid() == 0) \
                and not os.statvfs(physical).f_flag & os.ST_RDONLY
        except (OSError, ValueError):
            return False

    def user_access(self, rel: str, sid: str) -> bool | None:
        # Owner ruling D4. Only a committed entry has a DACL to read; unknown is never a reason
        # to write on its own (the pass decides).
        from hermes_upgrade.engine import winacl

        target = self._resolve(rel)
        physical = self.overlay.lookup(target) if self.overlay else target
        entry = self.info(rel, follow_symlinks=False)
        if entry is None or entry.kind not in ('dir', 'file'):
            return None
        if self.overlay is not None:
            # A grant staged on the entry, or on an ancestor with its subtree, is applied at commit.
            for q in (target, *target.parents):
                staged = self.overlay.acls.get(q)
                if (staged and staged[1]['sid'].upper() == sid.upper()
                        and (q == target or staged[1]['subtree'])):
                    return True
        if physical != target:
            return None
        acl = winacl.backend()
        try:
            return winacl.covers(acl.read(str(target)), sid, entry.kind == 'dir', acl.resolve)
        except (OSError, ValueError):
            return None

    def grant_user_access(self, rel: str, sid: str, *, subtree: bool = False) -> None:
        if self.readonly or self.overlay is None:
            raise ReadOnlyViewError(self.id)
        target = self._resolve(rel)
        entry = self.info(rel, follow_symlinks=False)
        if entry is None:
            raise FileNotFoundError(rel)
        if entry.kind not in ('dir', 'file'):
            raise ValueError(f'not a file or directory: {rel}')
        if not sid.upper().startswith('S-1-'):
            raise ValueError('a grant needs a full SID')
        self.overlay.grant(target, self.home, sid, subtree)

    def _physical(self, logical: Path) -> Path | None:
        """The ORIGINAL entry an operation on ``logical`` reaches; None when the transaction itself
        creates it (a stage, a directory made by this overlay or an implicit parent)."""
        if self.overlay is None:
            return logical
        q = self.overlay.lookup(logical)
        if q is None:
            return None
        if any(q == s or q.is_relative_to(s) for s in self.overlay.stages):
            original = self.overlay.stages.get(q)
            return original if original is not None else None
        if not q.exists(follow_symlinks=False) and self.overlay.is_dir(logical):
            return None  # implicit parent of a staged create
        return q

    def _may(self, logical: Path, need: access.Need) -> bool | None:
        physical = self._physical(logical)
        return True if physical is None else access.allowed(physical, need)

    def _may_create(self, logical: Path) -> bool | None:
        """``mkdir(parents=True)`` or a new file: the deepest existing ancestor must take entries."""
        for anc in logical.parents:
            q = self.overlay.lookup(anc) if self.overlay else anc
            if self.overlay.is_dir(anc) if self.overlay else anc.is_dir():
                return self._may(anc, 'attach')
            if q is not None and q.exists(follow_symlinks=False):
                return False  # a non-directory in the way: mkdir raises
        return None

    def permits(self, action: str, rel: str, dst: str | None = None) -> bool | None:
        """Whether the release's own operation on the ORIGINAL entries would be allowed to this
        process (read-only, never a probe write; the tool's private stage is never evidence).

        ``write``: rewrite the existing file ``rel`` in place. ``create``: make ``rel`` (file or
        directory, missing parents included). ``remove``: unlink or rename the entry ``rel`` out of
        its parent. ``replace``: the engine's publication of a rewritten ``rel`` (a rename over it).
        ``move``: rename the entry ``rel`` to ``dst``. ``rmdir``: remove ``rel`` as an EMPTY real
        directory (any child, including names hidden from ``iterdir``, refuses). ``None``: unknown.
        """
        if action == 'write':
            if self.info(rel) is None or not self.is_file(rel):
                return None
            return self._may(self._resolve(rel), 'write')
        if action == 'create':
            return self._may_create(self._resolve(rel, follow_leaf=False))
        target = self._resolve(rel, follow_leaf=False)
        entry = self.info(rel, follow_symlinks=False)
        if entry is None:
            return None
        if action == 'remove':
            return self._may(target, 'detach')
        if action == 'replace':
            # The engine replaces the file the path resolves to (a leaf link stays).
            if self.info(rel) is None:
                return None
            resolved = self._resolve(rel)
            return _all(self._may(resolved, 'detach'), self._may(resolved.parent, 'attach'))
        if action == 'rmdir':
            if entry.kind != 'dir':
                return False  # rmdir of a link or a file raises
            names = self._children(target)
            if names:
                return False
            # An unlistable directory (no read access) may still be empty: unknown, not a refusal.
            detach = self._may(target, 'detach')
            return detach if names is not None else _all(None, detach)
        if action == 'move':
            if dst is None:
                raise ValueError('move needs a destination')
            other = self._resolve(dst, follow_leaf=False)
            checks = [self._may(target, 'detach'), self._may_create(other)]
            if entry.kind == 'dir' and os.name != 'nt' and other.parent != target.parent:
                checks.append(self._may(target, 'attach'))  # rename(2): '..' of the moved directory
            return _all(*checks)
        raise ValueError(f'unknown action: {action!r}')

    def rmdir(self, rel: str) -> None:
        """Delete an EMPTY real directory at commit, as ``os.rmdir`` would; a link, a file or a
        directory with any known child (also one hidden from ``iterdir``) raises ``OSError``.
        Publication IS ``os.rmdir``, atomic with emptiness: a directory that is not empty then (or
        that could not be listed here and is not empty) stays exactly as it is, as the native call
        refuses it. Emptiness is also checked before the commit intent where it can be listed.
        A directory whose metadata rollback could not recreate (``dirmeta.capture``: an owner this
        process cannot give back, an extended attribute it cannot set, ...) is left: nothing is
        staged, the call returns, and the run reports one ``directory-kept`` notice for it."""
        overlay, p = self._write(rel, leaf=False)
        entry = self.info(rel, follow_symlinks=False)
        if entry is None:
            raise FileNotFoundError(rel)
        if entry.kind != 'dir':
            raise NotADirectoryError(rel)
        if self._children(p):
            raise OSError(errno.ENOTEMPTY, os.strerror(errno.ENOTEMPTY), rel)
        physical = self._physical(p)
        if physical is not None:
            _, reason = dirmeta.capture(physical)
            if reason is not None:
                overlay.keep(self.home, relative(rel).as_posix(), reason)
                return
        overlay.rmdir(p, self.home)

    def _children(self, target: Path) -> set[str] | None:
        """Names in a directory as the transaction leaves it; None when it cannot be listed."""
        try:
            return self.overlay.children(target) if self.overlay else {q.name for q in target.iterdir()}
        except PermissionError:
            return None

    def mkdir(self, rel: str, *, mode: int = 0o700, exist_ok: bool = False) -> None:
        overlay, target = self._write(rel, leaf=False)
        if self.info(rel, follow_symlinks=False) is not None:
            if exist_ok and self.is_dir(rel):
                return
            raise FileExistsError(rel)
        overlay.guard_companion(target, self.home)
        overlay.stage(target, self.home, create=True, directory_mode=mode)

    def copy_text(self, src: str, dst: str, *, encoding: str, newline: str) -> None:
        overlay, target = self._write(dst)
        self._guard_companion_alias(overlay, dst, target)
        overlay.guard_companion(target, self.home)
        if self.info(dst, follow_symlinks=False) is not None:
            raise FileExistsError(dst)
        overlay.copy_text(self._resolve(src), target, self.home, encoding, newline)

    def grant_read(self, rel: str) -> None:
        """Start the owner-read grant of a pending chmod now, for a reader that cannot (a hold)."""
        overlay = self.overlay
        if self.readonly or overlay is None:
            raise ReadOnlyViewError(self.id)
        if (p := self._read(rel)) is not None:
            overlay.grant_read(p, self._resolve(rel), self.home)

    def _read(self, rel: str) -> Path | None:
        """Return the physical read location, or None for an overlay tombstone."""
        try:
            p = self._resolve(rel)
        except FileNotFoundError:
            return None
        return self.overlay.content(p) if self.overlay else p

    def exists(self, rel: str) -> bool:
        """Follow the leaf link; dangling links do not exist for content reads."""
        return self.is_file(rel) or self.is_dir(rel)

    def is_file(self, rel: str) -> bool:
        """Test the currently visible file."""
        p = self._read(rel)
        return p is not None and p.is_file()

    def is_dir(self, rel: str) -> bool:
        """Include implicit parents of staged creates."""
        try:
            p = self._resolve(rel)
        except FileNotFoundError:
            return False
        return self.overlay.is_dir(p) if self.overlay else p.is_dir()

    def read_bytes(self, rel: str) -> bytes:
        """Read the most recent staged or original contents."""
        p = self._read(rel)
        if p is None:
            raise FileNotFoundError(rel)
        if self.overlay is not None and not self.readonly:
            self.overlay.grant_read(p, self._resolve(rel), self.home)
        return p.read_bytes()

    def read_prefix(self, rel: str, size: int) -> bytes:
        """Read at most size bytes from the visible physical file without staging it.

        For an open store this is the on-disk main file, not a SQLite snapshot:
        cached pages and WAL frames may not be reflected during a write transaction.
        """
        if size < 0:
            raise ValueError('negative prefix size')
        path = self._read(rel)
        if path is None:
            raise FileNotFoundError(rel)
        if self.overlay is not None and not self.readonly:
            self.overlay.grant_read(path, self._resolve(rel), self.home)
        with path.open('rb', buffering=0) as stream:
            return stream.read(size)

    def read_text(self, rel: str) -> str:
        """Read UTF-8 without its BOM and normalize line endings."""
        return self.read_bytes(rel).decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")

    def iterdir(self, rel: str = "") -> Iterator[str]:
        """Yield visible direct children in sorted home-relative order."""
        p = self._resolve(rel)
        names = self.overlay.children(p) if self.overlay else {q.name for q in p.iterdir()}
        return iter((PurePosixPath(rel) / n).as_posix() for n in sorted(names) if not reserved(n))

    def glob(self, pattern: str) -> Iterator[str]:
        """Match logical paths without recursively descending through symlink cycles."""
        parts = relative(pattern, pattern=True).parts
        found: set[str] = set()

        def visit(rel: str, i: int) -> None:
            if i == len(parts):
                if rel and (not pattern.endswith("/") or self.is_dir(rel)):
                    found.add(rel)
                return
            if not self.is_dir(rel):
                return
            part = parts[i]
            if part == "**":
                visit(rel, i + 1)
            for child in self.iterdir(rel):
                if part == "**":
                    node = self._resolve(rel) / PurePosixPath(child).name
                    physical = self.overlay.lookup(node) if self.overlay else node
                    if physical is None or not physical.is_symlink():
                        visit(child, i)
                elif PurePosixPath(child).match(part):
                    visit(child, i + 1)

        visit("", 0)
        return iter(sorted(found))

    def fingerprint(self, rel: str) -> tuple[int, str] | None:
        """Use one opened file for both size and streamed digest."""
        path = self._read(rel)
        if path is None:
            return None
        flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NONBLOCK', 0)
        try:
            fd = os.open(path, flags)
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            return None
        except PermissionError:
            # Windows cannot open directories with os.open. Preserve real access errors.
            if os.name == 'nt' and stat.S_ISDIR(path.stat().st_mode):
                return None
            raise
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                return None
            with os.fdopen(fd, 'rb', closefd=False) as stream:
                return info.st_size, hashlib.file_digest(stream, 'sha256').hexdigest()
        finally:
            os.close(fd)

    def store_exists(self, rel: str) -> bool:
        """Test the main file without opening SQLite."""
        return self.is_file(rel)

    def store_reader(self, rel: str, *, private: bool = False) -> sqlite3.Connection:
        """Open a view-owned snapshot; subsequent writer changes are not visible.

        An original that cannot be looked at or read raises ``StoreUnreadableError``. With ``private``
        SQLite never opens the original, only the tool's complete copy of the members it uses: every
        SQLite error, and every other ``OSError``, is then the tool's own failure or damage in the data.
        """
        self._require_live()
        with original_read():
            self.admit_store(rel)
            logical = self._store_path(rel)
            p = self.overlay.lookup(logical) if self.overlay else logical
            if p is None:
                raise FileNotFoundError(rel)
        if self.overlay:
            staged = p in self.overlay.stages
            # Only the write phase starts a read grant (EG2-02); a read-only view
            # (predicate, notice) reads what is live, including a grant already applied.
            if not self.readonly:
                self.overlay.grant_family_read(logical, self.home)
            # Beside a stage only the original's own entries count, by name.
            beside = [q for main in (logical, self.overlay.stages.get(p)) if staged and main is not None
                      for q in (main, *(companion(main, suffix) for suffix in SIDECARS))]
            with original_read(*beside):
                try:
                    family = self.overlay.visible_family(logical, self.home, rel)
                except sqlite3.OperationalError as exc:
                    # No connection is open yet: a look at the original that failed, as SQLite words it.
                    cause = exc.__cause__
                    if staged or not private or not isinstance(cause, OSError) or cause.errno in _RESOURCES:
                        raise
                    raise _unreadable(cause) from exc
                if family is None:
                    raise FileNotFoundError(rel)
            probe = self.work / 'probe' / self.overlay.txn
            if probe.resolve() != probe:
                raise ValueError(f'unsafe probe directory: {probe}')
            with nullcontext() if staged else original_read(p, *family.members.values()):
                conn = reader(p, probe, label=rel, members=family.members, snapshot=staged,
                              private=private and not staged)
        else:
            installation = self.installation or Installation(self.home.path, (self.home,))
            with original_read(p, *(companion(p, suffix) for suffix in SIDECARS)):
                conn = reader(p, self.probe_dir, installation=installation, label=rel, private=private)
        self.readers.append(conn)
        return conn

    def store_digest(self, rel: str) -> str:
        """SHA-256 of the main file ``store(rel)`` would expose right after staging; stages nothing.

        A family with sidecars is recovered on a private copy by the statements staging runs. A
        file that is already staged, or has no sidecar, is hashed as it is: staging copies it
        byte for byte and does not recover it again. Like ``store`` it refuses a store that a link
        or another name puts out of reach, and leaves out companions SQLite does not open.
        """
        self._require_live()
        self.admit_store(rel)
        logical = self._store_path(rel)
        overlay = self.overlay
        if overlay is None:
            main = regular_member(logical, rel)
            sides = family_members(logical, rel) if main is not None else {}
        else:
            # The members and read grants of store_reader and staging, from the same question.
            family = overlay.visible_family(logical, self.home, rel, grant=not self.readonly)
            main = family.main if family is not None else None
            sides = family.members if family is not None and main not in overlay.stages else {}
        if main is None:
            raise FileNotFoundError(rel)
        if not sides:
            return sha256_file(main)
        if overlay:
            probe = self.work / 'probe' / overlay.txn
            if probe.resolve() != probe:
                raise ValueError(f'unsafe probe directory: {probe}')
            private_directory(probe)
        else:
            probe = outside(self.installation or Installation(self.home.path, (self.home,)), self.probe_dir)
        return recovered_digest(main, sides, probe)

    def close(self) -> None:
        """Close all outstanding readers and erase their probe copies."""
        for conn in self.readers:
            conn.close()
        self.readers.clear()

    def _write(self, rel: str, *, leaf: bool = True, admit: bool = True) -> tuple[Overlay, Path]:
        """Require a transaction; structural edits address the leaf entry, not its target.

        Every edit goes through here, so a database behind a link is admitted (``linked_fault``)
        whichever call reaches it first. Any other linked file has no -wal or -journal beside it.
        """
        if self.readonly or self.overlay is None:
            raise ReadOnlyViewError(self.id)
        p = self._resolve(rel, follow_leaf=leaf)
        if p == self.home.path or p == p.parent:
            raise ValueError("cannot replace a home or filesystem root")
        if admit:
            self.admit_store(rel, store=False)
        return self.overlay, p

    def writable(self, rel: str) -> Path:
        """Return the unique staged copy of an existing real file."""
        overlay, p = self._write(rel)
        self._guard_companion_alias(overlay, rel, p)
        metadata = overlay.guard_companion(p, self.home, metadata_stage=True)
        main = overlay.family_in_use(p)
        stage = overlay.stage(p, self.home, create=False)
        if metadata:
            overlay.metadata_companions[stage] = rel
        if main and stage in overlay.preimages:
            # Reading through the copy is fine; changed bytes would split the family.
            overlay.plain_mains[stage] = rel
        return stage

    def create(self, rel: str, *, follow_symlinks: bool = True) -> Path:
        """Stage a new regular file, optionally addressing the leaf entry."""
        overlay, p = self._write(rel, leaf=follow_symlinks)
        self._guard_companion_alias(overlay, rel, p)
        overlay.guard_companion(p, self.home)
        return overlay.stage(p, self.home, create=True)

    def write_bytes(self, rel: str, data: bytes) -> None:
        """Create or replace staged bytes."""
        overlay, p = self._write(rel)
        self._guard_companion_alias(overlay, rel, p)
        if overlay.guard_companion(p, self.home, data=data):
            return
        if overlay.family_in_use(p) and (self._read(rel) or p).read_bytes() != data:
            raise overlay.family_error(p, self.home, 'cannot write a SQLite main beside its companions; '
                                       'use store() or promote_store')
        overlay.stage(p, self.home, create=not self.exists(rel), data=data)

    def _guard_companion_alias(self, overlay: Overlay, rel: str, target: Path) -> None:
        leaf = self._resolve(rel, follow_leaf=False)
        if target != leaf:
            overlay.guard_companion(leaf, self.home)

    def write_in_place(self, rel: str, data: bytes) -> None:
        """Rewrite the existing regular file ``rel`` (a leaf link is followed) IN PLACE at commit: the
        same inode is truncated and written, as the release's ``write_text`` does, so it needs no
        write access to the directory and every hard link sees the new bytes. The original bytes and
        mode are saved in the transaction's backup slot before the write; rollback and recovery write
        them back into the same inode. Reads in this transaction see ``data``. Use it only where the
        release writes in place; ``write_bytes`` (replacement) stays the default."""
        overlay, p = self._write(rel)
        if not self.is_file(rel):
            raise FileNotFoundError(rel)
        self._guard_companion_alias(overlay, rel, p)
        if overlay.guard_companion(p, self.home, data=data):
            return
        if overlay.family_in_use(p) and (self._read(rel) or p).read_bytes() != data:
            raise overlay.family_error(p, self.home, 'cannot write a SQLite main beside its companions; '
                                       'use store() or promote_store')
        overlay.stage(p, self.home, create=False, inplace=True, data=data)

    def write_text(self, rel: str, text: str) -> None:
        """Preserve the visible file's BOM and first newline convention."""
        self._write(rel)
        old = self.read_bytes(rel) if self.is_file(rel) else b""
        i = next((i for i, b in enumerate(old) if b in (10, 13)), len(old))
        newline = "\r\n" if old[i : i + 2] == b"\r\n" else "\r" if old[i : i + 1] == b"\r" else "\n"
        payload = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", newline).encode()
        self.write_bytes(rel, (codecs.BOM_UTF8 if old.startswith(codecs.BOM_UTF8) else b"") + payload)

    def verify_published(self, rel: str) -> None:
        """Have the commit hash the published file and compare it with its staged image (HI-06)."""
        overlay, p = self._write(rel)
        overlay.verify_published(p)

    def remove(self, rel: str) -> None:
        """Delete the directory entry itself at commit."""
        overlay, p = self._write(rel, leaf=False)
        overlay.remove(p, self.home)

    def move(self, src: str, dst: str) -> None:
        """Rename entries, never the objects named by leaf symlinks."""
        overlay, a = self._write(src, leaf=False)
        _, b = self._write(dst, leaf=False)
        overlay.move(a, b, self.home)

    def move_store_raw(self, src: str, dst: str, *, companions: Mapping[str, str | None]) -> None:
        overlay, a = self._write(src, leaf=False)
        if not a.is_relative_to(self.home.path):
            raise StoreFamilyError(src, 'out-of-scope')

        def target(name: str) -> Path:
            _, p = self._write(name, leaf=False)
            if not p.is_relative_to(self.home.path):
                raise StoreFamilyError(name, 'out-of-scope')
            return p

        b = target(dst)
        destinations = {suffix: target(name) if name is not None else None
                        for suffix, name in companions.items()}
        overlay.move_store_raw(a, b, self.home, destinations)

    def copy(self, src: str, dst: str, *, preserve_metadata: bool = False,
             source_home: HomeView | None = None) -> None:
        """Stream the visible source into a new staged file."""
        overlay, target = self._write(dst)
        self._guard_companion_alias(overlay, dst, target)
        origin = self if source_home is None else source_home
        if not isinstance(origin, View) or origin.overlay is not overlay:
            raise ValueError('copy source must belong to this transaction')
        source = origin._resolve(src)
        overlay.guard_family_split(source, origin.home, copy_main=True)
        overlay.copy(source, target, self.home, preserve_metadata=preserve_metadata)

    def savepoint(self, rel: str) -> Callable[[], None]:
        """Remember what is staged for ``rel`` now; the returned call puts exactly that back."""
        overlay, p = self._write(rel, admit=False)
        return overlay.savepoint(p)

    def discard(self, rel: str) -> None:
        """Restore the selected subtree's original overlay image."""
        overlay, p = self._write(rel, leaf=False, admit=False)
        _, target = self._write(rel, admit=False)
        overlay.discard({p, target}, rel)

    def copy_store(self, src: str, dst: str) -> None:
        """Copy every present member without asking SQLite to open it."""
        overlay, target = self._write(dst, leaf=False)
        overlay.guard_companion(target, self.home)
        self.admit_store(src)
        overlay.copy_store(self._store_path(src), target, self.home, label=src)

    def promote_store(self, src: str, dst: str) -> None:
        """Publish the candidate only in the overlay; keep dst's actual pre-image."""
        overlay, a = self._write(src)
        _, b = self._write(dst, admit=False)
        self.admit_store(dst)
        overlay.guard_companion(a, self.home)
        overlay.guard_companion(b, self.home)
        overlay.promote_store(a, b, self.home)

    def store(self, rel: str, *, raw: bool = False,
              lineage: tuple[StoreLineage, ...] = ()) -> sqlite3.Connection:
        """Open only a staged copy, including all original recovery sidecars."""
        overlay, _ = self._write(rel, admit=False)
        p = self._store_path(rel)
        overlay.guard_companion(p, self.home)
        return overlay.store(p, self.home, admit=lambda: self.admit_store(rel), raw=raw, label=rel,
                             lineage=lineage)


class ReadOnlyViews(tuple[View, ...]):
    """Sequence-compatible resource scope for detection and planning."""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc: type[BaseException] | None, value: BaseException | None, tb: TracebackType | None
    ) -> None:
        for view in self:
            view.close()


def readonly_views(installation: Installation, *, probe_dir: Path | None = None) -> ReadOnlyViews:
    """Use as a context manager to deterministically close every detection probe."""
    views = ReadOnlyViews(View(h, installation.root / '.upgrade', installation=installation,
                               probe_dir=probe_dir) for h in installation.homes)
    for view in views:
        view.names = views[0].names
    return views
