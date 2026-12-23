"""Installation discovery and the read/write boundary presented to steps."""

import codecs
import os
import re
import sqlite3
import stat
import sys
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import mkdtemp
from types import TracebackType
from typing import TYPE_CHECKING, Self

from hermes_upgrade.engine.api import EntryInfo, ReadOnlyViewError
from hermes_upgrade.engine.probes import outside
from hermes_upgrade.lib.fsx import copy_file, private_directory, remove_tree

if TYPE_CHECKING:
    from hermes_upgrade.engine.staging import Overlay

SIDECARS = ("-wal", "-shm", "-journal")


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


def reader(path: Path, probe: Path | None, *, installation: Installation | None = None) -> sqlite3.Connection:
    """Use external scratch for nontransactional probes; clean originals need none."""
    directory = None
    if any(sidecar_size(Path(f"{path}{ext}")) for ext in ("-wal", "-journal")):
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
            for ext in ("", *SIDECARS):
                src = Path(f"{path}{ext}")
                if not ext or sidecar_size(src) is not None:
                    copy_file(src, directory / ("db" + ext), writable=True)
            path = directory / "db"
            with closing(sqlite3.connect(path, autocommit=True)) as recovery:
                recovery.execute("select count(*) from sqlite_schema").fetchone()
        uri = path.as_uri() + ("?mode=ro" if directory else "?mode=ro&immutable=1")
        conn = sqlite3.connect(uri, uri=True, autocommit=True, factory=Probe)
        conn.directory = directory
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA query_only=ON")
        return conn
    except BaseException:
        if directory:
            remove_tree(directory)
        raise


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


def _posix_unlinkable(entry: os.stat_result, path: Path, pending: int | None) -> bool:
    """unlink(2) needs the directory: write and search, the sticky rule; a mapped entry, no mount.

    The kernel answers for the effective user (mode, ACL, privilege, read-only filesystem). A mode
    ``pending`` for the directory in this transaction must grant it too; it cannot grant it alone,
    since the commit deletes before it changes modes.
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
    return os.access(parent, os.W_OK | os.X_OK, effective_ids=os.access in os.supports_effective_ids)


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
        todo = list(relative(rel).parts)
        here = self.home.path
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
            if q is None or not q.is_symlink() or (not todo and not follow_leaf):
                here = child
                continue
            hops += 1
            if hops > 40:
                raise ValueError(f"symlink loop: {rel!r}")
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

    def location(self, rel: str = "") -> str:
        return str(self._resolve(rel))

    def info(self, rel: str = "", *, follow_symlinks: bool = True) -> EntryInfo | None:
        try:
            logical = self._resolve(rel, follow_leaf=follow_symlinks)
        except FileNotFoundError:
            return None
        q = self.overlay.lookup(logical) if self.overlay else logical
        try:
            st = q.lstat() if q is not None else None
        except (FileNotFoundError, NotADirectoryError):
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
        if os.name != 'nt':
            self.overlay.chmod(target, self.home, stat.S_IMODE(mode), entry)

    def mkdir(self, rel: str, *, mode: int = 0o700, exist_ok: bool = False) -> None:
        overlay, target = self._write(rel, leaf=False)
        if self.info(rel, follow_symlinks=False) is not None:
            if exist_ok and self.is_dir(rel):
                return
            raise FileExistsError(rel)
        overlay.stage(target, self.home, create=True, directory_mode=mode)

    def copy_text(self, src: str, dst: str, *, encoding: str, newline: str) -> None:
        overlay, target = self._write(dst)
        if self.info(dst, follow_symlinks=False) is not None:
            raise FileExistsError(dst)
        overlay.copy_text(self._resolve(src), target, self.home, encoding, newline)

    def _read(self, rel: str) -> Path | None:
        """Return the physical read location, or None for an overlay tombstone."""
        try:
            p = self._resolve(rel)
        except FileNotFoundError:
            return None
        return self.overlay.lookup(p) if self.overlay else p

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
        if self.overlay is not None:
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
        if self.overlay is not None:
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

    def store_exists(self, rel: str) -> bool:
        """Test the main file without opening SQLite."""
        return self.is_file(rel)

    def store_reader(self, rel: str) -> sqlite3.Connection:
        """Return a view-owned read-only connection without mutating original sidecars."""
        p = self._read(rel)
        if p is None:
            raise FileNotFoundError(rel)
        if self.overlay:
            self.overlay.grant_family_read(self._resolve(rel), self.home)
            probe = self.work / 'probe' / self.overlay.txn
            if probe.resolve() != probe:
                raise ValueError(f'unsafe probe directory: {probe}')
            conn = reader(p, probe)
            if p in self.overlay.stages:
                self.overlay.stage_readers.setdefault(p, []).append(conn)
        else:
            installation = self.installation or Installation(self.home.path, (self.home,))
            conn = reader(p, self.probe_dir, installation=installation)
        self.readers.append(conn)
        return conn

    def close(self) -> None:
        """Close all outstanding readers and erase their probe copies."""
        for conn in self.readers:
            conn.close()
        self.readers.clear()

    def _write(self, rel: str, *, leaf: bool = True) -> tuple[Overlay, Path]:
        """Require a transaction; structural edits address the leaf entry, not its target."""
        if self.readonly or self.overlay is None:
            raise ReadOnlyViewError(self.id)
        p = self._resolve(rel, follow_leaf=leaf)
        if p == self.home.path or p == p.parent:
            raise ValueError("cannot replace a home or filesystem root")
        return self.overlay, p

    def writable(self, rel: str) -> Path:
        """Return the unique staged copy of an existing real file."""
        overlay, p = self._write(rel)
        return overlay.stage(p, self.home, create=False)

    def create(self, rel: str) -> Path:
        """Stage a new real file without replacing a dangling link to it."""
        overlay, p = self._write(rel)
        return overlay.stage(p, self.home, create=True)

    def write_bytes(self, rel: str, data: bytes) -> None:
        """Create or replace staged bytes."""
        self._write(rel)
        (self.writable(rel) if self.exists(rel) else self.create(rel)).write_bytes(data)

    def write_text(self, rel: str, text: str) -> None:
        """Preserve the visible file's BOM and first newline convention."""
        self._write(rel)
        old = self.read_bytes(rel) if self.is_file(rel) else b""
        i = next((i for i, b in enumerate(old) if b in (10, 13)), len(old))
        newline = "\r\n" if old[i : i + 2] == b"\r\n" else "\r" if old[i : i + 1] == b"\r" else "\n"
        payload = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", newline).encode()
        self.write_bytes(rel, (codecs.BOM_UTF8 if old.startswith(codecs.BOM_UTF8) else b"") + payload)

    def remove(self, rel: str) -> None:
        """Delete the directory entry itself at commit."""
        overlay, p = self._write(rel, leaf=False)
        overlay.remove(p, self.home)

    def move(self, src: str, dst: str) -> None:
        """Rename entries, never the objects named by leaf symlinks."""
        overlay, a = self._write(src, leaf=False)
        _, b = self._write(dst, leaf=False)
        overlay.move(a, b, self.home)

    def copy(self, src: str, dst: str) -> None:
        """Stream the visible source into a new staged file, preserving bytes and mode."""
        overlay, target = self._write(dst)
        overlay.copy(self._resolve(src), target, self.home)

    def discard(self, rel: str) -> None:
        """Drop only this file's stage and its SQLite recovery sidecars."""
        overlay, p = self._write(rel)
        overlay.discard(p)

    def store(self, rel: str) -> sqlite3.Connection:
        """Open only a staged copy, including all original recovery sidecars."""
        overlay, p = self._write(rel)
        return overlay.store(p, self.home)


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
    return ReadOnlyViews(View(h, installation.root / '.upgrade', installation=installation,
                              probe_dir=probe_dir) for h in installation.homes)
