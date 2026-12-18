"""Directories an elevated Windows process creates must stay usable by the same user unelevated.

Since CPython 3.13, ``os.mkdir(path, 0o700)`` on Windows applies a protected DACL of exactly
SYSTEM, Administrators and OWNER RIGHTS. An elevated process's default owner is
``BUILTIN\\Administrators``, so OWNER RIGHTS resolves to Administrators too, and the user's own
non-elevated token (where Administrators is deny-only) gets ``WinError 5`` on the directory and on
everything created inside it (#139845, #139485, the ``gateway-locks`` reports in #134889 W2). A plain
``mkdir`` inherits its parent's ACL instead, which under ``%LOCALAPPDATA%`` names the user, so the
``mode=0o700`` sites are the ones that strand the user.

:func:`make_user_dir` is the one place Hermes state/lock/log directories are created. Off Windows,
or in a non-elevated process, it is exactly ``Path.mkdir``. In an elevated Windows process it adds
an explicit, inheriting full-control ACE for the token's user SID to the directory, so the directory
and every child created later stay usable by that user after elevation ends. An elevated call on an
existing directory re-grants the same ACE, which repairs a directory an earlier elevated run left
behind; the pywin32 write does not propagate, so when it had to write, the entries already inside
(an old token lock) are granted too, once, never through a link. A non-elevated process cannot change such a DACL; callers that hit one report it once with
:func:`unusable_dir_remedy`.

An elevated grant never goes through a junction, symlink or other reparse point (nor a hard-linked
file): same-user medium-integrity code can swap any entry under the home for a junction to e.g.
``C:\\Program Files\\X``, and a grant that followed it would hand the user full control of the
target across the UAC boundary. The path is lstat-checked first, and the pywin32 grant opens it with
``FILE_FLAG_OPEN_REPARSE_POINT`` and re-checks the handle, so a swap after the check is not followed
either; the icacls fallback passes ``/L``. :func:`grant_tree_user_access` is the recursive form
(the post-update repair), pruning every reparse point instead of descending into it.
"""
from __future__ import annotations

import contextvars
import functools
import logging
import os
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

log = logging.getLogger(__name__)

_TOKEN_QUERY = 0x0008
_TOKEN_USER = 1
_TOKEN_ELEVATION = 20
_TOKEN_ELEVATION_TYPE = 18
TOKEN_ELEVATION_TYPE_DEFAULT = 1  # no split token: UAC off, or the built-in Administrator

FILE_ATTRIBUTE_DIRECTORY = 0x10
FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_READ_CONTROL = 0x00020000
_WRITE_DAC = 0x00040000
_FILE_SHARE_ALL = 0x7  # read | write | delete: never block another Hermes process
_OPEN_EXISTING = 3
_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000  # needed to open a directory handle
_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000  # open the link itself, never its target


class ReparsePointRefused(OSError):
    """The grant target is (or became) a junction, symlink, other reparse point or hard link."""


def is_reparse_point(path: str | Path) -> bool:
    """True when *path* itself is a symlink, junction or other reparse point (never followed), or
    cannot be lstat-ed at all; the safe answer for "may an elevated grant act on this path"."""
    try:
        st = os.lstat(path)
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT:
        return True
    isjunction = getattr(os.path, "isjunction", None)  # 3.12+; st_file_attributes covers 3.11
    return bool(isjunction and isjunction(path))


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def process_elevation(pid: int | None = None) -> bool | None:
    """``TokenElevation`` of *pid*'s token (default: this process). The ONE elevation probe: the
    grants below, the refused-owner naming in ``gateway.runtime_bootstrap_windows`` and the
    Windows service installer all read it. None when the process or its token cannot be opened
    (across an elevation boundary that refusal is itself an answer the caller interprets)."""
    value = _token_dword(pid, _TOKEN_ELEVATION)
    return None if value is None else bool(value)


def process_elevation_type() -> int | None:
    """This process's ``TokenElevationType``: 1 Default (no split token: UAC off, or the built-in
    Administrator without Admin Approval Mode), 2 Full (UAC-elevated, with a normal twin), 3 Limited.
    None off Windows or on any error."""
    return _token_dword(None, _TOKEN_ELEVATION_TYPE) if sys.platform == "win32" else None


def _token_dword(pid: int | None, info_class: int) -> int | None:
    """One DWORD-sized ``GetTokenInformation`` class of *pid*'s token (default: this process)."""
    import ctypes
    from ctypes import wintypes

    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    advapi.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                           ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    own = pid is None
    process = kernel.GetCurrentProcess() if own else kernel.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION,
                                                                         False, pid)
    if not process:
        return None
    token = wintypes.HANDLE()
    try:
        if not advapi.OpenProcessToken(process, _TOKEN_QUERY, ctypes.byref(token)):
            return None
        value, size = wintypes.DWORD(), wintypes.DWORD()
        if not advapi.GetTokenInformation(token, info_class, ctypes.byref(value),
                                          ctypes.sizeof(value), ctypes.byref(size)):
            return None
        return value.value
    finally:
        if token:
            kernel.CloseHandle(token)
        if not own:  # the pseudo-handle of GetCurrentProcess is never closed
            kernel.CloseHandle(process)


@functools.lru_cache(maxsize=1)
def process_is_elevated() -> bool:
    """True for an elevated (UAC full-token) Windows process; False elsewhere or on any error."""
    if sys.platform != "win32":
        return False
    return bool(process_elevation())


def _strip_win32_prefix(path: str) -> str:
    if path.startswith("\\\\?\\UNC\\"):
        return "\\\\" + path[8:]
    return path.removeprefix("\\\\?\\")


def _grant_with_pywin32(path: Path, is_dir: bool, expected: str | None = None) -> bool:
    """Write the ACE on the handle; True when it was written (False: already present). The write
    does NOT propagate (``SetKernelObjectSecurity``), so a written dir's existing children are owed."""
    import ntsecuritycon
    import win32api
    import win32file
    import win32security

    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32security.TOKEN_QUERY)
    user_sid = win32security.GetTokenInformation(token, win32security.TokenUser)[0]
    # Act on the handle, never the name: GetFileSecurity/SetFileSecurity resolve a junction or symlink
    # to its target, so a swap after the lstat check would still redirect the grant.
    handle = win32file.CreateFile(str(path), _READ_CONTROL | _WRITE_DAC, _FILE_SHARE_ALL, None, _OPEN_EXISTING,
                                  _FILE_FLAG_BACKUP_SEMANTICS | _FILE_FLAG_OPEN_REPARSE_POINT, None)
    try:
        if expected is not None:
            # A parent swapped for a junction after the lstat checks resolves the name elsewhere.
            final = _strip_win32_prefix(win32file.GetFinalPathNameByHandle(handle, 0))
            if os.path.normcase(final.rstrip("\\")) != os.path.normcase(expected.rstrip("\\")):
                raise ReparsePointRefused(f"{path} resolves to {final}, not {expected}")
        info = win32file.GetFileInformationByHandle(handle)
        attributes, links = info[0], info[7]
        if attributes & FILE_ATTRIBUTE_REPARSE_POINT:
            raise ReparsePointRefused(f"{path} is a junction, symlink or other reparse point")
        if not attributes & FILE_ATTRIBUTE_DIRECTORY and links > 1:
            raise ReparsePointRefused(f"{path} is a hard link ({links} names); its other names may be outside")
        is_dir = bool(attributes & FILE_ATTRIBUTE_DIRECTORY)
        descriptor = win32security.GetKernelObjectSecurity(handle, win32security.DACL_SECURITY_INFORMATION)
        dacl = descriptor.GetSecurityDescriptorDacl()
        inherit = (win32security.OBJECT_INHERIT_ACE | win32security.CONTAINER_INHERIT_ACE) if is_dir else 0
        if dacl is not None:
            for index in range(dacl.GetAceCount()):
                (ace_type, flags, *_), mask, sid = dacl.GetAce(index)[:3]
                if (ace_type == win32security.ACCESS_ALLOWED_ACE_TYPE and sid == user_sid
                        and mask & ntsecuritycon.FILE_ALL_ACCESS == ntsecuritycon.FILE_ALL_ACCESS
                        and flags & inherit == inherit and not flags & win32security.INHERIT_ONLY_ACE):
                    return False  # already granted: never grow the DACL on repeat calls
        else:
            dacl = win32security.ACL()
        dacl.AddAccessAllowedAceEx(win32security.ACL_REVISION_DS, inherit, ntsecuritycon.FILE_ALL_ACCESS, user_sid)
        descriptor.SetSecurityDescriptorDacl(True, dacl, False)
        # The handle form of SetFileSecurity: same semantics (no propagation walk), no name resolution.
        win32security.SetKernelObjectSecurity(handle, win32security.DACL_SECURITY_INFORMATION, descriptor)
        return True
    finally:
        handle.Close()


def filtered_token_unusable(paths: list[Path]) -> list[Path] | None:
    """Which of *paths* this user's filtered (non-elevated) token could not read and write, by the
    kernel's own ``AccessCheck`` against each entry's security descriptor. The token stands in for
    UAC's filtered twin the way the Windows tests build it: Administrators deny-only, every
    privilege but SeChangeNotify removed. None when it cannot be answered (no pywin32, any error)."""
    try:
        import ntsecuritycon as con
        import win32api
        import win32file
        import win32security
    except ImportError:
        return None
    info = win32security.OWNER_SECURITY_INFORMATION | win32security.GROUP_SECURITY_INFORMATION \
        | win32security.DACL_SECURITY_INFORMATION
    want = con.FILE_GENERIC_READ | con.FILE_GENERIC_WRITE
    mapping = (con.FILE_GENERIC_READ, con.FILE_GENERIC_WRITE, con.FILE_GENERIC_EXECUTE, con.FILE_ALL_ACCESS)
    try:
        process = win32security.OpenProcessToken(
            win32api.GetCurrentProcess(), win32security.TOKEN_DUPLICATE | win32security.TOKEN_QUERY)
        admins = win32security.ConvertStringSidToSid("S-1-5-32-544")
        restricted = win32security.CreateRestrictedToken(
            process, win32security.DISABLE_MAX_PRIVILEGE, [(admins, 0)], None, None)
        token = win32security.DuplicateToken(restricted, win32security.SecurityIdentification)
        unusable = []
        for path in paths:
            handle = win32file.CreateFile(str(path), _READ_CONTROL, _FILE_SHARE_ALL, None, _OPEN_EXISTING,
                                          _FILE_FLAG_BACKUP_SEMANTICS | _FILE_FLAG_OPEN_REPARSE_POINT, None)
            try:
                descriptor = win32security.GetKernelObjectSecurity(handle, info)
            finally:
                handle.Close()
            # The pair is the access status and the granted mask: a refusal is (0, 0), a grant
            # carries the mask, so its larger value decides without relying on the pair's order.
            first, second = win32security.AccessCheck(descriptor, token, want, mapping)[:2]
            if max(first, second) & want != want:
                unusable.append(path)
        return unusable
    except Exception as exc:  # health: allow BLE001 -- pywintypes.error is not an OSError; unknown, not unusable
        log.debug("Could not check the filtered token's access: %s", exc)
        return None


@functools.lru_cache(maxsize=1)
def _whoami_sid() -> str:
    whoami = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"], capture_output=True, text=True,
                            check=True, encoding="utf-8", errors="replace", timeout=_bounded_timeout(30))
    sid = whoami.stdout.strip().rsplit(",", 1)[-1].strip().strip('"')
    if not sid.upper().startswith("S-1-"):
        raise OSError(f"could not resolve the current user SID from whoami: {whoami.stdout!r}")
    return sid


def _grant_with_icacls(path: Path, is_dir: bool, expected: str | None = None,
                       subtree_has_link: bool | None = None) -> None:
    """*subtree_has_link*: the caller's own walk already answered it (None: walk here)."""
    if expected is None:
        # icacls opens by name, so nothing pins the object between the checks and the write. Inside
        # the home the components were lstat-checked against a known root; with no expected root
        # (off-home, or a path whose home provenance was lost) there is nothing to check: refuse.
        raise ReparsePointRefused(f"{path} has no trusted root to check (icacls fallback, no pywin32)")
    if is_dir and subtree_has_link:
        raise ReparsePointRefused(f"{path} holds a junction, symlink or hard link (icacls fallback)")
    if is_dir and subtree_has_link is None:
        # icacls applies an inheritable ACE through SetNamedSecurityInfo, which also propagates it
        # down the existing subtree; refuse when that subtree holds a link it could descend into.
        # Walk the WHOLE subtree before judging: the generator appends a link it meets after its
        # last yield, so checking inside the loop admitted a tree whose only link came last. A
        # hard-linked file is refused too: the inherited ACE lands on its other names outside.
        nested: list[Path] = []
        linked = [entry for entry, entry_is_dir in iter_tree_without_reparse_points(path, nested)
                  if not entry_is_dir and _hard_linked_file(entry)]
        if nested or linked:
            raise ReparsePointRefused(f"{(nested + linked)[0]} under {path} is a junction, symlink or hard "
                                      "link (icacls fallback)")
    ace = f"*{_whoami_sid()}:(OI)(CI)F" if is_dir else f"*{_whoami_sid()}:F"
    # /L: act on a symbolic link or junction itself, not its target (the lstat check already refused
    # one; this covers a swap between that check and icacls opening the path). Without pywin32 there
    # is no handle to pin, so *expected* cannot be re-checked here.
    subprocess.run(["icacls", str(path), "/grant", ace, "/Q", "/L"], capture_output=True,
                   check=True, timeout=_bounded_timeout(60))


def _hard_linked_file(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return True
    return not stat.S_ISDIR(st.st_mode) and st.st_nlink > 1


def _grant(path: Path, is_dir: bool = True, expected: str | None = None,
           subtree_has_link: bool | None = None) -> bool:
    """Grant the token's user full control on *path* itself; raise :class:`ReparsePointRefused`
    for a reparse point or hard-linked file (or, with *expected*, a handle that resolves anywhere
    else) and anything else on failure.

    Returns True when the existing children are still owed: the pywin32 write does not propagate,
    while the icacls fallback (``SetNamedSecurityInfo``) does, and refuses a dir holding a link."""
    if is_reparse_point(path) or _hard_linked_file(path):
        raise ReparsePointRefused(f"{path} is a junction, symlink, other reparse point or hard link")
    try:
        return _grant_with_pywin32(path, is_dir, expected) and is_dir
    except ImportError:
        _grant_with_icacls(path, is_dir, expected, subtree_has_link)
        return False


def _components_below_home(path: Path) -> list[Path]:
    """*path* and each ancestor of it strictly below the Hermes home (lexically), outermost first;
    empty when *path* is not under the home. The home itself (and above) is the user's own choice
    and may legitimately be a link; an entry INSIDE it is what same-user code can swap."""
    try:
        from hermes_constants import get_hermes_home
        home = Path(os.path.abspath(get_hermes_home()))
        rel = Path(os.path.abspath(path)).relative_to(home)
    except (ImportError, ValueError, OSError):
        return []
    return [home.joinpath(*rel.parts[:i]) for i in range(1, len(rel.parts) + 1)]


def _expected_final(path: Path) -> str | None:
    """Where *path* must resolve when nothing below the home is a link: the home's real path plus
    the relative parts. None off-home (only the leaf's own open-reparse check applies there)."""
    components = _components_below_home(path)
    if not components:
        return None
    home = components[0].parent
    return os.path.join(os.path.realpath(home), *Path(os.path.abspath(path)).relative_to(home).parts)


def _warn_refused(path: Path, exc: BaseException) -> None:
    log.warning("Not granting the current user access to %s while elevated (%s): an elevated grant "
                "never follows a junction or link out of the Hermes home. If this is your own link, "
                "point HERMES_HOME (or the link) at the real directory.", path, exc)


def _elevated(elevated: bool | None) -> bool:
    """The host fact every grant decision takes: *elevated* as passed, else probed (an elevated
    Windows process; :func:`process_is_elevated` is False on every other host)."""
    return process_is_elevated() if elevated is None else elevated


def grant_user_access(path: str | Path, *, elevated: bool | None = None, repair_children: bool = False) -> bool:
    """Give the token's user an inheriting full-control ACE on *path* when this process is elevated.

    True when a grant was attempted and did not fail; False off Windows, when not elevated, when
    *path* is a junction/symlink/reparse point (refused, one warning), or when the grant failed
    (logged; the directory itself still exists). *elevated* defaults to the probed host fact.

    With *repair_children* (an existing dir an earlier elevated run may have filled), a write that
    does not propagate is followed by the same grant on everything already below *path*, never
    through a link; children are best-effort and never change the result."""
    if not _elevated(elevated):
        return False
    target = Path(path)
    try:
        for component in _components_below_home(target):
            if is_reparse_point(component):
                raise ReparsePointRefused(f"{component} is a junction, symlink or other reparse point")
        expected = _expected_final(target)
        children_owed = _grant(target, expected=expected)
    except ReparsePointRefused as exc:
        _warn_refused(target, exc)
        return False
    except Exception as exc:  # health: allow BLE001 -- pywintypes.error is not an OSError; never fail the mkdir
        log.warning("Could not grant the current user access to %s created while elevated (%s); a "
                    "non-elevated Hermes may not be able to use it. To repair, from an elevated prompt run: "
                    'icacls "%s" /reset /t', target, exc, target)
        return False
    if repair_children and children_owed:
        real = expected or os.path.realpath(target)
        skipped: list[Path] = []
        entries = [(p, d) for p, d in iter_tree_without_reparse_points(target, skipped) if p != target]
        _, _, failed = _grant_entries(target, real, entries, skipped)
        if failed:
            log.debug("Granting the existing entries under %s failed for %d, e.g. %s: %s",
                      target, len(failed), *failed[0])
    return True


# The tree grant's deadline, read by the walk between children: a directory's listing is checked
# without a yield, so the consumer's per-entry check alone could not stop it (#143124).
_walk_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar("_walk_deadline", default=None)


def _past(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def iter_tree_without_reparse_points(root: str | Path, skipped: list[Path]) -> Iterator[tuple[Path, bool]]:
    """Yield ``(path, is_dir)`` for *root* and everything under it, never entering or yielding a
    junction, symlink or other reparse point (each one is appended to *skipped* instead).

    ``os.walk`` is not enough: it follows directory junctions (``os.path.islink`` is False for one).
    Unreadable directories are skipped silently, like ``icacls /C``."""
    root = Path(root)
    if is_reparse_point(root):
        skipped.append(root)
        return
    stack = [root]
    deadline = _walk_deadline.get()
    while stack:
        directory = stack.pop()
        yield directory, True
        try:
            listing = os.scandir(directory)
        except OSError:
            continue
        with listing:
            # One entry at a time, never a whole directory listed and sorted first: a directory of
            # 100k links must not outlive the repair's budget before its first deadline check.
            while True:
                if _past(deadline):
                    raise AclGrantDeferred(0, skipped, [])
                try:
                    child = Path(next(listing).path)
                except StopIteration:
                    break
                except OSError:
                    break
                if is_reparse_point(child):
                    skipped.append(child)
                elif child.is_dir():
                    stack.append(child)
                else:
                    yield child, False


def _bounded_timeout(default: float) -> float:
    """*default* clamped to what is left of the tree grant's deadline (a subprocess wait must not
    outlive the budget either); raises :class:`AclGrantDeferred` once nothing is left."""
    deadline = _walk_deadline.get()
    if deadline is None:
        return default
    left = deadline - time.monotonic()
    if left <= 0:
        raise AclGrantDeferred(0, [], [])
    return min(default, left)


#: Bound on the working set :func:`grant_tree_user_access` grants before the bulk walk.
_WORKING_SET_CAP = 5_000


def working_set(root: Path, names: tuple[str, ...], truncated: list[Path] | None = None,
                ) -> list[tuple[Path, bool]]:
    """*root*, every entry directly in it, and every entry directly in each dir *names* lists
    under it, never a link: the bounded set a non-elevated Hermes needs to start, granted (and
    checked) before the bulk walk. Each of those dirs gets its own share of
    :data:`_WORKING_SET_CAP`, so a huge ``logs`` cannot crowd out ``sessions``; a dir whose
    share ran out is appended to *truncated* (its remaining entries are left to the bulk walk)."""
    entries: list[tuple[Path, bool]] = [(root, True)]
    share = _WORKING_SET_CAP // (1 + len(names))

    def add_children(directory: Path) -> None:
        taken = 0
        try:
            with os.scandir(directory) as listing:
                for entry in listing:
                    if taken >= share:
                        if truncated is not None:
                            truncated.append(directory)
                        return
                    child = Path(entry.path)
                    if not is_reparse_point(child):
                        entries.append((child, child.is_dir()))
                        taken += 1
        except OSError:
            pass

    add_children(root)
    for name in names:
        directory = root / name
        if directory.is_dir() and not is_reparse_point(directory):
            add_children(directory)
    return entries


def _grant_working_set(root: Path, real_root: str, names: tuple[str, ...],
                       deadline: float | None) -> tuple[list[Path], set[Path]]:
    """Grant :func:`working_set` first; return ``(left, done)``: the entries it left ungranted
    (failed, or not reached by *deadline*) and the ones it granted, which the bulk walk then skips.
    A link is refused and skipped, as in the bulk walk."""
    entries = working_set(root, names)
    left: list[Path] = []
    done: set[Path] = set()
    for index, (path, is_dir) in enumerate(entries):
        try:
            if _past(deadline):
                raise AclGrantDeferred(0, [], [])
            _grant(path, is_dir, os.path.join(real_root, *path.relative_to(root).parts))
        except ReparsePointRefused:
            continue
        except AclGrantDeferred:
            return left + [p for p, _ in entries[index:]], done
        except Exception:  # health: allow BLE001 -- pywintypes.error is not an OSError; reported as left
            left.append(path)
        else:
            done.add(path)
    return left, done


def grant_tree_user_access(root: str | Path, *, pin_root: bool = False,
                           elevated: bool | None = None,
                           deadline: float | None = None, progress=None, first: tuple[str, ...] = (),
                           ) -> tuple[int, list[Path], list[tuple[Path, str]]]:
    """Recursive :func:`grant_user_access` (the elevated post-update repair): grant the token's user
    full control on *root* and every directory and file under it, inheriting on directories.

    With *pin_root*, *root* is the operator's own choice (``HERMES_HOME``) and may itself be a link:
    it is resolved once and the walk runs below the real directory. A link BELOW it is still never
    entered or granted through.

    *deadline* is an absolute :func:`time.monotonic` value for the whole repair. The walk is
    consumed as it yields while the per-entry writer is available, so a large home never
    materialises every entry first — a 562k-entry home cost ~1.6 GB and minutes of silence
    before the first grant (#143124) — and the deadline can stop it between entries. The icacls
    fallback cannot stream (it needs the whole-tree link map first), but it is bounded by the
    same deadline in both of its stages, so neither branch can outlive the budget. Grants
    already made stand (they are idempotent); the rest raises :class:`AclGrantDeferred`.
    *progress*, when given, is called as ``(granted, skipped, failed)`` every
    ``_TREE_GRANT_PROGRESS_EVERY`` grants so a long repair can say it is moving.

    *first* names the dirs whose direct entries, with *root* and its own direct entries, are granted
    before the bulk walk (:func:`working_set`): the walk's order is the file system's, so without it
    a deadline could expire in a cache while ``sessions`` or ``gateway-locks`` stayed unusable. A
    deferral then carries the working-set entries left ungranted as ``essentials``.

    Returns ``(granted, skipped, failed)``: *skipped* are the reparse points (and hard-linked files)
    that were neither granted nor entered, *failed* the ``(path, reason)`` grants that raised. A
    no-op ``(0, [], [])`` off Windows or when not elevated (*elevated* defaults to the probe)."""
    if not _elevated(elevated):
        return 0, [], []
    root = Path(os.path.realpath(root) if pin_root else os.path.abspath(root))
    skipped: list[Path] = []
    real_root = os.path.realpath(root)
    # ONE walk either way: the streamed grants consume it as it yields, and when the per-entry
    # writer turns out to be missing (pywin32 absent or its extension fails to load) on the very
    # first entry, the icacls fallback materialises the rest of the same walk.
    walk = iter_tree_without_reparse_points(root, skipped)
    token = _walk_deadline.set(deadline)
    essentials: list[Path] = []
    done: set[Path] = set()
    try:
        if first:
            essentials, done = _grant_working_set(root, real_root, first, deadline)
            walk = (entry for entry in walk if entry[0] not in done)
        try:
            granted, skipped, failed = _grant_entries_streaming(
                root, real_root, walk, skipped, deadline=deadline, progress=progress)
        except _NativeWriterMissing as missing:
            # The icacls fallback writes with propagation and refuses a dir holding a link, so it
            # still needs the whole-tree link map one materialised walk provides. That walk is the
            # first thing a large home pays for, so it is bounded like the grants are (the walk
            # itself stops at the deadline): running out of budget here defers the repair with
            # nothing granted instead of materialising every entry past the deadline -- the wedged
            # launch #143124 reported.
            entries = [missing.entry, *walk]
            granted, skipped, failed = _grant_entries(root, real_root, entries, skipped,
                                                      deadline=deadline, progress=progress)
    except AclGrantDeferred as deferred:
        deferred.essentials, deferred.granted = essentials, deferred.granted + len(done)
        raise
    finally:
        _walk_deadline.reset(token)
    granted += len(done)
    if skipped:
        log.warning("Elevated ACL repair skipped %d junction/symlink/hard-link entr%s under %s (never "
                    "granted through): %s", len(skipped), "y" if len(skipped) == 1 else "ies", root,
                    ", ".join(str(p) for p in skipped[:5]) + (" ..." if len(skipped) > 5 else ""))
    return granted, skipped, failed


#: Called with the running counts so a long repair can say it is moving (#143124: 30+ minutes
#: of silence is indistinguishable from a hang).
_TREE_GRANT_PROGRESS_EVERY = 10_000


class AclGrantDeferred(RuntimeError):
    """The elevated tree grant ran out of its time budget; what it granted stands.

    Raised from the walk, not from a failed grant: the ACEs written so far are the same ones
    a finished repair would have written, so resuming later repeats them harmlessly. The point
    is that a home large enough to need half an hour can no longer hold the update tail — and
    with it the next launch — hostage (#143124).
    """

    def __init__(self, granted: int, skipped: list[Path], failed: list[tuple[Path, str]]):
        super().__init__(
            f"ACL repair stopped at its time budget after granting {granted} "
            f"entr{'y' if granted == 1 else 'ies'}"
        )
        self.granted = granted
        self.skipped = skipped
        self.failed = failed
        self.essentials: list[Path] = []  # working-set entries left ungranted (grant_tree_user_access)


class _NativeWriterMissing(Exception):
    """The per-entry (pywin32) writer cannot be imported; *entry* is the walked entry it failed on,
    still ungranted, so the caller can hand it with the rest of the walk to the icacls fallback."""

    def __init__(self, entry: tuple[Path, bool]):
        super().__init__("pywin32 is unavailable")
        self.entry = entry


def _grant_native(path: Path, is_dir: bool, expected: str) -> None:
    """:func:`_grant` with the pywin32 writer only: a missing writer raises ImportError instead of
    falling back to icacls, whose propagating write needs the link map a streamed walk lacks."""
    if is_reparse_point(path) or _hard_linked_file(path):
        raise ReparsePointRefused(f"{path} is a junction, symlink, other reparse point or hard link")
    _grant_with_pywin32(path, is_dir, expected)


def _grant_entries_streaming(root: Path, real_root: str, walk: Iterator[tuple[Path, bool]],
                             skipped: list[Path], *, deadline: float | None = None, progress=None,
                             ) -> tuple[int, list[Path], list[tuple[Path, str]]]:
    """Grant each entry of *walk* as it yields, never materialising the tree first, with the
    non-propagating writer (no link map needed). Raises :class:`_NativeWriterMissing` when the
    writer cannot be imported on the first entry, before anything was granted."""
    first = [True]

    def grant(path: Path, is_dir: bool, expected: str) -> None:
        was_first, first[0] = first[0], False
        try:
            _grant_native(path, is_dir, expected)
        except ImportError as exc:
            if was_first:
                raise _NativeWriterMissing((path, is_dir)) from exc
            raise

    return _grant_each(root, real_root, walk, skipped, grant, deadline=deadline, progress=progress)


def _grant_each(root: Path, real_root: str, entries, skipped: list[Path], grant, *,
                deadline: float | None, progress) -> tuple[int, list[Path], list[tuple[Path, str]]]:
    """The one grant loop both writers share: *grant* each entry at its pinned real path, count
    refusals into *skipped* and failures like ``icacls /C``, report progress every
    ``_TREE_GRANT_PROGRESS_EVERY`` grants, and stop at *deadline* (also when the walk feeding
    *entries* stops there) with :class:`AclGrantDeferred` carrying the counts reached."""
    granted, failed = 0, []
    iterator = iter(entries)
    while True:
        try:
            path, is_dir = next(iterator)
        except StopIteration:
            return granted, skipped, failed
        except AclGrantDeferred:
            raise AclGrantDeferred(granted, skipped, failed) from None
        if _past(deadline):
            raise AclGrantDeferred(granted, skipped, failed)
        try:
            grant(path, is_dir, os.path.join(real_root, *path.relative_to(root).parts))
        except ReparsePointRefused:
            skipped.append(path)
        except _NativeWriterMissing:
            raise
        except AclGrantDeferred:  # a clamped subprocess wait, or a subtree check, hit the deadline
            raise AclGrantDeferred(granted, skipped, failed) from None
        except Exception as exc:  # health: allow BLE001 -- pywintypes.error is not an OSError; keep going like /C
            failed.append((path, str(exc) or type(exc).__name__))
        else:
            granted += 1
            if progress is not None and not granted % _TREE_GRANT_PROGRESS_EVERY:
                progress(granted, skipped, failed)


def _link_ancestor_dirs(root: Path, linked: set[Path], deadline: float | None = None) -> set[Path]:
    """Every ancestor of *linked* that sits inside *root*, computed once per branch; stops at
    *deadline* like every other stage of the tree grant."""
    holds_link: set[Path] = set()
    for count, link in enumerate(linked - {root}):
        if not count % 256 and _past(deadline):
            raise AclGrantDeferred(0, [], [])
        if not link.is_relative_to(root):
            continue
        for parent in link.parents:
            if parent in holds_link:
                break
            holds_link.add(parent)
            if parent == root:
                break
    return holds_link


def _grant_entries(root: Path, real_root: str, entries: list[tuple[Path, bool]],
                   skipped: list[Path], *, deadline: float | None = None, progress=None,
                   ) -> tuple[int, list[Path], list[tuple[Path, str]]]:
    """Grant each walked entry on its own (the pywin32 write does not propagate). The ONE walk
    that produced *entries* and *skipped* also decides which dirs hold a link, so the icacls
    fallback never re-walks a subtree per directory (it refuses exactly those dirs, as before).
    Bounded by *deadline* like the streamed grants, the link scan included."""
    linked = {root, *skipped}  # a skipped link, or the root itself when it was skipped
    for path, is_dir in entries:
        if _past(deadline):
            raise AclGrantDeferred(0, skipped, [])
        if not is_dir and _hard_linked_file(path):
            linked.add(path)
    holds_link = _link_ancestor_dirs(root, linked, deadline)
    if root in skipped:
        holds_link.add(root)

    def grant(path: Path, is_dir: bool, expected: str) -> None:
        _grant(path, is_dir, expected, subtree_has_link=is_dir and path in holds_link)

    return _grant_each(root, real_root, entries, skipped, grant, deadline=deadline, progress=progress)


# Dir OBJECTS this elevated process already granted, as ``(path, volume serial, file id)`` from
# ``os.lstat`` (st_dev / st_ino are exactly those on Windows): the grant reads and may rewrite a
# DACL, and the callers (log handlers, lock acquires) re-enter on hot paths. Keyed by identity, not
# name: media release deletes a digest dir and the next capture recreates it at the same path.
_granted: set[tuple[Path, int, int]] = set()


def _identity(path: Path) -> tuple[Path, int, int] | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return path, st.st_dev, st.st_ino


def make_user_dir(path: str | Path, mode: int = 0o777, *, parents: bool = False, exist_ok: bool = False,
                  elevated: bool | None = None) -> Path:
    """``Path.mkdir`` (same arguments and defaults) that keeps an elevated Windows creation usable
    by the same user unelevated.

    Off Windows or unelevated this is ``Path.mkdir`` and nothing else. Elevated, every directory
    this call created (missing parents included) is granted the user's inheriting full-control ACE,
    and an existing leaf (the repair case) once per directory object per process, except that a
    component that is a junction/symlink/reparse point stops the grants with one warning. An
    existing leaf without ``exist_ok`` is still granted before the ``FileExistsError``. *elevated*
    is the host fact (default: probed); production passes nothing."""
    target = Path(path)
    if not _elevated(elevated):
        target.mkdir(mode=mode, parents=parents, exist_ok=exist_ok)
        return target
    created = []
    probe = target
    while not probe.exists() and probe.parent != probe:
        created.append(probe)
        probe = probe.parent
    try:
        target.mkdir(mode=mode, parents=parents, exist_ok=exist_ok)
    except FileExistsError:
        # ``Path.mkdir`` contract: an existing leaf still raises without exist_ok. The directory an
        # earlier elevated run left is repaired first, so the caller's error is never the reason a
        # non-elevated Hermes stays locked out of it.
        if target.is_dir() and not is_reparse_point(target):
            _grant_dirs(target, [target])
        raise
    _grant_dirs(target, list(reversed(created or [target])), fresh=set(created))
    return target


def repair_user_dir(path: str | Path) -> None:
    """:func:`make_user_dir`'s existing-leaf repair without its ``mkdir``: elevated, an existing
    directory gets the same once-per-object grant attempt; a missing *path* stays missing."""
    target = Path(path)
    if process_is_elevated() and target.is_dir():
        _grant_dirs(target, [target])


def _grant_dirs(target: Path, to_grant: list[Path], fresh: set[Path] = frozenset()) -> None:
    """Grant *to_grant*; a dir in *fresh* (this call created it) is always granted, an existing
    one once per verified object identity."""
    # A junction/symlink planted at (or swapped in for) the leaf, a created component, or any
    # existing ancestor inside the home: grant nothing, one warning (nothing past it is in the home).
    for component in dict.fromkeys([*_components_below_home(target), *to_grant]):
        if is_reparse_point(component):
            _warn_refused(component, ReparsePointRefused("junction, symlink or other reparse point"))
            return
    for directory in to_grant:
        key = _identity(directory)
        if key is None or (directory not in fresh and key in _granted):
            continue
        if grant_user_access(directory, elevated=True, repair_children=directory not in fresh):
            _granted.add(key)


def unusable_dir_remedy(path: str | Path, *, windows: bool | None = None) -> str:
    """The one-line repair for a directory this process may not use (owner from an elevated run).
    *windows* is the host fact (default: this host)."""
    if (os.name == "nt") if windows is None else windows:
        return f'from an elevated prompt run: icacls "{path}" /reset /t'
    return f'run: sudo chown -R "$(id -un)" "{path}"'
