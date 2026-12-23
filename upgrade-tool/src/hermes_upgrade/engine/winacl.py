"""Windows DACL grants for the ACL operation (owner ruling D4, 2026-12-16).

The grant mirrors hermes-agent v1.0.2 hermes_cli/hermes_dir_acl.py:160-209 (pywin32 backend): read
the object's DACL, and when no single ACCESS_ALLOWED ACE for the SID covers FILE_ALL_ACCESS with
OI|CI on a directory (no flags required on a file) and without INHERIT_ONLY, append one such ACE
(OI|CI on a directory, no flags on a file) at the end; a NULL DACL becomes an empty one first.
Inherited ACEs count. The low-level descriptor calls do not propagate to children (the release uses
Get/SetKernelObjectSecurity; this module uses GetFileSecurityW/SetFileSecurityW, which have the same
non-propagating semantics).

Descriptors are handled as SDDL text restricted to the DACL part (``D:<flags>(ace)(ace)...``), so
the decision and the edit are pure functions that run on any platform; only ``Backend`` touches the
OS. The rollback image of an entry is its DACL SDDL before the grant.

Verifiable only on Windows: the ctypes calls, the SDDL the OS emits (aliases, rights spelling), the
token SID, ACE order after SetFileSecurityW, and rollback by SDDL restore.
"""

import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

FILE_ALL_ACCESS = 0x1F01FF
# SDDL file and generic-free rights, as ConvertSecurityDescriptorToStringSecurityDescriptorW spells them.
RIGHTS = {
    'FA': 0x1F01FF, 'FR': 0x120089, 'FW': 0x120116, 'FX': 0x1200A0,
    'RC': 0x20000, 'SD': 0x10000, 'WD': 0x40000, 'WO': 0x80000,
    'CC': 0x1, 'DC': 0x2, 'LC': 0x4, 'SW': 0x8, 'RP': 0x10, 'WP': 0x20, 'DT': 0x40, 'LO': 0x80,
    'CR': 0x100,
}
# Well-known aliases a token user SID can be printed as; others need the OS (Backend.resolve).
ALIASES = {'SY': 'S-1-5-18', 'LS': 'S-1-5-19', 'NS': 'S-1-5-20'}
_ACE = re.compile(r'\(([^()]*)\)')


@dataclass(frozen=True, slots=True)
class Dacl:
    flags: str  # control flags after 'D:' (P, AI, AR), kept verbatim
    aces: tuple[str, ...] | None  # None: a NULL DACL (NO_ACCESS_CONTROL)


def parse(sddl: str) -> Dacl:
    """Split the DACL part of an SDDL string. Any other part (O:, G:, S:) is refused."""
    if not sddl.startswith('D:'):
        raise ValueError('not a DACL-only SDDL string')
    body = sddl[2:]
    head = body.split('(', 1)[0]
    if 'NO_ACCESS_CONTROL' in head:
        return Dacl(head.replace('NO_ACCESS_CONTROL', ''), None)
    aces = tuple(_ACE.findall(body))
    if ''.join(f'({a})' for a in aces) != body[len(head):]:
        raise ValueError('unexpected SDDL text after the DACL')
    return Dacl(head, aces)


def supported(sddl: str) -> bool:
    """Whether ``parse`` handles the descriptor losslessly. A descriptor it cannot handle (for
    example a conditional ACE, whose condition nests parentheses) is never edited: the grant of
    that entry is a best-effort failure, as any other DACL the release cannot change."""
    try:
        return render(parse(sddl)) == sddl
    except ValueError:
        return False


def render(dacl: Dacl) -> str:
    if dacl.aces is None:
        return f'D:{dacl.flags}NO_ACCESS_CONTROL'
    return 'D:' + dacl.flags + ''.join(f'({a})' for a in dacl.aces)


def mask(rights: str) -> int:
    if rights.lower().startswith('0x'):
        return int(rights, 16)
    if len(rights) % 2:
        raise ValueError(f'unknown SDDL rights: {rights}')
    total = 0
    for i in range(0, len(rights), 2):
        code = rights[i:i + 2]
        if code not in RIGHTS:
            return 0  # generic or unknown rights never count as FILE_ALL_ACCESS (as the release)
        total |= RIGHTS[code]
    return total


def _flags(text: str) -> set[str]:
    return {text[i:i + 2] for i in range(0, len(text), 2)}


def same_sid(text: str, sid: str, resolve: Callable[[str], str] | None = None) -> bool:
    if text.upper().startswith('S-'):
        return text.upper() == sid.upper()
    full = ALIASES.get(text) or (resolve(text) if resolve else None)
    return full is not None and full.upper() == sid.upper()


def covers(sddl: str, sid: str, directory: bool, resolve: Callable[[str], str] | None = None) -> bool:
    """Copied from hermes-agent v1.0.2 hermes_cli/hermes_dir_acl.py:168-185 (the ACE test)."""
    dacl = parse(sddl)
    for ace in dacl.aces or ():
        parts = ace.split(';')
        if len(parts) < 6 or parts[0] != 'A':
            continue
        flags = _flags(parts[1])
        if 'IO' in flags or (directory and not {'OI', 'CI'} <= flags):
            continue
        if mask(parts[2]) & FILE_ALL_ACCESS == FILE_ALL_ACCESS and same_sid(parts[5], sid, resolve):
            return True
    return False


def granted(sddl: str, sid: str, directory: bool) -> str:
    """The DACL with the release's ACE appended (a NULL DACL starts empty)."""
    dacl = parse(sddl)
    ace = f'A;{"OICI" if directory else ""};FA;;;{sid}'
    return render(Dacl(dacl.flags, (*(dacl.aces or ()), ace)))


def _ace_key(ace: str, resolve: Callable[[str], str] | None) -> tuple[str, ...]:
    parts = ace.split(';')
    if len(parts) != 6:
        return (ace,)  # an object or conditional ACE: only its verbatim text is the same ACE
    kind, flags, rights, obj, inherit, who = parts
    codes = [rights[i:i + 2] for i in range(0, len(rights), 2)]
    if rights.lower().startswith('0x') or (len(rights) % 2 == 0 and all(c in RIGHTS for c in codes)):
        rights = hex(mask(rights))  # 'FA' and '0x1f01ff' are one mask; generic rights stay verbatim
    sid = who.upper() if who.upper().startswith('S-') else (ALIASES.get(who) or
                                                            (resolve(who) if resolve else None) or who)
    return kind, ''.join(sorted(_flags(flags))), rights, obj, inherit, sid.upper()


def same(a: str, b: str, resolve: Callable[[str], str] | None = None) -> bool:
    """Whether two DACL strings are the same DACL: the same control flags (verbatim) and the same
    ACEs in the same order, up to how the OS spells a right (``FA`` / ``0x1f01ff``), a SID (alias
    or ``S-1-...``) or the order of an ACE's flags. Used on replay (HI-03, fourth review): a covered
    DACL is the grant's result only when it is the whole computed post-image, not merely when it
    holds a qualifying ACE."""
    if a == b:
        return True
    try:
        x, y = parse(a), parse(b)
    except ValueError:
        return False
    if (x.aces is None) != (y.aces is None) or x.flags != y.flags:
        return False
    xs, ys = x.aces or (), y.aces or ()
    return len(xs) == len(ys) and all(_ace_key(p, resolve) == _ace_key(q, resolve)
                                      for p, q in zip(xs, ys, strict=True))


class Backend:
    """The OS side: read and write one entry's DACL as SDDL, never following a reparse point."""

    def read(self, path: str) -> str:
        raise OSError('Windows ACLs are not available on this platform')

    def write(self, path: str, sddl: str) -> None:
        raise OSError('Windows ACLs are not available on this platform')

    def resolve(self, alias: str) -> str | None:
        return ALIASES.get(alias)


class WindowsBackend(Backend):  # pragma: no cover - Windows only
    DACL_SECURITY_INFORMATION = 0x4
    PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
    UNPROTECTED_DACL_SECURITY_INFORMATION = 0x20000000
    SDDL_REVISION_1 = 1

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self.ctypes, self.wintypes = ctypes, wintypes
        self.advapi = ctypes.WinDLL('advapi32', use_last_error=True)
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        w, p = wintypes, ctypes.POINTER
        a = self.advapi
        a.GetFileSecurityW.argtypes = [w.LPCWSTR, w.DWORD, w.LPVOID, w.DWORD, p(w.DWORD)]
        a.GetFileSecurityW.restype = w.BOOL
        a.SetFileSecurityW.argtypes = [w.LPCWSTR, w.DWORD, w.LPVOID]
        a.SetFileSecurityW.restype = w.BOOL
        a.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
            w.LPVOID, w.DWORD, w.DWORD, p(w.LPWSTR), p(w.ULONG)]
        a.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = w.BOOL
        a.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
            w.LPCWSTR, w.DWORD, p(w.LPVOID), p(w.ULONG)]
        a.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = w.BOOL
        a.ConvertStringSidToSidW.argtypes = [w.LPCWSTR, p(w.LPVOID)]
        a.ConvertStringSidToSidW.restype = w.BOOL
        a.ConvertSidToStringSidW.argtypes = [w.LPVOID, p(w.LPWSTR)]
        a.ConvertSidToStringSidW.restype = w.BOOL
        self.kernel.LocalFree.argtypes = [w.HLOCAL]
        self.kernel.LocalFree.restype = w.HLOCAL

    def _fail(self, what: str, path: str) -> OSError:
        code = self.ctypes.get_last_error()
        return OSError(code, f'{what} failed', path)

    def read(self, path: str) -> str:
        c, w = self.ctypes, self.wintypes
        needed = w.DWORD(0)
        self.advapi.GetFileSecurityW(path, self.DACL_SECURITY_INFORMATION, None, 0, c.byref(needed))
        if not needed.value:
            raise self._fail('GetFileSecurityW', path)
        buffer = c.create_string_buffer(needed.value)
        if not self.advapi.GetFileSecurityW(path, self.DACL_SECURITY_INFORMATION, buffer, needed,
                                            c.byref(needed)):
            raise self._fail('GetFileSecurityW', path)
        text = w.LPWSTR()
        if not self.advapi.ConvertSecurityDescriptorToStringSecurityDescriptorW(
                buffer, self.SDDL_REVISION_1, self.DACL_SECURITY_INFORMATION, c.byref(text), None):
            raise self._fail('ConvertSecurityDescriptorToStringSecurityDescriptorW', path)
        try:
            return text.value or 'D:'
        finally:
            self.kernel.LocalFree(c.cast(text, w.HLOCAL))

    def write(self, path: str, sddl: str) -> None:
        c, w = self.ctypes, self.wintypes
        descriptor = w.LPVOID()
        if not self.advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl, self.SDDL_REVISION_1, c.byref(descriptor), None):
            raise self._fail('ConvertStringSecurityDescriptorToSecurityDescriptorW', path)
        try:
            info = self.DACL_SECURITY_INFORMATION
            # Only the control flags are needed: a rollback restores a snapshot verbatim.
            flags = sddl[2:].split('(', 1)[0] if sddl.startswith('D:') else ''
            info |= (self.PROTECTED_DACL_SECURITY_INFORMATION if flags.startswith('P')
                     else self.UNPROTECTED_DACL_SECURITY_INFORMATION)
            if not self.advapi.SetFileSecurityW(path, info, descriptor):
                raise self._fail('SetFileSecurityW', path)
        finally:
            self.kernel.LocalFree(descriptor)

    def resolve(self, alias: str) -> str | None:
        c, w = self.ctypes, self.wintypes
        sid, text = w.LPVOID(), w.LPWSTR()
        if not self.advapi.ConvertStringSidToSidW(alias, c.byref(sid)):
            return None
        try:
            if not self.advapi.ConvertSidToStringSidW(sid, c.byref(text)):
                return None
            try:
                return text.value
            finally:
                self.kernel.LocalFree(c.cast(text, w.HLOCAL))
        finally:
            self.kernel.LocalFree(sid)


def entries(path: str, subtree: bool, work: str, skip: Sequence[str] = ()) -> list[tuple[str, bool]]:
    """The grant targets in walk order: the entry, then (``subtree``) every entry below it that is
    not a reparse point, not a file with more than one name, not engine work space (``work``
    and ``.hermes-upgrade-*`` slots) and not at or below a ``skip`` path (a held home, owner ruling
    D7). Unreadable directories are skipped, as the release skips them
    (v1.0.2 hermes_cli/hermes_dir_acl.py:238-252)."""
    top = Path(path)
    st = top.lstat()
    top_dir = top.is_dir() and not top.is_symlink()
    if top.is_symlink() or getattr(st, 'st_reparse_tag', 0):
        raise OSError(f'refusing an ACL grant through a link: {path}')
    found = [(path, top_dir)]
    if not (subtree and top_dir):
        return found
    excluded = {os.path.normcase(os.path.normpath(p)) for p in skip}
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            listing = sorted(os.scandir(current), key=lambda e: e.name)
        except OSError:
            continue
        for entry in listing:
            if (os.path.normcase(entry.path) == os.path.normcase(work)
                    or entry.name.startswith('.hermes-upgrade-')
                    or os.path.normcase(os.path.normpath(entry.path)) in excluded):
                continue
            try:
                # Not entry.stat(): scandir leaves st_nlink at 0 on Windows (Windows VM evidence).
                info = os.lstat(entry.path)
            except OSError:
                continue
            if entry.is_symlink() or entry.is_junction() or getattr(info, 'st_reparse_tag', 0):
                continue
            if entry.is_dir(follow_symlinks=False):
                found.append((entry.path, True))
                stack.append(entry.path)
            elif entry.is_file(follow_symlinks=False) and info.st_nlink <= 1:
                found.append((entry.path, False))
    return found


_backend: Backend | None = None


def backend() -> Backend:
    """The process backend; tests replace it with ``use``."""
    global _backend
    if _backend is None:
        _backend = WindowsBackend() if os.name == 'nt' else Backend()
    return _backend


def use(replacement: Backend | None) -> None:
    global _backend
    _backend = replacement
