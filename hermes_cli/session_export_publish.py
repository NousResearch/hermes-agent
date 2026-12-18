"""Publish one shared reply (``hermes sessions export --reply N --publish ADAPTER:DEST``).

The reply is already cut out of its session and redacted (``session_export.select_reply``). Publishing
adds the consent step: the user names the adapter and destination explicitly, sees an estimate of who
will be able to read it (and what that estimate cannot see) and the exact text that will leave, and
nothing is written until they confirm. A published reply also loses every local path reference, since
even a home-relative or project path tells a recipient about the sender's machine. Adapters are a table
so another destination is one entry, not a new code path.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
import secrets
import stat
import sys
from typing import Callable

PATH_PLACEHOLDER = "«path»"
_C = r"[^\s`'\"<>()\[\]{}|,;*?]"  # a character a path token may contain
_LOCAL_PATH = re.compile("|".join([
    rf"(?P<url>\b(?!file:)[A-Za-z][A-Za-z0-9+.-]*://{_C}+)",  # http(s)://, ssh:// ...: left as written
    rf"\bfile://{_C}+",                                       # file:// URLs are local paths
    rf"\\\\{_C}+",                                            # UNC \\host\share\...
    rf"\b[A-Za-z]:[\\/]{_C}*",                                # C:\ or C:/
    rf"~[\w.-]*[\\/]{_C}*",                                   # ~/x, ~user/x
    rf"(?<![\w.:/\\~-])/{_C}*[A-Za-z0-9_]{_C}*",              # /abs/unix (not a/b, not a URL tail)
    rf"(?<![\w/\\])\.{{1,2}}[\\/]{_C}+",                      # ./x, ../x
    r"(?<![\w./\\@-])[\w.-]+(?:[\\/][\w.@+-]+)*[\\/][\w@+-]+\.[A-Za-z0-9]{1,8}\b",  # src/app/x.py
    r"(?<![\w./\\@-])[\w.-]+(?:[\\/][\w.@+-]+){2,}",          # a/b/c (two separators or more)
    r"(?<![\w./\\@-])[\w.-]+(?:\\[\w.@+-]+)+",                # a\b (prose never uses backslashes)
]))
_TRAILING = ".:!?"


def scrub_local_paths(text: str) -> tuple[str, int]:
    """``(text, count)`` with every local path reference (``~/…``, ``/abs/…``, ``C:\\…``, ``\\\\host\\…``,
    ``file://…``, ``./…``, ``src/app/x.py``, ``a/b/c``) replaced by ``«path»``. Network URLs and prose such
    as ``and/or`` or ``TCP/IP`` stay as written."""
    count = 0

    def _sub(match: re.Match) -> str:
        nonlocal count
        token = match.group(0)
        kept = len(token.rstrip(_TRAILING))
        if match.group("url") or not kept:
            return token
        count += 1
        return PATH_PLACEHOLDER + token[kept:]

    return _LOCAL_PATH.sub(_sub, text), count


@dataclass(frozen=True)
class Destination:
    """Where a reply goes, an estimate of who can read it there and that estimate's limits."""
    adapter: str
    location: str
    audience: str
    limits: str
    deliver: Callable[[str], str]


def _current_umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _posix_audience(folder_st: os.stat_result, file_mode: int) -> str:
    """Estimated readers of a new file: a class needs the folder's search bit AND the file's read bit."""
    import grp
    import pwd

    def _name(lookup, ident):
        try:
            return lookup(ident)[0]
        except KeyError:
            return str(ident)

    if folder_st.st_mode & stat.S_IXOTH and file_mode & stat.S_IROTH:
        return "any account that can reach this folder"
    if folder_st.st_mode & stat.S_IXGRP and file_mode & stat.S_IRGRP:
        return f"members of group '{_name(grp.getgrgid, folder_st.st_gid)}' who can reach this folder"
    return f"only account '{_name(pwd.getpwuid, os.getuid())}'"


def _folder(dest: str, *, number: int, suffix: str) -> Destination:
    """A folder the recipients already read (a team share, a synced drop folder). The file is created new,
    never overwriting, with mode 0644 narrowed by the user's umask (never widened past it)."""
    folder = os.path.realpath(os.path.expanduser(dest))
    if not os.path.isdir(folder):
        raise ValueError(f"folder:{dest} is not an existing folder; create it (and share it) first.")
    if not os.access(folder, os.W_OK | os.X_OK):
        raise ValueError(f"folder:{dest} is not writable by you.")
    path = os.path.join(folder, f"hermes-reply-{number}-{secrets.token_hex(4)}.{suffix}")
    if sys.platform == "win32":
        audience = "unknown: Windows sharing settings and ACLs are not inspected"
        limits = "check who this folder is shared with before confirming"
    else:
        mode = 0o644 & ~_current_umask()
        audience = f"{_posix_audience(os.stat(folder), mode)} (file mode {mode:04o} after your umask)"
        limits = ("estimated from this folder's and the new file's permission bits only; parent folders, "
                  "ACLs, mounts, backups and any sync or sharing service can narrow or widen it")

    def deliver(text: str) -> str:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)  # the umask applies
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    return Destination("folder", path, audience, limits, deliver)


ADAPTERS: dict[str, Callable[..., Destination]] = {"folder": _folder}


def resolve_destination(spec: str, *, number: int, suffix: str) -> Destination:
    """``ADAPTER:DEST`` -> a resolved :class:`Destination`. ``ValueError`` names the problem."""
    adapter, sep, dest = spec.partition(":")
    if adapter not in ADAPTERS or not sep or not dest:
        raise ValueError(f"--publish takes ADAPTER:DEST, e.g. folder:/srv/team-share "
                         f"(adapters: {', '.join(sorted(ADAPTERS))}).")
    return ADAPTERS[adapter](dest, number=number, suffix=suffix)


def preview(destination: Destination, rendered: str, *, number: int, total: int, attachments: int,
            paths: int) -> str:
    """Everything the user consents to: adapter, exact location, estimated audience and its limits, what is in
    and what is left out, then *rendered* exactly (it is what ``deliver`` writes)."""
    others = total - 1
    left_out = [f"the other {others} turn{'' if others == 1 else 's'}" if others else None,
                "every prompt, tool call and tool result, reasoning, the session id, title and model",
                f"{attachments} attachment{'' if attachments == 1 else 's'}" if attachments else None,
                f"{paths} local path reference{'' if paths == 1 else 's'} (shown as {PATH_PLACEHOLDER})" if paths
                else None]
    return "\n".join([
        "Publish one reply (preview: nothing has been sent)",
        f"  Adapter:          {destination.adapter}",
        f"  Destination:      {destination.location}",
        f"  Estimated reader: {destination.audience}",
        f"  Estimate limits:  {destination.limits}",
        f"  Included:         reply {number} of {total}, final answer text only, redacted",
        f"  Left out:         {'; '.join(part for part in left_out if part)}",
        "----- begin reply (exactly what will be written) -----",
        rendered.rstrip("\n"),
        "----- end reply -----",
    ])
