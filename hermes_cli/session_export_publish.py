"""Publish one shared reply (``hermes sessions export --reply N --publish ADAPTER:DEST``).

The reply is already cut out of its session and redacted (``session_export.select_reply``). Publishing
adds the consent step: the user names the adapter and destination explicitly, sees an estimate of who
will be able to read it (and what that estimate cannot see) and the exact text that will leave, and
nothing is written until they confirm. A published reply also loses the local path references it can
recognise (pattern-based, so the preview says it is not exhaustive), since
even a home-relative or project path tells a recipient about the sender's machine. Adapters are a table
so another destination is one entry, not a new code path.
"""
from __future__ import annotations

from dataclasses import dataclass
import getpass
import os
import re
import secrets
import stat
import sys
from typing import Callable

PATH_PLACEHOLDER = "«path»"
_C = r"[^\s`'\"<>()\[\]{}|,;*?]"  # a character a path token may contain
_EXT = ("md|mdx|txt|rst|log|csv|tsv|json|jsonl|yaml|yml|toml|ini|cfg|conf|env|lock|xml|html?|css|scss|"
        "py|pyi|ipynb|js|mjs|cjs|ts|tsx|jsx|vue|rb|go|rs|java|kt|swift|c|h|cc|cpp|hpp|cs|php|pl|lua|sh|bash|"
        "zsh|ps1|bat|cmd|sql|db|sqlite3?|pem|key|crt|pdf|docx?|xlsx?|pptx?|png|jpe?g|gif|svg|webp|zip|tar|"
        "gz|tgz|exe|dll|so|dylib|bin|plist|service|tf|proto|gradle")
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
    r"(?P<pair>(?<![\w./\\@$-])[\w.-]+/[\w.-]+)(?![\w/])",    # src/app: unless it reads as prose
    rf"(?P<file>(?<![\w./\\@-])[\w-][\w.-]*\.(?i:{_EXT}))\b(?![\w/-])",  # deploy.md: a known extension
]))
# A quoted span that starts like a path, holds a backslash, or ends in name.ext after a separator is one path,
# spaces included ("C:\Program Files\app", '~/My Docs/plan v2.md').
_QUOTED = re.compile(r"(?<!\w)([\"'`])([^\"'`\n]+?)\1(?!\w)")
_QUOTED_PATH = re.compile(rf"\s*(?:~|/|\.{{1,2}}[\\/]|[A-Za-z]:[\\/]|\\\\|file://)|.*\\|.*/.*\.(?i:{_EXT})\s*$")
# word/word pairs English uses as prose; a pair of digits (24/7, 5/month) or capitals (TCP/IP, A/B) is prose too
_PROSE_PAIRS = frozenset(
    "and/or either/or he/she his/her him/her s/he w/o yes/no on/off true/false read/write input/output "
    "client/server pros/cons km/h n/a day/night start/stop open/close before/after this/that".split())
_PROSE_SEGMENT = re.compile(r"[A-Z0-9&+]{1,6}|\d[\w]*")
_TRAILING = ".:!?"


def _is_prose(match: re.Match) -> bool:
    token = match.group(0).rstrip(_TRAILING)
    if match.group("pair"):
        head, _, tail = token.partition("/")
        return (token.lower() in _PROSE_PAIRS or head.isdigit()
                or all(_PROSE_SEGMENT.fullmatch(part) for part in (head, tail)))
    if match.group("file"):  # Node.js, Vue.js: a capitalised name before .js is a product, not a file
        stem, _, ext = token.rpartition(".")
        return ext.lower() == "js" and stem[:1].isupper()
    return False


def scrub_local_paths(text: str) -> tuple[str, int]:
    """``(text, count)`` with local path references replaced by ``«path»``: home-relative, absolute, Windows
    and UNC paths, ``file://`` URLs, relative project paths (``./x``, ``src/app``, ``src/app/x.py``), bare
    file names with a known extension (``deploy.md``) and quoted paths with spaces. Network URLs and common
    prose (``and/or``, ``TCP/IP``, ``24/7``, ``Node.js``) stay. Pattern matching: it can miss an unusual path
    or replace a path-like word, which is why the publish preview shows the result before anything leaves."""
    count = 0

    def _quoted(match: re.Match) -> str:
        nonlocal count
        quote, body = match.group(1), match.group(2)
        if "://" in body and not body.lstrip().startswith("file://") or not _QUOTED_PATH.match(body):
            return match.group(0)
        count += 1
        return f"{quote}{PATH_PLACEHOLDER}{quote}"

    def _token(match: re.Match) -> str:
        nonlocal count
        token = match.group(0)
        kept = len(token.rstrip(_TRAILING))
        if match.group("url") or not kept or _is_prose(match):
            return token
        count += 1
        return PATH_PLACEHOLDER + token[kept:]

    text = _QUOTED.sub(_quoted, text)
    return _LOCAL_PATH.sub(_token, text), count


@dataclass(frozen=True)
class Destination:
    """Where a reply goes, an estimate of who can read it there and that estimate's limits."""
    adapter: str
    location: str
    audience: str
    limits: str
    deliver: Callable[[str], str]


def _current_umask() -> int | None:
    """This process's umask, read without changing it (Linux ``/proc``); ``None`` when no such query exists:
    ``os.umask`` can only read by setting, which would race every other thread creating files."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("Umask:"):
                    return int(line.split()[1], 8)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _posix_audience(folder_st: os.stat_result, file_mode: int) -> str:
    """Estimated readers of a new file: a class needs the folder's search bit AND the file's read bit."""
    import grp

    def _name(lookup, ident):
        try:
            return lookup(ident)[0]
        except KeyError:
            return str(ident)

    if folder_st.st_mode & stat.S_IXOTH and file_mode & stat.S_IROTH:
        return "any account that can reach this folder"
    if folder_st.st_mode & stat.S_IXGRP and file_mode & stat.S_IRGRP:
        return f"members of group '{_name(grp.getgrgid, folder_st.st_gid)}' who can reach this folder"
    return f"only account '{getpass.getuser()}'"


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
    elif (umask := _current_umask()) is None:
        audience = "unknown: your umask cannot be read here without changing it"
        limits = ("the file is created 0644 narrowed by your umask; check the folder's sharing and your umask "
                  "before confirming")
    else:
        mode = 0o644 & ~umask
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
                f"{attachments} attachment{'' if attachments == 1 else 's'}" if attachments else None]
    return "\n".join([
        "Publish one reply (preview: nothing has been sent)",
        f"  Adapter:          {destination.adapter}",
        f"  Destination:      {destination.location}",
        f"  Estimated reader: {destination.audience}",
        f"  Estimate limits:  {destination.limits}",
        f"  Included:         reply {number} of {total}, final answer text only, redacted",
        f"  Left out:         {'; '.join(part for part in left_out if part)}",
        f"  Path check:       {paths} local path reference{'' if paths == 1 else 's'} replaced by {PATH_PLACEHOLDER}. "
        "Recognition is pattern-based, not exhaustive: it can miss an unusual path or replace a path-like "
        "word, so read the text below before confirming",
        "----- begin reply (exactly what will be written) -----",
        rendered.rstrip("\n"),
        "----- end reply -----",
    ])
