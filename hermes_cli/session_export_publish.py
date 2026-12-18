"""Publish one shared reply (``hermes sessions export --reply N --publish ADAPTER:DEST``).

The reply is already cut out of its session and redacted (``session_export.select_reply``). Publishing
adds the consent step: the user names the adapter and destination explicitly, sees who will be able to
read it and the exact text that will leave, and nothing is written until they confirm. Adapters are a
table so another destination is one entry, not a new code path.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import secrets
import stat
import sys
from typing import Callable


@dataclass(frozen=True)
class Destination:
    """Where a reply goes and who can read it there, resolved before anything is written."""
    adapter: str
    location: str
    audience: str
    deliver: Callable[[str], str]


def _posix_audience(st: os.stat_result) -> str:
    """Who can open a file in *folder* by its permission bits (search bit = can open a named file)."""
    import grp
    import pwd

    def _name(lookup, ident):
        try:
            return lookup(ident)[0]
        except KeyError:
            return str(ident)

    tail = "; also anything that syncs or serves this folder"
    if st.st_mode & stat.S_IXOTH:
        return f"any account that can reach the folder (its permissions let every account in){tail}"
    if st.st_mode & stat.S_IXGRP:
        return f"members of group '{_name(grp.getgrgid, st.st_gid)}' (the folder lets its group in){tail}"
    return f"only account '{_name(pwd.getpwuid, st.st_uid)}' (the folder lets no one else in){tail}"


def _folder(dest: str, *, number: int, suffix: str) -> Destination:
    """A folder the recipients already read (a team share, a synced drop folder). The file is created new,
    never overwriting, and made readable to the same audience the folder grants."""
    folder = os.path.realpath(os.path.expanduser(dest))
    if not os.path.isdir(folder):
        raise ValueError(f"folder:{dest} is not an existing folder; create it (and share it) first.")
    if not os.access(folder, os.W_OK | os.X_OK):
        raise ValueError(f"folder:{dest} is not writable by you.")
    path = os.path.join(folder, f"hermes-reply-{number}-{secrets.token_hex(4)}.{suffix}")
    if sys.platform == "win32":
        audience = f"anyone the folder's sharing settings allow (Windows ACLs are not inspected: check {folder})"
    else:
        audience = _posix_audience(os.stat(folder))

    def deliver(text: str) -> str:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        if sys.platform != "win32":
            os.chmod(path, 0o644)  # the umask must not narrow the audience the preview promised
        return path

    return Destination("folder", path, audience, deliver)


ADAPTERS: dict[str, Callable[..., Destination]] = {"folder": _folder}


def resolve_destination(spec: str, *, number: int, suffix: str) -> Destination:
    """``ADAPTER:DEST`` -> a resolved :class:`Destination`. ``ValueError`` names the problem."""
    adapter, sep, dest = spec.partition(":")
    if adapter not in ADAPTERS or not sep or not dest:
        raise ValueError(f"--publish takes ADAPTER:DEST, e.g. folder:/srv/team-share "
                         f"(adapters: {', '.join(sorted(ADAPTERS))}).")
    return ADAPTERS[adapter](dest, number=number, suffix=suffix)


def preview(destination: Destination, rendered: str, *, number: int, total: int, attachments: int) -> str:
    """Everything the user consents to: adapter, exact location, audience, what is in and what is left out."""
    others = total - 1
    left_out = [f"the other {others} turn{'' if others == 1 else 's'}" if others else None,
                "every prompt, tool call and tool result, reasoning, the session id, title and model",
                f"{attachments} attachment{'' if attachments == 1 else 's'}" if attachments else None]
    return "\n".join([
        "Publish one reply (preview: nothing has been sent)",
        f"  Adapter:        {destination.adapter}",
        f"  Destination:    {destination.location}",
        f"  Who can read:   {destination.audience}",
        f"  Included:       reply {number} of {total}, final answer text only, redacted",
        f"  Left out:       {'; '.join(part for part in left_out if part)}",
        "----- begin reply -----",
        rendered.rstrip("\n"),
        "----- end reply -----",
    ])
