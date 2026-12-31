"""The credential read denylist, resolved from disk once for a list of paths checked at one moment.

``agent.file_safety`` owns the policy (which stores, which messages) and stays the entry point for a single
path. An index is a picture of the disk: build it when the paths to check are known, use it for that one
list, and drop it. A module of its own, so a process that loaded ``agent.file_safety`` before an update can
still import it.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from agent import file_safety


def resolve_below(base: str, relative: str) -> str:
    """``os.path.realpath(base/relative)`` for a *base* that is already resolved: only the parts below *base*
    are looked at, instead of every folder from ``/`` down. *relative* has no ``.``, ``..`` or empty part."""
    whole = os.path.join(base, relative)
    if os.name == "nt":  # realpath also expands short names and junctions there
        return os.path.realpath(whole)
    path = base
    for part in relative.split("/"):
        path = os.path.join(path, part)
        try:
            linked = stat.S_ISLNK(os.lstat(path).st_mode)
        except (FileNotFoundError, NotADirectoryError):
            return whole  # nothing there, so nothing below it can be a link either
        except OSError:
            linked = True
        if linked:
            return os.path.realpath(whole)
    return whole


@dataclass(frozen=True)
class ReadDenyIndex:
    """The resolved Hermes read denylist, as ``deny_key`` text."""

    hub_dirs: tuple[str, ...]
    credential_files: frozenset[str]
    denied_dirs: tuple[tuple[str, str, str], ...]
    under: tuple[str, ...]  # every directory above with a trailing separator, for one ``startswith``


def read_deny_index() -> ReadDenyIndex:
    """Resolve the read denylist of every credential home as it is on disk now."""
    homes = [str(home) for home in file_safety._credential_store_dirs()]
    key = file_safety.deny_key
    hub_dirs = tuple(key(os.path.join(home, "skills", ".hub")) for home in homes)
    denied_dirs = tuple((key(resolve_below(home, subdir)), dir_msg, file_msg)
                        for subdir, dir_msg, file_msg in file_safety._READ_DENIED_DIRS for home in homes)
    return ReadDenyIndex(
        hub_dirs=hub_dirs,
        credential_files=frozenset(key(resolve_below(home, name))
                                   for name in file_safety._CREDENTIAL_FILE_NAMES for home in homes),
        denied_dirs=denied_dirs,
        under=tuple(folder.rstrip(os.sep) + os.sep for folder in (*hub_dirs, *(entry[0] for entry in denied_dirs))),
    )


def _store_reason(key: str, index: ReadDenyIndex) -> Optional[str]:
    """Why *key* (the resolved path as ``deny_key`` text) is a Hermes store, or None."""
    in_folder = (key.rstrip(os.sep) + os.sep).startswith(index.under)
    if in_folder and any(file_safety.deny_path_under(key, hub) for hub in index.hub_dirs):
        return ("is an internal Hermes cache file and cannot be read directly to prevent "
                "prompt injection. Use the skills_list or skill_view tools instead.")
    if key in index.credential_files:
        return ("is a Hermes credential store and cannot be read directly. Provider tools "
                "consume these credentials through internal channels." + file_safety._DID_SUFFIX)
    if in_folder:
        for folder, dir_msg, file_msg in index.denied_dirs:
            if file_safety.deny_path_under(key, folder):
                return (dir_msg if key == folder else file_msg) + file_safety._DID_SUFFIX
    return None


def _names_along_links(path: str) -> Iterator[str]:
    """The name of *path* and of every link it leads through, one link at a time."""
    for _ in range(64):  # more links than any OS follows, so a loop ends here
        yield os.path.basename(path)
        try:
            path = os.path.join(os.path.dirname(path), os.readlink(path))
        except (OSError, ValueError):
            return


def read_block_error(path: str, index: Optional[ReadDenyIndex] = None, *,
                     resolved: Optional[str] = None) -> Optional[str]:
    """``file_safety.get_read_block_error(path)`` against *index* (default: the denylist as it is on disk now).
    *resolved* is what *path* resolves to, from a caller that just resolved it."""
    # NT/device-namespace check runs on the RAW string, before resolve():
    # on Windows, resolving \??\UNC\host\share (or \\?\UNC\, GLOBALROOT)
    # already triggers outbound SMB auth — the NTLM leak happens before any
    # resolved-path denylist could fire. Namespace prefixes also bypass
    # normal path normalization, defeating prefix-comparison denylists.
    if nt_error := file_safety.get_nt_namespace_error(path, verb="Read"):
        return nt_error
    from terminal_backends.hosted_scope import sandbox_lexical_path
    local = file_safety.local_drive_spelling(path)
    if (lexical := sandbox_lexical_path(local)) is not None:
        resolved = str(Path(lexical))
    elif resolved is None:
        resolved = str(Path(local).expanduser().resolve())
    index = index or read_deny_index()
    if file_safety.is_blocked_device_path(os.path.expanduser(local)) or file_safety.is_blocked_device_path(resolved):
        reason = ("is a device or process file: reading it can hang or leak process state "
                  "(environment, command line, memory layout)." + file_safety._DID_SUFFIX)
    else:
        reason = _store_reason(file_safety.deny_key(resolved), index)
        # Every name on the way: a project's ``.env`` may be a link to a secrets file that is called something
        # else, and may itself be reached through a link. A sandbox path's links are not this host's to follow.
        names = [os.path.basename(local), os.path.basename(resolved)]
        if reason is None and lexical is None and local != resolved:
            names.extend(_names_along_links(os.path.expanduser(local)))
        if reason is None and any(map(file_safety.is_project_env_basename, names)):
            reason = ("is a secret-bearing environment file and cannot be read to prevent credential "
                      "leakage. If you need to check the file structure, read .env.example instead."
                      + file_safety._DID_SUFFIX)
    return f"Access denied: {path} {reason}" if reason else None
