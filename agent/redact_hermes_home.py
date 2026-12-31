"""Resolved-home test for agent.redact's detection of the credential files in a Hermes home."""

import os
import posixpath
from collections.abc import Sequence

from agent.file_safety import _READ_DENIED_DIRS, _hermes_dirs

_STORE_DIRS = tuple(entry[0].lower().split("/") for entry in _READ_DENIED_DIRS)


def is_store_path(path: str, store: Sequence[str]) -> bool:
    """Whether *path* names *store* directly in a home. ``vault`` or ``webapp`` further down is a folder of a skill
    or a checkout."""
    parts = posixpath.normpath(path).split("/")
    return [part.lower() for part in parts[-len(store):]] == list(store) and _is_home("/".join(parts[:-len(store)]))


def in_store_dir(path: str) -> bool:
    """Whether *path* is one of the credential directories (``grep -r``) or lies in one."""
    parts = posixpath.normpath(path).split("/")
    return any(is_store_path("/".join(parts[:i + len(store)]), store) for store in _STORE_DIRS
               for i, part in enumerate(parts) if part.lower() == store[0])


def _is_home(path: str) -> bool:
    """Whether *path* is a home itself; empty is what ``$HERMES_HOME/`` leaves, or a relative path."""
    parent, _, name = path.rpartition("/")
    if name.lower() in ("", ".hermes", "$hermes_home", "${hermes_home}"):
        return True
    if parent.rpartition("/")[2] == "profiles":
        return _is_home(parent.rpartition("/")[0])
    # Below a ``.hermes`` folder the path is compared as written: every file there would cost a file access.
    below = ".hermes" in path.lower().split("/")
    return (os.path.normcase(os.path.expanduser(path)) if below else _resolved(path)) in _resolved_homes()


def _is_under_hermes_home(path: str) -> bool:
    """True when an absolute path sits under the active Hermes home or root.

    The default home's basename is an installation detail — ``.hermes`` on POSIX, ``hermes``
    under ``AppData/Local`` on Windows — and a resolved path never spells ``$HERMES_HOME``,
    so the literal-segment test in ``_is_secret_file_arg`` cannot see a native Windows path.
    Compare against the resolved homes instead. Only reached for the names
    ``login_files.is_home_secret_file`` accepts, so the resolve cost stays off the per-token command scan.
    """
    target = _resolved(path)
    return target is not None and any(target == base or target.startswith(base + os.sep) for base in _resolved_homes())


def _resolved(path: str) -> str | None:
    from terminal_backends.hosted_scope import sandbox_lexical_path
    # A hosted path names a file in the sandbox: judged as written (never empty), not resolved on this host.
    try:
        return os.path.normcase(sandbox_lexical_path(path) or os.path.realpath(os.path.expanduser(path)))
    except (OSError, ValueError):
        return None


def _resolved_homes() -> list[str]:
    homes = []
    for home in _hermes_dirs():
        try:
            homes.append(os.path.normcase(os.path.realpath(str(home))))
        except (OSError, ValueError):
            continue
    return homes
