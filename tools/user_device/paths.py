"""Paths on the user's computer, in the form its shell takes (Git Bash's ``/c/...`` on Windows).

The file tools resolve a ``device="user"`` path here, never with this host's semantics: ``~`` is the
user's home (from the descriptor, not this process's HOME), nothing is dereferenced on this host,
and a Windows drive path (``C:\\Users\\a\\x.txt``, ``C:/Users/a/x.txt``) becomes ``/c/Users/a/x.txt``.
"""
from __future__ import annotations

import posixpath
import re
from pathlib import PurePosixPath
from typing import Any, Mapping, Optional

_DRIVE = re.compile(r"^([A-Za-z]):(?:[\\/]|$)")


def shell_path(text: str, *, windows: bool) -> str:
    """*text* in the device shell's form: on Windows a drive path maps to ``/<drive>/...``, ``\\`` to ``/``."""
    if not windows:
        return text
    match = _DRIVE.match(text)
    if match:
        text = f"/{match.group(1).lower()}/" + text[2:].lstrip("\\/")
    return text.replace("\\", "/")


def native_path(text: str, *, windows: bool) -> str:
    """A shell-form path as a program on that computer opens it: ``/c/Users/a`` is ``C:/Users/a`` on Windows."""
    if windows and (match := re.match(r"^/([A-Za-z])(?:/|$)", text)):
        return f"{match.group(1).upper()}:/" + text[3:]
    return text


def device_home(descriptor: Mapping[str, Any]) -> Optional[str]:
    """The user's home on that computer, in its shell's form; None when the app did not report one."""
    windows = descriptor.get("os") == "windows"
    return shell_path(str(descriptor.get("home") or ""), windows=windows).rstrip("/") or None


def device_path(filepath: str, descriptor: Mapping[str, Any], cwd: Optional[str]) -> PurePosixPath:
    """*filepath* resolved on the user's computer: ``~`` against its home, a relative path against *cwd*
    (the device task's working directory), normalized without touching this host. ``~user`` stays as given."""
    windows = descriptor.get("os") == "windows"
    home = device_home(descriptor)
    text = shell_path(str(filepath or "").strip(), windows=windows)
    if home and (text == "~" or text.startswith("~/")):
        text = home + text[1:]
    if not text.startswith(("/", "~")):
        base = shell_path(str(cwd or descriptor.get("cwd") or home or "/"), windows=windows)
        text = posixpath.join(base, text)
    return PurePosixPath(posixpath.normpath(text) if text.startswith("/") else text)
