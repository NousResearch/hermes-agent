"""Lexical and resolved path containment checks."""

import os
from pathlib import Path


def is_within(path: Path | str, root: Path | str, *, resolve: bool = False) -> bool:
    """True when *path* equals *root* or lies below it.

    With ``resolve=False`` (default), compares normalized lexical components without touching
    the filesystem or resolving symlinks, rejecting parent escapes (``..``) even when *root*
    is relative (e.g. ``.`` or ``..``). With ``resolve=True``, resolves both paths first.
    Empty paths, cross-drive paths on Windows, and resolution errors return ``False``.
    """
    try:
        path_str = os.fspath(path)
        root_str = os.fspath(root)
    except TypeError:
        return False
    if not path_str or not root_str:
        return False
    try:
        target = Path(path_str).resolve() if resolve else Path(os.path.normpath(path_str))
        base = Path(root_str).resolve() if resolve else Path(os.path.normpath(root_str))
        return ".." not in target.relative_to(base).parts
    except (OSError, RuntimeError, ValueError):
        return False
