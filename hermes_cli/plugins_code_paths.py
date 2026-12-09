"""Python import paths that plugins expose to ``execute_code`` cells (``ctx.register_code_path``).

A plugin shipping a helper library for ``execute_code`` registers a directory inside its own install
directory; every local ``execute_code`` child for that profile appends it to ``PYTHONPATH`` after the
Hermes entries (staging dir, runtime site-packages, Hermes root) and any inherited ``PYTHONPATH``.
Unloading or disabling the plugin removes its paths immediately.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable, Optional

_LOCK = threading.Lock()
# token -> (scope, owner, resolved_path_str)
_REGISTRATIONS: dict[object, tuple[str, Optional[str], str]] = {}


def validate_code_path(path: str | os.PathLike[str], plugin_root: str | os.PathLike[str]) -> str:
    """Resolve *path* and verify it is an existing directory inside *plugin_root*.

    Relative paths resolve against *plugin_root*. Symlinks are resolved before checking containment
    so a symlink inside the plugin directory cannot expose an outside directory.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("code path must be a path string or Path")
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raise TypeError("code path must be a path string or Path")
    if not raw.strip():
        raise ValueError("code path must be a non-empty path")
    if not plugin_root:
        raise ValueError("plugin has no install directory")
    try:
        root = Path(plugin_root).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"plugin install directory does not exist: {plugin_root}") from exc
    if not root.is_dir():
        raise ValueError(f"plugin install path is not a directory: {root}")

    candidate = Path(raw)
    target = candidate if candidate.is_absolute() else root / candidate
    try:
        resolved = target.resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"invalid code path {raw!r}: {exc}") from exc

    if not resolved.is_relative_to(root):
        raise ValueError(f"code path {raw!r} must be inside plugin directory {root}")
    if not resolved.exists():
        raise FileNotFoundError(f"code path does not exist: {resolved}")
    if not resolved.is_dir():
        raise ValueError(f"code path is not a directory: {resolved}")
    resolved_str = str(resolved)
    if os.pathsep in resolved_str:
        raise ValueError(f"code path must not contain {os.pathsep!r}: {resolved_str}")
    return resolved_str


def register_code_path(
    scope: str,
    path: str | os.PathLike[str],
    plugin_root: str | os.PathLike[str],
    *,
    owner: Optional[str] = None,
) -> tuple[str, Callable[[], None]]:
    """Validate and register *path* for profile *scope*; return ``(resolved_path, release)``."""
    resolved = validate_code_path(path, plugin_root)
    token = object()
    with _LOCK:
        _REGISTRATIONS[token] = (scope, owner, resolved)

    def release() -> None:
        with _LOCK:
            _REGISTRATIONS.pop(token, None)

    return resolved, release


def resolve_code_paths(scope: Optional[str] = None) -> tuple[str, ...]:
    """Registered plugin code paths for *scope* (default: active profile), in registration order.

    Deduplicated (case-insensitively on Windows via ``os.path.normcase``) and filtered to paths
    that still exist as directories on disk.
    """
    with _LOCK:
        registrations = tuple(_REGISTRATIONS.values())
    if not registrations:
        return ()
    if scope is None:
        from hermes_constants import hermes_home_key
        scope = hermes_home_key()
    seen: set[str] = set()
    out: list[str] = []
    for reg_scope, _, entry in registrations:
        if reg_scope != scope:
            continue
        norm = os.path.normcase(entry)
        if norm in seen or not os.path.isdir(entry):
            continue
        seen.add(norm)
        out.append(entry)
    return tuple(out)
