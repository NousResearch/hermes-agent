"""Shared path, profile, and source-reference helpers for bundle migration."""

from __future__ import annotations

from contextlib import suppress
import os
from pathlib import Path
import sys

_BUNDLE_PAYLOAD_MARKER = "/agent-payload/"


def _norm_path_key(path: Path) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = Path(os.path.abspath(str(path)))
    return os.path.normcase(str(resolved))


def _paths_overlap(a: Path, b: Path) -> bool:
    try:
        ra, rb = a.resolve(), b.resolve()
    except OSError:
        return _norm_path_key(a) == _norm_path_key(b)
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)


def _is_bundle_path_text(text: str) -> bool:
    lowered = text.replace("\\", "/").lower()
    return _BUNDLE_PAYLOAD_MARKER in lowered or "/windowsapps/" in lowered


def _profile_homes(hermes_home: Path) -> list[tuple[str, Path]]:
    """Return ``(profile_name, home_path)`` for the default root and live named profiles."""
    homes: list[tuple[str, Path]] = [("default", hermes_home)]
    profiles_dir = hermes_home / "profiles"
    if not profiles_dir.is_dir():
        return homes
    from hermes_constants import PROFILE_ID_RE, named_profile_has_identity, named_profile_is_deleted

    try:
        entries = sorted(profiles_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return homes
    for entry in entries:
        if entry.name == "default" or not PROFILE_ID_RE.match(entry.name):
            continue
        if entry.is_dir() and named_profile_has_identity(entry) and not named_profile_is_deleted(entry):
            homes.append((entry.name, entry))
    return homes


def _text_references_source(
    text: str,
    source_root: Path,
    hermes_home: Path,
    *,
    platform: str | None = None,
) -> bool:
    if not text or _is_bundle_path_text(text):
        return False
    norm_text = os.path.normcase(text.replace("\\", "/"))
    markers = [os.path.normcase(str(source_root.resolve()).replace("\\", "/"))]
    markers.append(os.path.normcase(str(source_root).replace("\\", "/")))
    with suppress(ImportError, OSError, ValueError):
        from pm.environments import install_key

        markers.append(os.path.normcase(f"installs/{install_key(source_root)}/"))
    if (platform or sys.platform) == "win32":
        win_bin = os.path.normcase(str((hermes_home / "bin" / "hermes").resolve()).replace("\\", "/"))
        markers.append(win_bin)
    return any(marker and marker in norm_text for marker in markers)
