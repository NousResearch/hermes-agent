"""Configured snapshot-root exclusions (``checkpoints.exclude_paths``).

Working directories whose snapshot root equals or lives under one of the configured
path globs are never snapshotted: the store's ``info/exclude`` matches paths relative to
the snapshot root, so it cannot express "skip this absolute subtree", and one pre-write
checkpoint inside an installed game (a wine ``drive_c`` tree) staged hundreds of MB of
assets, each file under ``max_file_size_mb``.
"""
import fnmatch
from pathlib import Path
from typing import Optional

_GLOB_CHARS = "*?["


def _resolve_pattern(pattern: str) -> str:
    """Expand ``~`` and resolve the literal prefix of an absolute pattern.

    Candidates are resolved paths, so a pattern naming a symlink alias
    (``/mnt/games-link/**`` -> ``/data/games``) only matches once its literal
    prefix is resolved too.  Components from the first glob character on are
    kept verbatim.
    """
    expanded = Path(pattern).expanduser()
    if not expanded.is_absolute():
        return str(expanded)
    parts = expanded.parts[1:]
    literal: list[str] = []
    rest: list[str] = []
    for part in parts:
        if rest or any(ch in _GLOB_CHARS for ch in part):
            rest.append(part)
        else:
            literal.append(part)
    resolved = Path(expanded.anchor).joinpath(*literal).resolve() if literal else Path(expanded.anchor)
    return str(resolved.joinpath(*rest))


def _path_glob_match(path: str, pattern: str) -> bool:
    """Component-wise match: ``*`` is one component, ``**`` zero or more."""
    path_parts = Path(path).parts
    pattern_parts = Path(pattern).parts
    starts = range(len(path_parts)) if not Path(pattern).is_absolute() else (0,)

    def match(pi: int, xi: int) -> bool:
        if pi == len(pattern_parts):
            return xi == len(path_parts)
        if pattern_parts[pi] == "**":
            return any(match(pi + 1, j) for j in range(xi, len(path_parts) + 1))
        return (xi < len(path_parts) and fnmatch.fnmatchcase(path_parts[xi], pattern_parts[pi])
                and match(pi + 1, xi + 1))

    return any(match(0, start) for start in starts)


def excluded_by_config(abs_dir: str, patterns) -> Optional[str]:
    """The first configured pattern covering ``abs_dir`` or one of its ancestors, else None."""
    if isinstance(patterns, str):
        patterns = [patterns]
    candidates = [str(Path(abs_dir).expanduser().resolve())]
    candidates += [str(p) for p in Path(candidates[0]).parents]
    for raw in patterns or []:
        pattern = str(raw).strip()
        if pattern:
            pattern = _resolve_pattern(pattern)
            if any(_path_glob_match(candidate, pattern) for candidate in candidates):
                return str(raw)
    return None


def normalize_exclude_paths(exclude_paths) -> list[str]:
    """``checkpoints.exclude_paths`` as a list of non-blank strings (a YAML scalar is one pattern)."""
    if isinstance(exclude_paths, str):
        exclude_paths = [exclude_paths]
    if not isinstance(exclude_paths, (list, tuple)):
        return []
    return [str(p) for p in exclude_paths if str(p).strip()]
