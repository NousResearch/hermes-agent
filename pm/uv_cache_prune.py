"""Exact-to-lock pruning for uv caches.

The lock is the contract for anything downstream consumes wholesale: a
shipped bundle payload and a rolling CI cache snapshot both must not carry
wheels the project's uv.lock cannot resolve. Rolling caches accumulate
entries for superseded pins (prefix restores across dependency changes);
pruning to the lock keeps every consumer exact without discarding wheels
the current lock still needs (unlike ``uv cache prune --ci``).
"""
from __future__ import annotations

import ast
from email.parser import HeaderParser
import os
import re
import shutil
from pathlib import Path

from pm.filesystem import long_root

_DIST_INFO_RE = re.compile(r"([A-Za-z0-9_.]+?)-\d[^-]*\.dist-info")
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")
_REQ_EXTRAS_RE = re.compile(r"^\s*[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?\s*\[([^\]]+)\]")


def _normalized(name: str) -> str:
    """PEP 503 name: a ``ruamel.yaml-*.dist-info`` bucket is the lock's ``ruamel-yaml``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_requirement_name(spec: str) -> str | None:
    match = _REQ_NAME_RE.match(spec)
    return _normalized(match.group(1)) if match else None


def _parse_requirement_extras(spec: str) -> set[str]:
    match = _REQ_EXTRAS_RE.match(spec)
    if not match:
        return set()
    return {_normalized(item.strip()) for item in match.group(1).split(",") if item.strip()}


def lock_package_names(source_repo: Path) -> set[str]:
    """Dist names the lock can resolve; the exactness contract for a cache."""
    import tomllib

    data = tomllib.loads((source_repo / "uv.lock").read_text(encoding="utf-8"))
    return {_normalized(entry["name"]) for entry in data["package"]}


def build_system_package_names(source_repo: Path) -> set[str]:
    """Dist names declared in ``pyproject.toml`` ``[build-system].requires``.

    Editable project syncs (``uv sync --frozen --offline``) resolve build
    backends from ``build-system.requires`` even when those packages are not
    runtime dependencies in ``uv.lock`` (for example, ``wheel``).
    """
    return set(_build_system_requirements(source_repo))


def _build_system_requirements(source_repo: Path) -> dict[str, set[str]]:
    pyproject = source_repo / "pyproject.toml"
    if not pyproject.is_file():
        return {}
    import tomllib

    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    raw_requires = data.get("build-system", {}).get("requires", ())
    if not isinstance(raw_requires, list):
        return {}
    reqs: dict[str, set[str]] = {}
    for item in raw_requires:
        if not isinstance(item, str):
            continue
        name = _parse_requirement_name(item)
        if name is not None:
            reqs.setdefault(name, set()).update(_parse_requirement_extras(item))
    return reqs


def _marker_may_hold(marker: str, active_extras: set[str]) -> bool:
    """Whether a ``Requires-Dist`` marker can hold with no extra or with one of *active_extras*.

    The CI prune runs from PM's empty command venv, where ``packaging`` is not importable, so the
    marker is read as the Python expression its grammar is a subset of. ``extra == "..."`` is
    decided; every other comparison is unknown, since the cache can serve another target. Only a
    marker that is false for every extra is dropped: anything unparseable keeps its dependency.
    """
    try:
        tree = ast.parse(marker.strip(), mode="eval").body
    except (SyntaxError, ValueError):  # 3.11 raises ValueError for a NUL byte
        return True
    return any(_marker_value(tree, extra) is not False for extra in {"", *active_extras})


def _marker_value(node: ast.expr, extra: str) -> bool | None:
    """Three-valued marker result for one ``extra`` value: None when the environment decides."""
    if isinstance(node, ast.BoolOp):
        values = [_marker_value(value, extra) for value in node.values]
        decisive = isinstance(node.op, ast.Or)  # True decides an ``or``, False an ``and``
        if decisive in values:
            return decisive
        return None if None in values else not decisive
    if not (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)):
        return None
    sides = (node.left, node.comparators[0])
    names = [side.id for side in sides if isinstance(side, ast.Name)]
    literals = [side.value for side in sides if isinstance(side, ast.Constant) and isinstance(side.value, str)]
    if names != ["extra"] or len(literals) != 1:
        return None
    return _normalized(literals[0]) == extra


def _metadata_requires(metadata_path: Path, active_extras: set[str]) -> dict[str, set[str]]:
    """Return non-optional (plus requested-extra) ``Requires-Dist`` targets from METADATA."""
    try:
        headers = HeaderParser().parsestr(metadata_path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return {}
    deps: dict[str, set[str]] = {}
    for spec in headers.get_all("Requires-Dist") or ():
        req_part, _, marker = spec.partition(";")
        if marker and not _marker_may_hold(marker, active_extras):
            continue
        name = _parse_requirement_name(req_part)
        if name is not None:
            deps.setdefault(name, set()).update(_parse_requirement_extras(req_part))
    return deps


def _expand_build_requires(
    dist_info_by_name: dict[str, list[Path]],
    roots: dict[str, set[str]],
) -> set[str]:
    """Expand ``[build-system].requires`` through cached ``METADATA`` ``Requires-Dist``."""
    seen: dict[str, set[str]] = {}
    queue: list[tuple[str, set[str]]] = [(name, set(extras)) for name, extras in roots.items()]
    while queue:
        name, extras = queue.pop()
        prev = seen.get(name)
        if prev is not None and extras <= prev:
            continue
        merged = extras if prev is None else (prev | extras)
        seen[name] = merged
        for dist_info in dist_info_by_name.get(name, ()):
            meta = dist_info / "METADATA"
            if not meta.is_file():
                continue
            for dep_name, dep_extras in _metadata_requires(meta, merged).items():
                queue.append((dep_name, dep_extras))
    return set(seen)


def _drop_dangling_links(cache: Path) -> int:
    """Delete wheel and sdist links whose ``archive-v0/`` bucket is gone.

    URL, git and named-index entries sit a hash directory deeper than ``pypi``
    and are not pruned by name, but their links point into buckets the prune
    removed. A link with no target is never a cache hit, and a payload that
    ships one fails ``publish_prepared``'s link check. ``os.walk`` lists a
    dangling link among the files, so the walk never follows one.
    """
    dropped = 0
    for family_dir in (*cache.glob("wheels-v*"), *cache.glob("sdists-v*")):
        for directory, _dirs, files in os.walk(family_dir):
            for name in files:
                entry = Path(directory, name)
                if entry.is_symlink() and not entry.exists():
                    entry.unlink()
                    dropped += 1
    return dropped


def prune_uv_cache_to_lock(cache: Path, source_repo: Path) -> int:
    """Delete cache entries for dists neither the lock nor build-system requires can resolve.

    Unidentifiable buckets (no dist-info) survive — pruning fails open for
    unknown layouts, never for identifiable stale pins. Links left without a
    target go too. Returns the pruned entry count for the build log.
    """
    keep = lock_package_names(source_repo)
    build_roots = _build_system_requirements(source_repo)

    buckets: list[tuple[Path, str | None]] = []
    dist_info_by_name: dict[str, list[Path]] = {}
    archive = cache / "archive-v0"
    if archive.is_dir():
        for bucket in archive.iterdir():
            if not bucket.is_dir():
                continue
            name: str | None = None
            for marker_file in bucket.glob("*.dist-info"):
                match = _DIST_INFO_RE.match(marker_file.name)
                if match:
                    name = _normalized(match.group(1))
                    dist_info_by_name.setdefault(name, []).append(marker_file)
                    break
            buckets.append((bucket, name))

    if build_roots:
        keep |= _expand_build_requires(dist_info_by_name, build_roots)

    pruned = 0
    for bucket, name in buckets:
        if name is not None and name not in keep:
            shutil.rmtree(long_root(bucket), ignore_errors=True)
            pruned += 1
    for family_dir in (*cache.glob("wheels-v*/pypi"), *cache.glob("sdists-v*/pypi")):
        if not family_dir.is_dir():
            continue
        for entry in family_dir.iterdir():
            if entry.is_dir() and _normalized(entry.name) not in keep:
                shutil.rmtree(long_root(entry), ignore_errors=True)
                pruned += 1
    return pruned + _drop_dangling_links(cache)
