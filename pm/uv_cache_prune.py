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
from collections.abc import Callable, Iterable, Iterator
from email.parser import HeaderParser
import os
import re
import shutil
from pathlib import Path

from pm.filesystem import is_junction, long_root, remove_tree

_DIST_INFO_RE = re.compile(r"([A-Za-z0-9_.]+?)-(\d[^-]*)\.dist-info")
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")
_REQ_EXTRAS_RE = re.compile(r"^\s*[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?\s*\[([^\]]+)\]")
_REQ_PIN_RE = re.compile(r"^\s*[A-Za-z0-9][A-Za-z0-9._-]*\s*(?:\[[^\]]*\])?\s*\(?\s*==\s*([A-Za-z0-9_.!+-]+)\s*\)?\s*$")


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


def _parse_requirement_pin(spec: str) -> str | None:
    """The version a lone ``==`` specifier names; None for a range, a wildcard or no specifier."""
    match = _REQ_PIN_RE.match(spec)
    return match.group(1) if match else None


def lock_package_names(source_repo: Path) -> set[str]:
    """Dist names the lock can resolve; the exactness contract for a cache."""
    import tomllib

    data = tomllib.loads((source_repo / "uv.lock").read_text(encoding="utf-8"))
    return {_normalized(entry["name"]) for entry in data["package"]}


def _build_system_requirements(source_repo: Path) -> dict[tuple[str, str | None], set[str]]:
    """``[build-system].requires`` keyed by name and exact pin, with the extras each asks for.

    Editable project syncs (``uv sync --frozen --offline``) resolve build
    backends from ``build-system.requires`` even when those packages are not
    runtime dependencies in ``uv.lock`` (for example, ``wheel``).
    """
    pyproject = source_repo / "pyproject.toml"
    if not pyproject.is_file():
        return {}
    import tomllib

    data = tomllib.loads(pyproject.read_text(encoding="utf-8-sig"))
    raw_requires = data.get("build-system", {}).get("requires", ())
    if not isinstance(raw_requires, list):
        return {}
    reqs: dict[tuple[str, str | None], set[str]] = {}
    for item in raw_requires:
        if not isinstance(item, str):
            continue
        req_part = item.partition(";")[0]
        name = _parse_requirement_name(req_part)
        if name is not None:
            reqs.setdefault((name, _parse_requirement_pin(req_part)), set()).update(_parse_requirement_extras(req_part))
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


def _metadata_requires(metadata_path: Path, active_extras: set[str]) -> dict[tuple[str, str | None], set[str]]:
    """Return non-optional (plus requested-extra) ``Requires-Dist`` targets from METADATA."""
    try:
        headers = HeaderParser().parsestr(metadata_path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return {}
    deps: dict[tuple[str, str | None], set[str]] = {}
    for spec in headers.get_all("Requires-Dist") or ():
        req_part, _, marker = spec.partition(";")
        if marker and not _marker_may_hold(marker, active_extras):
            continue
        name = _parse_requirement_name(req_part)
        if name is not None:
            deps.setdefault((name, _parse_requirement_pin(req_part)), set()).update(_parse_requirement_extras(req_part))
    return deps


def _expand_build_requires(
    dist_info_by_name: dict[str, list[tuple[str, Path]]],
    roots: dict[tuple[str, str | None], set[str]],
) -> set[str]:
    """Expand ``[build-system].requires`` through cached ``METADATA`` ``Requires-Dist``.

    An exact ``==`` pin whose version is cached reads only that version and its local builds
    (``==2.0`` admits ``2.0+vendor``), so an older backend's dependencies don't outlive a bump.
    A range, or a pin whose exact version string isn't cached (``==2.0`` also admits ``2.0.0``),
    reads every cached version: without ``packaging`` there is no PEP 440 matching here, and
    the prune fails open.
    """
    seen: dict[tuple[str, str | None], set[str]] = {}
    queue = [(req, set(extras)) for req, extras in roots.items()]
    while queue:
        req, extras = queue.pop()
        prev = seen.get(req)
        if prev is not None and extras <= prev:
            continue
        merged = extras if prev is None else (prev | extras)
        seen[req] = merged
        name, pin = req
        cached = dist_info_by_name.get(name, [])
        literal = any(version == pin for version, _dist_info in cached)
        for version, dist_info in cached:
            if literal and not (version == pin or version.startswith(f"{pin}+")):
                continue
            meta = dist_info / "METADATA"
            if not meta.is_file():
                continue
            queue.extend(_metadata_requires(meta, merged).items())
    return {name for name, _pin in seen}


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


_ARCHIVE_BUCKET_RE = re.compile(r"archive-v0[/\\]([^/\\\s]+)")


def _editable_archive_buckets(cache: Path) -> set[str]:
    """Return ``archive-v0/<id>`` names referenced by ``sdists-v*/editable`` pointers/links."""
    buckets: set[str] = set()
    for editable_dir in cache.glob("sdists-v*/editable"):
        if not editable_dir.is_dir():
            continue
        for directory, dirs, files in os.walk(editable_dir):
            for name in (*dirs, *files):
                entry = Path(directory, name)
                target = ""
                try:
                    if entry.is_symlink():
                        target = os.readlink(entry)
                    elif entry.is_file() and entry.stat().st_size <= 256:
                        target = entry.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                match = _ARCHIVE_BUCKET_RE.search(target)
                if match:
                    buckets.add(match.group(1))
    return buckets


def _is_editable_bucket(bucket: Path, referenced: set[str]) -> bool:
    """True for PEP 660 editable wheel buckets built from a local checkout path.

    Editable buckets embed the builder's ephemeral checkout path and receive a fresh random
    ``archive-v0/<id>`` on every CI rebuild. Shipping them never helps an offline user sync
    and shifts every later entry in ``uv-cache.hpkg`` across MSIX 64 KiB block boundaries.
    """
    return bucket.name in referenced or any(bucket.glob("__editable__*.pth"))


def prune_uv_cache_to_lock(cache: Path, source_repo: Path) -> int:
    """Delete cache entries for dists neither the lock nor build-system requires can resolve.

    Builder-local editable project caches (``sdists-v*/editable`` and ``archive-v0/<id>``
    buckets referenced by them or carrying a PEP 660 ``__editable__*.pth``) are pruned too:
    they bind to the builder's temp path and are rebuilt offline from the shipped project
    tree and ``[build-system].requires``. Unidentifiable buckets (no dist-info) survive —
    pruning fails open for unknown layouts, never for identifiable stale pins. Links left
    without a target go too. Returns the pruned entry count for the build log.
    """
    keep = lock_package_names(source_repo)
    build_roots = _build_system_requirements(source_repo)
    editable_buckets = _editable_archive_buckets(cache)

    pruned = 0
    buckets: list[tuple[Path, str | None]] = []
    dist_info_by_name: dict[str, list[tuple[str, Path]]] = {}
    archive = cache / "archive-v0"
    if archive.is_dir():
        for bucket in archive.iterdir():
            if not bucket.is_dir():
                continue
            if _is_editable_bucket(bucket, editable_buckets):
                shutil.rmtree(long_root(bucket), ignore_errors=True)
                pruned += 1
                continue
            name: str | None = None
            for marker_file in bucket.glob("*.dist-info"):
                match = _DIST_INFO_RE.match(marker_file.name)
                if match:
                    name = _normalized(match.group(1))
                    dist_info_by_name.setdefault(name, []).append((match.group(2), marker_file))
                    break
            buckets.append((bucket, name))

    if build_roots:
        keep |= _expand_build_requires(dist_info_by_name, build_roots)

    for bucket, name in buckets:
        if name is not None and name not in keep:
            shutil.rmtree(long_root(bucket), ignore_errors=True)
            pruned += 1
    for editable_dir in cache.glob("sdists-v*/editable"):
        if editable_dir.is_dir():
            shutil.rmtree(long_root(editable_dir), ignore_errors=True)
            pruned += 1
    for family_dir in (*cache.glob("wheels-v*/pypi"), *cache.glob("sdists-v*/pypi")):
        if not family_dir.is_dir():
            continue
        for entry in family_dir.iterdir():
            if entry.is_dir() and _normalized(entry.name) not in keep:
                shutil.rmtree(long_root(entry), ignore_errors=True)
                pruned += 1
    return pruned + _drop_dangling_links(cache)


_SEED_MARKER_FULL = ".seeded"
_SEED_MARKER_SDISTS = ".seeded-sdists"
_SEED_MARKERS = frozenset({_SEED_MARKER_FULL, _SEED_MARKER_SDISTS})
_SDIST_NON_POINTER_SUFFIXES = frozenset({
    ".whl", ".lock", ".http", ".msgpack", ".rev", ".json", ".toml", ".txt", ".gitignore", ".git",
})


class _UnresolvedPointerError(Exception):
    """A pointer-shaped sdist entry whose ``archive-v0`` target the payload cache does not hold."""


def _pointer_text_bucket(name: str, size: int, read: Callable[[], bytes],
                         has_bucket: Callable[[str], bool]) -> str | None:
    """The ``archive-v0`` bucket a uv pointer file's text names, or ``None`` if it is not a pointer.

    The one text rule for both payload formats: a loose ``uv-cache/`` file and a ``uv-cache.hpkg``
    member. Raises ``_UnresolvedPointerError`` for a bucket *has_bucket* rejects.
    """
    if Path(name).suffix.lower() in _SDIST_NON_POINTER_SUFFIXES or not 0 < size <= 256:
        return None
    try:
        text = read().decode("utf-8-sig").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not text.startswith("archive-v0/"):
        return None
    bucket = text[len("archive-v0/"):]
    if not bucket or "/" in bucket or "\\" in bucket or bucket in (".", "..") or not has_bucket(bucket):
        raise _UnresolvedPointerError(name)
    return bucket


def _sdist_tree_buckets(revisions: Iterable[tuple[int, list[str | None]]]) -> set[str] | None:
    """The ``archive-v0`` buckets one ``sdists-v*`` tree's non-editable revisions reference.

    Each revision is its wheel count and each entry's bucket (``None`` for a non-pointer). A
    revision holding wheels must name one bucket per wheel, and a tree holding files must hold a
    wheel revision. Returns ``None`` when the layout is unrecognized or a pointer cannot be
    resolved, so the caller fails open instead of risking a compiler-free source build.
    """
    buckets: set[str] = set()
    saw_revision = saw_whl_revision = False
    try:
        for whl_count, pointers in revisions:
            saw_revision = True
            found = {bucket for bucket in pointers if bucket is not None}
            if whl_count:
                saw_whl_revision = True
                if len(found) != whl_count:
                    return None
            buckets |= found
    except _UnresolvedPointerError:
        return None
    if saw_revision and not saw_whl_revision:
        return None
    return buckets


def _parse_archive_pointer(path: Path, payload_cache: Path, root: Path) -> str | None:
    """The validated ``archive-v0`` bucket name *path* references, or ``None`` if it is not a pointer.

    Raises ``_UnresolvedPointerError`` when a pointer-shaped entry cannot resolve inside
    *payload_cache*: seeding or pruning against it would leave a dangling pointer.
    """
    archive_root = root / "archive-v0"
    if path.is_symlink():
        target = Path(os.path.realpath(path))
        if target.parent == archive_root and target.is_dir():
            return target.name
        if "archive-v0" in Path(os.readlink(path)).parts:
            raise _UnresolvedPointerError(path)
        return None
    if not path.is_file():
        return None
    try:
        size = path.stat().st_size
    except OSError:
        return None
    return _pointer_text_bucket(path.name, size, path.read_bytes,
                                lambda bucket: (payload_cache / "archive-v0" / bucket).is_dir())


def _sdist_dir_revisions(sdist_dir: Path, payload_cache: Path,
                         root: Path) -> Iterator[tuple[int, list[str | None]]]:
    """Each non-editable revision directory under one loose ``sdists-v*`` dir, for ``_sdist_tree_buckets``."""
    for child in sdist_dir.iterdir():
        if child.name == "editable" or not child.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(child):
            current = Path(dirpath)
            candidates = [*filenames, *(name for name in dirnames if (current / name).is_symlink())]
            if candidates:
                yield (sum(name.endswith(".whl") for name in filenames),
                       [_parse_archive_pointer(current / name, payload_cache, root) for name in candidates])


def plan_sdist_cache(payload_cache: Path) -> tuple[list[str], list[Path]] | None:
    """Plan the sdist-only cache slice: built sdists, git checkouts, interpreter metadata,
    and root files.

    Returns ``(archive_buckets, relative_entries)`` where ``archive_buckets`` belong under
    ``archive-v0/``, or ``None`` if any ``sdists-v*`` layout is unrecognized and the caller
    should fail open.
    """
    root = Path(os.path.realpath(payload_cache))
    buckets: set[str] = set()
    entries: list[Path] = []
    for entry in sorted(payload_cache.iterdir(), key=lambda item: item.name):
        name = entry.name
        if name in _SEED_MARKERS:
            continue
        if name.startswith("sdists-v") and entry.is_dir() and not entry.is_symlink():
            found = _sdist_tree_buckets(_sdist_dir_revisions(entry, payload_cache, root))
            if found is None:
                return None
            buckets.update(found)
            for child in sorted(entry.iterdir(), key=lambda item: item.name):
                if child.name == "editable":
                    continue
                entries.append(Path(name) / child.name)
        elif (
            (name.startswith(("git-v", "interpreter-v")) and entry.is_dir() and not entry.is_symlink())
            or entry.is_symlink()
            or not entry.is_dir()
        ):
            entries.append(Path(name))
    return sorted(buckets), entries


def _remove_cache_entry(path: Path) -> None:
    target = long_root(path)
    if target.is_symlink() or not target.is_dir():
        target.unlink(missing_ok=True)
    elif is_junction(target):
        target.rmdir()
    else:
        remove_tree(target)


def prune_uv_cache_to_sdists(cache: Path) -> int | None:
    """Prune a staged payload cache to pre-built sdists, git/interpreter metadata, and root files.

    Drops downloadable registry wheels (``wheels-v*``, ``simple-v*``, ``builds-v*``, and
    ``archive-v0/`` buckets not referenced by any non-editable ``sdists-v*`` revision) so
    Windows MSIX bundles do not ship a second copy of every public PyPI wheel while keeping
    compiler-built native sdists intact. Fails open (returns ``None`` without deleting
    anything) when any ``sdists-v*`` tree has an unrecognized layout or unresolved pointer.
    """
    root = long_root(cache)
    plan = plan_sdist_cache(root)
    if plan is None:
        return None
    keep_buckets = set(plan[0])
    keep_top: set[str] = set()
    keep_sdist_children: dict[str, set[str]] = {}
    for rel in plan[1]:
        parts = rel.parts
        if len(parts) == 1:
            keep_top.add(parts[0])
        elif len(parts) == 2:
            keep_top.add(parts[0])
            keep_sdist_children.setdefault(parts[0], set()).add(parts[1])

    pruned = 0
    archive = root / "archive-v0"
    if archive.is_dir() and not archive.is_symlink():
        for bucket in list(archive.iterdir()):
            if bucket.name not in keep_buckets:
                _remove_cache_entry(bucket)
                pruned += 1
        if not any(archive.iterdir()):
            archive.rmdir()

    for entry in list(root.iterdir()):
        name = entry.name
        if name == "archive-v0" and entry.is_dir() and not entry.is_symlink():
            continue
        if name in keep_sdist_children and entry.is_dir() and not entry.is_symlink():
            allowed = keep_sdist_children[name]
            for child in list(entry.iterdir()):
                if child.name not in allowed:
                    _remove_cache_entry(child)
                    pruned += 1
            continue
        if name not in keep_top:
            _remove_cache_entry(entry)
            pruned += 1
    return pruned
