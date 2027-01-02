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

_DIST_INFO_RE = re.compile(r"([A-Za-z0-9_.]+?)-(\d[^-]*)\.dist-info")
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")
_REQ_EXTRAS_RE = re.compile(r"^\s*[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?\s*\[([^\]]+)\]")
_REQ_PIN_RE = re.compile(r"^\s*[A-Za-z0-9][A-Za-z0-9._-]*\s*(?:\[[^\]]*\])?\s*\(?\s*==\s*([A-Za-z0-9_.!+-]+)\s*\)?\s*$")

_VERSION_RE = re.compile(
    r"v?(?:(?P<epoch>\d+)!)?(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre>alpha|a|beta|b|preview|pre|c|rc)[-_.]?(?P<pre_n>\d+)?)?"
    r"(?:-(?P<post_dash>\d+)|[-_.]?(?P<post>post|rev|r)[-_.]?(?P<post_n>\d+)?)?"
    r"(?:[-_.]?(?P<dev>dev)[-_.]?(?P<dev_n>\d+)?)?"
    r"(?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?")
_PRE_NAMES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
# uv's wheel entries: ``<version>-<python>-<abi>-<platform>``, bare or with a cache-policy or lock suffix.
_WHEEL_ENTRY_RE = re.compile(r"([^-]+)-[^-]+-[^-]+-[^-]+?(?:\.(?:http|rev|lock|msgpack))?")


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


def _version_key(version: str) -> tuple | None:
    """A PEP 440 version as a comparable key (``2026.04.0`` equals ``2026.4``); None if it is not one."""
    match = _VERSION_RE.fullmatch(version.strip().lower())
    if match is None:
        return None
    release = [int(part) for part in match["release"].split(".")]
    while len(release) > 1 and release[-1] == 0:
        release.pop()
    pre = match["pre"] and (_PRE_NAMES.get(match["pre"], match["pre"]), int(match["pre_n"] or 0))
    post = int(match["post_n"] or match["post_dash"] or 0) if match["post"] or match["post_dash"] else None
    dev = int(match["dev_n"] or 0) if match["dev"] else None
    local = tuple(int(part) if part.isdigit() else part for part in re.split(r"[-_.]", match["local"] or "") if part)
    return int(match["epoch"] or 0), tuple(release), pre, post, dev, local


def _locked_versions(source_repo: Path) -> dict[str, set[tuple | None]]:
    """Version keys per dist in the project's lock and in ``pm/uv.lock``, which installs from the same cache."""
    import tomllib

    versions: dict[str, set[tuple | None]] = {}
    for lock in (source_repo / "uv.lock", source_repo / "pm" / "uv.lock"):
        if lock.is_file():
            for entry in tomllib.loads(lock.read_text(encoding="utf-8"))["package"]:
                versions.setdefault(_normalized(entry["name"]), set()).add(_version_key(entry.get("version", "")))
    return versions


def _pin_admits(pin: str | None, version: str) -> bool:
    """Whether ``==pin`` accepts *version*: ``==2.0`` admits ``2.0.0`` and ``2.0+vendor``, ``==2.0+a`` only itself."""
    wanted, cached = _version_key(pin or ""), _version_key(version)
    if wanted is None or cached is None:
        return pin == version
    return cached == wanted if wanted[-1] else cached[:-1] == wanted[:-1]


def _exact_versions(source_repo: Path, build_requirements: set[tuple[str, str | None]],
                    dist_info_by_name: dict[str, list[tuple[str, Path]]]) -> dict[str, set[tuple | None]]:
    """The versions to keep of each dist whose every use is an exact pin; other dists keep all of theirs.

    A dist is left out when a pin is a range or not comparable, or when no cached version is a pinned one.
    """
    exact = _locked_versions(source_repo)
    for name, pin in build_requirements:
        if name in exact:
            exact[name].add(_version_key(pin or ""))
            exact[name].update(_version_key(version) for version, _dist_info in dist_info_by_name.get(name, ())
                               if _pin_admits(pin, version))
    return {
        name: versions for name, versions in exact.items()
        if None not in versions
        and any(_version_key(version) in versions for version, _dist_info in dist_info_by_name.get(name, ()))
    }


def _entry_version(entry: Path, *, sdist: bool) -> str:
    """The version a cache entry under a dist's directory is for, or "" for an unrecognized name."""
    if sdist:  # one directory per version
        return entry.name if entry.is_dir() and not entry.is_symlink() else ""
    match = _WHEEL_ENTRY_RE.fullmatch(entry.name)
    return match.group(1) if match else ""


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
) -> set[tuple[str, str | None]]:
    """Expand ``[build-system].requires`` through cached ``METADATA`` ``Requires-Dist``.

    An exact ``==`` pin reads only the cached versions it admits (``_pin_admits``), so an older
    backend's dependencies don't outlive a bump. A range, or a pin with no admitted version
    cached, reads every cached version: ranges are not matched here, and the prune fails open.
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
        admitted = [entry for entry in cached if _pin_admits(pin, entry[0])]
        # A version that is not PEP 440 is never pruned, so its dependencies stay too.
        unknown = [entry for entry in cached if entry not in admitted and _version_key(entry[0]) is None]
        for _version, dist_info in [*admitted, *unknown] if admitted else cached:
            meta = dist_info / "METADATA"
            if not meta.is_file():
                continue
            queue.extend(_metadata_requires(meta, merged).items())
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

    A rolling cache also holds superseded versions of locked dists. Those go too, but only for a
    dist whose every use is an exact pin (``_exact_versions``), and an entry whose name or version
    is not recognized stays.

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
    buckets: list[tuple[Path, str | None, str]] = []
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
            version = ""
            for marker_file in bucket.glob("*.dist-info"):
                match = _DIST_INFO_RE.match(marker_file.name)
                if match:
                    name, version = _normalized(match.group(1)), match.group(2)
                    dist_info_by_name.setdefault(name, []).append((version, marker_file))
                    break
            buckets.append((bucket, name, version))

    build_requirements = _expand_build_requires(dist_info_by_name, build_roots) if build_roots else set()
    keep |= {name for name, _pin in build_requirements}
    exact = _exact_versions(source_repo, build_requirements, dist_info_by_name)

    def superseded(name: str, version: str) -> bool:
        key = _version_key(version)
        return key is not None and name in exact and key not in exact[name]

    for bucket, name, version in buckets:
        if name is not None and (name not in keep or superseded(name, version)):
            shutil.rmtree(long_root(bucket), ignore_errors=True)
            pruned += 1
    for editable_dir in cache.glob("sdists-v*/editable"):
        if editable_dir.is_dir():
            shutil.rmtree(long_root(editable_dir), ignore_errors=True)
            pruned += 1
    # A named index keeps PyPI's layout under a 16-digit hash of its URL.
    for family_dir in (family for kind in ("wheels-v*", "sdists-v*")
                       for index in ("pypi", "index/" + "[0-9a-f]" * 16)
                       for family in cache.glob(f"{kind}/{index}")):
        if not family_dir.is_dir():
            continue
        sdist = family_dir.relative_to(cache).parts[0].startswith("sdists-")
        for entry in family_dir.iterdir():
            if not entry.is_dir():
                continue
            name = _normalized(entry.name)
            if name not in keep:
                shutil.rmtree(long_root(entry), ignore_errors=True)
                pruned += 1
                continue
            for child in entry.iterdir():
                if not superseded(name, _entry_version(child, sdist=sdist)):
                    continue
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(long_root(child), ignore_errors=True)
                else:
                    child.unlink()
                pruned += 1
    return pruned + _drop_dangling_links(cache)
