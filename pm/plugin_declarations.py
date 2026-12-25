"""Read plugin build declarations without importing CLI configuration or plugin code."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
import contextvars
import copy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import re
import tomllib
import zipfile


def native_manifest_file(plugin_dir: Path) -> Path | None:
    for path in (plugin_dir / "plugin.yaml", plugin_dir / "plugin.yml"):
        try:
            path.stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ValueError(f"Could not inspect plugin manifest {path}: {exc}") from exc
        return path
    return None


# File text -> its parse, for the pyproject.toml and plugin manifest reads below. Every publication reads the manifest
# and pyproject of every member of every home, and core's pyproject once per member: a worker serving a whole
# default-plugins pass (pm.client.one_worker, one or two requests per home) re-parsed every home's unchanged files
# per request, which made the pass quadratic in the profile count. Keyed by the text read, so an edit (however
# fast or same-sized) is a miss; stdlib only, as PM's bootstrap reads these before the app's packages exist.
_PARSED_TOML: dict[str, dict] = {}
_PARSED_MANIFESTS: dict[str, object] = {}
_PARSED_MAX = 1024
_IMMUTABLE_PARSED_TYPES = (str, int, float, bool, type(None))


def _clone_parsed(value):
    """Fast copy of plain YAML/TOML structures (dict/list/scalars), falling back to deepcopy."""
    value_type = type(value)
    if value_type in _IMMUTABLE_PARSED_TYPES:
        return value
    if value_type is dict:
        return {k: _clone_parsed(v) for k, v in value.items()}
    if value_type is list:
        return [_clone_parsed(v) for v in value]
    return copy.deepcopy(value)


def _parsed_readonly(cache: dict, text: str, parse):
    """Cached ``parse(text)`` shared across read-only internal callers that never mutate or expose it."""
    if text not in cache:
        if len(cache) >= _PARSED_MAX:
            cache.clear()
        cache[text] = parse(text)
    return cache[text]


def _parsed(cache: dict, text: str, parse):
    """A copy of ``parse(text)``, parsed once per distinct *text*."""
    return _clone_parsed(_parsed_readonly(cache, text, parse))


def _load_toml_readonly(path: Path) -> dict:
    """Read-only cached ``tomllib.loads`` of *path*; callers must not mutate or return the mapping."""
    return _parsed_readonly(_PARSED_TOML, path.read_text(encoding="utf-8-sig"), tomllib.loads)


def _load_toml(path: Path) -> dict:
    """``tomllib.loads`` of *path* (BOM tolerated); raises ``OSError`` / ``tomllib.TOMLDecodeError`` as reading
    and parsing it would."""
    return _parsed(_PARSED_TOML, path.read_text(encoding="utf-8-sig"), tomllib.loads)


def _read_native_manifest_readonly(path: Path) -> dict:
    """Read-only cached native manifest mapping; callers must not mutate or expose it."""
    import hermes_yaml as yaml

    try:
        data = _parsed_readonly(_PARSED_MANIFESTS, path.read_text(encoding="utf-8-sig"), yaml.safe_load)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not read plugin manifest {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Plugin manifest must be a mapping: {path}")
    return data


def read_native_manifest(path: Path) -> dict:
    data = _read_native_manifest_readonly(path)
    return _clone_parsed(data) if data else {}


def manifest_version_error(manifest: dict, name: str) -> str | None:
    from hermes_cli.plugins_manifest import SUPPORTED_MANIFEST_VERSION, requires_hermes_error

    reason = requires_hermes_error(manifest)
    if reason:
        return f"Plugin '{name}' {reason}"
    version = manifest.get("manifest_version")
    if version is None:
        return None
    try:
        parsed = int(version)
    except (TypeError, ValueError):
        return f"Plugin '{name}' has invalid manifest_version '{version}' (expected an integer)."
    if parsed > SUPPORTED_MANIFEST_VERSION:
        return (f"Plugin '{name}' requires manifest_version {version}, "
                f"but this installer only supports up to {SUPPORTED_MANIFEST_VERSION}.")
    return None


@dataclass(frozen=True)
class PythonDeclaration:
    files: tuple[Path, ...]
    pyproject: Path | None
    requirements: tuple[str, ...]
    manifest: dict
    requires_python: str | None = None
    # The pyproject itself installs something: the plugin as a package, or extras/dependency groups
    # (``uv sync --all-packages`` installs a member's default groups as well as its dependencies).
    pyproject_installs: bool = False
    _install_requirements: tuple[str, ...] = field(init=False, repr=False, compare=False)

    @property
    def external(self) -> bool:
        return str(self.manifest.get("python_runtime") or "").strip().lower() == "external"

    @property
    def install_requirements(self) -> tuple[str, ...]:
        return self._install_requirements

    @property
    def installs_packages(self) -> bool:
        """Admission would put packages into the shared environment: what dependency consent asks
        about and what makes the plugin a workspace member. ``dependencies = []`` installs nothing,
        so like no pyproject it asks no consent and stays out of the environment stamp, which hashes
        a member's whole tree (each enable or update would build a generation for nothing)."""
        return not self.external and (bool(self.install_requirements) or self.pyproject_installs)

    def python_error(self, version: str) -> str | None:
        """Why this member cannot join a workspace built for *version*; uv intersects every
        member's requires-python, so one excluding member fails the whole lock."""
        from packaging.specifiers import SpecifierSet

        if not self.installs_packages or not self.requires_python:
            return None
        if SpecifierSet(self.requires_python).contains(version, prereleases=True):
            return None
        return f"requires Python {self.requires_python}, but Hermes runs on Python {version}"

    def __post_init__(self) -> None:
        install = () if self.external else applicable_requirements(self.requirements)
        object.__setattr__(self, "_install_requirements", install)


@lru_cache(maxsize=2048)
def _applicable_spec(spec: str) -> bool:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    req = Requirement(spec)
    return not req.url and canonicalize_name(req.name) != "hermes-agent"


@lru_cache(maxsize=2048)
def _requirement_canonical_name(spec: str) -> str | None:
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    try:
        return canonicalize_name(Requirement(spec).name)
    except InvalidRequirement:
        return None


def applicable_requirements(specs: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Index requirements only; let uv evaluate markers for the target interpreter.

    The application checkout supplies Hermes itself. Installing it from an index
    would replace that checkout; direct URLs bypass the reviewed package source.
    Markers must survive snapshots built for a different Python or platform.
    """
    return tuple(spec for spec in specs if _applicable_spec(spec))


def unsupported_requirements(specs: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    from packaging.requirements import Requirement

    return tuple(spec for spec in specs if Requirement(spec).url)


# Set inside :func:`one_declaration_pass`: the declarations read during a single member/stamp pass.
_DECLARATION_PASS: contextvars.ContextVar[dict[Path, PythonDeclaration] | None] = contextvars.ContextVar(
    "declaration_pass", default=None,
)


@contextmanager
def one_declaration_pass() -> Iterator[None]:
    """Inside this block each plugin dir's declaration is read at most once.

    A single ``Venv.expected_stamp`` pass inspects every selected plugin across
    ``enabled_member_dirs``, ``select_workspace_members``, ``build_member_dirs`` and
    ``members_stamp``; sharing the read within the pass avoids 4x redundant file/parse work
    without caching across calls.
    """
    token = _DECLARATION_PASS.set({}) if _DECLARATION_PASS.get() is None else None
    try:
        yield
    finally:
        if token is not None:
            _DECLARATION_PASS.reset(token)


def read_python_declaration(plugin_dir: Path) -> PythonDeclaration:
    """One effective surface for consent, membership, builds and currency.

    A pyproject with a ``[project]`` table owns packaging. Tooling-only
    pyprojects (for example, a plugin's Ruff configuration) remain legacy
    manifest plugins and must not become uv workspace members. Both YAML
    suffixes and both dependency aliases have identical semantics. Reading
    never initializes a home, discovers code, or depends on the caller's CLI
    import state.
    """
    shared = _DECLARATION_PASS.get()
    if shared is not None:
        cached = shared.get(plugin_dir)
        if cached is not None:
            return cached
        resolved = plugin_dir.resolve()
        cached = shared.get(resolved)
        if cached is not None:
            shared[plugin_dir] = cached
            return cached
        declaration = _read_python_declaration_uncached(plugin_dir)
        shared[plugin_dir] = declaration
        shared[resolved] = declaration
        return declaration
    return _read_python_declaration_uncached(plugin_dir)


def _read_python_declaration_uncached(plugin_dir: Path) -> PythonDeclaration:
    native = native_manifest_file(plugin_dir)
    files = [native] if native is not None else []
    manifest = read_native_manifest(native) if native is not None else {}
    if native is None:
        portable = plugin_dir / "plugin.json"
        try:
            portable.lstat()
        except FileNotFoundError:
            pass
        else:
            from hermes_cli.agent_plugins import read_agent_plugin_manifest

            manifest, _diagnostics = read_agent_plugin_manifest(plugin_dir)
            files.append(portable)
    project = plugin_dir / "pyproject.toml"
    try:
        text = project.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        text = None
    if text is not None:
        files.append(project)
        if "GENERATED by pm" not in text:
            document = _parsed_readonly(_PARSED_TOML, text, tomllib.loads)
            metadata = document.get("project")
            if isinstance(metadata, Mapping):
                specs = metadata.get("dependencies", [])
                if not isinstance(specs, list) or any(not isinstance(v, str) for v in specs):
                    raise ValueError(f"invalid project.dependencies: {project}")
                requires_python = metadata.get("requires-python")
                if requires_python is not None and not isinstance(requires_python, str):
                    raise ValueError(f"invalid project.requires-python: {project}")
                uv = document.get("tool", {}).get("uv", {})
                installs = ("build-system" in document or uv.get("package") is True
                            or any(metadata.get("optional-dependencies", {}).values())
                            or any(document.get("dependency-groups", {}).values())
                            or bool(uv.get("dev-dependencies")))
                return PythonDeclaration(tuple(files), project, tuple(specs), manifest, requires_python, installs)
    specs = []
    for key in ("pip_dependencies", "python_dependencies"):
        values = manifest.get(key, [])
        if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
            raise ValueError(f"invalid {key}: {native}")
        specs.extend(values)
    return PythonDeclaration(tuple(files), None, tuple(dict.fromkeys(specs)), manifest)


def _normalize_extra(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class CoreBaseClosure:
    """Packages and package extras guaranteed by Hermes core's base environment."""

    versions: Mapping[str, frozenset[str]]
    extras: frozenset[tuple[str, str]]
    extra_targets: Mapping[tuple[str, str], frozenset[str]] = field(default_factory=dict)


_CORE_LOCK_CLOSURE_CACHE: dict[tuple, CoreBaseClosure | None] = {}
_ROOT_SOURCES = ({"editable": "."}, {"virtual": "."}, {"directory": "."})


def _eval_marker(marker_text: str | None, env: Mapping[str, str]) -> bool:
    """Evaluate a PEP 508 marker conservatively: any parse/eval error returns False."""
    if not marker_text:
        return True
    from packaging.markers import InvalidMarker, Marker, UndefinedComparison, UndefinedEnvironmentName

    try:
        return bool(Marker(marker_text).evaluate(env))
    except (InvalidMarker, UndefinedComparison, UndefinedEnvironmentName):
        return False


def _root_project_name(project_root: Path) -> str | None:
    from packaging.utils import canonicalize_name

    try:
        doc = _load_toml_readonly(project_root / "pyproject.toml")
    except (OSError, tomllib.TOMLDecodeError):
        return None
    name = doc.get("project", {}).get("name")
    return canonicalize_name(name) if isinstance(name, str) and name.strip() else None


def _is_generation_workspace(path: Path) -> bool:
    """True when *path* is a PM generation snapshot (``.../environments/<gen>/workspace``)."""
    resolved = path.resolve()
    return (
        resolved.name == "workspace"
        and len(resolved.parents) >= 2
        and resolved.parents[1].name == "environments"
    )


def _generation_workspace_owner(workspace: Path) -> Path | None:
    """Recover the canonical core root recorded for a PM generation workspace, or ``None``."""
    from pm.environments import install_key

    resolved = workspace.resolve()
    if not _is_generation_workspace(resolved) or len(resolved.parents) < 3:
        return None
    state = resolved.parents[2]
    try:
        recorded = (state / "inputs" / ".project-root").read_text(encoding="utf-8-sig").strip()
    except OSError:
        return None
    if not recorded:
        return None
    owner = Path(recorded).resolve()
    if install_key(owner) != state.name or _is_generation_workspace(owner):
        return None
    return owner


def _canonical_core_root(project_root: Path | None = None) -> Path | None:
    """Resolve the canonical Hermes core root (source checkout or sealed payload), never a generation workspace."""
    from pm import paths

    root = paths.install_root().resolve() if project_root is None else Path(project_root).resolve()
    if _is_generation_workspace(root):
        owner = _generation_workspace_owner(root)
        if owner is not None:
            return owner
        if project_root is not None:
            installed = paths.install_root().resolve()
            if not _is_generation_workspace(installed):
                return installed
        return None
    return root


def read_core_base_closure(
    project_root: Path | None = None,
    *,
    target_env: Mapping[str, str] | None = None,
    root_extras: Iterable[str] = (),
) -> CoreBaseClosure | None:
    """Resolve Hermes core's guaranteed base dependency closure from ``<core_root> / 'uv.lock'``.

    Walks ONLY the root package's base ``dependencies`` (never ``optional-dependencies``,
    ``dev-dependencies``, or any plugin generation), evaluating PEP 508 markers against
    *target_env*. Defaults *project_root* to the canonical core root (never a generation
    ``workspace/``). Returns ``None`` if the root or lockfile is missing, unreadable, malformed,
    or does not cover *target_env*, so callers fail conservatively. *root_extras* adds the
    closure of those core extras, as a sync selecting them installs it.
    """
    from packaging.markers import default_environment
    from packaging.utils import canonicalize_name
    from packaging.version import InvalidVersion, Version

    root = _canonical_core_root(project_root)
    if root is None:
        return None
    lock_path = root / "uv.lock"
    try:
        stat = lock_path.stat()
    except OSError:
        return None
    env = dict(default_environment()) if target_env is None else dict(target_env)
    selected = tuple(sorted({_normalize_extra(str(extra)) for extra in root_extras}))
    cache_key = (lock_path, stat.st_mtime_ns, stat.st_size, tuple(sorted(env.items())), selected)
    if cache_key in _CORE_LOCK_CLOSURE_CACHE:
        return _CORE_LOCK_CLOSURE_CACHE[cache_key]

    result = _parse_core_base_closure(lock_path, root, env, canonicalize_name, Version, InvalidVersion,
                                      root_extras=selected)
    if len(_CORE_LOCK_CLOSURE_CACHE) >= 32:
        _CORE_LOCK_CLOSURE_CACHE.clear()
    _CORE_LOCK_CLOSURE_CACHE[cache_key] = result
    return result


# A package's ``sdist = { ... }`` line and ``wheels = [ ... ]`` block, as uv writes them: one
# inline table per line, the block's entries indented and its ``]`` at column 0. They are ~90% of
# uv.lock's bytes and the closure walk reads none of them. Every entry starts with the artifact's
# location, so an extra or dependency group named ``wheels`` (entries ``{ name = ... }``) stays.
_LOCK_ARTIFACTS = re.compile(
    r"^sdist = \{ (?:url|path|filename) = [^\n]*\}\n"
    r"|^wheels = \[\n(?:[ \t]+\{ (?:url|path|filename) = [^\n]*\n)+\]\n", re.MULTILINE)


def _load_lock_graph(text: str) -> dict:
    """uv.lock's dependency graph: the document without its artifact URLs and hashes.

    Pure-Python ``tomllib`` spends ~0.2 s (0.3 s on a 2 vCPU host) on the full megabyte-class lock,
    and every launch's currency check walks it. Dropping the artifact entries first cuts that ~10x.
    Artifact entries the pattern does not match stay in the text; the closure never reads them. A
    hand-written lock the pattern cuts mid-value can fail to parse here; its closure is then None
    (:func:`_parse_core_base_closure`), as a corrupt lock's is.
    """
    return tomllib.loads(_LOCK_ARTIFACTS.sub("", text))


def _select_lock_root(packages: list, project_root: Path, canonicalize_name) -> dict | None:
    roots = [pkg for pkg in packages if isinstance(pkg, dict) and pkg.get("source") in _ROOT_SOURCES]
    if len(roots) > 1:
        expected_name = _root_project_name(project_root)
        if expected_name:
            roots = [pkg for pkg in roots if canonicalize_name(str(pkg.get("name", ""))) == expected_name]
    return roots[0] if len(roots) == 1 else None


def _index_lock_packages(packages: list, env: Mapping[str, str], canonicalize_name) -> dict[str, list[dict]]:
    by_name: dict[str, list[dict]] = {}
    for pkg in packages:
        if not isinstance(pkg, dict) or not isinstance(pkg.get("name"), str):
            continue
        res_markers = pkg.get("resolution-markers")
        if isinstance(res_markers, list) and res_markers:
            if not any(_eval_marker(marker, env) for marker in res_markers if isinstance(marker, str)):
                continue
        by_name.setdefault(canonicalize_name(pkg["name"]), []).append(pkg)
    return by_name


def _match_lock_edge(
    edge: object,
    by_name: Mapping[str, list[dict]],
    env: Mapping[str, str],
    canonicalize_name,
) -> tuple[list[dict], tuple[str, ...]]:
    if not isinstance(edge, dict) or not isinstance(edge.get("name"), str):
        return [], ()
    if not _eval_marker(edge.get("marker"), env):
        return [], ()
    canon = canonicalize_name(edge["name"])
    matched = [
        candidate for candidate in by_name.get(canon, ())
        if ("version" not in edge or candidate.get("version") == edge["version"])
        and ("source" not in edge or candidate.get("source") == edge["source"])
    ]
    raw_extras = edge.get("extra") or ()
    req_extras = tuple(_normalize_extra(str(item)) for item in raw_extras) if isinstance(raw_extras, list) else ()
    return matched, req_extras


def _enqueue_edges(
    edges: Iterable[object],
    queue: list[tuple[dict, tuple[str, ...]]],
    by_name: Mapping[str, list[dict]],
    env: Mapping[str, str],
    canonicalize_name,
    targets: set[str] | None = None,
) -> None:
    for edge in edges:
        matched, req_extras = _match_lock_edge(edge, by_name, env, canonicalize_name)
        for node in matched:
            if targets is not None:
                targets.add(canonicalize_name(node["name"]))
            queue.append((node, req_extras))


def _parse_core_base_closure(
    lock_path: Path,
    project_root: Path,
    env: Mapping[str, str],
    canonicalize_name,
    Version,
    InvalidVersion,
    *,
    root_extras: tuple[str, ...] = (),
) -> CoreBaseClosure | None:
    try:
        data = _load_lock_graph(lock_path.read_text(encoding="utf-8-sig"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    supported = data.get("supported-markers")
    if isinstance(supported, list) and supported:
        if not any(_eval_marker(marker, env) for marker in supported if isinstance(marker, str)):
            return None

    packages = data.get("package")
    if not isinstance(packages, list):
        return None
    root = _select_lock_root(packages, project_root, canonicalize_name)
    if root is None:
        return None

    by_name = _index_lock_packages(packages, env, canonicalize_name)
    versions: dict[str, set[str]] = {}
    extras: set[tuple[str, str]] = set()
    extra_targets: dict[tuple[str, str], set[str]] = {}
    visited_nodes: set[int] = set()
    visited_extras: set[tuple[int, str]] = set()

    queue: list[tuple[dict, tuple[str, ...]]] = []
    _enqueue_edges(root.get("dependencies", ()), queue, by_name, env, canonicalize_name)
    if root_extras:
        queue.append((root, root_extras))

    while queue:
        node, req_extras = queue.pop()
        canon = canonicalize_name(node["name"])
        version = node.get("version")
        if isinstance(version, str):
            try:
                Version(version)
            except InvalidVersion:
                pass
            else:
                versions.setdefault(canon, set()).add(version)

        node_id = id(node)
        if node_id not in visited_nodes:
            visited_nodes.add(node_id)
            _enqueue_edges(node.get("dependencies", ()), queue, by_name, env, canonicalize_name)

        opt_deps = node.get("optional-dependencies")
        opt_map = ({_normalize_extra(str(k)): v for k, v in opt_deps.items()}
                   if isinstance(opt_deps, Mapping) else {})
        for extra in req_extras:
            extras.add((canon, extra))
            if (node_id, extra) in visited_extras:
                continue
            visited_extras.add((node_id, extra))
            targets = extra_targets.setdefault((canon, extra), set())
            _enqueue_edges(opt_map.get(extra, ()), queue, by_name, env, canonicalize_name, targets=targets)

    return CoreBaseClosure(
        versions={name: frozenset(vers) for name, vers in versions.items()},
        extras=frozenset(extras),
        extra_targets={key: frozenset(vals) for key, vals in extra_targets.items()},
    )


@lru_cache(maxsize=128)
def _packed_versions(path: Path, mtime_ns: int, size: int) -> tuple[tuple[str, str], ...]:
    """Cache only metadata. importlib.metadata caches the open ZIP and pins the app on Windows."""
    from email.parser import BytesHeaderParser

    versions = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if name.count("/") == 1 and name.endswith(".dist-info/METADATA"):
                headers = BytesHeaderParser().parsebytes(archive.read(name))
                versions.append((headers.get("Name", ""), headers.get("Version", "")))
    return tuple(versions)


@dataclass(frozen=True)
class _SiteEntry:
    path: Path
    # None means an archive or legacy egg. An absent path contributes no distributions.
    infos: tuple[tuple[Path, tuple[int, ...]], ...] | None = ()
    stamp: tuple[int, ...] = ()


def _metadata_stamp(info: Path) -> tuple[int, ...]:
    for file in (info / "METADATA", info / "PKG-INFO", info):
        try:
            stat = file.stat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        return stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns, stat.st_ino
    return ()


def _search_path_stamp(entry: str) -> _SiteEntry | None:
    """Capture the listing once. Never confuse an unreadable path with an absent one."""
    from stat import S_ISDIR

    path = Path(entry)
    try:
        try:
            stat = path.stat()
        except FileNotFoundError:
            return _SiteEntry(path)
        if not S_ISDIR(stat.st_mode) or path.suffix.lower() == ".egg":
            return _SiteEntry(path, None, (stat.st_mtime_ns, stat.st_size))
        infos = sorted(child for child in path.iterdir() if child.name.lower().endswith((".dist-info", ".egg-info")))
        return _SiteEntry(path, tuple((info, _metadata_stamp(info)) for info in infos), (stat.st_mtime_ns,))
    except OSError:
        return None


def _site_versions(entries: tuple[_SiteEntry, ...]) -> Iterable[tuple[str, str]]:
    """Read exactly the distributions in the cache key, not a second directory listing."""
    from importlib.metadata import Distribution, distributions

    for entry in entries:
        if entry.infos is None:
            if entry.path.suffix == ".hpkg":
                yield from _packed_versions(entry.path, entry.stamp[0], entry.stamp[1])
            else:
                for dist in distributions(path=[str(entry.path)]):
                    if (metadata := dist.metadata) is not None:
                        yield metadata.get("Name", ""), metadata.get("Version", "")
            continue
        for info, _ in entry.infos:
            dist = Distribution.at(info)
            # importlib can suppress a transient PermissionError. Retry just this file once.
            for _attempt in range(2):
                metadata = dist.metadata
                name = metadata.get("Name", "") if metadata else ""
                version = metadata.get("Version", "") if metadata else ""
                if name and version:
                    break
            yield name, version


def _read_site_packages_distributions(site_dir: Path) -> dict[str, frozenset[str]] | None:
    """Read installed distribution versions from a ``site-packages`` directory and the paths its
    ``.pth`` files add (what the environment's interpreter imports from).

    Returns ``None`` if *site_dir* is missing or unreadable so callers fail conservatively.

    Workspace-membership checks call this once per plugin, so the metadata scan is cached per
    process on a stamp of every search path (see ``_search_path_stamp``); callers get a fresh dict.
    """
    import importlib

    # v0.23.6 processes cache pm.environments at boot before site_import_paths existed.
    site_import_paths = getattr(importlib.import_module("pm.environments"), "site_import_paths", None)

    try:
        if not site_dir.is_dir():
            return None
        search_paths = site_import_paths(site_dir) if site_import_paths is not None else [str(site_dir)]
        entries = []
        cacheable = True
        for path in search_paths:
            entry = _search_path_stamp(path)
            if entry is None:
                cacheable = False
                entry = _search_path_stamp(path)
            if entry is not None:
                entries.append(entry)
        if not cacheable:
            return _collect_site_distributions(tuple(entries))
        return dict(_scan_site_distributions(tuple(entries)))
    except _IncompleteScan as scan:
        return scan.found
    except (OSError, UnicodeDecodeError, zipfile.BadZipFile):
        return None


class _IncompleteScan(Exception):
    """A distribution came back without a name or version. ``importlib.metadata`` hides a ``PermissionError`` that
    way, and regaining access moves no stamp, so *found* answers this call only."""

    def __init__(self, found: dict[str, frozenset[str]]) -> None:
        super().__init__()
        self.found = found


def _collect_site_distributions(stamp: tuple[_SiteEntry, ...]) -> dict[str, frozenset[str]]:
    """The uncached scan behind ``_read_site_packages_distributions``, keyed on its search-path stamp. A read
    failure or an incomplete scan raises, so only a complete scan is kept."""
    from packaging.utils import canonicalize_name
    from packaging.version import InvalidVersion, Version

    found: dict[str, set[str]] = {}
    complete = True
    for raw_name, raw_version in _site_versions(stamp):
        if not raw_name or not raw_version:
            complete = False
            continue
        try:
            Version(raw_version)
        except InvalidVersion:
            continue
        found.setdefault(canonicalize_name(raw_name), set()).add(raw_version)
    result = {name: frozenset(vers) for name, vers in found.items()}
    if not complete:
        raise _IncompleteScan(result)
    return result


@lru_cache(maxsize=32)
def _scan_site_distributions(entries: tuple[_SiteEntry, ...]) -> dict[str, frozenset[str]]:
    found = _collect_site_distributions(entries)
    # A listed metadata file might itself have been replaced while reading it.
    if any(_metadata_stamp(info) != stamp for entry in entries for info, stamp in entry.infos or ()):
        raise _IncompleteScan(found)
    return found


def _intersect_closure_with_site(
    lock_closure: CoreBaseClosure,
    site_dists: Mapping[str, frozenset[str]],
) -> CoreBaseClosure:
    """Keep only packages proven present in BOTH core's lock base closure AND *site_dists*."""
    from packaging.version import Version

    versions: dict[str, frozenset[str]] = {}
    for name, lock_vers in lock_closure.versions.items():
        site_vers = site_dists.get(name)
        if not site_vers:
            continue
        site_parsed = {Version(v) for v in site_vers}
        matched = frozenset(v for v in lock_vers if Version(v) in site_parsed)
        if matched:
            versions[name] = matched

    extras = frozenset(
        (name, extra)
        for name, extra in lock_closure.extras
        if name in versions
        and all(dep in versions for dep in lock_closure.extra_targets.get((name, extra), ()))
    )
    return CoreBaseClosure(versions=versions, extras=extras, extra_targets=lock_closure.extra_targets)


def _resolve_base_closure(
    *,
    project_root: Path | None = None,
    base_site_packages: Path | None = None,
    target_env: Mapping[str, str],
) -> CoreBaseClosure | None:
    """Resolve the canonical core base closure for dependency satisfaction checks.

    - Explicit *base_site_packages*: read directly (and intersect with *project_root*'s lock if
      explicitly provided). Extras stay empty when checking site-packages alone (conservative).
    - Sealed payload (``payload_venv(root)`` exists): intersect ``root / 'uv.lock'`` base closure
      with ``payload_venv``'s ``site-packages`` (neither ever contains plugin-only packages, and
      ``uv.lock``'s base closure excludes optional extras).
    - Source checkout (no ``payload_venv``): use ``root / 'uv.lock'`` base closure directly, never
      a mutable plugin generation or ad-hoc developer venv.
    """
    if base_site_packages is not None:
        site_dists = _read_site_packages_distributions(Path(base_site_packages))
        if site_dists is None:
            return None
        if project_root is not None:
            lock_closure = read_core_base_closure(Path(project_root), target_env=target_env)
            if lock_closure is None:
                return None
            return _intersect_closure_with_site(lock_closure, site_dists)
        return CoreBaseClosure(versions=site_dists, extras=frozenset(), extra_targets={})

    from pm.environments import payload_venv, site_packages

    root = _canonical_core_root(project_root)
    if root is None:
        return None
    lock_closure = read_core_base_closure(root, target_env=target_env)
    if lock_closure is None:
        return None
    payload = payload_venv(root)
    if payload is None:
        return lock_closure
    site_dists = _read_site_packages_distributions(site_packages(payload))
    if site_dists is None:
        return None
    return _intersect_closure_with_site(lock_closure, site_dists)


def _pyproject_uv_sources(pyproject: Path | None) -> frozenset[str] | None:
    """Canonical names overridden in ``[tool.uv.sources]``; ``None`` if unreadable/malformed."""
    if pyproject is None:
        return frozenset()
    from packaging.utils import canonicalize_name

    try:
        document = _load_toml_readonly(pyproject)
    except (OSError, tomllib.TOMLDecodeError):
        return None
    sources = document.get("tool", {}).get("uv", {}).get("sources")
    if sources is None:
        return frozenset()
    if not isinstance(sources, Mapping):
        return None
    return frozenset(canonicalize_name(str(name)) for name in sources)


def _core_declared_extras(project_root: Path | None = None) -> frozenset[str] | None:
    """Normalized names of the extras Hermes core declares, or ``None`` when unreadable.

    PM's ``uv sync`` names only core extras (``--extra``, or ``--all-extras`` over the root),
    and a generation keeps only the member extras that sync selects, so these names bound
    which plugin extras can ever install.
    """
    root = _canonical_core_root(project_root)
    if root is None:
        return None
    try:
        document = _load_toml_readonly(root / "pyproject.toml")
    except (OSError, tomllib.TOMLDecodeError):
        return None
    optional = document.get("project", {}).get("optional-dependencies")
    if optional is None:
        return frozenset()
    if not isinstance(optional, Mapping):
        return None
    return frozenset(_normalize_extra(str(name)) for name in optional)


def self_references(specs: Iterable[str], own: str) -> list:
    """The requirements among *specs* that name the project *own* itself."""
    from packaging.requirements import Requirement

    references = []
    for spec in specs:
        if _requirement_canonical_name(spec) == own:
            references.append(Requirement(spec))
    return references


def reference_active(requirement, contexts: Iterable[str], target: Mapping[str, str] | None) -> bool:
    """Whether *requirement* applies on *target* under any of the installed extra *contexts*.

    uv lowers an extra's requirements to ``marker and extra == '<that extra>'``, and that extra
    is among *contexts* once it is reached, so one evaluation per installed extra covers base
    and extra requirements alike; a conjunction over two extras is kept, never dropped.
    """
    from packaging.markers import UndefinedComparison, UndefinedEnvironmentName

    if requirement.marker is None or target is None:
        return True
    try:
        return any(requirement.marker.evaluate({**target, "extra": extra}) for extra in contexts)
    except (UndefinedComparison, UndefinedEnvironmentName):
        return True


def selected_member_extras(document: dict, extras: Iterable[str],
                           target: Mapping[str, str] | None = None) -> tuple[set[str], set[str]]:
    """The member's extras this generation installs, and those it only names.

    Installed: those ``uv sync --extra`` names (it applies a name to every member declaring
    it), closed over the member's own ``name[extra]`` references, which install whatever
    references them. A reference is evaluated on *target* (the installing interpreter's
    marker environment) under every extra this sync installs, so a base dependency
    ``plugin[feature]; extra == 'runtime'`` installs ``feature`` once ``runtime`` is in, and
    ``plugin[windows]; sys_platform == 'win32'`` installs no ``windows`` on Linux; that extra
    is returned as named, because the build backend still validates the reference against
    the extras table. With no *target*, or a marker it cannot evaluate, the reference installs.
    """
    from packaging.utils import canonicalize_name

    project = document.get("project", {})
    declared = {_normalize_extra(key): specs for key, specs in project.get("optional-dependencies", {}).items()}
    own = canonicalize_name(str(project.get("name", "")))
    selected = {_normalize_extra(extra) for extra in extras} & declared.keys()
    references = {"": self_references(project.get("dependencies", []), own)}
    while True:
        for key in selected - references.keys():
            references[key] = self_references(declared[key], own)
        contexts = ("", *sorted(selected))
        reached = {key for requirements in references.values() for requirement in requirements
                   if reference_active(requirement, contexts, target)
                   for key in {_normalize_extra(name) for name in requirement.extras} & declared.keys()}
        if reached <= selected:
            break
        selected |= reached
    named = {key for requirements in references.values() for requirement in requirements
             for key in {_normalize_extra(name) for name in requirement.extras} & declared.keys()}
    return selected, named - selected


def _optional_dependencies_install(document: dict, *, project_root: Path | None,
                                   target_env: Mapping[str, str] | None,
                                   allow_marker_skip: bool) -> bool:
    """Whether a ``[project.optional-dependencies]`` extra can add packages to a PM sync.

    A generation keeps only the member extras its sync selects (``--extra`` names core
    extras, applied to every member declaring one) plus those its own ``name[extra]``
    references reach (``selected_member_extras``); uv never sees the rest. A
    selected extra named like a core extra installs only alongside that core extra, so it adds
    nothing when core's lock closure for base plus that extra already guarantees its specs.
    Anything unknown or unreadable counts as installing.
    """
    from packaging.markers import default_environment

    metadata = document.get("project", {})
    optional = metadata.get("optional-dependencies", {}) if isinstance(metadata, Mapping) else {}
    if not isinstance(optional, Mapping) or not any(optional.values()):
        return False
    core_extras = _core_declared_extras(project_root)
    root = _canonical_core_root(project_root)
    if core_extras is None or root is None:
        return True

    env = {key: str(value) for key, value in (default_environment() if target_env is None else target_env).items()}
    try:
        # With no known target interpreter every self-reference counts as installing.
        selected, _named = selected_member_extras(document, core_extras, env if allow_marker_skip else None)
    except (AttributeError, TypeError, ValueError):
        return True
    uv_sources = document.get("tool", {}).get("uv", {}).get("sources")
    has_uv_sources = uv_sources is not None and (not isinstance(uv_sources, Mapping) or bool(uv_sources))
    for key, specs in optional.items():
        extra = _normalize_extra(str(key))
        if extra not in selected or not specs:
            continue
        if extra not in core_extras or not isinstance(specs, list):
            return True
        closure = read_core_base_closure(root, target_env=env, root_extras=(extra,))
        # uv evaluates an extra's specs with ``extra`` bound to that extra's name, and unlike
        # base dependencies (stripped by ``applicable_requirements``) optional-dependencies keep
        # ``hermes-agent[x]`` intact for ``uv sync --all-packages --extra <name>``.
        if _unsatisfied_specs([str(spec) for spec in specs], closure, has_uv_sources=has_uv_sources,
                              env={**env, "extra": str(key)}, allow_marker_skip=allow_marker_skip,
                              include_core_extras=True):
            return True
    return False


def _pyproject_install_triggers(pyproject: Path | None, *, project_root: Path | None = None,
                                target_env: Mapping[str, str] | None = None,
                                allow_marker_skip: bool = True,
                                filter_extras: bool = False) -> tuple[str, ...]:
    """Human-readable names of the ``pyproject.toml`` features that set ``pyproject_installs``.

    With *filter_extras*, ``[project.optional-dependencies]`` counts only when an extra can add
    packages (``_optional_dependencies_install``): an extra no Hermes sync selects, or one whose
    specs core's same-named extra already pins, installs nothing new.
    """
    if pyproject is None:
        return ()
    try:
        document = _load_toml_readonly(pyproject)
    except (OSError, tomllib.TOMLDecodeError):
        return ("pyproject.toml",)
    metadata = document.get("project", {})
    uv = document.get("tool", {}).get("uv", {})
    triggers: list[str] = []
    if "build-system" in document:
        triggers.append("[build-system]")
    if uv.get("package") is True:
        triggers.append("tool.uv.package = true")
    if isinstance(metadata, Mapping) and any(metadata.get("optional-dependencies", {}).values()) and (
            not filter_extras
            or _optional_dependencies_install(document, project_root=project_root, target_env=target_env,
                                              allow_marker_skip=allow_marker_skip)):
        triggers.append("[project.optional-dependencies]")
    if any(document.get("dependency-groups", {}).values()):
        triggers.append("[dependency-groups]")
    if uv.get("dev-dependencies"):
        triggers.append("tool.uv.dev-dependencies")
    return tuple(triggers)


def unsatisfied_requirements(
    declaration: PythonDeclaration,
    *,
    project_root: Path | None = None,
    base_site_packages: Path | None = None,
    target_env: Mapping[str, str] | None = None,
    allow_marker_skip: bool = True,
) -> tuple[str, ...]:
    """Return declared requirements NOT guaranteed by Hermes core's base environment.

    Inspects ``declaration.requirements`` (before URL stripping) so applicable direct URLs
    are never bypassed. Fails conservatively: unparseable specs, applicable direct URLs,
    any non-empty ``[tool.uv.sources]`` override (direct or transitive), unverified extras,
    missing/incompatible versions, unevaluable markers, or an unreadable base environment
    all keep requirements unsatisfied so PM still resolves them in a workspace.
    """
    if declaration.external:
        return ()
    raw_specs = declaration.requirements
    if not raw_specs:
        return ()

    from packaging.markers import default_environment

    env = dict(default_environment()) if target_env is None else dict(target_env)
    closure = _resolve_base_closure(
        project_root=project_root,
        base_site_packages=base_site_packages,
        target_env=env,
    )
    uv_sources = _pyproject_uv_sources(declaration.pyproject)
    has_uv_sources = uv_sources is None or bool(uv_sources)
    return _unsatisfied_specs(raw_specs, closure, has_uv_sources=has_uv_sources, env=env,
                              allow_marker_skip=allow_marker_skip)


def _unsatisfied_specs(
    raw_specs: Iterable[str],
    closure: CoreBaseClosure | None,
    *,
    has_uv_sources: bool,
    env: Mapping[str, str],
    allow_marker_skip: bool,
    include_core_extras: bool = False,
) -> tuple[str, ...]:
    """The *raw_specs* that *closure* does not guarantee (see ``unsatisfied_requirements``)."""
    from packaging.markers import UndefinedComparison, UndefinedEnvironmentName
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    unsatisfied: list[str] = []
    for spec in raw_specs:
        try:
            req = Requirement(spec)
        except InvalidRequirement:
            unsatisfied.append(spec)
            continue
        if req.marker is not None and allow_marker_skip:
            try:
                if not req.marker.evaluate(env):
                    continue
            except (UndefinedComparison, UndefinedEnvironmentName):
                unsatisfied.append(spec)
                continue
        if req.url:
            unsatisfied.append(spec)
            continue
        name = canonicalize_name(req.name)
        if name == "hermes-agent":
            # In optional-dependencies (``include_core_extras=True``), ``hermes-agent[x]``
            # survives into the generated member and activates core extra ``x`` through the
            # workspace root. In base dependencies, ``applicable_requirements`` strips every
            # ``hermes-agent`` requirement so it is inert.
            if include_core_extras and req.extras:
                unsatisfied.append(spec)
            continue
        if closure is None or has_uv_sources:
            unsatisfied.append(spec)
            continue
        installed_versions = closure.versions.get(name)
        if not installed_versions:
            unsatisfied.append(spec)
            continue
        if not all(req.specifier.contains(Version(ver)) for ver in installed_versions):
            unsatisfied.append(spec)
            continue
        if req.extras:
            requested_extras = {_normalize_extra(extra) for extra in req.extras}
            if not all((name, extra) in closure.extras for extra in requested_extras):
                unsatisfied.append(spec)
                continue
    return tuple(unsatisfied)


@dataclass(frozen=True)
class WorkspaceMembershipAssessment:
    """Single source of truth for whether a plugin declaration needs a PM uv workspace member."""

    needs_member: bool
    reasons: tuple[str, ...]
    unsatisfied_requirements: tuple[str, ...]
    pyproject_installs: bool
    python_error: str | None = None


def _check_requires_python(
    declaration: PythonDeclaration,
    *,
    env: Mapping[str, str],
    project_root: Path | None,
    allow_marker_skip: bool,
    target_env: Mapping[str, str] | None,
) -> str | None:
    """Return a diagnostic if *declaration*'s ``requires-python`` fails to match the target Python."""
    if not declaration.requires_python or not declaration.installs_packages:
        return None
    from packaging.specifiers import InvalidSpecifier, SpecifierSet

    py_version = env.get("python_full_version") or env.get("python_version")
    if not py_version:
        return f"cannot verify requires-python {declaration.requires_python!r} without a target Python version"
    try:
        spec = SpecifierSet(declaration.requires_python)
    except InvalidSpecifier:
        return f"invalid requires-python {declaration.requires_python!r}"
    if not spec.contains(py_version, prereleases=True):
        return f"requires-python {declaration.requires_python!r} excludes Python {py_version}"
    if not allow_marker_skip and target_env is None:
        from pm import paths
        from pm.lock import Lockfile

        candidates = ([Path(project_root) / "pm" / "lock.json"] if project_root is not None else []) + [
            paths.lockfile_path()
        ]
        for lock_path in candidates:
            try:
                raw = Lockfile(lock_path).version("python")
            except (OSError, ValueError, KeyError):
                continue
            if isinstance(raw, str) and raw.strip():
                pinned = raw.partition("+")[0].strip()
                if not spec.contains(pinned, prereleases=True):
                    return f"requires-python {declaration.requires_python!r} excludes Python {pinned}"
                break
    return None


def assess_workspace_membership(
    declaration: PythonDeclaration,
    *,
    project_root: Path | None = None,
    base_site_packages: Path | None = None,
    target_env: Mapping[str, str] | None = None,
    allow_marker_skip: bool = True,
) -> WorkspaceMembershipAssessment:
    """Assess whether *declaration* requires a PM uv workspace member and why.

    Single source of truth for PM workspace membership: False for external plugins and for
    pure-metadata plugins whose declared requirements are already guaranteed by Hermes core's
    base environment (no build-system/extras/groups, no ``[tool.uv.sources]`` overrides,
    compatible ``requires-python``, and zero unsatisfied or direct-URL dependencies).
    """
    if declaration.external or (not declaration.installs_packages and not declaration.requirements):
        return WorkspaceMembershipAssessment(
            needs_member=False,
            reasons=(),
            unsatisfied_requirements=(),
            pyproject_installs=False,
        )

    from packaging.markers import default_environment

    env = dict(default_environment()) if target_env is None else dict(target_env)
    reasons: list[str] = []

    pyproject_installs = declaration.pyproject_installs
    if pyproject_installs:
        triggers = _pyproject_install_triggers(declaration.pyproject, project_root=project_root,
                                               target_env=env, allow_marker_skip=allow_marker_skip,
                                               filter_extras=True)
        # Only inert extras set the flag: that pyproject installs nothing through PM.
        if not triggers and not _pyproject_install_triggers(declaration.pyproject):
            triggers = ("pyproject.toml",)
        pyproject_installs = bool(triggers)
        if pyproject_installs:
            reasons.append(f"pyproject.toml triggers package installation ({', '.join(triggers)})")

    uv_sources = _pyproject_uv_sources(declaration.pyproject)
    if uv_sources is None:
        reasons.append("pyproject.toml [tool.uv.sources] is unreadable or malformed")
    elif uv_sources:
        reasons.append("pyproject.toml declares [tool.uv.sources] overrides")

    python_error = _check_requires_python(
        declaration,
        env=env,
        project_root=project_root,
        allow_marker_skip=allow_marker_skip,
        target_env=target_env,
    )
    if python_error is not None:
        reasons.append(python_error)

    unsatisfied = unsatisfied_requirements(
        declaration,
        project_root=project_root,
        base_site_packages=base_site_packages,
        target_env=env,
        allow_marker_skip=allow_marker_skip,
    )
    if unsatisfied:
        reasons.append(
            "unsatisfied Python requirement(s) not in Hermes core base environment: "
            + ", ".join(unsatisfied)
        )

    return WorkspaceMembershipAssessment(
        needs_member=bool(reasons),
        reasons=tuple(reasons),
        unsatisfied_requirements=unsatisfied,
        pyproject_installs=pyproject_installs,
        python_error=python_error,
    )


def needs_workspace_member(
    declaration: PythonDeclaration,
    *,
    project_root: Path | None = None,
    base_site_packages: Path | None = None,
    target_env: Mapping[str, str] | None = None,
    allow_marker_skip: bool = True,
) -> bool:
    """Whether *declaration* requires PM to add the plugin as a uv workspace member."""
    return assess_workspace_membership(
        declaration,
        project_root=project_root,
        base_site_packages=base_site_packages,
        target_env=target_env,
        allow_marker_skip=allow_marker_skip,
    ).needs_member