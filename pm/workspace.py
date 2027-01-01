"""Resolve core plus plugin requirements in a writable build snapshot.

Shipped source and locks are inputs, never mutation targets. Candidate
failure propagates without changing plugin configuration or the live venv.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from pm.environment import PythonEnvironment  # noqa: TID251

from pm import paths
from pm.filesystem import long_root
from pm.package import InstallError
from pm.plugin_declarations import (
    manifest_version_error,
    needs_workspace_member,
    read_python_declaration,
    reference_active,
    selected_member_extras,
    self_references,
)

_MEMBER_EXCLUDE = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__"})


def _member_ignored(directory, names):
    return [name for name in names if name in _MEMBER_EXCLUDE or name.endswith(".egg-info")]


# The uv failure classifier lives beside the uv runner (stdlib-only imports): the bootstrap
# runner streams uv output from a pre-3.11 system python where this module's tomllib import
# cannot load. Workspace callers keep reaching it from here.
from pm.environment import ResolutionConflict, classify_uv_failure  # noqa: TID251


def member_sources(plugin_dirs) -> dict[Path, Path]:
    """Map installed identities to build inputs, including staged plugin updates."""
    rows = plugin_dirs.items() if isinstance(plugin_dirs, Mapping) else ((path, path) for path in plugin_dirs)
    return {Path(identity).resolve(): Path(source).resolve() for identity, source in rows}


def members_stamp(plugin_dirs) -> str:
    """Hash the member inputs copied into a generation, independent of staging paths.

    A metadata-only member counts by its content key (``_shared_member_key``), once however many
    homes enable it: a profile enabling a plugin another profile already brings builds nothing new.
    """
    h = hashlib.sha256()
    shared: set[str] = set()
    for identity, entry in sorted(member_sources(plugin_dirs).items()):
        declaration = read_python_declaration(entry)
        inputs = _shared_member_inputs(declaration)
        if inputs is not None:
            shared.add(_shared_member_key(identity, inputs))
            continue
        h.update(str(identity).encode("utf-8"))
        h.update(b"\0")
        for source in declaration.files:
            h.update(source.name.encode("utf-8"))
            h.update(source.read_bytes())
            h.update(b"\0")
        if (entry / "pyproject.toml").is_file():
            walk_root = long_root(entry)
            for directory, dirs, files in os.walk(walk_root):
                dirs[:] = sorted(set(dirs) - set(_member_ignored(directory, dirs)))
                for name in sorted(set(files) - set(_member_ignored(directory, files))):
                    path = Path(directory) / name
                    h.update(path.relative_to(walk_root).as_posix().encode())
                    h.update(b"\0")
                    h.update(os.readlink(path).encode() if path.is_symlink() else path.read_bytes())
                    h.update(b"\0")
    for key in sorted(shared):
        h.update(b"shared\0")
        h.update(key.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


# What uv reads from a metadata-only (virtual) member: it never builds one, so no other file of
# the plugin reaches the lock. Any other [tool.uv] setting may name a path or steer resolution,
# so a member carrying one stays bound to its own tree.
_SHARED_PROJECT_KEYS = frozenset({"name", "version", "requires-python", "dependencies", "optional-dependencies"})
_SHARED_UV_KEYS = frozenset({"package", "conflicts", "default-groups", "dev-dependencies", "dependency-groups"})


def _shared_member_inputs(declaration) -> dict | None:
    """Everything a metadata-only member is generated from, or None for a member bound to its tree.

    Manifest-only members and virtual pyprojects (no build backend, no ``tool.uv.package = true``,
    no ``tool.uv.sources``, nothing dynamic) are generated from their declared metadata alone, so
    the same plugin enabled in many homes is one workspace member. Readme, license files and the
    plugin's code are never read for them.
    """
    import tomllib

    if declaration.pyproject is None:
        return _requirements_inputs(declaration)
    document = tomllib.loads(declaration.pyproject.read_text(encoding="utf-8-sig"))
    project = document["project"]
    uv = document.get("tool", {}).get("uv", {})
    if ("build-system" in document or uv.get("package") is True or project.get("dynamic")
            or not uv.keys() <= _SHARED_UV_KEYS):
        return None
    inputs = {**_requirements_inputs(declaration),
              "project": {key: value for key, value in project.items() if key in _SHARED_PROJECT_KEYS}}
    if uv:
        inputs["tool"] = {"uv": uv}
    if "dependency-groups" in document:
        inputs["dependency-groups"] = document["dependency-groups"]
    return inputs


def _requirements_inputs(declaration) -> dict:
    """A manifest-only member is generated from its installable requirements alone."""
    return {"requirements": list(declaration.install_requirements)}


def _shared_member_key(identity: Path, inputs: dict) -> str:
    """``<plugin dir name>-<sha256(inputs)[:16]>``: equal for every home carrying the same metadata.

    The name part is PEP 503-normalized: the key is also the member's package name
    (``hermes-plugin-<key>``), and uv treats ``acme-tools`` and ``acme_tools`` as one name, so two
    dirs differing only in separators must give one key, never two members named alike.
    """
    import re

    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    return f"{re.sub(r'[-_.]+', '-', _member_name(identity))}-{digest}"


def shared_member_key(plugin_dir: Path) -> str | None:
    """The shared workspace member *plugin_dir* builds as, or None for a member bound to its tree."""
    inputs = _shared_member_inputs(read_python_declaration(plugin_dir))
    return None if inputs is None else _shared_member_key(Path(plugin_dir), inputs)


def _published_store_entries(directory: Path) -> frozenset[str]:
    """Names of the PM tool-store entries published in *directory*, if it is a store root.

    The container image keeps its store in the ``tools`` package directory, so the snapshot would
    otherwise copy every pinned interpreter, browser and media binary (about 1.5 GB) into each
    dependency generation. Nothing builds from them: the build runs the store's own tools in
    place. A directory counts as a store only when its ``facts.json`` records published entries,
    and only those entries (plus hash-keyed fetch caches) are left out.
    """
    try:
        facts = json.loads((directory / "facts.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return frozenset()
    packages = facts.get("packages") if isinstance(facts, dict) else None
    if not isinstance(packages, dict):
        return frozenset()
    names = {fact["entry"] for fact in packages.values()
             if isinstance(fact, dict) and isinstance(fact.get("entry"), str)}
    names = {name for name in names if name and Path(name).name == name}
    names.update(child.name for child in directory.glob("fetch-*") if child.is_dir())
    return frozenset(name for name in names if (directory / name).is_dir())


_ROOT_DATA_DIRS = frozenset({"locales", "skills", "optional-skills", "plugin-catalog", "agent-catalog"})


def _copy_payload_file(src, dst):
    # copy2 calls CopyFile2 on recent Windows Python. For MSIX files its
    # per-file overhead can exceed the desktop startup budget in aggregate.
    shutil.copyfile(src, dst)
    shutil.copystat(src, dst)
    return dst


def _copy_trees(copies: Sequence[Callable[[], object]]) -> None:
    """Run each directory copy: at once on Windows and macOS, where most of the time goes to opening and closing
    ~8,000 small files; in turn on Linux, where threads make the copy slower."""
    if sys.platform not in ("win32", "darwin"):
        for copy in copies:
            copy()
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=8) as pool:
        for copied in [pool.submit(copy) for copy in copies]:
            copied.result()


def _editable_build_document(document: dict) -> dict:
    """*document* with only the top-level packages listed. An editable install maps just those, and setuptools
    compares every listed package with every other (37,000 path resolutions for core's subpackages)."""
    find = document.get("tool", {}).get("setuptools", {}).get("packages", {})
    find = find.get("find", {}) if isinstance(find, dict) else {}
    include = find.get("include", [])
    kept = [pattern for pattern in include if not (pattern.endswith(".*") and pattern[:-2] in include)]
    if kept:
        find["include"] = kept
    return document


def _copy_core_inputs(source: Path, destination: Path) -> None:
    """Build from a writable snapshot, never from signed/read-only source."""
    import fnmatch
    import tomllib

    metadata = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8-sig"))
    project = metadata.get("project", {})
    setuptools = metadata.get("tool", {}).get("setuptools", {})
    find = setuptools.get("packages", {}).get("find", {})
    patterns = find.get("include", ["*"])
    package_roots = {pattern.split(".", 1)[0] for pattern in patterns}
    # A ``where`` root (``src``) holds packages the include patterns name below it, not by its own name.
    where_roots = {Path(where).parts[0] for where in find.get("where", ["."]) if Path(where).parts}
    files = {"pyproject.toml", "setup.py", "setup.cfg"}
    readme = project.get("readme")
    if isinstance(readme, str):
        files.add(readme)
    elif isinstance(readme, dict) and "file" in readme:
        files.add(readme["file"])
    for pattern in project.get("license-files", []):
        files.update(str(p.relative_to(source)) for p in source.glob(pattern))
    files.update(p.name for p in source.glob("*.py"))

    # uv.lock is not excluded: the root lock is never copied (only ``files`` are; lock_and_sync
    # seeds or resolves it), and pm/uv.lock is the PM runtime's input (pm/runtime.py::_inputs).
    excluded = {".git", ".venv", "venv", "node_modules", "__pycache__", "build", "dist", "release"}
    # A root dist/ is build output, but below a package root it is shipped: the managed
    # environment runs from this snapshot and serves bundled plugins' dashboard/dist/.
    nested_excluded = excluded - {"dist"}
    def ignore(directory, names):
        published = _published_store_entries(Path(directory))
        return [name for name in names if name in nested_excluded or name.startswith(".")
                or name in published or name.endswith(".egg-info") or (Path(directory) / name).is_symlink()]

    from pm.environments import payload_root

    copy_file = _copy_payload_file if sys.platform == "win32" and payload_root(source) else shutil.copy2

    # Runtime data dirs ride the same one-pass directory sweep: they are read beside the
    # project root (agent/i18n.py, tools/skills_sync.py, hermes_cli/plugin_catalog.py),
    # not as package data, and are deliberately not setuptools packages. Naming them here
    # keeps a single copy even when the include patterns (or their
    # ["*"] default) already match — a second pass would collide with the copied directory.
    copies = []
    for entry in source.iterdir():
        if (entry.is_dir() and not entry.is_symlink() and entry.name not in excluded
                and not entry.name.startswith(".") and entry.resolve() != destination.resolve()
                and (entry.name in where_roots
                     or entry.name in _ROOT_DATA_DIRS
                     or any(fnmatch.fnmatchcase(entry.name, pattern) for pattern in package_roots))):
            target = destination / entry.name
            copies.append(partial(shutil.copytree, long_root(entry), long_root(target), ignore=ignore,
                                  copy_function=copy_file))
    _copy_trees(copies)
    for name in files:
        entry = source / name
        if not entry.is_file() or entry.is_symlink():
            continue
        if not entry.resolve().is_relative_to(source.resolve()):
            raise InstallError("venv", f"build input escapes the core project: {name}")
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_file(entry, target)


def _generate_pyproject(plugin_dirs: list[Path] | Mapping[Path, Path], root: Path, *, source: Path,
                        python: Path, extras: Iterable[str] = ()) -> None:
    """Snapshot core and plugin build inputs into a fresh generation for the *python* that installs it."""
    core_source = source.resolve()
    if root.resolve() == core_source or core_source.is_relative_to(root.resolve()):
        raise InstallError("venv", "workspace must not replace the core source")
    root.mkdir(parents=True)

    core_pyproject = core_source / "pyproject.toml"
    core_text = core_pyproject.read_text(encoding="utf-8-sig")

    sources_map = member_sources(plugin_dirs)
    declaring = {identity: entry for identity, entry in sources_map.items()
                 if read_python_declaration(entry).installs_packages}
    target = _target_environment(python) if declaring else {}
    candidates = (
        declaring
        if any(_is_member_candidate(entry, project_root=core_source, target_env=target)
               for entry in declaring.values())
        else {}
    )
    candidates = _fold_identical_copies(candidates, extras, target)
    # A set: homes sharing one metadata-only plugin share its member.
    members = {_workspace_member(entry, root, identity=identity, extras=extras, target=target)
               .relative_to(root).as_posix() for identity, entry in candidates.items()}

    if members:
        import tomllib

        import tomli_w

        document = tomllib.loads(core_text)
        uv_policy = document.setdefault("tool", {}).setdefault("uv", {})
        # Release age is checked when Hermes locks; users trust that lock (#135589).
        uv_policy.pop("exclude-newer", None)
        uv_policy.pop("exclude-newer-package", None)
        uv_policy["workspace"] = {"members": sorted(members)}
        # A member requirement naming core (a selected extra's ``hermes-agent[x] @ git+…``)
        # names a workspace member, which uv refuses without a source; root sources apply
        # to every member, renamed virtual ones included.
        uv_policy.setdefault("sources", {})[document["project"]["name"]] = {"workspace": True}
        _solve_only_for(uv_policy, target)
        text = tomli_w.dumps(_editable_build_document(document))
    else:
        # A member-less generation syncs frozen against core's own lock.
        text = core_text.rstrip("\n") + "\n"
    target_file = root / "pyproject.toml"
    text = _without_release_age(text)
    _copy_core_inputs(core_source, root)
    target_file.write_text(text, encoding="utf-8")


def _without_release_age(text: str) -> str:
    """Drop ``[tool.uv] exclude-newer`` from a generated root's pyproject text.

    The lock already holds checked versions; on the user's machine the cutoff only gates the
    build tools uv fetches for source builds (setuptools for Hermes itself), and a mirror that
    serves no upload times rejects all of them (#135589). Text-level so the pre-3.11 bootstrap
    python, which has no tomllib, can run it.
    """
    import re

    return re.sub(r"(?m)^exclude-newer\s*=.*\n", "", text)


# packaging.markers.default_environment(), computed by the target interpreter itself; stdlib
# only, because that interpreter need not have packaging installed.
_MARKER_ENVIRONMENT_PROBE = """
import json, os, platform, sys
v = sys.implementation.version
level = "" if v.releaselevel == "final" else f"{v.releaselevel[0]}{v.serial}"
print(json.dumps({
    "implementation_name": sys.implementation.name,
    "implementation_version": f"{v.major}.{v.minor}.{v.micro}{level}",
    "os_name": os.name,
    "platform_machine": platform.machine(),
    "platform_release": platform.release(),
    "platform_system": platform.system(),
    "platform_version": platform.version(),
    "python_full_version": platform.python_version(),
    "platform_python_implementation": platform.python_implementation(),
    "python_version": ".".join(platform.python_version_tuple()[:2]),
    "sys_platform": sys.platform,
}))
"""


# Interpreter (resolved path, stat identity) -> its marker environment. A worker serving a pass of
# requests (pm.client.one_worker) asks the same interpreter once instead of once per request.
_TARGET_ENVIRONMENTS: dict[tuple, dict[str, str]] = {}


def _target_environment(python: Path) -> dict[str, str]:
    """The PEP 508 marker environment of the interpreter that installs the generation.

    Asked of *python* rather than taken from this process, because PM can run under a
    bootstrap Python (an older Termux interpreter reports ``linux``) while uv evaluates
    markers against *python*. A replaced interpreter (new inode, size or mtime) is asked again.
    """
    import subprocess

    from pm.filesystem import native

    resolved = Path(native(python)).resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if key not in _TARGET_ENVIRONMENTS and resolved == Path(sys.executable).resolve():
        # The same binary answers identically in this process: a venv interpreter is a link to its
        # base, and none of these markers depend on sys.prefix. Spares a ~0.1 s child per launch.
        answer: list[str] = []
        exec(_MARKER_ENVIRONMENT_PROBE, {"print": answer.append})  # health: allow S102 -- our own constant
        _TARGET_ENVIRONMENTS[key] = json.loads(answer[0])
    if key not in _TARGET_ENVIRONMENTS:
        probe = subprocess.run([native(python), "-I", "-c", _MARKER_ENVIRONMENT_PROBE],
                               capture_output=True, text=True, encoding="utf-8", check=True, timeout=60)
        _TARGET_ENVIRONMENTS[key] = json.loads(probe.stdout)
    return dict(_TARGET_ENVIRONMENTS[key])


def _solve_only_for(uv_policy: dict, target: Mapping[str, str]) -> None:
    """Narrow ``tool.uv.environments`` to the platform of the interpreter that installs the generation.

    uv solves every platform the environments admit, and since uv 0.12.14 it fails the whole
    lock when one fork has no wheels for a dependency: onnxruntime and torch ship none for
    Android, so a Linux or macOS update evicted the plugin over a platform it never runs on.
    A generation installs into one interpreter on one machine (*target*, from
    ``_target_environment``); only core's committed lock has to cover every platform, and it
    never passes through here.
    """
    host = f"sys_platform == {target['sys_platform']!r} and platform_machine == {target['platform_machine']!r}"
    uv_policy["environments"] = [f"({entry}) and {host}" for entry in uv_policy.get("environments") or []] or [host]


def _is_member_candidate(plugin_dir: Path, *, project_root: Path | None = None,
                         target_env: Mapping[str, str] | None = None,
                         allow_marker_skip: bool = True) -> bool:
    return needs_workspace_member(
        read_python_declaration(plugin_dir),
        project_root=project_root,
        target_env=target_env,
        allow_marker_skip=allow_marker_skip,
    )


def _resolve_target_environment(
    python: Path | None = None,
    target_env: Mapping[str, str] | None = None,
) -> tuple[Mapping[str, str] | None, bool]:
    """Resolve the PEP 508 marker environment for the target managed Python.

    Returns ``(env, target_known)``. When neither *target_env* nor *python* is passed,
    probes PM's pinned installed interpreter read-only via ``pm._uv._toolchain(realize=False)``.
    If no target interpreter can be determined, returns ``(None, False)`` so callers treat
    marker-sensitive requirements conservatively instead of dropping them on the worker's Python.
    """
    if target_env is not None:
        return target_env, True
    if python is not None:
        return _target_environment(python), True
    import subprocess
    from pm._uv import _toolchain  # noqa: TID251

    try:
        tools = _toolchain(realize=False)
    except (InstallError, OSError, RuntimeError, ValueError, KeyError):
        tools = None
    if tools is not None:
        try:
            return _target_environment(tools[1]), True
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return None, False


def select_workspace_members(
    plugin_dirs: Iterable[Path],
    *,
    project_root: Path | None = None,
    python: Path | None = None,
    target_env: Mapping[str, str] | None = None,
) -> list[Path]:
    """Keep ALL package-declaring plugins if ANY needs a workspace solve, else ``[]``.

    When no plugin needs a workspace member, returning ``[]`` skips venv rebuilds and
    ``uv-cache`` seeding completely. When any plugin forces a shared ``uv`` solve, every
    package-declaring plugin stays in the workspace so ``uv`` enforces all of their
    constraints together (preventing an unsatisfied plugin from downgrading a package
    pinned by a core-satisfied plugin).
    """
    declaring = [(path, decl) for path in plugin_dirs
                 if (decl := read_python_declaration(path)).installs_packages]
    if not declaring:
        return []
    resolved_env, target_known = _resolve_target_environment(python=python, target_env=target_env)
    if not any(
        needs_workspace_member(
            decl,
            project_root=project_root,
            target_env=resolved_env,
            allow_marker_skip=target_known,
        )
        for _path, decl in declaring
    ):
        return []
    return [path for path, _decl in declaring]


def enabled_plugin_entries(*, proposed_home=None, enabled=None, disabled=None,
                           installing: Path | None = None,
                           skip_invalid_secondary: bool = False,
                           staged: Path | None = None) -> list[tuple[Path, str, Path]]:
    """``(home plugins dir, selection key, plugin dir)`` for every selected plugin, in config order.

    The key is what the home's config names, so a caller can edit that home's selection.
    """
    from pm.plugins_state import enabled_selection

    selection = enabled_selection(
        proposed_home=proposed_home, enabled=enabled, disabled=disabled, installing=installing,
        skip_invalid_secondary=skip_invalid_secondary, staged=staged,
    )
    entries = []
    for plugins_dir, pairs in selection.items():
        for name, tree in pairs:
            plugin_dir = tree if tree is not None else selected_plugin_dir(plugins_dir, name, installing=installing)
            if plugin_dir is not None:
                entries.append((plugins_dir, name, plugin_dir))
    return entries


def selected_plugin_dir(plugins_dir: Path, name: str, *, installing: Path | None = None) -> Path | None:
    """The tree a home's selection key names: the first installed tree in *plugins_dir* the key names
    (``hermes_cli.plugin_identity``, the loader's rule), else the dir it names by path there
    (``plugin_identity.path_tree``: a manifest-less or staged tree, the home's own ``<name>`` before a core-era
    key's catalog dir), then core's, else None."""
    from hermes_cli.plugin_identity import installed_trees, path_tree
    from pm.plugins_state import _is_directory

    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise InstallError("venv", f"invalid plugin key: {name}")
    trees = installed_trees(plugins_dir)
    named = next((tree for tree, identity in trees.items() if name in identity), None)
    if named is not None:
        return named
    by_path = path_tree(plugins_dir, name, trees, installing=installing)
    if by_path is not None:
        return by_path[0]
    plugin_dir = paths.repo_root() / "plugins" / relative
    return plugin_dir if _is_directory(plugin_dir) else None


def enabled_plugin_dirs(*, proposed_home=None, enabled=None, disabled=None,
                        installing: Path | None = None, skip_invalid_secondary: bool = False,
                        staged: Path | None = None) -> list[Path]:
    """Resolve the effective plugin selection without filtering dependency declarations."""
    entries = enabled_plugin_entries(proposed_home=proposed_home, enabled=enabled, disabled=disabled,
                                     installing=installing, skip_invalid_secondary=skip_invalid_secondary,
                                     staged=staged)
    return list(dict.fromkeys(plugin_dir for _plugins_dir, _name, plugin_dir in entries))


def staged_plugin_active(staged: Path, target: Path) -> bool:
    """Whether *target* is selected once *staged* replaces it: enabled by config, or a default-on
    model-provider judged on the STAGED manifest (an update may add or drop ``kind: model-provider``)."""
    from pm.plugins_state import is_active_model_provider_dir

    return (target.resolve() in enabled_plugin_dirs(installing=target, staged=staged)
            or is_active_model_provider_dir(staged, target))


def enabled_member_dirs(*, proposed_home=None, enabled=None, disabled=None,
                        python: Path | None = None,
                        target_env: Mapping[str, str] | None = None) -> list[Path]:
    """Keep every selected member or refuse an incompatible selection.

    A member that does not accept the running Hermes (``hermes_fit_error``) sits out instead:
    the verdict is only as good as our version identity (an untagged source checkout reads
    as an older release), the loader skips that plugin anyway, and the member rejoins as
    soon as the verdict flips. Enabling one is still refused at admission. Judged with no
    core extra selected; ``build_member_dirs`` adds the extras a build selects.
    """
    selected = enabled_plugin_dirs(proposed_home=proposed_home, enabled=enabled, disabled=disabled,
                                   skip_invalid_secondary=proposed_home is None)
    valid: list[Path] = []
    for path in selected:
        declaration = read_python_declaration(path)
        if hermes_fit_error(declaration, ()):
            continue
        reason = manifest_version_error(declaration.manifest, path.name)
        if reason:
            raise InstallError("venv", reason)
        valid.append(path)
    return select_workspace_members(valid, python=python, target_env=target_env)


def build_member_dirs(extras: Iterable[str], python: Path | None = None) -> list[Path]:
    """``enabled_member_dirs`` for a build selecting core *extras*: a plugin extra they select
    can add a ``hermes-agent`` requirement the running Hermes misses, which sits out too.
    A build passes its interpreter *python*, whose markers the generation (and so the loader)
    sees; PM itself may run under a bootstrap Python."""
    extras = list(extras)
    target = None
    if python is not None:
        selected = enabled_plugin_dirs(skip_invalid_secondary=True)
        if any(read_python_declaration(path).installs_packages for path in selected):
            target = _target_environment(python)
    members = enabled_member_dirs() if target is None else enabled_member_dirs(target_env=target)
    kept = [path for path in members
            if not core_requirement_error(read_python_declaration(path), extras, target)]
    if len(kept) == len(members):
        return kept
    return select_workspace_members(kept, python=python, target_env=target)


def _member_key(identity: Path) -> str:
    """``<plugin dir name>-<sha256(path)[:16]>``: the hash keeps two same-named plugins from
    different homes apart; the name is what a user sees in uv's conflict text
    (``hermes-plugin-<key> depends on …``) — a bare hash told them nothing to disable.
    Only members bound to their tree use it; metadata-only ones use ``_shared_member_key``."""
    digest = hashlib.sha256(str(identity.resolve()).encode()).hexdigest()[:16]
    return f"{_member_name(identity)}-{digest}"


def _member_name(identity: Path) -> str:
    import re

    return re.sub(r"[^a-z0-9._-]+", "-", identity.name.lower()).strip("-.") or "plugin"


def _prune_member_sources(settings: dict, installed: set[str]) -> bool:
    """Drop ``tool.uv.sources`` alternatives for an extra or group this generation removed.

    uv refuses a source qualified by an extra or group the project no longer declares
    ("Source entry ... only applies to extra `dev`, but the `dev` extra does not exist"), so a
    pruned development extra must take its sources with it. An extra declared but left empty
    installs nothing, so its sources go too. A package keeps its key while any alternative
    remains; unqualified (runtime) alternatives always stay.
    """
    from pm.install import _extra_key

    sources = settings.get("sources")
    if not isinstance(sources, dict):
        return False

    def applies(spec) -> bool:
        if not isinstance(spec, dict):
            return True
        if "group" in spec:
            return False
        return "extra" not in spec or _extra_key(str(spec["extra"])) in installed

    pruned = {}
    for package, entry in sources.items():
        if isinstance(entry, list):
            alternatives = [spec for spec in entry if applies(spec)]
            if alternatives:
                pruned[package] = alternatives
        elif applies(entry):
            pruned[package] = entry
    if pruned == sources:
        return False
    if pruned:
        settings["sources"] = pruned
    else:
        settings.pop("sources")
    return True


def _rename_virtual_member(document: dict, name: str) -> None:
    """Give a virtual member its unique workspace *name*, its self-references included.

    ``dependencies = ["myplugin[runtime]"]`` in a project named ``myplugin`` installs the
    member's own ``runtime`` extra. Left on the declared name after the rename, uv reads it as
    a different package: a lock failure when no index has that name, or someone else's
    package installed in place of the extra when one does. Extras, specifiers and markers
    stay as written; only the leading name changes.
    """
    import re

    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    project = document.setdefault("project", {})
    own = canonicalize_name(str(project.get("name", "")))
    project["name"] = name
    if not own:
        return

    def renamed(spec):
        try:
            if not isinstance(spec, str) or canonicalize_name(Requirement(spec).name) != own:
                return spec
        except InvalidRequirement:
            return spec  # uv reports it; renaming cannot make it valid.
        return re.sub(r"^\s*[A-Za-z0-9][A-Za-z0-9._-]*", name, spec, count=1)

    if "dependencies" in project:
        project["dependencies"] = [renamed(spec) for spec in project["dependencies"]]
    for extra, specs in project.get("optional-dependencies", {}).items():
        project["optional-dependencies"][extra] = [renamed(spec) for spec in specs]
    for conflict in document.get("tool", {}).get("uv", {}).get("conflicts", []):
        for item in conflict:
            if isinstance(item, dict) and canonicalize_name(str(item.get("package", ""))) == own:
                item["package"] = name


def _runtime_member_metadata(document: dict, extras: Iterable[str],
                             target: Mapping[str, str] | None = None) -> bool:
    """Keep what this generation installs, not a plugin checkout's development environment.

    uv locks every declared group and extra of every member even when sync excludes it, so a
    test pin (``dev = ["httpx<0.28"]``) would fail the lock against core's runtime pins. Sync
    never installs a member's groups (core's ``default-groups = []`` covers the workspace) and
    installs only the extras named by ``--extra``. The original plugin source stays untouched.
    """
    from pm.install import _extra_key

    changed = "dependency-groups" in document
    document.pop("dependency-groups", None)
    project = document.get("project", {})
    optional = project.get("optional-dependencies")
    keep: set[str] = set()
    if optional:
        keep, named = selected_member_extras(document, extras, target)
        # A named-only extra stays declared but empty: its pins cannot reach the lock.
        kept = {key: specs if _extra_key(key) in keep else [] for key, specs in optional.items()
                if _extra_key(key) in keep | named}
        if kept != optional:
            changed = True
            if kept:
                project["optional-dependencies"] = kept
            else:
                project.pop("optional-dependencies")
    kept_extras = {_extra_key(key) for key in project.get("optional-dependencies", {})}
    settings = document.get("tool", {}).get("uv", {})
    changed = _prune_member_sources(settings, keep) or changed
    for key in ("default-groups", "dependency-groups", "dev-dependencies"):
        if key in settings:
            settings.pop(key)
            changed = True
    if "conflicts" in settings:
        conflicts = [[spec for spec in conflict
                      if "group" not in spec and ("extra" not in spec or _extra_key(spec["extra"]) in kept_extras)]
                     for conflict in settings["conflicts"]]
        conflicts = [conflict for conflict in conflicts if len(conflict) > 1]
        if conflicts != settings["conflicts"]:
            if conflicts:
                settings["conflicts"] = conflicts
            else:
                settings.pop("conflicts")
            changed = True
    return changed


def _recorded_extras() -> list[str]:
    """The extras of the generation this install selected: what a gate asked outside a build
    (admission, the loader) evaluates a plugin's extras under."""
    from pm.environments import runtime_facts_path
    from pm.lock import Facts

    extras = (Facts(runtime_facts_path(paths.repo_root())).get("venv") or {}).get("extras")
    return [extra for extra in extras if isinstance(extra, str)] if isinstance(extras, list) else []


def core_requirement_error(declaration, extras: Iterable[str] | None = None,
                           target: Mapping[str, str] | None = None) -> Optional[str]:
    """Why the plugin's applicable requirement on ``hermes-agent`` rejects the running Hermes.

    PM satisfies ``hermes-agent`` from the checkout itself: a runtime requirement naming it is
    dropped, and a selected extra naming it binds to the workspace root, where uv ignores the
    specifier. So the specifier is judged here, PEP 440 like any requirement, under *extras*
    (the core extras the build selects; ``None`` reads the recorded selection) and the markers
    of *target* (the installing interpreter; ``None`` is this process, which the loader runs
    in). The identity is the one ``requires_hermes`` reads (the committed pyproject version is
    a placeholder); with none (``unknown``) nothing is judged. It is read only for a plugin
    that names core: the read walks git, and every plugin passes here at startup.
    """
    import tomllib

    from packaging.markers import default_environment
    from packaging.version import InvalidVersion, Version

    from hermes_cli.plugins_manifest import running_hermes_version
    from pm.install import _extra_key

    if declaration.external:
        return None
    environment = default_environment() if target is None else target
    specs, installed = list(declaration.requirements), set()
    if declaration.pyproject is not None:
        document = tomllib.loads(declaration.pyproject.read_text(encoding="utf-8-sig"))
        installed = selected_member_extras(document, _recorded_extras() if extras is None else extras, environment)[0]
        specs += [spec for name, values in document["project"].get("optional-dependencies", {}).items()
                  if _extra_key(name) in installed for spec in values]
    pins = [requirement for requirement in self_references(specs, "hermes-agent")
            if requirement.specifier and reference_active(requirement, ("", *sorted(installed)), environment)]
    if not pins:
        return None
    current = running_hermes_version()
    try:
        Version(current)
    except InvalidVersion:
        return None
    rejected = [str(requirement) for requirement in pins
                if not requirement.specifier.contains(current, prereleases=True)]
    return f"requires {rejected[0]}, running {current}" if rejected else None


def hermes_fit_error(declaration, extras: Iterable[str] | None = None) -> Optional[str]:
    """Why this Hermes is not one the plugin accepts: its ``requires_hermes`` or an applicable
    ``hermes-agent`` requirement rejects the running version. Either verdict is only as good as
    our version identity, so a selected misfit sits out of the build (config untouched) and
    rejoins once it flips; admission refuses it."""
    from hermes_cli.plugins_manifest import requires_hermes_error

    return requires_hermes_error(declaration.manifest) or core_requirement_error(declaration, extras)


def _project_member_metadata(document: dict, declaration, name: str | None, extras: Iterable[str],
                             target: Mapping[str, str] | None) -> bool:
    """Project a member's pyproject *document* onto what this generation installs; *name* renames a
    virtual member. Whether anything changed."""
    changed = False
    if declaration.install_requirements != declaration.requirements:
        document["project"]["dependencies"] = list(declaration.install_requirements)
        changed = True
    if name is not None:
        # Before the extras pass, so its self-reference closure reads the names uv will see.
        _rename_virtual_member(document, name)
    return _runtime_member_metadata(document, extras, target) or changed


def _default_member_version(document: dict) -> bool:
    """uv rejects any [project] table whose version is neither set nor dynamic, at parse time and
    for buildable members too, so a version-less member would abort every `uv lock` of the
    workspace: give it the same inert version plugin-deps use. PEP 621 forbids a static version
    while "version" is listed under project.dynamic, so an explicitly dynamic one is left alone."""
    project = document.get("project")
    if project is not None and "version" not in project and "version" not in project.get("dynamic", ()):
        project["version"] = "0.0.0"
        return True
    return False


def _external_path_sources(document: dict, plugin_dir: Path, identity: Path):
    """``(spec, path)`` for each relative ``tool.uv.sources`` path outside the plugin tree.

    A tree inside the plugin is copied with its member; one outside stays where the installed
    identity points, so the member names it by that absolute *path*.
    """
    for sources in document.get("tool", {}).get("uv", {}).get("sources", {}).values():
        for spec in sources if isinstance(sources, list) else [sources]:
            if not isinstance(spec, dict) or "path" not in spec:
                continue
            relative = Path(spec["path"])
            if relative.is_absolute() or (plugin_dir / relative).resolve().is_relative_to(plugin_dir.resolve()):
                continue
            yield spec, (identity / relative).resolve().as_posix()


# The record a catalog install writes into each home's own copy at its root
# (``hermes_cli.plugins_cmd_catalog.CATALOG_SIDECAR``): it carries that home's install details.
# Every other entry the member copy keeps is a build input, whatever its name: a backend can
# package a root dotfile (hatch ``force-include``).
_INSTALL_RECORDS = frozenset({".hermes-catalog.json"})


def _hash_tree_entry(h, path: Path, relative: str) -> None:
    """Feed one entry of a member tree as its build sees it: kind, permission bits, link target or bytes.

    A symlink and a file whose text is that link's target build different files, and so does a
    file whose executable bit differs (wheels record the mode). File data is streamed: a plugin
    can carry model weights or other assets far larger than the memory a sync has.
    """
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        h.update(b"l\0" + relative.encode() + b"\0" + os.readlink(path).encode() + b"\0")
    elif stat.S_ISDIR(info.st_mode):
        h.update(b"d\0" + relative.encode() + b"\0")
    elif stat.S_ISREG(info.st_mode):
        h.update(f"f{stat.S_IMODE(info.st_mode):o}\0{relative}\0".encode())
        with open(path, "rb") as data:
            h.update(hashlib.file_digest(data, "sha256").digest())
    else:
        h.update(f"o{info.st_mode:o}\0{relative}\0".encode())


def _buildable_document(entry: Path):
    """``(declaration, pyproject document)`` for a member that keeps its declared name, else None.

    Metadata-only and virtual members carry a unique ``hermes-plugin-<key>`` name and cannot collide.
    """
    import tomllib

    declaration = read_python_declaration(entry)
    if declaration.pyproject is None or _shared_member_inputs(declaration) is not None:
        return None
    document = tomllib.loads(declaration.pyproject.read_text(encoding="utf-8-sig"))
    if "build-system" not in document and document.get("tool", {}).get("uv", {}).get("package") is not True:
        return None
    return declaration, document


def _build_inputs_digest(identity: Path, entry: Path, declaration, document: dict, extras: Iterable[str],
                         target: Mapping[str, str] | None) -> str:
    """Digest of what a buildable member's build reads: its copied tree and its external path sources.

    External path sources are read after the generation's projection (``_project_member_metadata``):
    a dev group's sibling checkout resolves under each home but is pruned before the build, so it
    must not tell two copies apart.
    """
    h = hashlib.sha256()
    walk_root = long_root(entry)
    for directory, dirs, files in os.walk(walk_root):
        skipped = set(_member_ignored(directory, dirs + files))
        if Path(directory) == Path(walk_root):
            skipped |= _INSTALL_RECORDS
        dirs[:] = sorted(set(dirs) - skipped)
        for name in sorted(set(dirs + files) - skipped):
            path = Path(directory) / name
            _hash_tree_entry(h, path, path.relative_to(walk_root).as_posix())
    _project_member_metadata(document, declaration, None, extras, target)
    for _spec, path in _external_path_sources(document, entry, identity):
        h.update(path.encode() + b"\0")
    return h.hexdigest()


def _fold_identical_copies(candidates: Mapping[Path, Path], extras: Iterable[str],
                           target: Mapping[str, str] | None) -> dict[Path, Path]:
    """One member for a buildable plugin that several homes hold identical copies of.

    A buildable member keeps its declared ``[project].name`` (uv checks it against the metadata
    its backend builds), so the same plugin enabled from two homes, a cloned profile's copy of
    the default home's, put one name into the workspace twice: every ``uv lock`` failed with
    "Two workspace members are both named" and no home's plugin dependencies could be prepared.
    Copies with the same build inputs build the same package, so the first in selection order
    stands for all of them; each home still loads the plugin from its own tree. Copies that
    differ stay separate members. Only names declared more than once are compared, so a plugin
    no other home holds is never read here.
    """
    from collections import Counter

    from packaging.utils import canonicalize_name

    buildable = {identity: found for identity, entry in candidates.items()
                 if (found := _buildable_document(entry)) is not None}
    names = {identity: canonicalize_name(str(document.get("project", {}).get("name", "")))
             for identity, (_declaration, document) in buildable.items()}
    repeated = {name for name, count in Counter(names.values()).items() if count > 1}
    kept: dict[Path, Path] = {}
    seen: set[tuple[str, str]] = set()
    for identity, entry in candidates.items():
        if names.get(identity) in repeated:
            fingerprint = (names[identity], _build_inputs_digest(identity, entry, *buildable[identity],
                                                                 extras, target))
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
        kept[identity] = entry
    return kept


def _workspace_member(plugin_dir: Path, root: Path, *, identity: Path, extras: Iterable[str] = (),
                      target: Mapping[str, str] | None = None) -> Path:
    """Keep workspace members with their generation, not a temporary install clone.

    A metadata-only member is keyed by its content (``_shared_member_inputs``), so every home
    carrying the same plugin returns the same member; one bound to its tree is a copy of that
    tree keyed by its installed path.
    """
    import json
    import tomllib

    declaration = read_python_declaration(plugin_dir)
    pyproject = declaration.pyproject
    shared = _shared_member_inputs(declaration)
    if pyproject is not None and shared is not None:
        # Only the declared metadata, never the plugin's files: uv does not build a virtual member.
        document = {key: value for key, value in shared.items() if key != "requirements"}
        key = _shared_member_key(identity, shared)
        member = root / "plugin-sources" / key
        _project_member_metadata(document, declaration, f"hermes-plugin-{key}", extras, target)
        _default_member_version(document)
        import tomli_w

        member.mkdir(parents=True, exist_ok=True)  # another home's copy wrote these same bytes
        (member / "pyproject.toml").write_text(tomli_w.dumps(document), encoding="utf-8")
        return member
    if pyproject is not None:
        key = _member_key(identity)
        member = root / "plugin-sources" / key
        shutil.copytree(long_root(plugin_dir), long_root(member), symlinks=True,
                        ignore=_member_ignored)
        document = tomllib.loads(pyproject.read_text(encoding="utf-8-sig"))
        # uv identifies a workspace member by [project].name, so the same virtual
        # plugin enabled in two profiles would declare one name twice and fail
        # `uv lock`. A member with no build backend is metadata-only: it can carry
        # the unique key in its name, as manifest-only members already do. A
        # buildable member keeps its declared name — uv verifies it against the
        # package metadata its backend produces.
        # tool.uv.package = true opts into uv package mode: real build metadata, so buildable.
        virtual = "build-system" not in document and document.get("tool", {}).get("uv", {}).get("package") is not True
        changed = _project_member_metadata(document, declaration, f"hermes-plugin-{key}" if virtual else None,
                                           extras, target)
        for spec, path in _external_path_sources(document, plugin_dir, identity):
            spec["path"] = path
            changed = True
        changed = _default_member_version(document) or changed
        if virtual or changed:
            import tomli_w

            (member / "pyproject.toml").write_text(tomli_w.dumps(document), encoding="utf-8")
        return member
    specs = declaration.install_requirements
    key = _shared_member_key(identity, _requirements_inputs(declaration))
    member = root / "plugin-deps" / key
    member.mkdir(parents=True, exist_ok=True)  # another home's copy writes these same bytes
    (member / "pyproject.toml").write_text(
        f'[project]\nname = "hermes-plugin-{key}"\nversion = "0.0.0"\n'
        'requires-python = ">=3.11"\n'
        f'dependencies = {json.dumps(specs)}\n[tool.uv]\npackage = false\n',
        encoding="utf-8",
    )
    return member


def install_node_sidecar(
    plugin_dir: Path,
    *,
    explicit: bool = False,
) -> Optional[str]:
    """Install plugin-local dependencies using PM's paired npm/Node context.

    Explicit user consent permits acquisition even when on-demand installs
    are disabled. Returns None on success, otherwise a diagnostic.
    """
    package_json = plugin_dir / "package.json"
    if not package_json.is_file():
        return None  # nothing to install

    import pm
    from pm.install import lazy_installs_allowed

    # Tool availability does not authorize mutation of the sidecar itself.
    if not explicit and not lazy_installs_allowed():
        return "lazy installs are disabled — run `hermes plugins install` and approve Node dependencies"

    # a lockfile means reproducible `npm ci`; plain `npm install` otherwise
    install_cmd = ["ci"] if (plugin_dir / "package-lock.json").is_file() else ["install"]
    try:
        runner = pm.ensure("npm", explicit=explicit)
        npm, env = pm.npm_command(runner.env, explicit=explicit)
        proc = runner.run(
            [npm, *install_cmd, "--no-audit", "--no-fund"],
            cwd=str(plugin_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
            env=env,
        )
    except Exception as exc:
        return f"npm {install_cmd[0]} failed to run: {exc}"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-300:]
        return f"npm {install_cmd[0]} exited {proc.returncode}: {tail}"
    return None


def _conjuncts(marker: str) -> frozenset[str]:
    """Top-level ``and`` terms of a PEP 508 marker; a marker with a top-level ``or`` stays one term."""
    def ungroup(term: str) -> str:
        """Ignore parentheses surrounding a whole marker conjunction."""
        term = term.strip()
        while term.startswith("(") and term.endswith(")"):
            depth, quote = 0, ""
            for offset, char in enumerate(term):
                if quote:
                    quote = "" if char == quote else quote
                elif char in ("'", '"'):
                    quote = char
                elif char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                    if depth == 0 and offset != len(term) - 1:
                        return term
            if depth:
                return term
            term = term[1:-1].strip()
        return term

    terms, depth, quote, start = [], 0, "", 0
    for index, char in enumerate(marker):
        if quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char in "()":
            depth += 1 if char == "(" else -1
        elif depth == 0 and marker.startswith(" or ", index):
            return frozenset({ungroup(marker)})
        elif depth == 0 and marker.startswith(" and ", index):
            terms.append(marker[start:index])
            start = index + len(" and ")
    terms.append(marker[start:])
    return frozenset(ungroup(term) for term in terms)


def _matching_fork_entries(
    forks: Mapping[tuple[str, tuple[str, ...]], list],
    name: str,
    markers: Sequence[str],
    *,
    allow_coarser: bool = False,
) -> list[tuple[tuple[str, ...], list]]:
    """Fork entries for *name* in *forks* matching *markers* (exact key first, then narrowed)."""
    if not markers:
        return []
    key = (name, tuple(markers))
    if key in forks:
        return [(key[1], forks[key])]
    wanted = [_conjuncts(marker) for marker in markers]
    narrowed = [
        (fork_markers, pins)
        for (fork_name, fork_markers), pins in forks.items()
        if fork_name == name
        and any(core <= _conjuncts(fm) for core in wanted for fm in fork_markers)
    ]
    if narrowed or not allow_coarser:
        return narrowed
    return [
        (fork_markers, pins)
        for (fork_name, fork_markers), pins in forks.items()
        if fork_name == name and fork_markers
        and any(_conjuncts(fm) <= core for core in wanted for fm in fork_markers)
    ]


def _seed_fork_pins(forks: Mapping[tuple[str, tuple[str, ...]], list], name: str, markers: Sequence[str]) -> list:
    """The seed's pins for the fork core's *markers* name, or ``[]`` when no seed fork matches.

    A generation solves only its host (``_solve_only_for``), so each seed fork is core's fork
    with the host terms ANDed on: a seed fork matches when it holds every term of a core marker.
    """
    return [pin for _, pins in _matching_fork_entries(forks, name, markers) for pin in pins]


def _target_fork_pins(
    forks: Mapping[tuple[str, tuple[str, ...]], list],
    name: str,
    target: Mapping[str, str],
) -> list:
    """Pins for *name* in *forks* whose markers apply to *target* (including unforked pins)."""
    from packaging.markers import Marker

    return [
        pin
        for (fork_name, fork_markers), pins in forks.items()
        if fork_name == name
        and (not fork_markers or any(Marker(marker).evaluate(target) for marker in fork_markers))
        for pin in pins
    ]


def _recorded_fork_pins(
    recorded_forks: Mapping[tuple[str, tuple[str, ...]], list],
    name: str,
    seed_markers: Sequence[str],
) -> list:
    """Recorded core pins matching *seed_markers* (exact, host-narrowed, or split)."""
    if not seed_markers:
        return []
    exact = recorded_forks.get((name, tuple(seed_markers)))
    if exact is not None:
        return exact
    seed_terms = [_conjuncts(marker) for marker in seed_markers]
    return [
        pin
        for (rec_name, rec_markers), pins in recorded_forks.items()
        if rec_name == name and rec_markers
        and any(
            (rec_terms := _conjuncts(rec)) <= s_terms or s_terms <= rec_terms
            for rec in rec_markers
            for s_terms in seed_terms
        )
        for pin in pins
    ]


def _aligned_fork_pins(
    name: str,
    seeded_forks: Mapping[tuple[str, tuple[str, ...]], list],
    recorded_pins: Mapping[str, list],
    recorded_forks: Mapping[tuple[str, tuple[str, ...]], list],
    *,
    markers: Sequence[str] = (),
) -> list[tuple[list, list]]:
    """Pair each forked seed entry for *name* (scoped to *markers* when given) with its recorded pins."""
    seed_entries = (
        _matching_fork_entries(seeded_forks, name, markers, allow_coarser=True)
        if markers
        else [(m, pins) for (n, m), pins in seeded_forks.items() if n == name]
    )
    if not any(m for m, _ in seed_entries):
        return []
    recorded_is_forked = any(m for (n, m) in recorded_forks if n == name)
    aligned: list[tuple[list, list]] = []
    for s_markers, s_pins in seed_entries:
        matched = _recorded_fork_pins(recorded_forks, name, s_markers)
        if not matched and not recorded_is_forked:
            matched = recorded_pins[name]
        if not matched:
            return []
        aligned.append((s_pins, matched))
    return aligned


def _pins_diverged_from_recorded(prior: Sequence, before: Sequence) -> bool:
    """Whether none of the seed's *prior* pins is one of the recorded core lock's *before* pins."""
    return all(p not in before for p in prior)


def _target_selects_upgrade_scope(
    seeded_forks: Mapping[tuple[str, tuple[str, ...]], list],
    name: str,
    markers: Sequence[str],
    target: Mapping[str, str],
) -> bool:
    """Whether *target* selects every seed fork of *name* an upgrade scoped to *markers* reaches.

    An unforked upgrade (no *markers*) reaches every seed fork, so a sibling fork the installing
    interpreter never selects still decides between ``==`` and ``<=``.
    """
    from packaging.markers import Marker

    entries = _matching_fork_entries(seeded_forks, name, markers, allow_coarser=True)
    scope = [m for m, _ in entries] or [m for (n, m) in seeded_forks if n == name]
    return all(not m or any(Marker(marker).evaluate(target) for marker in m) for m in scope)


def _seed_diverged_from_recorded(
    name: str,
    markers: Sequence[str],
    prior: Sequence,
    seeded_forks: Mapping[tuple[str, tuple[str, ...]], list],
    built_from: tuple[Mapping[str, list], Mapping[tuple[str, tuple[str, ...]], list]] | None,
    target: Mapping[str, str] | None,
) -> bool:
    """Whether *seed_lock* pinned *name* off ``core-uv.lock`` (or owned *name* without core)."""
    if built_from is None:
        return False
    recorded_pins, recorded_forks = built_from
    if name not in recorded_pins:
        return True

    if markers:
        key = (name, tuple(markers))
        if (exact_before := recorded_forks.get(key)) and (exact_prior := seeded_forks.get(key)):
            return _pins_diverged_from_recorded(exact_prior, exact_before)

    if target is not None and _target_selects_upgrade_scope(seeded_forks, name, markers, target):
        target_prior = _target_fork_pins(seeded_forks, name, target)
        target_before = _target_fork_pins(recorded_forks, name, target)
        if target_prior and target_before:
            return _pins_diverged_from_recorded(target_prior, target_before)

    if aligned := _aligned_fork_pins(name, seeded_forks, recorded_pins, recorded_forks, markers=markers):
        return all(_pins_diverged_from_recorded(s_pins, b_pins) for s_pins, b_pins in aligned)

    if markers:
        matched_before = _seed_fork_pins(recorded_forks, name, markers)
        matched_prior = _seed_fork_pins(seeded_forks, name, markers)
        if matched_before and matched_prior:
            return _pins_diverged_from_recorded(matched_prior, matched_before)
        if matched_before and not any(m for (n, m) in seeded_forks if n == name):
            return _pins_diverged_from_recorded(prior, matched_before)
        if matched_prior and not any(m for (n, m) in recorded_forks if n == name):
            return _pins_diverged_from_recorded(matched_prior, recorded_pins[name])
        if aligned := _aligned_fork_pins(name, seeded_forks, recorded_pins, recorded_forks):
            return all(_pins_diverged_from_recorded(s_pins, b_pins) for s_pins, b_pins in aligned)

    return _pins_diverged_from_recorded(prior, recorded_pins[name])


CORE_LOCK_RECORD = "core-uv.lock"


def _registry_pins(lock: Path) -> tuple[dict, dict]:
    """``(name -> pins, (name, resolution-markers) -> pins)`` for a lock's index packages."""
    import tomllib

    from packaging.utils import canonicalize_name
    from packaging.version import InvalidVersion, Version

    pins: dict[str, list[Version]] = {}
    forks: dict[tuple[str, tuple[str, ...]], list[Version]] = {}
    for package in tomllib.loads(lock.read_text(encoding="utf-8-sig")).get("package", []):
        if "registry" not in package.get("source", {}):
            continue
        try:
            name, pinned = canonicalize_name(package["name"]), Version(package["version"])
        except (KeyError, InvalidVersion):
            continue
        pins.setdefault(name, []).append(pinned)
        forks.setdefault((name, tuple(package.get("resolution-markers", []))), []).append(pinned)
    return pins, forks


def core_lock_upgrades(core_lock: Path, seed_lock: Path, *, python: Path | None = None) -> list[str]:
    """``uv lock -P`` requirements moving a seeded generation onto core's newer pins.

    uv keeps every seeded pin that still resolves, so a core uv.lock bump (a security fix in a
    transitive) never reached an install with plugin members (#91424). Only an index package
    core's lock holds at a version newer than every pin the seed has for it moves: a package
    only a plugin brings is not core's to pin, and one a plugin moved above core's pin stays
    where the plugin needs it. Path, git and URL sources follow core's manifest already.
    When the seed's generation recorded the core lock it was built from, only a pin core moved
    since then counts, so a plugin holding a package below core's pin keeps it. A moved pin is
    exact (``==``) where the seed matched that record, and a ceiling (``<=``) where the seed
    already diverged from it or the record did not pin the package, so a plugin's bound stays
    valid within core's manifest ranges while an uncapped pin converges onto core's version
    (#173951); PEP 440 local versions stay exact. A fork the installing
    *python* never selects is skipped: ``-P`` unpins the name in every fork.
    """
    import tomllib

    from packaging.markers import Marker
    from packaging.utils import canonicalize_name
    from packaging.version import InvalidVersion, Version

    seeded, forks = _registry_pins(seed_lock)
    record = seed_lock.with_name(CORE_LOCK_RECORD)
    built_from = _registry_pins(record) if record.is_file() else None
    target = _target_environment(python) if python is not None else None
    upgrades = []
    for package in tomllib.loads(core_lock.read_text(encoding="utf-8-sig")).get("package", []):
        name = canonicalize_name(package.get("name", ""))
        if "registry" not in package.get("source", {}) or name not in seeded:
            continue
        try:
            version = Version(package["version"])
        except (KeyError, InvalidVersion):
            continue
        markers = package.get("resolution-markers", [])
        if target is not None and markers and not any(Marker(marker).evaluate(target) for marker in markers):
            continue
        if built_from is not None and name in built_from[0]:
            before = _seed_fork_pins(built_from[1], name, markers) or built_from[0][name]
            if not all(version > pinned for pinned in before):
                continue
        # A platform fork compares against the seed's same fork, so a bump to one fork still moves.
        prior = _seed_fork_pins(forks, name, markers) or seeded[name]
        if all(version > pinned for pinned in prior):
            # A name core forks by platform carries each fork's markers, or the exact pins clash.
            joined = " or ".join(f"({marker})" for marker in markers)
            diverged = _seed_diverged_from_recorded(name, markers, prior, forks, built_from, target)
            op = "<=" if diverged and version.local is None else "=="
            upgrades.append(f"{name}{op}{version}" + (f"; {joined}" if joined else ""))
    return upgrades


def lock_and_sync(
    plugin_dirs: list[Path] | Mapping[Path, Path],
    extras: list[str],
    *,
    root: Path,
    source: Path,
    seed_lock: Path | None,
    environment: PythonEnvironment,
    frozen: bool = False,
    replay: Path | None = None,
    upgrade: Sequence[str] = (),
) -> None:
    """Prepare a fresh generation using explicit inputs and a prepared engine.

    The caller selects the seed; uv retains its compatible versions except the
    *upgrade* requirements (``uv lock -P``), which bind as given (exact pins, or
    ceilings for pins that already diverged from core-uv.lock) unless the seed has no
    core-uv.lock and they conflict: then they become ceilings. Repair copies the
    recorded build inputs and never reads current manifests.
    Resolver conflicts remain distinct from download/build failures.
    """
    if root.exists() or root.is_symlink():
        raise InstallError("venv", f"workspace must be fresh: {root}")
    if replay is None:
        _generate_pyproject(plugin_dirs, root, source=source, python=environment.python, extras=extras)
        if seed_lock is not None:
            (root / "uv.lock").write_bytes(seed_lock.read_bytes())
    else:
        if not (replay / "pyproject.toml").is_file() or not (replay / "uv.lock").is_file():
            raise InstallError("venv", f"recorded workspace is missing: {replay}")
        # Sibling generations keep external relative paths at the same depth;
        # snapshotted members and their exact lock travel with the workspace.
        # Use the snapshot's exclusions: build/ may hold an in-tree backend.
        shutil.copytree(long_root(replay), long_root(root), symlinks=True, ignore=_member_ignored)
        # A generation recorded before the cutoff left the user's machine still carries it.
        manifest = root / "pyproject.toml"
        manifest.write_text(_without_release_age(manifest.read_text(encoding="utf-8-sig")), encoding="utf-8")
        frozen = True

    try:
        environment.sync(root, extras=extras, frozen=frozen, upgrade=() if frozen else upgrade)
    except ResolutionConflict:
        if frozen or not upgrade or seed_lock is None or seed_lock.with_name(CORE_LOCK_RECORD).is_file():
            raise
        # A seed without core-uv.lock cannot tell a core bump from a plugin cap holding a pin below
        # core's (#157146): core's pin becomes a ceiling, so it moves as far as the plugins allow.
        (root / "uv.lock").write_bytes(seed_lock.read_bytes())
        ceilings = [
            requirement.replace("==", "<=", 1) if "+" not in requirement.split(";", 1)[0] else requirement
            for requirement in upgrade
        ]
        environment.sync(root, extras=extras, frozen=False, upgrade=ceilings)
