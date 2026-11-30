"""Admission against a dependency environment PM cannot rebuild.

A Nix package's Python environment is its store closure: immutable, and built from a lockfile and
a source tree the installed package does not carry. PM therefore never builds a generation there.
A plugin or extra is admitted when the environment the application already runs from satisfies
what it declares, and refused by name otherwise, so the user knows what to add to the package.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path

# The application's import path, handed to the PM worker: the worker runs on PM's own interpreter
# and cannot see what the application (and the wrapper's PYTHONPATH additions) can import.
APPLICATION_PATH_ENV = "HERMES_PM_APPLICATION_PATH"

REMEDY = ("add them to the Nix package (extraPythonPackages for plugin requirements, "
          "extraDependencyGroups for Hermes extras) and rebuild; nothing was changed")


def export_application_path(environment: dict[str, str]) -> None:
    """Record this process's import path for a PM child, unless this process is PM's own.

    PM's interpreter must pass the application's path on, not replace it with its own.
    """
    import sys
    from pm.package import InstallError
    from pm.runtime import is_runtime

    try:
        own = is_runtime()
    except InstallError:
        own = False  # A broken packaged runtime is reported where it is launched, not here.
    if not own:
        environment[APPLICATION_PATH_ENV] = os.pathsep.join(entry for entry in sys.path if entry)


def is_nix_package() -> bool:
    """True when the tree being synced is a Nix package's own.

    The package keeps its stamp outside the code (``HERMES_INSTALL_ROOT``), and only the executing
    tree may resolve through it. A PM worker's ``repo_root`` is the tree its caller named, so a
    Nix-installed Hermes that syncs some other checkout must read that checkout's stamp, not its own.
    """
    from pm.paths import install_root, repo_root

    root = repo_root()
    executing = Path(__file__).resolve().parent.parent
    owner = install_root() if Path(root).resolve() == executing else Path(root)
    try:
        stamp = json.loads((owner / "install-stamp.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return isinstance(stamp, dict) and stamp.get("distribution") == "nix"


def application_path() -> list[str] | None:
    """The application's import path, or None when no caller supplied one."""
    value = os.environ.get(APPLICATION_PATH_ENV)
    if not value:
        return None
    return [entry for entry in value.split(os.pathsep) if entry]


def _installed(path: list[str]) -> dict:
    from importlib.metadata import distributions
    from packaging.utils import canonicalize_name

    found: dict = {}
    for distribution in distributions(path=path):
        name = distribution.metadata.get("Name")
        if name:
            # The first entry on the path is the one an import resolves to.
            found.setdefault(canonicalize_name(name), distribution)
    return found


def _unmet(specs: Iterable[str], installed: dict, *, extra: str = "",
           walked: set[tuple[str, str]] | None = None) -> list[str]:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import InvalidVersion, Version

    walked = set() if walked is None else walked
    missing = []
    for spec in specs:
        requirement = Requirement(spec)
        if requirement.marker is not None and not requirement.marker.evaluate({"extra": extra}):
            continue
        name = canonicalize_name(requirement.name)
        distribution = installed.get(name)
        if distribution is None:
            missing.append(str(requirement))
            continue
        # ``dist[feature]`` asks for more than ``dist``: what the installed distribution itself requires
        # for that feature has to be importable too. *walked* ends cycles between distributions' extras.
        for feature in sorted(requirement.extras):
            edge = (name, canonicalize_name(feature))
            if edge in walked:
                continue
            walked.add(edge)
            missing.extend(_unmet(_feature_requirements(distribution, feature), installed, walked=walked))
        try:
            version = Version(distribution.version)
        except InvalidVersion:
            continue  # Present; a version no specifier can be compared with is not provably wrong.
        if requirement.specifier and not requirement.specifier.contains(version, prereleases=True):
            missing.append(f"{requirement} (found {distribution.version})")
    return missing


def _feature_requirements(distribution, feature: str) -> list[str]:
    """What *distribution* requires only for *feature*, without the markers that selected it."""
    from packaging.requirements import Requirement

    wanted = []
    for spec in distribution.requires or ():
        requirement = Requirement(spec)
        marker = requirement.marker
        if marker is None or marker.evaluate({"extra": ""}) or not marker.evaluate({"extra": feature}):
            continue
        requirement.marker = None
        wanted.append(str(requirement))
    return wanted


def _extra_requirements(extra: str, installed: dict, seen: set[str]) -> list[str] | None:
    """Requirements the installed Hermes declares for *extra*; None when it declares no such extra."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    key = canonicalize_name(extra)
    core = installed.get("hermes-agent")
    if core is None:
        return None
    declared = {canonicalize_name(name) for name in core.metadata.get_all("Provides-Extra") or ()}
    if key not in declared:
        return None
    if key in seen:
        return []
    seen.add(key)
    wanted: list[str] = []
    for spec in core.requires or ():
        requirement = Requirement(spec)
        marker = requirement.marker
        if marker is None or "extra" not in str(marker) or not marker.evaluate({"extra": key}):
            continue
        if canonicalize_name(requirement.name) == "hermes-agent":
            # ``all = ["hermes-agent[web]", ...]``: an extra made of other extras.
            for nested in requirement.extras:
                wanted.extend(_extra_requirements(nested, installed, seen) or ())
            continue
        requirement.marker = None
        wanted.append(str(requirement))
    return wanted


def _gated_off(extra: str, installed: dict) -> bool:
    """The installed Hermes declares requirements for *extra* and none applies on this platform.

    pyproject's ``[tool.hermes.extras-platforms]`` gate is not in the package, so the requirements'
    own markers are the only record that an extra (``matrix`` on macOS) is unsupported here.
    """
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    clause = f'extra == "{canonicalize_name(extra)}"'
    markers = [Requirement(spec).marker for spec in installed["hermes-agent"].requires or ()]
    own = [marker for marker in markers if marker is not None and clause in str(marker)]
    return bool(own) and not any(marker.evaluate({"extra": canonicalize_name(extra)}) for marker in own)


def _member_requirements(declaration, extras: Iterable[str]) -> list[str]:
    """What PM's own build installs for a plugin member under *extras*.

    ``uv sync --extra`` gives every member declaring a requested extra that extra, closed over the
    member's ``plugin[feature]`` self-references (pm.plugin_declarations.selected_member_extras); a
    self-reference names the plugin itself, which a Nix package never carries as a distribution.
    Dependency groups are a checkout's development environment, which PM never installs.
    """
    import tomllib
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from pm.install import _extra_key
    from pm.plugin_declarations import applicable_requirements, selected_member_extras

    if declaration.pyproject is None or declaration.external:
        return list(declaration.install_requirements)
    document = tomllib.loads(declaration.pyproject.read_text(encoding="utf-8-sig"))
    project = document.get("project")
    if not isinstance(project, Mapping):
        return list(declaration.install_requirements)
    optional = {_extra_key(key): specs for key, specs in project.get("optional-dependencies", {}).items()}
    target = {key: str(value) for key, value in default_environment().items()}
    selected, _named = selected_member_extras(document, extras, target)
    own = canonicalize_name(str(project.get("name", "")))
    wanted = list(declaration.install_requirements)
    for key in sorted(selected):
        wanted.extend(applicable_requirements(optional[key]))
    return [spec for spec in wanted if canonicalize_name(Requirement(spec).name) != own]


def _added_by(declaration, extras: list[str]) -> list[str]:
    """What *extras* add to an already selected member: the requirements of its extras they select."""
    base = set(_member_requirements(declaration, ()))
    return [spec for spec in _member_requirements(declaration, extras) if spec not in base]


def missing(extras: Iterable[str] = (), members: Iterable[Path] | Mapping | None = None,
            enabled: Iterable[Path] = ()) -> list[str]:
    """What the package's environment lacks for *extras* and plugin *members*, as readable entries.

    A member is also reported when its ``requires-python`` excludes the running interpreter, which
    is the application's: the package builds PM's runtime and the application on one Python.
    An *enabled* member is already selected, so only what *extras* add to it is judged.
    """
    import platform
    from pm.plugin_declarations import read_python_declaration

    # A staged update maps the installed plugin (the name the user knows) to its staged source.
    extras = list(extras or ())
    sources = list(members.items() if isinstance(members, Mapping) else ((d, d) for d in members or ()))
    declarations = [(Path(identity).name, read_python_declaration(Path(directory))) for identity, directory in sources]
    added = [(Path(directory).name, _added_by(read_python_declaration(Path(directory)), extras)) for directory in enabled]
    path = application_path()
    if path is None:
        # Reached only when PM was started by something other than Hermes; nothing can be proven
        # either way, and admitting unchecked would report an install that did not happen.
        asked = [f"extra '{extra}'" for extra in extras]
        asked += [f"plugin '{name}'" for name, declaration in declarations if _member_requirements(declaration, extras)]
        asked += [f"plugin '{name}'" for name, wanted in added if wanted]
        return [f"{entry} (cannot be checked: the application's import path is unknown)" for entry in asked]
    installed = _installed(path)
    report: list[str] = []
    for extra in extras:
        wanted = _extra_requirements(extra, installed, set())
        if wanted is None:
            report.append(f"extra '{extra}' (not built into this package)")
            continue
        if _gated_off(extra, installed):
            report.append(f"extra '{extra}' (not supported on this platform)")
        report.extend(f"{spec} (extra '{extra}')" for spec in _unmet(wanted, installed))
    for name, declaration in declarations:
        if reason := declaration.python_error(platform.python_version()):
            report.append(f"plugin '{name}' {reason}")
        wanted = _member_requirements(declaration, extras)
        report.extend(f"{spec} (plugin '{name}')" for spec in _unmet(wanted, installed))
    for name, wanted in added:
        report.extend(f"{spec} (plugin '{name}')" for spec in _unmet(wanted, installed))
    return report
