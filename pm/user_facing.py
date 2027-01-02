"""The terminal's PATH: the user's own tools first, Hermes's after them.

Hermes's process puts its store's tool dirs first (``pm.install.activate``), so Hermes's own
code resolves the pinned binaries. Terminal commands belong to the user and the agent, so they
run the tools the user installed, and Hermes's tools are the fallback for a machine without
them. Hermes's own operations must not depend on this PATH: they resolve pinned tools
through PM (``pm.env_for``, ``pm.installed_package``).

A sealed Windows payload's store sits under ``WindowsApps``. In the process tree that the
app's execution alias starts, a program whose own executable is outside the package cannot
start one inside it: cmd.exe running npm's ``npx.cmd`` gets "Access is denied" from the
packaged ``node.exe``, and a venv's ``Scripts\\python.exe`` redirector exits 101 when it
starts the packaged Python. A copy of the same files outside the package starts without
error, so there :func:`copies` swaps those dirs for PM's verified copies.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

LOG = logging.getLogger(__name__)

# Packages whose packaged dirs a sealed Windows payload swaps for writable copies.
COPIED = ("npm", "node", "python")


def applies() -> bool:
    """True for a sealed payload on Windows, the only layout with the restriction above."""
    from pm.install import sealed
    from pm.lookup import shared
    from pm.store import current_target

    return shared("target", current_target).startswith("win32") and sealed()


def writable_copy(name: str, *, realize: bool = True, explicit: bool = False,
                  why: str = "a copy outside the package is required"):
    """``(facts, store)`` of PM's verified copy of the installed *name* in the writable store.

    The first call copies the installed entry and checks its digest. It downloads nothing.
    If the install already lives in the writable store, that install is the answer. Returns
    ``None`` when *name* is not installed, or when no copy exists and *realize* is false.
    Raises the lazy-install refusal, naming *why*, when a copy is needed and lazy installs
    are off.
    """
    from pm import paths
    from pm.filesystem import long_root
    from pm.install import (_install, _installed_location, _lockfile, _refresh_found_env, _refuse_lazy,
                            lazy_installs_allowed)
    from pm.lock import Facts
    from pm.registry import get_package
    from pm.store import Store, current_target, digest_matches

    package, lockfile, target = get_package(name), _lockfile(), current_target()
    location = _installed_location(package, lockfile, target)
    if location is None:
        return None
    # Spelled like Store spells its root, so the comparison and the copy's file calls agree.
    writable = long_root(paths.writable_store_root())
    if location[1].root == writable:
        return location
    copied = _installed_location(package, lockfile, target, verify=explicit, roots=(writable,))
    # A prior source/CLI install can leave an unsigned tree for the exact same pin in the
    # shared writable store; compare against the sealed payload's post-signing digest so a
    # bundled Windows build replaces it with its signed copy instead of reusing it.
    source_digest = (location[0].get(name) or {}).get("digest")
    if copied is not None and source_digest and (copied[0].get(name) or {}).get("digest") != source_digest:
        copied = None
    if copied is not None and name == "ripgrep":
        # The writable files can change independently of facts.json. Check
        # against the sealed digest before handing an external shell the path.
        entry = copied[1].entry(copied[0].get(name)["entry"])
        if not digest_matches(entry, source_digest):
            copied = None
    if copied is not None and realize:
        # Another install's copy of this pin: running on it makes this checkout an owner (#149497).
        _refresh_found_env(package, copied, target, None)
    if copied is not None or not realize:
        return copied
    if not explicit and not lazy_installs_allowed():
        raise _refuse_lazy(name, why)
    copy_store, copy_facts = Store(writable), Facts(writable / "facts.json")
    _install(package, lockfile, copy_facts, copy_store, target, copy_from=location)
    return copy_facts, copy_store


def _dirs(facts, store, name: str) -> list[str]:
    """The PATH dirs that *store*'s install of *name* contributes, natively spelled."""
    from pm.filesystem import native

    dirs = facts.env_for(name, store.root).get("PATH") or []
    return [native(d) for d in ([dirs] if isinstance(dirs, str) else dirs) if d]


def _sealed_dirs(name: str) -> list[str]:
    from pm.install import _facts, _store

    facts, store = _facts(), _store()
    return _dirs(facts, store, name) if facts.installed(name, None, store.root) else []


def _copy_dirs(name: str) -> list[str]:
    """The PATH dirs of *name*'s writable copy, made on first use, or ``[]`` when PM may not make one."""
    from pm.package import InstallError

    try:
        location = writable_copy(name)
    except (InstallError, OSError) as exc:
        if name == "ripgrep":
            LOG.warning("Cannot prepare ripgrep outside WindowsApps: %s. Install ripgrep on PATH or "
                        "enable lazy installs and check the writable store permissions.", exc)
        else:
            LOG.debug("user-facing %s stays the packaged copy: %s", name, exc)
        return []
    return _dirs(*location, name) if location is not None else []


def in_package() -> bool:
    """True when the sealed store lies inside an installed MSIX package (the Store build): only
    there can a program the terminal starts not run packaged Git."""
    from hermes_platform.resolver.windows_package import package_full_name
    from pm import paths
    from pm.install import sealed

    return sealed() and package_full_name(str(paths.store_root()), os.environ) is not None


def git_path_for_children(path: str) -> str:
    """Keep PATH order, substituting only inherited MSIX Git dirs for their verified copies.

    The kernel can run packaged Git, but an external program it starts cannot. Unlike
    the terminal, a kernel must not add store tools to a client's own toolchain.
    """
    if "windowsapps" not in path.casefold() or not in_package():
        return path
    entries = path.split(os.pathsep)
    packaged = [Path(d) for d in _sealed_dirs("git")]
    if not set(packaged).intersection(map(Path, entries)):
        return path
    copied = _copy_dirs("git")
    if len(copied) != len(packaged):
        return path
    swap = dict(zip(packaged, copied))
    return os.pathsep.join(swap.get(Path(d), d) for d in entries)


def copies(dirs: list[str]) -> list[str]:
    """*dirs* with each packaged npm, node and python dir swapped for its writable copy on a
    sealed Windows payload. Inside MSIX, Git's bash and the ripgrep it launches must both
    run outside the package (#161495, #173618). Omit an unavailable ripgrep
    so command lookup can use a user install or the search tool's fallback."""
    if not applies():
        return list(dirs)
    swap = _copy_map(dirs, COPIED + (("git", "ripgrep") if in_package() else ()))
    return list(dict.fromkeys(c for d in dirs for c in swap.get(os.path.normcase(d), [d])))


def _copy_map(dirs: list[str], names: tuple[str, ...]) -> dict[str, list[str]]:
    """Map only inherited package dirs to available copies, without adding new tools."""
    inherited = set(map(os.path.normcase, dirs))
    swap: dict[str, list[str]] = {}
    for name in names:
        sealed = inherited.intersection(map(os.path.normcase, _sealed_dirs(name)))
        copied = _copy_dirs(name) if sealed else []
        if copied or name == "ripgrep":
            swap.update((d, copied) for d in sealed)
    return swap


def node_env(base_env: dict[str, str] | None = None, *,
             for_subprocess: bool = False, explicit: bool = False) -> dict[str, str]:
    """PM's paired npm/Node environment, optionally runnable through cmd.exe in a Windows package.

    Dependency setup surfaces refused or failed copies. Use :func:`npm_command` to select
    the matching npm executable without searching the current directory or ambient PATH.
    """
    from pm.install import env_for
    from pm.package import InstallError

    env = env_for("npm", base_env=base_env)
    if not for_subprocess or not applies():
        return env
    swap: dict[str, list[str]] = {}
    for name in ("node", "npm"):
        packaged_dirs = _sealed_dirs(name)
        if not packaged_dirs:
            continue  # The caller provisions missing tools before preparing this environment.
        location = writable_copy(name, explicit=explicit,
                                 why="a writable npm/Node toolchain is required for Windows subprocesses")
        if location is None:
            raise InstallError(name, "installed tool is unavailable outside the Windows package")
        copied_dirs = _dirs(*location, name)
        swap.update((os.path.normcase(directory), copied_dirs) for directory in packaged_dirs)
    path_key = next((key for key in env if key.upper() == "PATH"), "PATH")
    env[path_key] = os.pathsep.join(dict.fromkeys(
        copied for directory in env.get(path_key, "").split(os.pathsep)
        for copied in swap.get(os.path.normcase(directory), [directory]) if copied
    ))
    return env


def npm_command(base_env: dict[str, str] | None = None, *,
                explicit: bool = False) -> tuple[str, dict[str, str]]:
    """The selected PM npm executable and its runnable, paired Node environment.

    Resolve from installed facts, including the writable copy on sealed Windows. Never
    search CWD or PATH for Hermes's npm. Provision a missing toolchain under PM's
    existing lazy-install and explicit-consent policy.
    """
    from pm import ensure, is_installed
    from pm.filesystem import native
    from pm.install import _installed_location, _lockfile
    from pm.package import InstallError
    from pm.registry import get_package
    from pm.store import current_target

    if not all(is_installed(name) for name in ("node", "npm")):
        ensure("npm", explicit=explicit)
    env = node_env(base_env, for_subprocess=True, explicit=explicit)
    package, target = get_package("npm"), current_target()
    location = (writable_copy("npm", realize=False) if applies()
                else _installed_location(package, _lockfile(), target))
    if location is None:
        raise InstallError("npm", "npm binary is missing after preparation")
    facts, store = location
    binary = package.binary(store.entry(facts.get("npm")["entry"]), target)
    if binary is None:
        raise InstallError("npm", "npm has no executable for this platform")
    return native(binary), env


def _python_stub_dir(directory: str) -> bool:
    """True for the Windows app-alias dir when its ``python.exe`` is only the Store stub.

    The stub opens the Microsoft Store instead of running Python. A real Store Python puts its
    aliases in the same dir, and it also ships a ``python3.N.exe``, which the stub does not.
    """
    parts = [os.path.normcase(part) for part in Path(directory).parts[-2:]]
    if parts != [os.path.normcase("Microsoft"), os.path.normcase("WindowsApps")]:
        return False
    try:
        return not any(Path(directory).glob("python3.*.exe"))
    except OSError:
        return True


def _python_dirs() -> list[str]:
    from pm.install import env_for

    return [d for d in env_for("python", base_env={"PATH": ""}).get("PATH", "").split(os.pathsep) if d]


def user_cli_path(path: str) -> str:
    """*path* for a CLI the user installed that Hermes's own code runs (``bw``, a plugin's manager CLI).

    Keep Hermes's tools first. On sealed Windows, cmd.exe running npm's ``bw.cmd``
    cannot start the packaged Node, so substitute writable npm/Node copies in place.
    """
    if not applies():
        return path
    dirs = path.split(os.pathsep)
    swap = _copy_map(dirs, ("npm", "node"))
    return os.pathsep.join(c for d in dirs for c in swap.get(os.path.normcase(d), [d]))


def user_facing_path(path: str) -> str:
    """*path* with Hermes's store tool dirs (their writable copies, see :func:`copies`) moved
    behind the user's own entries.

    Hermes's Python stops just before the app-alias dir that holds the Store stub, so a
    machine without Python still runs a real one.
    """
    from pm.install import _store_path_dirs
    from pm.lookup import one_store_lookup

    with one_store_lookup():
        store = _store_path_dirs()
        if not store:
            return path
        ours = copies(store)
        python = {os.path.normcase(d) for d in copies(_python_dirs())}
    keys = {os.path.normcase(d) for d in (*store, *ours)}
    kept = [p for p in path.split(os.pathsep) if p and os.path.normcase(p) not in keys]
    cut = next((i for i, p in enumerate(kept) if _python_stub_dir(p)), len(kept))
    early = [d for d in ours if os.path.normcase(d) in python]
    late = [d for d in ours if os.path.normcase(d) not in python]
    return os.pathsep.join(dict.fromkeys([*kept[:cut], *early, *kept[cut:], *late]))


def _own_entry(directory: str) -> bool:
    """True for a PATH dir that only Hermes puts there: a tool of its store, one of its Python
    environments, or its launcher dir."""
    import sys

    from pm import paths
    from pm.environments import installs_root, payload_command_dir, payload_venv, venv_bin_dir

    root, entry = paths.repo_root(), Path(os.path.realpath(directory))
    shipped = payload_venv(root)
    exact = [payload_command_dir(root) or root / ".hermes" / "bin", *([venv_bin_dir(shipped)] if shipped else [])]
    # An interpreter venv of Hermes's own; one the user has activated is their choice.
    if sys.prefix != sys.base_prefix and os.environ.get("VIRTUAL_ENV") != sys.prefix:
        exact.append(venv_bin_dir(Path(sys.prefix)))
    return (any(entry == Path(os.path.realpath(d)) for d in exact)
            or any(entry.is_relative_to(os.path.realpath(d))
                   for d in (installs_root(), paths.store_root(), paths.writable_store_root())))


def project_command_path(path: str) -> str:
    """The PATH for the user's own project commands: the order of the shell this process was started
    from, then what else *path* has, and every dir of Hermes's own (:func:`_own_entry`) last.

    The terminal's order (:func:`user_facing_path`) moves only the tool dirs. Hermes's environment
    and launcher dir stay in front there, so a process an agent starts already inherits them first.
    """
    from pm.environments import inherited_path

    entries = list(dict.fromkeys(d for d in (*inherited_path().split(os.pathsep), *path.split(os.pathsep)) if d))
    own = [d for d in entries if _own_entry(d)]
    theirs = os.pathsep.join(d for d in entries if d not in own)
    return os.pathsep.join(dict.fromkeys([*user_facing_path(theirs).split(os.pathsep), *own]))


def active_user_venv(path: str) -> str | None:
    """The virtualenv that the first Python on *path* belongs to, unless it is Hermes's: what
    ``VIRTUAL_ENV`` names in the user's shell. Hermes's launcher drops the variable before any code runs."""
    names = ("python.exe",) if os.name == "nt" else ("python", "python3")
    first = next((d for d in path.split(os.pathsep) if d and any((Path(d) / n).is_file() for n in names)), None)
    if first is None or _own_entry(first) or not (Path(first).parent / "pyvenv.cfg").is_file():
        return None
    return str(Path(first).parent)
