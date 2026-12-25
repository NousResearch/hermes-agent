"""Adopt a newly selected dependency generation inside a running process.

A plugin that installs a requirement at runtime wants it importable without a restart. That
is safe only when nothing this process already loaded would change underneath it; otherwise
the new generation waits for the next process, which boots straight into it.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import re
import site
import sys
import threading
from pathlib import Path

from pm.environments import (
    install_state_dir, payload_venv, selected_venv, site_packages, venv_bin_dir, venv_python_version)


def running_environment(project_root: Path) -> Path | None:
    """This install's generation, selected or not, whose site-packages this process imports from.

    A generation that is no longer selected still counts: an update landed under this process,
    and a request from it is recorded and built but only the next process can load the result.
    """
    entries = {Path(entry).resolve() for entry in sys.path if entry}
    try:
        selected = selected_venv(project_root)
    except (OSError, RuntimeError, ValueError):
        return None
    shipped = _shipped_environment(project_root)
    for environment in (selected, *([shipped] if shipped else []),
                        *sorted((install_state_dir(project_root) / "environments").glob("*/venv"))):
        if site_packages(environment).resolve() in entries:
            return environment
    return None


def _shipped_environment(project_root: Path) -> Path | None:
    """The environment the install carries in its own tree: a sealed payload's, or the checkout's
    ``venv``/``.venv`` (a container image's). A process boots from it until PM commits a generation,
    and the next boot after one is committed loads that generation, so it is this install's too.
    Never the running interpreter's own venv elsewhere (a developer or test venv is not the install's)."""
    root = Path(project_root).resolve()
    payload = payload_venv(root)
    if payload is not None:
        return payload
    return next((root / name for name in ("venv", ".venv") if (root / name / "pyvenv.cfg").is_file()), None)


def _distributions(environment: Path) -> dict[str, importlib.metadata.Distribution]:
    return {re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower(): dist
            for dist in importlib.metadata.distributions(path=[str(site_packages(environment))])}


_adopted_from: list[Path] = []  # generations this process left behind: modules it loaded still read from them
_adopt_lock = threading.Lock()
_adoption_mismatch: str | None = None  # a changed module loaded mid-adoption: only a restart aligns it


def _loaded_from_changed(previous: Path, selected: Path) -> list[str]:
    """Modules loaded from a distribution whose version changed or disappeared, read from RECORD. Every
    generation this process imported from counts, not only *previous*: after one adoption, a module the
    boot generation loaded still runs from there."""
    new = _distributions(selected)
    loaded = []
    for source in dict.fromkeys([*_adopted_from, previous]):
        changed = set()
        for name, dist in _distributions(source).items():
            if name not in new or new[name].version != dist.version:
                changed.update(Path(str(dist.locate_file(file))).resolve() for file in dist.files or ())
        roots = (str(site_packages(source)), str(site_packages(source).resolve()))
        for name, module in list(sys.modules.items()):
            file = getattr(module, "__file__", None)
            if isinstance(file, str) and file.startswith(roots) and Path(file).resolve() in changed:
                loaded.append(name)
    return loaded


def _replace(value: str, old: Path, new: Path) -> str:
    return os.pathsep.join(str(new) if part and Path(part).resolve() == old.resolve() else part
                           for part in value.split(os.pathsep))


def adopt(previous: Path, selected: Path, running: Path) -> bool:
    """Swap this process from ``previous`` onto ``selected``; False means only a restart can load it."""
    with _adopt_lock:  # two loaders adopting at once must not both swap from the same generation
        return _adopt(previous, selected, running)


def _adopt(previous: Path, selected: Path, running: Path) -> bool:
    global _adoption_mismatch
    from hermes_cli.runtime_state import lease_generation

    if running.resolve() != previous.resolve():
        return False  # An update landed under this process; its code no longer matches the selection.
    if selected.resolve() == previous.resolve():
        return _adoption_mismatch is None
    if venv_python_version(previous) != venv_python_version(selected):
        return False  # built for another interpreter: its compiled modules would not load here
    if _loaded_from_changed(previous, selected):
        return False
    lease_generation(selected)  # The old lease stays: loaded modules keep reading from it.
    old, new = site_packages(previous), site_packages(selected)
    sys.path[:] = [str(new) if entry and Path(entry).resolve() == old.resolve() else entry for entry in sys.path]
    known = {pth.name for pth in old.glob("*.pth")}
    for pth in sorted(new.glob("*.pth")):
        if pth.name not in known:
            site.addpackage(str(new), pth.name, None)
    if os.environ.get("PYTHONPATH"):
        os.environ["PYTHONPATH"] = _replace(os.environ["PYTHONPATH"], old, new)
    os.environ["PATH"] = _replace(os.environ.get("PATH", ""), venv_bin_dir(previous), venv_bin_dir(selected))
    importlib.invalidate_caches()
    _adopted_from.append(previous)
    # The check above and the swap are not atomic against imports on other threads: a changed
    # module can load from the old generation in between (#169681). Re-check now that imports
    # resolve to the new generation. Undoing the swap would risk the mirror mismatch (a module
    # from the new generation under the old path), so keep the new path and record that only a
    # restart aligns the already-loaded module with the adopted generation's metadata.
    raced = _loaded_from_changed(previous, selected)
    if raced:
        _adoption_mismatch = (f"dependency generation {selected.parent.name} was adopted while "
                              f"{', '.join(sorted(raced))} loaded from {previous.parent.name}; "
                              "restart Hermes to align them")
        note_restart_pending(_adoption_mismatch)
        return False
    return True


def _running_and_selected(project_root: Path) -> tuple[Path, Path] | None:
    running = running_environment(project_root)
    if running is None:
        return None
    try:
        return running, selected_venv(project_root)
    except (OSError, RuntimeError, ValueError):
        return None


def restart_needed(project_root: Path) -> str | None:
    """Why this process must restart to load the selected generation, or None when it runs it.

    Also None when the process does not run from one of this install's generations (a developer
    venv, Nix): it never loads a PM selection, so a restart would not change what it imports.
    The reason names the selected generation, so it changes with every new publication.
    """
    if _adoption_mismatch is not None:
        return _adoption_mismatch
    pair = _running_and_selected(project_root)
    if pair is None or pair[0].resolve() == pair[1].resolve():
        return None
    running, selected = pair
    return (f"dependency generation {selected.parent.name} was published after this process "
            f"loaded {running.parent.name}")


_restart_pending: str | None = None


def note_restart_pending(reason: str) -> None:
    """Record that an install this process ran can only load in a new process.

    An auto-started gateway that nothing restarts reads it (``gateway.run_idle_exit``) and retires,
    so the next client starts one that boots the new generation instead of reattaching to this one.
    """
    global _restart_pending
    _restart_pending = reason


def restart_pending() -> str | None:
    return _restart_pending


def adopt_selected(project_root: Path) -> bool:
    """Move this process onto the selected generation. True when it already runs it, adopted it,
    or runs from no generation of this install at all (there is nothing to adopt)."""
    pair = _running_and_selected(project_root)
    return pair is None or adopt(pair[0], pair[1], pair[0])


def adopt_published(project_root: Path) -> bool:
    """Move this process onto a generation published after it booted (a plugin's dependencies installed
    by another process or by this one). True only when this process now imports from a generation it did
    not before; False when nothing was published since, when it runs from no generation of this install,
    or when :func:`adopt` refuses (something already loaded would change: only a restart loads that)."""
    return restart_needed(project_root) is not None and adopt_selected(project_root) \
        and restart_needed(project_root) is None
