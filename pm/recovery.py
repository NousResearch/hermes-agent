"""Restore dependency generations without importing the damaged environment."""
from __future__ import annotations

import contextlib
import shutil
import subprocess
import sys
from pathlib import Path

from pm.package import InstallError


STARTUP_IMPORTS = (
    ("ruamel.yaml", "ruamel.yaml", "YAML"),
    ("python-dotenv", "dotenv", "load_dotenv"),
    ("click", "click", "Command"),
    ("certifi", "certifi", "contents"),
    ("rich", "rich", "print"),
    ("cryptography", "cryptography.hazmat.bindings._rust", "openssl"),
    ("PyJWT", "jwt", "encode"),
    ("pydantic-core", "pydantic_core._pydantic_core", "SchemaValidator"),
    ("pydantic", "pydantic", "BaseModel"),
)

# What a rebuild takes beyond merging the image's uv cache onto the data volume: the generation
# hardlinks its packages from that cache, so this is its bytecode, the build's temporaries and
# the booted gateway's first writes. Below it the volume is too full to boot on at all.
REBUILD_HEADROOM_BYTES = 256 * 1024 ** 2


def validate_environment(python: Path | list[str], *, env: dict, cwd: Path) -> None:
    """Run startup import checks in the candidate, never the repairing process.

    *python* is the candidate's interpreter or its argv prefix (``venv_command``)."""
    script = (
        "import importlib, importlib.metadata, pathlib, re, tomllib\n"
        "project = tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8-sig'))['project']\n"
        "required = {re.split(r'[\\[<>=!~; @]', dep, 1)[0].lower().replace('_', '-')\n"
        "            for dep in project.get('dependencies', [])}\n"
        f"checks = {STARTUP_IMPORTS!r}\n"
        "for distribution, module, attribute in checks:\n"
        "    try:\n"
        "        importlib.metadata.distribution(distribution)\n"
        "    except importlib.metadata.PackageNotFoundError:\n"
        "        if distribution.lower().replace('_', '-') in required:\n"
        "            raise\n"
        "        continue\n"
        "    loaded = importlib.import_module(module)\n"
        "    getattr(loaded, attribute)\n"
        "    if module == 'certifi':\n"
        "        bundle = pathlib.Path(loaded.where())\n"
        "        assert bundle.is_file() and bundle.stat().st_size >= 1024, 'CA bundle is missing'\n"
    )
    command = [str(python), "-I"] if isinstance(python, (str, Path)) else [*python]
    result = subprocess.run([*command, "-c", script], cwd=cwd, env=env,
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, check=False)
    if result.returncode:
        raise InstallError("venv", f"startup validation failed: {result.stderr.strip()[-1000:]}")


def repair_dependencies(project_root: Path, *, explicit: bool = False) -> None:
    """Restore this installation's recorded set; never repair a foreign tree.

    ``explicit`` is the user's own repair command: only it may bypass the lazy-install policy."""
    from hermes_cli.venv_sync import collect_superseded_generations
    from pm.client import sync_venv
    from pm.paths import repo_root

    if Path(project_root).resolve() != repo_root().resolve():
        raise InstallError("venv", "recovery root does not match this PM installation")
    from pm.client import venv_is_current
    from pm.environments import payload_root, runtime_facts_path

    with contextlib.redirect_stdout(sys.stderr):
        if (payload_root(project_root) is not None and not runtime_facts_path(project_root).is_file()
                and not venv_is_current(project_root=project_root)):
            # A sealed bundle's fresh install key records nothing to restore (#168385), and its baked
            # stamp no longer matches (a plugin declares python_dependencies): a repair would build
            # the member-less selection. Sync the discovered plugin members' first generation under
            # the caller's install policy instead.
            sync_venv(explicit=explicit)
        else:
            # Recorded state, or a baked stamp that still matches while files are damaged: only a
            # forced rebuild restores deleted files (a sync would be a no-op).
            sync_venv(repair=True)
    collect_superseded_generations(project_root)


def _baseline_gaps(root: Path) -> list[str]:
    """Extras the store's shipped selection carries that the recorded selection lacks.

    A volume whose first generation was built before the image recorded its selection holds
    only what was installed on use (``["fal"]``, or ``[]``), and that generation replaces the
    image's environment with one missing everything the image ships.
    """
    from pm.environments import runtime_facts_path
    from pm.install import _carried, _extra_key, _facts
    from pm.lock import Facts
    from pm.packages import Venv

    fact = Facts(runtime_facts_path(root), strict=True).get("venv")
    if fact is None:
        return []
    # The same checks venv_is_current applies; a gap must not skip them.
    recorded = fact.get("extras") if isinstance(fact, dict) else None
    stamp = fact.get("stamp") if isinstance(fact, dict) else None
    if (not isinstance(recorded, list) or any(not isinstance(extra, str) for extra in recorded)
            or not isinstance(stamp, str) or not stamp):
        raise ValueError("invalid recorded dependency state")
    shipped = (_facts().get("venv") or {}).get("extras") or []
    have = {_extra_key(extra) for extra in recorded}
    return sorted({extra for extra in _carried(Venv(root), shipped) if _extra_key(extra) not in have})


def _image_covers_selection(root: Path, missing: list[str]) -> bool:
    """Whether the image's own environment is exactly the selection a rebuild would reach.

    The target is the one ``sync_venv`` computes (recorded extras still declared, the
    restored baseline, the enabled plugin members), compared by stamp with the selection
    the image recorded for its sealed venv.
    """
    from pm.environments import runtime_facts_path
    from pm.install import _facts, _target_selection
    from pm.lock import Facts
    from pm.packages import Venv

    image = _facts().get("venv")
    if not isinstance(image, dict) or not image.get("stamp"):
        return False
    fact = Facts(runtime_facts_path(root), strict=True).get("venv") or {}
    # Older images wrote platform-ineligible extras into the fallback record. Compare
    # only what can install here, without losing opt-ins or changing a rebuild's inputs.
    if fact.get("stamp") == "stale":
        from pm.extras import extra_supported
        from pm.features import opt_in_extras

        opt_in = set(opt_in_extras(root))
        fact = {**fact, "extras": [extra for extra in fact["extras"]
                                   if extra in opt_in or extra_supported(extra, importable=lambda _: False)]}
    _, stamp, _ = _target_selection(Venv(root), fact, extras=missing, inputs={}, repair=False,
                                    shipped=None, frozen=None)
    return stamp == image["stamp"]


def _select_image_environment(root: Path) -> None:
    """Drop the volume's selection so the image environment boots, and the uv cache only its builds used.

    The superseded generation is left to ``collect_generations``. The cache is merged back from
    the image on the next build that needs it.
    """
    from hermes_cli.runtime_state import runtime_lock
    from pm.environments import runtime_facts_path
    from pm.lock import Facts
    from pm.packages import uv_cache_path

    with runtime_lock(root, timeout=None):
        # Removed before the record is written: on a volume the cache already filled, that
        # write is what would fail.
        shutil.rmtree(uv_cache_path(), ignore_errors=True)
        Facts(runtime_facts_path(root), strict=True).forget(["venv"])


def _rebuild_shortfall() -> str:
    """Why the data volume cannot take a rebuild, or "" when it can.

    Measured, not guessed: the merge the build starts with is the bulk of it (hosted agents
    with 650-775 MB free filled their volume there), and it is near zero once this image's
    cache is merged.
    """
    from pm.environments import dependency_home_root
    from pm.packages import uv_cache_seed_bytes

    free = shutil.disk_usage(dependency_home_root()).free
    need = uv_cache_seed_bytes() + REBUILD_HEADROOM_BYTES
    return "" if free >= need else f"{free >> 20} MB free on the data volume, a rebuild needs {need >> 20} MB"


# Set once the fallback starts removing the uv cache. A removal that was started is finished on the
# same start, whatever the free space reads afterwards: see ``uv_cache_removal_unfinished``.
_uv_cache_removal_started = False


def _free_a_full_volume() -> None:
    """Delete the uv cache when the volume is too full to boot on, before the fallback record.

    Otherwise that record is the write that fails, and every boot fails the same way. Nothing
    reads the cache at boot, every generation holds its own links or copies of its files, and
    the next build merges the image's part back; a plugin's own wheels download again.
    """
    global _uv_cache_removal_started

    from pm.environments import dependency_home_root
    from pm.packages import uv_cache_path

    try:
        free = shutil.disk_usage(dependency_home_root()).free
    except OSError as exc:
        # Unknown is not full: keep the cache, and still record the fallback below.
        print(f"could not measure free space; keeping the uv cache: {exc}", file=sys.stderr)
        return
    if free < REBUILD_HEADROOM_BYTES:
        print(f"{free >> 20} MB free on the data volume: removing the uv cache", file=sys.stderr)
        _uv_cache_removal_started = True
        shutil.rmtree(uv_cache_path(), ignore_errors=True)


def _record_fallback(root: Path, missing: list[str]) -> None:
    """Record that nothing built for the selection is selected any more; its extras stay recorded."""
    from pm.environments import runtime_facts_path
    from pm.lock import Facts

    facts = Facts(runtime_facts_path(root), strict=True)
    fact = facts.get("venv") or {}
    # Keep the restored extras recorded too: a lazy install before the next boot
    # unions onto this selection and must not publish a generation without them.
    recorded = list(fact.get("extras") or [])
    # Never the recorded stamp: nothing built for this selection is selected any more, and a
    # stamp that still matches would read the image environment as current for good once
    # the cause clears (a plain restart whose plugin check raised).
    facts.record_state("venv", "stale", recorded + [extra for extra in missing if extra not in recorded])


_UV_PERMISSION_REPORTS = ("permission denied (os error 13)", "operation not permitted (os error 1)")


def _stopped_at_an_unreadable_file(exc: Exception) -> bool:
    """Whether a build failed on a file the service user may not read or link: the OS error, or uv's report."""
    return isinstance(exc, PermissionError) or any(report in str(exc).lower() for report in _UV_PERMISSION_REPORTS)


def refresh_dependencies(project_root: Path, *, retry_unreadable: bool = False) -> str:
    """Re-resolve the durable selection against inputs an external update replaced.

    A container image swaps the code and lock under a selection recorded on the data volume; a
    generation resolved against the previous lock must never boot the new code. A selection the
    image environment already is boots that environment. Anything else is rebuilt, or, on
    failure or without room for the rebuild, the image's own environment boots while the
    selection stays recorded, so the next boot or install rebuilds it. A recorded selection
    missing extras the image ships gets them back. Returns what happened.

    With ``retry_unreadable``, a rebuild that stops at a file the service user may not read
    returns ``unreadable`` and records nothing, so the caller can repair the uv cache's
    ownership and call again. Without it that failure ends in the fallback like any other.
    """
    global _uv_cache_removal_started

    from hermes_cli.runtime_state import runtime_lock
    from pm.client import sync_venv
    from pm.environments import runtime_facts_path
    from pm.install import venv_is_current
    from pm.paths import repo_root

    root = Path(project_root).resolve()
    if root != repo_root().resolve():
        raise InstallError("venv", "refresh root does not match this PM installation")
    _uv_cache_removal_started = False
    if not runtime_facts_path(root).is_file():
        return "base"
    missing = _baseline_gaps(root)
    # Everything past the recorded selection's own validity ends in the fallback when it raises
    # (plugin discovery reads every enabled manifest): escaping here would leave the previous
    # image's generation selected under the new code.
    try:
        if not missing and venv_is_current(project_root=root):
            return "current"
        if _image_covers_selection(root, missing):
            _select_image_environment(root)
            return "image"
        shortfall = _rebuild_shortfall()
        if shortfall:
            print(f"dependency refresh skipped: {shortfall}", file=sys.stderr)
        else:
            with contextlib.redirect_stdout(sys.stderr):
                # The image's baseline, not a user request: it never undoes a `--without`.
                sync_venv(missing or None, explicit=True, automatic=missing)
            return f"restored {', '.join(missing)}" if missing else "rebuilt"
    except Exception as exc:
        print(f"dependency refresh failed: {exc}", file=sys.stderr)
        if retry_unreadable and _stopped_at_an_unreadable_file(exc):
            return "unreadable"
    with runtime_lock(root, timeout=None):
        _free_a_full_volume()
        _record_fallback(root, missing)
    return "fallback"


def _refresh_outcome(root: Path) -> str:
    """What ``refresh_dependencies`` does next, read without changing anything.

    ``current``, ``image``, ``rebuild`` or ``fallback``: the same tests in the same order.
    """
    from pm.install import venv_is_current

    try:
        missing = _baseline_gaps(root)
        if not missing and venv_is_current(project_root=root):
            return "current"
        if _image_covers_selection(root, missing):
            return "image"
        return "fallback" if _rebuild_shortfall() else "rebuild"
    except Exception:  # health: allow BLE001 -- the refresh ends every failure of these tests in its fallback
        return "fallback"


def _unselected_generation(root: Path) -> bool:
    """Whether the collectors that follow a refresh have a generation to remove already."""
    import json

    from pm.environments import install_state_dir, selected_venv

    state = install_state_dir(root)
    selected = selected_venv(root).parent.resolve()
    if any(not marker.parent.is_symlink() and marker.parent.resolve() != selected
           for marker in (state / "environments").glob("*/.lease-managed")):
        return True
    runtime = state / "pm-runtime"
    try:
        pointer = json.loads((runtime / "selected.json").read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        pointer = {}
    current = runtime / pointer.get("generation", "")
    return any(generation != current and generation.is_dir() and not generation.is_symlink()
               and ((generation / ".lease-managed").is_file() or not (generation / "pm-runtime.json").is_file())
               for generation in (runtime / "generations").glob("*"))


def _volume_is_full() -> bool:
    """Whether ``_free_a_full_volume`` removes the uv cache now; free space it cannot measure is not full."""
    from pm.environments import dependency_home_root

    try:
        return shutil.disk_usage(dependency_home_root()).free < REBUILD_HEADROOM_BYTES
    except OSError:
        return False


def boot_cleanup_trees(project_root: Path) -> list[str]:
    """Which dependency trees the boot refresh and the collection after it change: ``installs``, ``cache``.

    Named is a tree they delete from, or finish an interrupted write in. The container entrypoint
    re-owns every file of a named tree before it runs them as the service user, because a folder
    another user owns stops a removal part way. A tree not named is left to the entrypoint's
    background repair, so a refresh that is only retried (offline, or no room on the volume) does
    not hold every start for a walk of all its files. A rebuild that only reads the cache is not
    named either: the entrypoint repairs the cache and retries once if that build stops at a file
    the service user may not read (``refresh_dependencies(retry_unreadable=True)``).
    """
    from pm.environments import base_venv, runtime_facts_path, selected_venv
    from pm.packages import uv_cache_seed_bytes

    root = Path(project_root).resolve()
    trees = {"installs"} if _unselected_generation(root) else set()
    if not runtime_facts_path(root).is_file():
        return sorted(trees)
    outcome = _refresh_outcome(root)
    if outcome == "current":
        return sorted(trees)
    if selected_venv(root) != base_venv(root):
        # Every other outcome drops or replaces the selection, and the collection removes its generation.
        trees.add("installs")
    if (outcome == "image"  # the cache goes with the selection
            or (outcome == "rebuild" and uv_cache_seed_bytes())  # the build first merges the image's cache
            or (outcome == "fallback" and _volume_is_full())):  # the cache is what the fallback frees
        trees.add("cache")
    return sorted(trees)


def uv_cache_removal_unfinished() -> bool:
    """Whether this process's refresh started removing the uv cache and part of it is still there.

    A rebuild can fill the volume, which no check made before the refresh can know. The removal
    that follows then meets files nobody repaired, and stops at a folder another user owns. True
    as well when the refresh raised because the fallback record had no room to be written, and
    when the part that was removed freed enough that the volume no longer reads as full. Never
    true for a refresh that failed before its fallback: that one keeps its cache.
    """
    from pm.packages import uv_cache_path

    return _uv_cache_removal_started and uv_cache_path().exists()


def finish_uv_cache_removal(project_root: Path) -> None:
    """Remove the rest of the uv cache, once the entrypoint has repaired its ownership.

    Free space is not measured again: the removal was started, and what it already freed or a
    collection in between says nothing about the part left behind. The fallback record is written
    again afterwards, because the removal may have stopped before there was room for it.
    """
    from hermes_cli.runtime_state import runtime_lock
    from pm.packages import uv_cache_path

    root = Path(project_root).resolve()
    missing = _baseline_gaps(root)
    with runtime_lock(root, timeout=None):
        shutil.rmtree(uv_cache_path(), ignore_errors=True)
        _record_fallback(root, missing)
