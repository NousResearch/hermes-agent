"""Build/CI operations with caller-owned inputs, independent of live selection."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import threading
import time
from types import MappingProxyType

from pm.artifact_mirror import resolve_artifacts
from pm.filesystem import long_root, native
from pm.install import InstalledPackage
from pm.lock import Lockfile
from pm.package import InstallError, Package


def check_project_lock(
    source: Path, *, python: Path | None = None, cache: Path | None = None,
    env: Mapping[str, str] | None = None, offline: bool = False, explicit: bool = False,
    quiet: bool = False,
) -> None:
    """Reject a missing or stale lock without rewriting source or creating a venv.

    ``quiet`` captures uv's output instead of reporting it: for a caller that
    expects a stale lock and says so itself, the red failure tail is noise.
    The error still carries uv's message.
    """
    from pm.environment import managed_environment  # noqa: TID251
    from pm.operations import _require_install_allowed

    if not offline:
        _require_install_allowed(explicit)
    source = Path(source).absolute()
    if not (source / "pyproject.toml").is_file():
        raise InstallError("venv", f"project manifest is missing: {source}")
    environment = managed_environment(
        source / ".venv", python=Path(python) if python is not None else None,
        cache=Path(cache) if cache is not None else None, env=env,
        offline=offline, explicit=explicit, output=None if quiet else sys.stderr,
    )
    environment.check_lock(source)


def export_requirements(
    source: Path, out: Path, *, extras: Sequence[str] = (), python: Path | None = None,
    cache: Path | None = None, env: Mapping[str, str] | None = None, explicit: bool = False,
) -> None:
    """Export locked runtime requirements, preserving markers and direct URL pins."""
    from pm.environment import managed_environment  # noqa: TID251
    from pm.operations import _require_install_allowed

    _require_install_allowed(explicit)
    source, out = Path(source).absolute(), Path(out).absolute()
    if not (source / "pyproject.toml").is_file():
        raise InstallError("venv", f"project manifest is missing: {source}")
    if not (source / "uv.lock").is_file():
        raise InstallError("venv", f"frozen export requires a lock: {source / 'uv.lock'}")
    environment = managed_environment(
        source / ".venv", python=Path(python) if python is not None else None,
        cache=Path(cache) if cache is not None else None, env=env,
        explicit=explicit, output=sys.stderr,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    environment.export_requirements(source, out, extras=extras)


def build_requirements_environment(
    requirements: Sequence[str], *, out: Path, python: Path | None = None,
    cache: Path | None = None, env: Mapping[str, str] | None = None,
    wheelhouse: Path | None = None, offline: bool = False, sealed: bool = False,
    explicit: bool = False, lock: Path | None = None,
) -> Path:
    """Create and check a fresh environment. Never mutate an existing destination.

    Wheelhouse builds disable indexes and source builds. Failure removes only
    this invocation's exclusively claimed output, not prior builds. *lock* is the
    uv.lock the requirements were exported from: its overrides apply to the
    install and the closing check.
    """
    from pm.environment import _fresh_build, managed_environment  # noqa: TID251
    from pm.operations import _require_install_allowed, _requirements

    _require_install_allowed(explicit)
    requirements = _requirements(requirements) if requirements or isinstance(requirements, str) else []
    out = Path(out).absolute()
    lock = Path(lock).absolute() if lock is not None else None
    wheelhouse = Path(wheelhouse).absolute() if wheelhouse is not None else None
    if wheelhouse is not None and not wheelhouse.is_dir():
        raise InstallError("venv", f"wheelhouse directory is missing: {wheelhouse}")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"environment destination already exists: {out}")
    environment = managed_environment(
        out, python=Path(python) if python is not None else None,
        cache=Path(cache) if cache is not None else None, env=env,
        offline=offline, explicit=explicit, output=sys.stderr,
    )
    with _fresh_build(environment, sealed=sealed, lock=lock):
        environment.install_requirements(requirements, wheelhouse=wheelhouse, lock=lock)
    return environment.executable


def _tool_workers(count: int) -> int:
    return min(count, max(1, min(8, os.cpu_count() or 1)))


def _is_tool_current(package, lock, facts, store, target: str) -> bool:
    """Read-only check: True when the store entry already satisfies the lock without writes."""
    from pm.install import _entry_verified, _identity
    from pm.store import fetch_entry_name

    if getattr(package, "pin_only", False):
        return False
    version = lock.version(package.name)
    if version is None or package.missing_reason(target) or package.native_abi_reason(target):
        return False
    entry_name = package.store_entry(version, target)
    entry = store.entry(entry_name)
    previous_entry = store.entry(f".previous-{entry_name}")
    if previous_entry.exists():
        return False
    selected = facts.get(package.name)
    if not selected or selected.get("entry") != entry_name:
        return False
    if not facts.installed(package.name, version, store.root, _identity(lock, package.name, target)):
        return False
    if facts.env_for(package.name, store.root) != package.env(entry, target):
        return False
    artifacts = resolve_artifacts(lock.artifacts(package.name, target), target)
    if any(store.entry(fetch_entry_name(a["sha256"])).exists() for a in artifacts):
        return False
    return _entry_verified(package, selected, store, target)


def _verify_one_tool(package, lock, facts, source_store: Path, target: str) -> tuple[str, InstalledPackage, dict]:
    from pm.install import _identity
    from pm.store import digest_matches

    version = lock.version(package.name)
    identity = _identity(lock, package.name, target)
    if not version or identity is None:
        raise InstallError(package.name, "tool source failed verification: missing pin")
    fact = facts.get(package.name)
    expected = package.store_entry(version, target)
    entry = source_store / expected
    if (not fact or fact.get("entry") != expected
            or not entry.is_dir() or not entry.resolve().is_relative_to(source_store)
            or not facts.installed(package.name, version, source_store, identity)
            or not digest_matches(entry, fact.get("digest"))):
        raise InstallError(package.name, "tool source failed verification", "run preparation again")
    _copy_links(package, entry)
    binary = package.binary(entry, target)
    env = package.env(entry, target)
    if ((binary is not None and (not binary.is_file() or not binary.resolve().is_relative_to(entry)))
            or facts.env_for(package.name, source_store) != env):
        raise InstallError(package.name, "tool source failed verification: binary or environment")
    # The selection leaves PM (bundle scripts compare and execute it): ordinary spelling.
    return (
        package.name,
        InstalledPackage(Path(native(entry)), version, Path(native(binary)) if binary is not None else None),
        env,
    )


def _install_waves(missing: Sequence[Package], lock: Lockfile, target: str) -> list[list[Package]]:
    """Partition missing packages into topological waves safe to install concurrently.

    No package in a wave depends on another package in the same wave, and no two
    packages in a wave share a lockfile artifact sha256 or store entry name.
    """
    pending = list(missing)
    remaining = {pkg.name for pkg in pending}
    waves: list[list[Package]] = []
    while pending:
        wave: list[Package] = []
        used_shas: set[str] = set()
        used_entries: set[str] = set()
        next_pending: list[Package] = []
        for pkg in pending:
            unmet = [dep for dep in pkg.deps if dep in remaining]
            if unmet:
                next_pending.append(pkg)
                continue
            version = lock.version(pkg.name)
            entry_name = pkg.store_entry(version, target) if version is not None else pkg.name
            shas = (
                set()
                if getattr(pkg, "pin_only", False)
                else {artifact["sha256"] for artifact in resolve_artifacts(lock.artifacts(pkg.name, target), target)}
            )
            if wave and (entry_name in used_entries or not used_shas.isdisjoint(shas)):
                next_pending.append(pkg)
                continue
            wave.append(pkg)
            used_entries.add(entry_name)
            used_shas.update(shas)
        if not wave:
            raise ValueError(f"cannot schedule remaining packages: {[pkg.name for pkg in next_pending]}")
        waves.append(wave)
        for pkg in wave:
            remaining.discard(pkg.name)
        pending = next_pending
    return waves


def prepare_tools(names: Sequence[str], *, out: Path, target: str,
                  cache: Path | None = None) -> Path:
    """Realize an explicit tool closure in a build-owned store, not live state."""
    from pm.install import _install, _lockfile, _reclaim_set_aside
    from pm.lock import Facts
    from pm.package import StatePackage
    from pm.registry import walk
    from pm.store import Store

    if isinstance(names, str):
        raise TypeError("names must be a sequence, not a string")
    packages = walk(list(names))
    if any(isinstance(package, StatePackage) for package in packages):
        raise ValueError("prepare_tools accepts tools, not application state")
    out = Path(out).resolve()
    store, lock = Store(out), _lockfile()
    with store.install_lock():
        facts = Facts(out / "facts.json", strict=True)
        _reclaim_set_aside(store)
        workers = _tool_workers(len(packages))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                current = list(pool.map(
                    lambda pkg: _is_tool_current(pkg, lock, facts, store, target),
                    packages,
                ))
        else:
            current = [_is_tool_current(pkg, lock, facts, store, target) for pkg in packages]
        missing = [package for package, is_current in zip(packages, current) if not is_current]
        commit_lock = threading.Lock()
        for wave in _install_waves(missing, lock, target):
            wave_workers = _tool_workers(len(wave))
            if wave_workers > 1:
                with ThreadPoolExecutor(max_workers=wave_workers) as pool:
                    futures = [
                        pool.submit(
                            _install, package, lock, facts, store, target,
                            _lock_held=True, _commit_lock=commit_lock,
                        )
                        for package in wave
                    ]
                    for future in futures:
                        future.result()
            else:
                for package in wave:
                    _install(package, lock, facts, store, target, _lock_held=True)
    return out


def _copy_links(package, entry: Path) -> None:
    from pm.filesystem import is_junction

    for directory, dirs, files in os.walk(entry):
        for name in dirs + files:
            path = Path(directory) / name
            if path.is_symlink() or is_junction(path):
                if (Path(os.readlink(path)).is_absolute() or not path.exists()
                        or not path.resolve().is_relative_to(entry)):
                    raise InstallError(package.name, f"tool copy link escapes entry: {native(path)}")


@dataclass(frozen=True)
class VerifiedTools:
    entries: Mapping[str, InstalledPackage]
    _envs: tuple[dict, ...]

    def environment(self, base: Mapping[str, str]) -> dict[str, str]:
        from pm.package import compose_env

        return compose_env(list(self._envs), base=dict(base))


def verified_tools(names: Sequence[str], *, source_store: Path, target: str,
                   lock: Lockfile | None = None) -> VerifiedTools:
    """Read a pinned tool closure without writes, acquisition or binary execution.

    Publication already ran package verification. Admission binds its recorded
    digest to the canonical entry, lock and declared environment; it does not
    rerun arbitrary version probes just to read a previously published tool.
    """
    from pm.install import _lockfile
    from pm.lock import Facts
    from pm.package import StatePackage
    from pm.registry import walk

    if isinstance(names, str):
        raise TypeError("names must be a sequence, not a string")
    packages = walk(list(names))
    if any(isinstance(package, StatePackage) for package in packages):
        raise ValueError("verified_tools accepts tool packages, not application state")
    source_store = Path(source_store).resolve()
    if not (source_store / "facts.json").is_file():
        raise InstallError("tools", f"source facts missing: {source_store}")
    # Admission walks and digests whole tool trees: spell the root like Store does.
    source_store = long_root(source_store)
    facts = Facts(source_store / "facts.json", strict=True)
    lock = lock if lock is not None else _lockfile()
    realized = [package for package in packages if not getattr(package, "pin_only", False)]
    workers = _tool_workers(len(realized))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            checked = list(pool.map(
                lambda pkg: _verify_one_tool(pkg, lock, facts, source_store, target),
                realized,
            ))
    else:
        checked = [_verify_one_tool(pkg, lock, facts, source_store, target) for pkg in realized]
    entries = {name: installed for name, installed, _env in checked}
    envs = [env for _name, _installed, env in checked]
    return VerifiedTools(MappingProxyType(entries), tuple(envs))


def stage_tools(names: Sequence[str], *, source_store: Path, out: Path, target: str) -> Path:
    """Copy a current, verified tool closure without acquisition or live selection.

    Stores must be disjoint. Both publication locks cover admission and copying;
    the ordinary installer owns verification, independent copies and fresh facts.
    """
    from contextlib import ExitStack
    from pm.install import _install, _lockfile
    from pm.lock import Facts
    from pm.package import StatePackage
    from pm.registry import walk
    from pm.store import Store

    if isinstance(names, str):
        raise TypeError("names must be a sequence, not a string")
    source_store, out = Path(source_store).resolve(), Path(out).resolve()
    if source_store.is_relative_to(out) or out.is_relative_to(source_store):
        raise ValueError("tool stores must be disjoint")
    if not (source_store / "facts.json").is_file():
        raise InstallError("tools", f"source facts missing: {source_store}")
    packages = walk(list(names))
    if any(isinstance(package, StatePackage) for package in packages):
        raise ValueError("stage_tools accepts tool packages, not application state")
    source, destination = Store(source_store), Store(out)
    lock = _lockfile()
    with ExitStack() as stack:
        for store in sorted((source, destination), key=lambda store: str(store.root)):
            stack.enter_context(store.install_lock())
        selection = verified_tools(names, source_store=source_store, target=target, lock=lock)
        facts = Facts(source_store / "facts.json", strict=True)
        selected = [pkg for pkg in packages if pkg.name in selection.entries]

        def _verify_source_package(package) -> None:
            fact = facts.get(package.name)
            assert fact is not None  # Admission requires the selected fact under the same store lock.
            try:
                reason = package.verify(source.entry(fact["entry"]), target)
            except OSError as exc:
                raise InstallError(package.name, "tool copy source failed verification", "run preparation again") from exc
            if reason:
                raise InstallError(package.name, "tool copy source failed verification", "run preparation again")

        workers = _tool_workers(len(selected))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_verify_source_package, selected))
        else:
            for package in selected:
                _verify_source_package(package)

        staged = Facts(out / "facts.json", strict=True)
        commit_lock = threading.Lock()

        def _stage_one(package) -> None:
            started = time.monotonic()
            _install(package, lock, staged, destination, target,
                     copy_from=(facts, source), _lock_held=True, _fresh_copy=True,
                     _source_verified=True, _commit_lock=commit_lock)
            # Copy plus re-digest of a large tree runs silently for minutes on Windows.
            print(f"    copied {package.name} ({time.monotonic() - started:.1f}s)", flush=True)

        copy_workers = _tool_workers(len(packages))
        if copy_workers > 1:
            with ThreadPoolExecutor(max_workers=copy_workers) as pool:
                list(pool.map(_stage_one, packages))
        else:
            for package in packages:
                _stage_one(package)
    return out


def prune_cache(cache: Path, *, ci: bool = False) -> None:
    """Prune unused cache entries; CI mode also discards downloaded wheels."""
    from pm.environment import managed_environment  # noqa: TID251

    cache = Path(cache).absolute()
    environment = managed_environment(cache, cache=cache, realize=False, output=sys.stderr)
    environment.prune_cache(ci=ci)
