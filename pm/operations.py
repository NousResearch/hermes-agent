"""Python dependency operations executed by the isolated package manager.

Callers describe a dependency graph and its lifetime, never a uv command.
Only the private environment engine knows how to obtain or invoke uv.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import uuid

from pm.filesystem import long_root
from pm.package import InstallError


def _require_install_allowed(explicit: bool) -> None:
    from pm.install import _refuse_lazy, lazy_installs_allowed

    if not explicit and not lazy_installs_allowed():
        raise _refuse_lazy("venv", "Python dependency operation requires an explicit request")


def build_environment(
    *, source: Path, out: Path, python: Path | None = None,
    cache: Path | None = None, env: Mapping[str, str] | None = None,
    extras: Sequence[str] = (), groups: Sequence[str] = (),
    all_extras: bool = False, no_install_project: bool = False,
    frozen: bool = True, sealed: bool = False, offline: bool = False,
    explicit: bool = False, timeout: int = 1800,
) -> Path:
    """Build and validate a fresh destination; never overwrite an existing tree.

    A build has no profile/plugin discovery or application selection side effects.
    Failure removes only the destination exclusively created by this invocation.
    Sealed builds prune only the .pth files that refer to build-time state.
    """
    from pm.environment import _fresh_build, managed_environment  # noqa: TID251
    from pm.native_build import source_build_environment

    source, out = Path(source).absolute(), Path(out).absolute()
    if not (source / "pyproject.toml").is_file():
        raise InstallError("venv", f"project manifest is missing: {source}")
    if frozen and not (source / "uv.lock").is_file():
        raise InstallError("venv", f"frozen build requires a lock: {source / 'uv.lock'}")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"environment destination already exists: {out}")
    _require_install_allowed(explicit)
    # A caller-supplied env is already the build environment (bundle staging
    # prepares its own, shared with its Node builds).
    if env is None:
        env = source_build_environment(source)
    environment = managed_environment(
        out, python=Path(python) if python is not None else None,
        cache=Path(cache) if cache is not None else None, env=env,
        offline=offline, explicit=explicit, output=sys.stderr,
    )
    with _fresh_build(environment, sealed=sealed, lock=source / "uv.lock"):
        environment.sync(source, extras=extras, groups=groups, all_extras=all_extras,
                         no_install_project=no_install_project, frozen=frozen, timeout=timeout)
    return environment.executable


def lock_project(
    source: Path, *, upgrade: bool = False, python: Path | None = None,
    env: Mapping[str, str] | None = None, cache: Path | None = None,
    offline: bool = False, explicit: bool = False,
) -> None:
    """Refresh the project's resolution without creating or selecting a venv."""
    from pm.environment import managed_environment  # noqa: TID251

    source = Path(source).absolute()
    if not (source / "pyproject.toml").is_file():
        raise InstallError("venv", f"project manifest is missing: {source}")
    _require_install_allowed(explicit)
    environment = managed_environment(
        source / ".venv", python=Path(python) if python is not None else None,
        cache=Path(cache) if cache is not None else None, env=env,
        offline=offline, explicit=explicit, output=sys.stderr,
    )
    environment.lock(source, upgrade=upgrade)


def stage_manager_runtime(
    *, python: Path, destination: Path, project: Path | None = None,
    offline: bool = False, wheelhouse: Path | None = None, cache: Path | None = None,
) -> Path:
    """Stage PM's independent dependency graph using its private toolchain."""
    from pm._uv import _toolchain  # noqa: TID251
    from pm.runtime_stage import stage_runtime  # noqa: TID251

    destination, python = Path(destination).absolute(), Path(python).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"environment destination already exists: {destination}")
    # Tools are staged before this bootstrap: acquiring them here would need
    # the TLS dependencies in the very runtime we are constructing.
    tools = _toolchain(realize=False)
    if tools is None:
        raise InstallError("pm-runtime", "stage pinned tools before building the manager runtime")
    destination.mkdir(parents=True)
    try:
        executable = stage_runtime(tools[0], python, destination,
                                   project=Path(project) if project is not None else None,
                                   offline=offline, wheelhouse=Path(wheelhouse) if wheelhouse is not None else None,
                                   cache=Path(cache) if cache is not None else None)
        from pm.lock import _write
        _write(destination / "pm-runtime.json", {})
        return executable
    except BaseException:
        shutil.rmtree(long_root(destination), ignore_errors=True)
        raise


def _environment_root(name: str, root: Path | None) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("environment name must be a simple package name")
    if root is not None:
        return Path(root).absolute()
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "environments" / name


def _python(environment: Path) -> Path:
    from pm.environments import venv_python

    return venv_python(environment)


def _selection(root: Path) -> dict:
    try:
        record = json.loads((root / "active.json").read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise InstallError("venv", f"cannot read environment selection: {root}") from exc
    pool = record.get("pool") if isinstance(record, dict) else None
    if (not isinstance(record, dict) or not isinstance(record.get("generation"), str)
            or not re.fullmatch(r"gen-[0-9a-f]{32}", record["generation"])
            or (pool is not None and not (isinstance(pool, str) and Path(pool).is_absolute()))):
        raise InstallError("venv", f"invalid environment selection: {root}")
    return record


def _generation_dir(root: Path, selected: dict) -> Path:
    """Where a selection's generation lives: its own root, or the shared pool it names."""
    return Path(selected["pool"]) if selected.get("pool") else root


def _ready(generation: Path, *, pooled: bool) -> Path | None:
    """A generation's interpreter when the generation is usable, else None (then it is rebuilt).

    The one test both lookup and ``_ensure_pooled`` apply: no unfinished build, the
    publication marker for a shared generation, and a venv with its interpreter.
    """
    from pm.environments import INCOMPLETE_GENERATION_MARKER

    python = _python(generation / "venv")
    usable = (not (generation / INCOMPLETE_GENERATION_MARKER).exists()
              and (not pooled or (generation / _COMPLETE).is_file())
              and python.is_file() and (generation / "venv" / "pyvenv.cfg").is_file())
    return python if usable else None


def environment_python(name: str, *, root: Path | None = None) -> Path | None:
    """Read the selected interpreter without acquiring tools or writing state."""
    root = _environment_root(name, root)
    selected = _selection(root)
    if not selected:
        return None
    home = _generation_dir(root, selected)
    environment = home / selected["generation"] / "venv"
    if not environment.resolve().is_relative_to(home.resolve()):
        raise InstallError(name, "selected environment escapes its root")
    return _ready(environment.parent, pooled=bool(selected.get("pool")))


def _tool(python: Path, executable: str) -> Path | None:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", executable):
        raise ValueError("tool executable must be a filename, not a path")
    directory = python.parent
    suffixes = (".exe", ".cmd", "") if os.name == "nt" else ("",)
    return next((directory / (executable + suffix) for suffix in suffixes
                 if (directory / (executable + suffix)).is_file()), None)


def python_tool(name: str, executable: str, *, root: Path | None = None) -> Path | None:
    """Return a selected tool entrypoint, never an installer executable."""
    python = environment_python(name, root=root)
    return _tool(python, executable) if python is not None else None


def _requirements(requirements: Sequence[str]) -> list[str]:
    from packaging.requirements import InvalidRequirement, Requirement

    if isinstance(requirements, str) or not requirements:
        raise ValueError("an isolated environment needs a nonempty sequence of requirements")
    try:
        return sorted({str(Requirement(requirement)) for requirement in requirements})
    except (InvalidRequirement, TypeError) as exc:
        raise ValueError(f"invalid environment requirement: {exc}") from exc


def ensure_environment(
    name: str, requirements: Sequence[str], *, root: Path | None = None,
    explicit: bool = False, timeout: int = 1800,
    executable: str | None = None,
) -> Path:
    """Make an isolated dependency set current, then atomically select it.

    An optional tool entrypoint is validated before publication, not afterwards.
    """
    root = _environment_root(name, root)
    requirements = _requirements(requirements)
    if executable is not None:
        _tool(Path("unused/python"), executable)  # Validate before any write.

    def build(generation: Path, base_python: Path) -> Path:
        (generation / "pyproject.toml").write_text(
            '[project]\nname = "hermes-side-environment"\nversion = "0"\n'
            'requires-python = ">=3.11"\ndependencies = '
            + json.dumps(requirements) + '\n[tool.uv]\npackage = false\n', encoding="utf-8",
        )
        previous = _selection(root)
        if previous:
            seed = root / previous["generation"] / "uv.lock"
            if seed.is_file():
                shutil.copyfile(seed, generation / "uv.lock")
        return build_environment(source=generation, out=generation / "venv", python=base_python,
                                 frozen=False, explicit=explicit, timeout=timeout)

    return _ensure_generation(name, root, {"requirements": requirements}, build,
                              record={"requirements": requirements}, explicit=explicit,
                              executable=executable)


def ensure_project_environment(
    name: str, project: Path, *, extras: Sequence[str] = (), groups: Sequence[str] = (),
    root: Path | None = None, env: Mapping[str, str] | None = None,
    explicit: bool = False, timeout: int = 1800, pool: Path | None = None,
) -> Path:
    """Make an isolated environment of a project's LOCKED dependencies current.

    The project itself is not installed, and nothing reaches PM facts or the
    selected application generation: this serves side environments such as the
    test suite's. The identity covers the lock and manifest bytes, so any edit
    that can change the resolved set selects a fresh generation.

    With ``pool``, generations are named by that identity and shared by every
    project whose inputs match (``_ensure_pooled``), but only where ``_poolable``
    proves the shared tree is the one this project would build privately: ``root``
    then holds only this project's selection. Otherwise it is built privately.
    """
    root = _environment_root(name, root)
    project = Path(project).absolute()
    extras, groups = sorted(set(extras)), sorted(set(groups))
    captured = _project_inputs(project)
    if pool is not None:
        # One canonical spelling, so symlinked data roots agree on what is selected.
        pool = Path(pool).resolve()
        if not _poolable(project, captured, root, name, pool):
            pool = None

    def build(generation: Path, base_python: Path) -> Path:
        if pool is None:
            python = build_environment(source=project, out=generation / "venv", python=base_python,
                                       env=env, extras=extras, groups=groups, no_install_project=True,
                                       frozen=True, explicit=explicit, timeout=timeout)
            # The sync read the live checkout: publish only what the identity names.
            if _project_inputs(project) != captured:
                raise InstallError("venv", f"{project} changed its lock or manifest during the build; run it again")
            return python
        # Sync the bytes the identity hashes, never the live checkout: a lock switched
        # away and back while uv ran must not publish the other lock's packages.
        from pm.native_build import source_build_environment

        source = generation / "inputs"
        source.mkdir()
        for file, data in captured.items():
            (source / file).write_bytes(data)
        return build_environment(source=source, out=generation / "venv", python=base_python,
                                 env=env if env is not None else source_build_environment(project),
                                 extras=extras, groups=groups, no_install_project=True,
                                 frozen=True, explicit=explicit, timeout=timeout)

    digests = {file: hashlib.sha256(data).hexdigest() for file, data in captured.items()}
    return _ensure_generation(name, root, {"manifests": digests, "extras": extras, "groups": groups},
                              build, record={"extras": extras, "groups": groups}, explicit=explicit, pool=pool)


def _project_inputs(project: Path) -> dict[str, bytes]:
    """The bytes a locked sync of ``project`` reads: its manifest, lock and ``uv.toml`` if any."""
    try:
        inputs = {file: (project / file).read_bytes() for file in ("pyproject.toml", "uv.lock")}
    except FileNotFoundError as exc:
        raise InstallError("venv", f"locked project environment needs {exc.filename}") from exc
    if (project / "uv.toml").is_file():  # never pooled (``_poolable``), but it shapes a private build
        inputs["uv.toml"] = (project / "uv.toml").read_bytes()
    return inputs


# [tool.uv] settings that can name an index or files outside the lock's own URLs.
_LOCAL_UV_SETTINGS = frozenset({"find-links", "index", "index-url", "extra-index-url", "no-index", "workspace"})
_REMOTE_SOURCE = ("http://", "https://", "ssh://", "git+")
# uv settings from the environment that can make a sync read the checkout's own files. A remote
# index cannot change a locked artifact (each is hash-pinned), only the unpinned build tools a
# source build fetches, which per-checkout environments on main share too.
_LOCAL_UV_ENV = ("UV_FIND_LINKS", "UV_NO_INDEX")


def _poolable(project: Path, inputs: Mapping[str, bytes], root: Path, name: str, pool: Path) -> bool:
    """Whether a generation shared through ``pool`` is provably isolated for this project.

    All must hold, else the project keeps a private environment as before pooling:
    not Windows (repair and reclaim there have no lease to honour); ``root`` is the
    standard ``<pool parent>/<key>/<name>`` state folder beside a pool named for
    ``name`` alone, the only layout reclaim (``_pool_selections``) scans; and the
    lock and manifest resolve nothing from the filesystem (every lock source is a
    remote URL or the project itself, no ``uv.toml``, no [tool.uv] index, link or
    workspace setting), since a shared build syncs a copy of them elsewhere.
    """
    import tomllib

    root = root.resolve()
    if (os.name == "nt" or root.name != name or root.parent.parent != pool.parent
            or pool.name != f"{name}s" or "uv.toml" in inputs or (project / "uv.toml").exists()):
        return False
    try:
        lock, manifest = (tomllib.loads(inputs[file].decode("utf-8")) for file in ("uv.lock", "pyproject.toml"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        return False
    settings = manifest.get("tool", {}).get("uv", {})
    sources = [spec for value in settings.get("sources", {}).values()
               for spec in (value if isinstance(value, list) else [value])]
    return (not _LOCAL_UV_SETTINGS & settings.keys()
            and not any(os.environ.get(var) for var in _LOCAL_UV_ENV)
            and not any(isinstance(spec, dict) and {"path", "workspace"} & spec.keys() for spec in sources)
            # "." is the project itself only as its own editable/virtual source: a registry "."
            # (find-links beside pyproject) reads wheels from the checkout.
            and all((kind in ("editable", "virtual") and value == ".") or str(value).startswith(_REMOTE_SOURCE)
                    for package in lock.get("package", []) for kind, value in (package.get("source") or {}).items()))


# A pooled generation no live selection names is reclaimed once it has been idle this long.
POOL_IDLE_SECONDS = 86400
_LAST_USED = ".last-used"
_COMPLETE = ".complete"
_LEASE = ".lease"


def hold_generation(prefix: Path):
    """Keep the generation holding venv ``prefix`` from being reclaimed while this process runs.

    Returns the open lease (keep a reference; closing releases it), or None where no lease is
    needed. Every user holds ``<generation>.lease`` shared; reclaim (``_reclaim``) takes it
    exclusively without waiting (``_exclusive_lease``), as does repair, so neither touches a
    generation any run holds. Only runs that call this hold one: a tool pointed straight at the
    interpreter does not. Windows never shares generations (``_poolable``), so needs none.
    Raises when the generation was reclaimed before the lease was taken.
    """
    generation = Path(prefix).parent
    if os.name == "nt" or not re.fullmatch(r"gen-[0-9a-f]{32}", generation.name):
        return None
    import fcntl

    lease = (generation.parent / f"{generation.name}{_LEASE}").open("a+b")
    fcntl.flock(lease.fileno(), fcntl.LOCK_SH)
    if not (Path(prefix) / "pyvenv.cfg").is_file():
        lease.close()
        raise InstallError("venv", f"{generation} was reclaimed before this run started; activate again")
    return lease


@contextlib.contextmanager
def _exclusive_lease(generation: Path):
    """Try ``generation``'s lease exclusively, without waiting; yield whether it was taken.

    Every destructive operation on a generation (reclaim, repair) holds this first.
    Running processes hold the lease shared (``hold_generation``), so a refusal means
    one still uses the tree: skip it or fail, never delete it.
    """
    from pm.filesystem import lock_fd

    # The lock files stay: unlinking one would let a waiter and a newcomer lock different inodes.
    with (generation.parent / f"{generation.name}{_LEASE}").open("a+b") as lease:
        yield lock_fd(lease.fileno(), wait=False)


def _reclaim(generation: Path) -> bool:
    """Delete an unused generation unless a running process holds its lease."""
    try:
        with _exclusive_lease(generation) as owned:
            if not owned:
                return False
            trash = generation.parent / f".trash-{generation.name}-{uuid.uuid4().hex[:8]}"
            generation.rename(trash)
    except OSError:
        return False
    shutil.rmtree(long_root(trash), ignore_errors=True)
    return True


def _idle(path: Path, seconds: float) -> bool:
    import time

    try:
        return time.time() - path.stat().st_mtime > seconds
    except OSError:
        return True


def _ensure_pooled(pool: Path, identity: str, build: Callable[[Path, Path], Path], base_python: Path) -> Path:
    """Return the complete shared generation for ``identity``, building it at most once.

    The generation is named by its inputs, so projects with equal inputs resolve
    the same tree and projects with different inputs never do. A per-identity
    lock serializes creators; the winner builds at the final path (venv scripts
    embed it, so a renamed tree would not run) behind ``.build-incomplete`` and
    publishes it by creating ``.complete`` after the tree is flushed. Nothing
    writes into a complete generation again: it is only selected or reclaimed.
    Replacing an unpublished tree needs its exclusive lease, like reclaim.
    """
    from pm.environments import INCOMPLETE_GENERATION_MARKER, flush_before_selecting
    from pm.filesystem import lock_fd

    generation = pool / f"gen-{identity[:32]}"
    pool.mkdir(parents=True, exist_ok=True)
    with (pool / f"{generation.name}.lock").open("a+b") as mutex:
        lock_fd(mutex.fileno(), wait=True)
        python = _ready(generation, pooled=True)
        if python is not None:
            (generation / _LAST_USED).touch()
            return python
        with _exclusive_lease(generation) as owned:
            if not owned:
                raise InstallError("venv", f"{generation} is unfinished or damaged, but a running test process "
                                           "still uses it; stop that run, then sync again")
            # Only an interrupted build leaves a tree here; the lock proves nobody is finishing it.
            shutil.rmtree(long_root(generation), ignore_errors=True)
            generation.mkdir()
            (generation / INCOMPLETE_GENERATION_MARKER).touch()
            try:
                python = build(generation, base_python)
                flush_before_selecting()
                (generation / INCOMPLETE_GENERATION_MARKER).unlink()
                (generation / _COMPLETE).touch()
                (generation / _LAST_USED).touch()
            except BaseException:
                shutil.rmtree(long_root(generation), ignore_errors=True)
                raise
    return python


def _pool_selections(pool: Path, name: str) -> set[str]:
    """Pooled generations a live project selects.

    Projects sharing a pool keep their selections beside it, one state folder
    each (``<pool parent>/<key>/<name>/active.json``); a pool serves one
    ``name`` (``_poolable``), so this scan sees every user. A project whose recorded
    checkout (``inputs/.project-root``) is provably deleted, as the orphan
    sweep judges it, no longer holds its generation; the sweep later removes
    the rest of such a state folder, and the selections of states it reclaims.
    An unreadable record keeps everything.
    """
    from pm.install_states import _provably_deleted

    pool = pool.resolve()
    data_root = pool.parent.parent
    live = set()
    for record in pool.parent.glob(f"*/{name}/active.json"):
        try:
            checkout = record.parent.parent / "inputs" / ".project-root"
            recorded = checkout.read_text(encoding="utf-8-sig").strip() if checkout.is_file() else ""
            if recorded and _provably_deleted(Path(recorded), data_root):
                continue
            selected = _selection(record.parent)
            if selected.get("pool") and Path(selected["pool"]).resolve() == pool:
                live.add(selected["generation"])
        except (OSError, InstallError):
            return {generation.name for generation in pool.glob("gen-*")}
    return live


def _collect_root_generations(root: Path, *, locked: bool = False) -> list[Path]:
    """Reclaim idle generations under ``root`` that its ``active.json`` does not select.

    Fails closed when ``active.json`` is missing, unreadable or invalid, when ``root``'s
    install lock is held, or when a generation's lease is held.
    """
    from pm.filesystem import lock_fd

    if not root.is_dir():
        return []
    candidates = [generation for generation in sorted(root.glob("gen-*"))
                  if generation.is_dir() and not generation.is_symlink()
                  and _idle(generation, POOL_IDLE_SECONDS)]
    if not candidates:
        return []

    def sweep() -> list[Path]:
        try:
            selected = _selection(root)
            if not selected:
                return []
            pool = selected.get("pool")
            keep = None if pool and Path(pool).resolve() != root.resolve() else selected["generation"]
        except (InstallError, OSError):
            return []
        removed: list[Path] = []
        for generation in candidates:
            if generation.name == keep or not _idle(generation, POOL_IDLE_SECONDS):
                continue
            if _reclaim(generation):
                removed.append(generation)
        return removed

    if locked:
        return sweep()
    try:
        with (root / ".install.lock").open("a+b") as mutex:
            if not lock_fd(mutex.fileno(), wait=False):
                return []
            return sweep()
    except OSError:
        return []


def _collect_pooled_generations(pool: Path, name: str, *, keep: str | None = None) -> list[Path]:
    """Reclaim pooled generations no live project selects, nobody used for a day and no run holds.

    Age and selections are decided under the generation's lock, the one every reuse
    takes, so a checkout reusing it meanwhile keeps it; a generation being built
    holds that lock and is skipped, one a running process leases too.
    """
    from pm.filesystem import lock_fd

    if os.name == "nt" or not pool.is_dir():
        return []
    pool = pool.resolve()
    removed: list[Path] = []
    for generation in sorted(pool.glob("gen-*")):
        if (not generation.is_dir() or generation.is_symlink()
                or generation.name == keep
                or not _idle(generation / _LAST_USED, POOL_IDLE_SECONDS)):
            continue
        try:
            with (pool / f"{generation.name}.lock").open("a+b") as mutex:
                if (lock_fd(mutex.fileno(), wait=False)
                        and _idle(generation / _LAST_USED, POOL_IDLE_SECONDS)
                        and generation.name not in _pool_selections(pool, name)
                        and _reclaim(generation)):
                    removed.append(generation)
        except OSError:
            continue
    return removed


def _collect_pool(pool: Path, root: Path, name: str, keep: str, *, locked: bool = False) -> list[Path]:
    """Reclaim unused legacy generations under ``root`` and unused pooled generations in ``pool``."""
    return [
        *_collect_root_generations(root, locked=locked),
        *_collect_pooled_generations(pool, name, keep=keep),
    ]


def collect_project_environment_generations(installs: Path, name: str) -> list[Path]:
    """Reclaim idle, unselected, unleased pooled and per-checkout generations under ``installs``."""
    installs = Path(installs)
    if not installs.is_dir():
        return []
    installs = installs.resolve()
    pool = installs / f"{name}s"
    removed = _collect_pooled_generations(pool, name)
    for root in sorted(installs.glob(f"*/{name}")):
        if root.parent != pool and root.is_dir() and not root.is_symlink():
            removed.extend(_collect_root_generations(root))
    return removed


def _ensure_generation(
    name: str, root: Path, inputs: dict, build: Callable[[Path, Path], Path], *, record: dict, explicit: bool,
    executable: str | None = None, pool: Path | None = None,
) -> Path:
    """Select the generation whose inputs match, building one only when none does.

    Build at the final path: Windows launchers and scripts embed that path.
    The prior generation survives both successful replacement and failed builds.
    With ``pool``, the generation is shared by identity (``_ensure_pooled``).
    """
    from pm.filesystem import lock_fd, native
    from pm._uv import _toolchain  # noqa: TID251
    from pm.install import _refuse_lazy, lazy_installs_allowed
    from pm.lock import Lockfile, _write
    from pm import paths
    from pm.store import current_target

    lock = Lockfile(paths.lockfile_path())
    target = current_target()
    inputs = {**inputs, "python": lock.version("python"), "target": target,
              "artifacts": [item["sha256"] for item in lock.artifacts("python", target)]}

    def selected_python() -> Path | None:
        tools = _toolchain(realize=False)
        return tools[1].resolve() if tools is not None else None

    def identity(base_python: Path) -> str:
        # The same pinned artifact can live in different stores. A venv's
        # pyvenv.cfg keeps the original interpreter path, not just its version.
        # The store spells its root extended-length on Windows; the identity must not.
        return hashlib.sha256(json.dumps({**inputs, "interpreter": native(base_python)},
                                         sort_keys=True).encode()).hexdigest()

    def current(base_python: Path | None) -> Path | None:
        if base_python is None:
            return None
        selected = _selection(root)
        python = environment_python(name, root=root)
        if (selected.get("inputs") == identity(base_python) and python is not None
                and selected.get("pool") == (str(pool) if pool is not None else None)
                and (executable is None or _tool(python, executable) is not None)):
            if pool is not None:
                with contextlib.suppress(OSError):
                    (pool / selected["generation"] / _LAST_USED).touch()
            return python
        return None

    existing = current(selected_python())
    if existing is not None:
        if pool is not None:
            _collect_pool(pool, root, name, keep=_selection(root)["generation"])
        return existing
    if not explicit and not lazy_installs_allowed():
        raise _refuse_lazy(name, "isolated Python environment is missing or outdated")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".install.lock").open("a+b") as mutex:
        lock_fd(mutex.fileno(), wait=True)
        base_python = selected_python()
        existing = current(base_python)
        if existing is not None:
            return existing
        if base_python is None:
            tools = _toolchain(explicit=explicit)
            if tools is None:
                raise InstallError(name, "PM's pinned toolchain is unavailable")
            base_python = tools[1].resolve()
        if pool is not None:
            key = identity(base_python)
            python = _ensure_pooled(pool, key, build, base_python)
            _write(root / "active.json", {"generation": f"gen-{key[:32]}", "pool": str(pool),
                                           "inputs": key, **record})
            _collect_pool(pool, root, name, keep=f"gen-{key[:32]}", locked=True)
            return python
        generation = root / f"gen-{uuid.uuid4().hex}"
        generation.mkdir()
        try:
            python = build(generation, base_python)
            if executable is not None and _tool(python, executable) is None:
                raise InstallError(name, f"installed requirements do not provide {executable!r}")
            from pm.environments import flush_before_selecting
            flush_before_selecting()
            _write(root / "active.json", {"generation": generation.name,
                                           "inputs": identity(base_python), **record})
        except BaseException:
            shutil.rmtree(long_root(generation), ignore_errors=True)
            raise
    return python


def ensure_python_tool(
    name: str, requirements: Sequence[str], executable: str, *,
    root: Path | None = None, explicit: bool = False, timeout: int = 1800,
) -> Path:
    python = ensure_environment(name, requirements, root=root, explicit=explicit,
                                timeout=timeout, executable=executable)
    tool = _tool(python, executable)
    assert tool is not None  # Validated under the publication lock above.
    return tool
