"""Python dependency operations executed by the isolated package manager.

Callers describe a dependency graph and its lifetime, never a uv command.
Only the private environment engine knows how to obtain or invoke uv.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
import errno
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

from pm.filesystem import long_root
from pm.package import InstallError

LOG = logging.getLogger(__name__)
_PROC_ROOT = Path("/proc")
_GENERATION_LEASE_FILE = ".lease"
_LEASE_HOOK_MODULE = "_hermes_env_lease"
_PERMISSION_ERRNOS = frozenset({errno.EACCES, errno.EPERM})

_LEASE_HOOK_SOURCE = '''\
"""Hold a shared generation lease for the lifetime of this interpreter process."""
from __future__ import annotations

import os
from pathlib import Path
import sys

_LEASE_HANDLE: int | None = None


def _acquire() -> None:
    global _LEASE_HANDLE
    if _LEASE_HANDLE is not None:
        return
    candidates = [Path(sys.prefix).parent / ".lease", Path(sys.prefix) / ".lease"]
    here = Path(__file__).resolve()
    for parent in list(here.parents)[:6]:
        candidates.append(parent / ".lease")
    lease = next((p for p in candidates if p.is_file() and not p.is_symlink()), None)
    if lease is None:
        return
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        class _Overlapped(ctypes.Structure):
            _fields_ = [
                ("Internal", ctypes.c_void_p),
                ("InternalHigh", ctypes.c_void_p),
                ("Offset", wintypes.DWORD),
                ("OffsetHigh", wintypes.DWORD),
                ("hEvent", wintypes.HANDLE),
            ]

        kernel32.LockFileEx.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
            wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_Overlapped),
        ]
        kernel32.LockFileEx.restype = wintypes.BOOL
        handle = kernel32.CreateFileW(str(lease), 0x80000000, 0x7, None, 3, 0x80, None)
        if handle == ctypes.c_void_p(-1).value:
            return
        ov = _Overlapped()
        if not kernel32.LockFileEx(handle, 0x1, 0, 1, 0, ctypes.byref(ov)):
            kernel32.CloseHandle(handle)
            return
        _LEASE_HANDLE = int(handle)
    else:
        import fcntl

        fd = os.open(lease, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BaseException:
            os.close(fd)
            return
        _LEASE_HANDLE = fd


try:
    _acquire()
except OSError:
    pass
'''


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
    if (not isinstance(record, dict) or not isinstance(record.get("generation"), str)
            or not re.fullmatch(r"gen-[0-9a-f]{32}", record["generation"])):
        raise InstallError("venv", f"invalid environment selection: {root}")
    return record


def environment_python(name: str, *, root: Path | None = None) -> Path | None:
    """Read the selected interpreter without acquiring tools or writing state."""
    root = _environment_root(name, root)
    selected = _selection(root)
    if not selected:
        return None
    environment = root / selected["generation"] / "venv"
    if not environment.resolve().is_relative_to(root.resolve()):
        raise InstallError(name, "selected environment escapes its root")
    python = _python(environment)
    return python if python.is_file() and (environment / "pyvenv.cfg").is_file() else None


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
    explicit: bool = False, timeout: int = 1800,
) -> Path:
    """Make an isolated environment of a project's LOCKED dependencies current.

    The project itself is not installed, and nothing reaches PM facts or the
    selected application generation: this serves side environments such as the
    test suite's. The identity covers the lock and manifest bytes, so any edit
    that can change the resolved set selects a fresh generation.
    """
    root = _environment_root(name, root)
    project = Path(project).absolute()
    extras, groups = sorted(set(extras)), sorted(set(groups))
    manifests = {}
    for manifest in ("pyproject.toml", "uv.lock"):
        try:
            manifests[manifest] = hashlib.sha256((project / manifest).read_bytes()).hexdigest()
        except FileNotFoundError as exc:
            raise InstallError("venv", f"locked project environment needs {project / manifest}") from exc

    def build(generation: Path, base_python: Path) -> Path:
        return build_environment(source=project, out=generation / "venv", python=base_python,
                                 env=env, extras=extras, groups=groups, no_install_project=True,
                                 frozen=True, explicit=explicit, timeout=timeout)

    return _ensure_generation(name, root, {"manifests": manifests, "extras": extras, "groups": groups},
                              build, record={"extras": extras, "groups": groups}, explicit=explicit)


def _ensure_generation(
    name: str, root: Path, inputs: dict, build: Callable[[Path, Path], Path], *, record: dict, explicit: bool,
    executable: str | None = None,
) -> Path:
    """Select the generation whose inputs match, building one only when none does.

    Build at the final path: Windows launchers and scripts embed that path.
    The prior generation survives both successful replacement and failed builds.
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
                and (executable is None or _tool(python, executable) is not None)):
            return python
        return None

    existing = current(selected_python())
    if existing is not None:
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
        generation = root / f"gen-{uuid.uuid4().hex}"
        generation.mkdir()
        try:
            python = build(generation, base_python)
            if executable is not None and _tool(python, executable) is None:
                raise InstallError(name, f"installed requirements do not provide {executable!r}")
            install_environment_lease(generation)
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


def install_environment_lease(generation: Path) -> Path:
    """Install a generation-level ``.lease`` file and venv startup ``.pth`` hook.

    Any Python process booting inside the generation's venv automatically holds
    a shared kernel lock on ``<generation>/.lease`` until exit (including
    symlinked ``venv/bin/python`` interpreters on macOS framework builds and
    cross-UID runners on Linux).
    """
    from pm.environments import site_packages

    lease = generation / _GENERATION_LEASE_FILE
    lease.write_bytes(b"")
    with suppress(OSError):
        lease.chmod(0o644)
    venv_dir = generation / "venv"
    venv_root = venv_dir if (venv_dir / "pyvenv.cfg").is_file() or venv_dir.is_dir() else generation
    if (venv_root / "pyvenv.cfg").is_file():
        site_dir = site_packages(venv_root)
        site_dir.mkdir(parents=True, exist_ok=True)
        (site_dir / f"{_LEASE_HOOK_MODULE}.py").write_text(_LEASE_HOOK_SOURCE, encoding="utf-8")
        (site_dir / f"{_LEASE_HOOK_MODULE}.pth").write_text(
            f"import {_LEASE_HOOK_MODULE}\n", encoding="utf-8",
        )
    return lease


def _windows_lease_held(lease: Path) -> bool | None:
    if sys.platform != "win32" or not lease.exists():
        return None
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    kernel32.LockFileEx.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_Overlapped),
    ]
    kernel32.LockFileEx.restype = wintypes.BOOL
    kernel32.UnlockFileEx.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, ctypes.POINTER(_Overlapped),
    ]
    kernel32.UnlockFileEx.restype = wintypes.BOOL
    handle = kernel32.CreateFileW(str(long_root(lease)), 0x80000000, 0x7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        err = ctypes.get_last_error()
        return None if err == 2 else True
    try:
        ov = _Overlapped()
        if not kernel32.LockFileEx(handle, 0x3, 0, 1, 0, ctypes.byref(ov)):
            return True
        kernel32.UnlockFileEx(handle, 0, 1, 0, ctypes.byref(ov))
        return False
    finally:
        kernel32.CloseHandle(handle)


def _generation_lease_held(generation: Path) -> bool | None:
    """``True`` if held or unreadable, ``False`` if ``.lease`` exists and is free, ``None`` if absent."""
    lease = generation / _GENERATION_LEASE_FILE
    if lease.is_symlink():
        return True
    if os.name == "nt":
        try:
            return _windows_lease_held(lease)
        except OSError:
            return True
    import fcntl

    try:
        fd = os.open(lease, os.O_RDONLY)
    except FileNotFoundError:
        return None
    except OSError:
        return True
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        with suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def _owned_privately_by_current_user(root: Path, entry: Path) -> bool:
    """Whether *root* and *entry* are owned by this POSIX UID and not world-writable."""
    geteuid = getattr(os, "geteuid", None)
    if geteuid is None:
        return True
    euid = geteuid()
    if euid == 0:
        return True
    try:
        for target in (root, entry):
            st = target.lstat()
            if st.st_uid != euid or (st.st_mode & 0o002) != 0:
                return False
    except OSError:
        return False
    return True


def _is_permission_denied(exc: OSError) -> bool:
    return isinstance(exc, PermissionError) or exc.errno in _PERMISSION_ERRNOS


def _proc_pid_is_kernel_or_exited(pid_dir: Path) -> bool:
    try:
        return (pid_dir / "cmdline").read_bytes() == b""
    except OSError as exc:
        if _is_permission_denied(exc):
            return False
        return not pid_dir.exists()


def _root_spellings(root: Path, root_resolved: Path) -> tuple[str, ...]:
    resolved_str = str(root_resolved)
    candidates = [resolved_str, os.path.abspath(root)]
    if sys.platform == "darwin":
        data_prefix = "/System/Volumes/Data"
        if resolved_str.startswith(data_prefix + "/"):
            candidates.append(resolved_str.removeprefix(data_prefix))
        elif resolved_str.startswith("/"):
            candidates.append(data_prefix + resolved_str)
    cleaned = [c.rstrip(os.sep) for c in candidates if c.rstrip(os.sep)]
    return tuple(dict.fromkeys(cleaned))


def _normalize_under_root(
    raw: str, root_resolved_str: str, root_spellings: tuple[str, ...],
) -> str | None:
    for base in root_spellings:
        if raw == base:
            return root_resolved_str
        if raw.startswith(base + os.sep):
            return root_resolved_str + raw[len(base):]
    return None


def _record_cmdline_token(
    token: str, root_resolved_str: str, root_spellings: tuple[str, ...], held: set[str],
) -> None:
    matched = _normalize_under_root(token, root_resolved_str, root_spellings)
    if matched is not None:
        held.add(matched)
        return
    if "gen-" not in token or not os.path.isabs(token):
        return
    path = Path(token)
    for resolver in (lambda p: p.parent.resolve() / p.name, lambda p: p.resolve()):
        try:
            candidate = str(resolver(path))
        except (OSError, RuntimeError, ValueError):
            continue
        matched = _normalize_under_root(candidate, root_resolved_str, root_spellings)
        if matched is not None:
            held.add(matched)
            return


def _scan_proc_fds(
    fd_dir: Path, root_str: str, root_spellings: tuple[str, ...], held: set[str],
) -> tuple[bool, bool]:
    try:
        fds = os.listdir(fd_dir)
    except OSError as exc:
        return False, _is_permission_denied(exc)
    denied = False
    for fd in fds:
        try:
            raw = os.readlink(fd_dir / fd).removesuffix(" (deleted)")
        except OSError as exc:
            denied = denied or _is_permission_denied(exc)
            continue
        matched = _normalize_under_root(raw, root_str, root_spellings)
        if matched is not None:
            held.add(matched)
    return True, denied


def _scan_proc_links(
    pid_dir: Path, root_str: str, root_spellings: tuple[str, ...], held: set[str],
) -> tuple[bool, bool]:
    readable = False
    denied = False
    for link_name in ("cwd", "exe"):
        try:
            raw = os.readlink(pid_dir / link_name).removesuffix(" (deleted)")
            readable = True
        except OSError as exc:
            denied = denied or _is_permission_denied(exc)
            continue
        matched = _normalize_under_root(raw, root_str, root_spellings)
        if matched is not None:
            held.add(matched)
    return readable, denied


def _scan_proc_maps(
    pid_dir: Path, root_str: str, root_spellings: tuple[str, ...], held: set[str],
) -> tuple[bool, bool]:
    try:
        maps_text = (pid_dir / "maps").read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        return False, _is_permission_denied(exc)
    if maps_text and any(base in maps_text for base in root_spellings):
        for line in maps_text.splitlines():
            parts = line.split(None, 5)
            if len(parts) == 6:
                matched = _normalize_under_root(
                    parts[5].removesuffix(" (deleted)"), root_str, root_spellings,
                )
                if matched is not None:
                    held.add(matched)
    return True, False


def _scan_proc_cmdline(
    pid_dir: Path, root_str: str, root_spellings: tuple[str, ...], held: set[str],
) -> bool:
    try:
        cmdline_bytes = (pid_dir / "cmdline").read_bytes()
    except OSError as exc:
        return _is_permission_denied(exc)
    if cmdline_bytes and (
        b"gen-" in cmdline_bytes
        or any(base.encode("utf-8", "surrogateescape") in cmdline_bytes for base in root_spellings)
    ):
        for raw_arg in cmdline_bytes.split(b"\0"):
            if raw_arg:
                _record_cmdline_token(os.fsdecode(raw_arg), root_str, root_spellings, held)
    return False


def _scan_proc_pid(
    pid_dir: Path,
    *,
    is_self: bool,
    root_str: str,
    root_spellings: tuple[str, ...],
    held: set[str],
) -> tuple[bool, bool]:
    fd_ok, fd_denied = _scan_proc_fds(pid_dir / "fd", root_str, root_spellings, held)
    link_ok, link_denied = _scan_proc_links(pid_dir, root_str, root_spellings, held)
    maps_ok, maps_denied = _scan_proc_maps(pid_dir, root_str, root_spellings, held)
    cmd_denied = False if is_self else _scan_proc_cmdline(pid_dir, root_str, root_spellings, held)
    readable = fd_ok or link_ok or maps_ok
    denied = fd_denied or link_denied or maps_denied or cmd_denied
    if denied and _proc_pid_is_kernel_or_exited(pid_dir):
        denied = False
    return readable, denied


def _proc_holder_targets_under(
    root_resolved: Path,
    root_spellings: tuple[str, ...],
    *,
    proc_root: Path = _PROC_ROOT,
) -> tuple[set[str], bool] | None:
    """Scan ``/proc/<pid>/{fd,cwd,exe,maps,cmdline}``; return ``(held, complete)`` or ``None``."""
    try:
        pids = [d for d in os.listdir(proc_root) if d.isdigit()]
    except OSError:
        return None
    if not pids:
        return None
    self_pid = str(os.getpid())
    if (proc_root / self_pid).exists():
        try:
            os.listdir(proc_root / self_pid / "fd")
        except OSError:
            return None

    root_str = str(root_resolved)
    held: set[str] = set()
    inspected = 0
    complete = True
    for pid in pids:
        readable, denied = _scan_proc_pid(
            proc_root / pid,
            is_self=(pid == self_pid),
            root_str=root_str,
            root_spellings=root_spellings,
            held=held,
        )
        if readable:
            inspected += 1
        if denied:
            complete = False
    return (held, complete) if inspected > 0 else None


def _resolve_posix_tool(name: str, known_dirs: tuple[str, ...]) -> str | None:
    try:
        from hermes_platform.resolver import locate_command
    except ModuleNotFoundError as exc:
        if exc.name != "hermes_platform" and not "hermes_platform".startswith(f"{exc.name}."):
            raise
    else:
        resolved = locate_command(name, known_dirs=known_dirs)
        return resolved.command[0] if resolved.found else None
    for directory in known_dirs:
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _add_ps_holder_targets(
    root_resolved_str: str,
    root_spellings: tuple[str, ...],
    held: set[str],
) -> None:
    """Supplement ``lsof`` with ``ps`` command lines so symlinked venv entrypoints count."""
    ps_bin = _resolve_posix_tool("ps", ("/bin", "/usr/bin"))
    if ps_bin is None:
        return
    try:
        out = subprocess.run(
            [ps_bin, "-A", "-ww", "-opid=", "-ocommand="],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return
    if out.returncode != 0:
        return
    self_pid = str(os.getpid())
    patterns = [
        re.compile(re.escape(base + os.sep) + r"(gen-[0-9a-f]{32})(?=$|[\s/\"'])")
        for base in root_spellings
    ]
    for line in out.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or parts[0] == self_pid or "gen-" not in parts[1]:
            continue
        command = parts[1]
        matched_line = False
        for pattern in patterns:
            for match in pattern.finditer(command):
                held.add(root_resolved_str + os.sep + match.group(1))
                matched_line = True
        if not matched_line:
            for token in command.split():
                if "gen-" in token:
                    _record_cmdline_token(token, root_resolved_str, root_spellings, held)


def _lsof_holder_targets_under(
    root_resolved: Path,
    root_spellings: tuple[str, ...],
) -> set[str] | None:
    """Scan open FDs, ``cwd``, ``txt`` and mmap regions via ``lsof`` on POSIX hosts without ``/proc``."""
    lsof = _resolve_posix_tool("lsof", ("/usr/sbin", "/usr/bin"))
    if lsof is None:
        return None
    try:
        out = subprocess.run(
            [lsof, "-n", "-P", "-F", "pn"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode not in (0, 1):
        return None

    root_str = str(root_resolved)
    self_tag = f"p{os.getpid()}"
    saw_self = False
    saw_pathname = False
    held: set[str] = set()
    for line in out.stdout.splitlines():
        if line == self_tag:
            saw_self = True
        elif line.startswith("n"):
            raw = line[1:]
            if raw.startswith("/"):
                saw_pathname = True
            matched = _normalize_under_root(raw, root_str, root_spellings)
            if matched is not None:
                held.add(matched)
    if not saw_pathname or (out.returncode == 1 and not saw_self):
        return None

    _add_ps_holder_targets(root_str, root_spellings, held)
    return held


def _probe_live_holders(
    root_resolved: Path,
    *,
    root: Path | None = None,
    proc_root: Path | None = None,
) -> tuple[set[str], bool] | None:
    """Return ``(held_paths, scan_complete)`` under *root_resolved*, or ``None`` if probing fails."""
    if os.name == "nt":
        return set(), True
    spellings = _root_spellings(root or root_resolved, root_resolved)
    active_proc = _PROC_ROOT if proc_root is None else proc_root
    if (active_proc / "self" / "fd").is_dir():
        return _proc_holder_targets_under(root_resolved, spellings, proc_root=active_proc)
    lsof_held = _lsof_holder_targets_under(root_resolved, spellings)
    if lsof_held is None:
        return None
    geteuid = getattr(os, "geteuid", None)
    return lsof_held, (geteuid is None or geteuid() == 0)


def _open_fd_targets_under(
    root_resolved: Path,
    *,
    root: Path | None = None,
    proc_root: Path | None = None,
) -> set[str] | None:
    """Resolved paths under *root_resolved* held by live processes, or ``None`` if probing fails."""
    probed = _probe_live_holders(root_resolved, root=root, proc_root=proc_root)
    return None if probed is None else probed[0]


def collect_environment_generations(
    root: Path, *, min_age_seconds: float = 86400,
) -> list[Path]:
    """Remove superseded ``gen-<hex32>`` side/test-environment directories under *root*.

    Preserves the generation named in ``active.json``, generations younger than
    *min_age_seconds*, the generation running the current interpreter, any
    generation holding an active ``.lease`` kernel lock, and any generation
    referenced by a live process (open file descriptor, working directory,
    executable, or memory-mapped file). Fails closed when ``.install.lock`` is
    held, ``active.json`` is missing/invalid, live-holder probing fails, or
    unreadable ``/proc`` entries prevent proving a generation is unused.
    """
    from pm.filesystem import lock_fd

    removed: list[Path] = []
    if not root.is_dir() or root.is_symlink():
        return removed
    try:
        mutex = (root / ".install.lock").open("a+b")
    except OSError:
        return removed
    with mutex:
        if not lock_fd(mutex.fileno(), wait=False):
            return removed
        try:
            selected = _selection(root).get("generation")
        except InstallError:
            return removed
        if not selected:
            return removed
        root_resolved = root.resolve()
        root_str = str(root_resolved)
        root_prefix = root_str + os.sep
        probed = _probe_live_holders(root_resolved, root=root)
        if probed is None:
            LOG.warning(
                "cannot inspect live environment holders under %s; skipping generation collection",
                root_resolved,
            )
            return removed
        held_targets, holders_complete = probed
        raw_prefix = os.path.abspath(sys.prefix)
        active_prefix: Path | None = None
        if raw_prefix == root_str or raw_prefix.startswith(root_prefix):
            try:
                active_prefix = Path(raw_prefix).resolve()
            except OSError:
                active_prefix = Path(raw_prefix)
        now = time.time()
        for entry in sorted(root.iterdir()):
            if entry.is_symlink() or not entry.is_dir():
                continue
            if not re.fullmatch(r"gen-[0-9a-f]{32}", entry.name) or entry.name == selected:
                continue
            try:
                newest_mt = entry.stat().st_mtime
                venv_dir = entry / "venv"
                if venv_dir.exists() and not venv_dir.is_symlink():
                    newest_mt = max(newest_mt, venv_dir.stat().st_mtime)
            except OSError:
                continue
            if now - newest_mt < min_age_seconds:
                continue
            gen_resolved = entry.resolve()
            if active_prefix is not None and (
                active_prefix == gen_resolved or active_prefix.is_relative_to(gen_resolved)
            ):
                continue
            lease_state = _generation_lease_held(entry)
            if lease_state is True:
                continue
            gen_str = str(gen_resolved)
            gen_prefix = gen_str + os.sep
            if any(h == gen_str or h.startswith(gen_prefix) for h in held_targets):
                continue
            if not holders_complete and (
                lease_state is None or not _owned_privately_by_current_user(root, entry)
            ):
                LOG.warning(
                    "skipping environment generation %s: unreadable process entries prevent proving it is unused",
                    entry,
                )
                continue
            try:
                shutil.rmtree(long_root(entry))
            except OSError as exc:
                LOG.warning("failed to remove superseded environment generation %s: %s", entry, exc)
                continue
            removed.append(entry)
    return removed
