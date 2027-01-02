"""Bounded, local-only credential discovery before a terminal command can produce output."""

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from itertools import islice
import os
from pathlib import Path
import shlex
import stat
from threading import Lock

from agent.credential_values import file_policy, parse_file_values, read_credential_file
from agent.file_safety import _BLOCKED_PROJECT_ENV_BASENAMES, is_project_env_basename
from agent.redact_command_segments import _command_segments
from agent.redact_secret_sources import bind_project_values, exact_file_forms
from agent.redaction.file_reads import file_read_operands
from hermes_constants import get_default_hermes_root, get_hermes_home, get_process_hermes_home, hermes_home_key
from home_retirement import on_retire
from terminal_backends.hosted_scope import hosted_scope

_MAX_DEPTH = 16
_MAX_FILES = 96
_MAX_CANDIDATES = 256
_MAX_FILE_BYTES = 256 << 10
_MAX_READ_BYTES = 4 << 20
_MAX_SCAN_ENTRIES = 256
_MAX_SESSIONS = 64
_MAX_VALUES = 512
_MAX_RETAINED_CHARS = 256 << 10


@dataclass
class _Session:
    # Path signatures contain no file contents. Values survive a cd, deletion or rotation.
    checked: OrderedDict[Path, tuple[int, ...]] = field(default_factory=OrderedDict)
    values: tuple[str, ...] = ()
    lock: Lock = field(default_factory=Lock)


_sessions: OrderedDict[tuple[str, str, str], _Session] = OrderedDict()
_lock = Lock()


def _get_session(home: str, scope: str, task: str) -> _Session:
    with _lock:
        entry = _sessions.setdefault((home, scope, task), _Session())
        _sessions.move_to_end((home, scope, task))
        if len(_sessions) > _MAX_SESSIONS:
            _sessions.popitem(last=False)
        return entry


def release_project_credentials(scope: str) -> None:
    _discard(hermes_home_key(), scope)


def _discard(home: str, scope: str | None = None) -> None:
    with _lock:
        for key in list(_sessions):
            if key[0] == home and (scope is None or key[1] == scope):
                del _sessions[key]


on_retire(_discard)


def _path(raw: str, base: Path) -> Path | None:
    if not raw or any(c in raw for c in "\0\n\r$`*?[]{}") or (raw.startswith("~") and not raw.startswith("~/")):
        return None
    path = Path.home() / raw[2:] if raw.startswith("~/") else Path(raw)
    return base / path


def _project_dirs(cwd: Path) -> list[Path]:
    """Use at most one Git worktree. Outside Git there is no authority to read ancestor files."""
    dirs = []
    for directory in (cwd, *cwd.parents[:_MAX_DEPTH]):
        dirs.append(directory)
        if (directory / ".git").exists():  # a directory or a worktree's pointer file
            return dirs
        if directory == Path.home() or directory == directory.parent:
            break
    return [cwd]


def _relative_paths(directory: Path, patterns: list[str], budget: list[int]):
    for pattern in patterns[:_MAX_FILES]:
        if not isinstance(pattern, str) or not pattern.startswith("./") or "**" in pattern or "\0" in pattern:
            continue
        rel = Path(pattern[2:])
        if rel.is_absolute() or ".." in rel.parts or not rel.name:
            continue
        try:
            parent = (directory / rel.parent).resolve()
        except (OSError, RuntimeError):
            continue
        if not parent.is_relative_to(directory):
            continue
        if not any(c in rel.name for c in "*?["):
            yield parent / rel.name
            continue
        if budget[0]:
            yield from _match_dir(parent, rel.name, budget)


def _match_dir(directory: Path, name: str, budget: list[int]):
    try:
        with os.scandir(directory) as entries:
            for entry in islice(entries, budget[0]):
                budget[0] -= 1
                if fnmatchcase(entry.name, name):
                    yield Path(entry.path)
    except OSError:
        return


def _command_paths(command: str, cwd: Path):
    """Static, direct file readers and literal cd targets. Never run or expand shell code."""
    if len(command) > 8192:
        return
    for segment in _command_segments(command, lines=True, shell_heredocs=False)[:32]:
        try:
            args = shlex.split(segment, comments=True)
        except ValueError:
            continue
        if not args:
            continue
        verb = args[0]
        if verb == "builtin" and len(args) > 1:
            args = args[1:]
            verb = args[0]
        if verb == "cd":
            operands = args[2:] if args[1:2] == ["--"] else args[1:]
            target = _path(operands[0], cwd) if len(operands) == 1 and not operands[0].startswith("-") else None
            if target is not None and target.is_dir():
                cwd = target.resolve()
                yield cwd, None
            continue
        # File operand detection also recognizes nested/remote read commands for output heuristics.
        # Discovery intentionally considers only direct local readers, not command strings or SSH.
        if Path(verb).name in {"bash", "sh", "ssh", "sudo", "docker", "podman", "kubectl", "git", "eval"}:
            continue
        if verb in {"source", "."}:
            words = args[1:2]
        elif Path(verb).name == "cut":
            words = args[1:]
        else:
            words = [word for operand_group in file_read_operands(segment) for word in operand_group]
        for word in words:
            path = _path(word, cwd)
            if path is not None and is_project_env_basename(path.name):
                yield cwd, path


def _discovery_paths(cwd: Path, command: str, patterns: list[str]):
    # Explicit file operands get first claim on the budget.
    discovered = list(_command_paths(command, cwd))
    for _, path in discovered:
        if path is not None:
            yield path
    seen = set()
    budget = [_MAX_SCAN_ENTRIES]
    for working in [cwd, *(p for p, path in discovered if path is None)]:
        for directory in _project_dirs(working):
            if directory in seen:
                continue
            seen.add(directory)
            yield from (directory / name for name in sorted(_BLOCKED_PROJECT_ENV_BASENAMES))
    for directory in sorted(seen, key=lambda p: (-len(p.parts), p)):
        yield from _relative_paths(directory, patterns, budget)


def _path_values(path: Path, entry: _Session, home: Path, foreign_root: Path, budget: list[int]) -> set[str]:
    # Resolve the parent to check the profile boundary, but never follow a final symlink.
    path = path.parent.resolve() / path.name
    if path.is_relative_to(foreign_root) and (not home.is_relative_to(foreign_root) or not path.is_relative_to(home)):
        return set()
    st = path.lstat()
    limit = min(_MAX_FILE_BYTES, budget[0])
    if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
        return set()
    signature = st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
    if entry.checked.get(path) == signature:
        return set()
    raw = read_credential_file(path, limit)
    budget[0] -= len(raw)
    if not raw or len(raw) > limit or b"\0" in raw:
        return set()
    values = set(parse_file_values(path, raw.decode("utf-8-sig")))
    entry.checked[path] = signature
    entry.checked.move_to_end(path)
    if len(entry.checked) > _MAX_FILES:
        entry.checked.popitem(last=False)
    return values


def _collect(entry: _Session, home: Path, cwd: Path, command: str, patterns: list[str]) -> tuple[str, ...]:
    root = get_default_hermes_root(home=home).resolve()
    foreign_root = root / "profiles" if root == home else root
    with entry.lock:
        previous = dict.fromkeys(entry.values)
        chars = sum(map(len, previous))
        budget = [_MAX_READ_BYTES]
        paths = islice(_discovery_paths(cwd, command, patterns), _MAX_CANDIDATES)
        for path in dict.fromkeys(paths):
            if budget[0] <= 0 or len(previous) >= _MAX_VALUES or chars >= _MAX_RETAINED_CHARS:
                break
            try:
                values = _path_values(path, entry, home, foreign_root, budget)
            except (OSError, ValueError, RecursionError, RuntimeError):
                continue
            for value in exact_file_forms(values):
                if value not in previous and chars + len(value) <= _MAX_RETAINED_CHARS and len(previous) < _MAX_VALUES:
                    previous[value] = None
                    chars += len(value)
        entry.values = tuple(sorted(previous, key=len, reverse=True))
        return entry.values


@contextmanager
def project_credentials(env, backend: str, cwd: str, command: str, scope: str, task: str, *, fallback=False):
    """Bind one command's values even when the stream is constructed on a different thread."""
    values = ()
    home = get_hermes_home()
    if backend == "local" and getattr(env, "uses_host_filesystem", False) is True and hosted_scope() is None:
        try:
            enabled, patterns = file_policy(home, launch=home == get_process_hermes_home())
            if enabled:
                # Use the same fallback path as the local backend, not the gateway process cwd.
                resolved, _ = env._usable_cwd(cwd) if fallback else (cwd, None)
                path = _path(resolved, Path(env.cwd))
                if path is not None and path.is_dir():
                    entry = _get_session(hermes_home_key(home), scope, task) if scope or task else _Session()
                    values = _collect(entry, home.resolve(), path.resolve(), command, patterns)
        except (AttributeError, OSError, TypeError, ValueError, RuntimeError):
            # Files can vanish while they are being discovered. Preserve the command's behavior.
            pass
    with bind_project_values(hermes_home_key(home), values):
        yield


def execute_with_project_credentials(env, backend, scope, task, command, **kwargs):
    with project_credentials(env, backend, kwargs["cwd"], command, scope, task, fallback=kwargs.get("allow_cwd_fallback")):
        return env.execute(command, **kwargs)
