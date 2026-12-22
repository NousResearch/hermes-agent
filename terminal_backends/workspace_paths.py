"""Path resolution for the file tools: task-aware base dir, ``~`` expansion, workspace-divergence warning.

Core invariant: the base directory anchoring relative paths is ALWAYS absolute
and derived from the task's terminal cwd, never from the process cwd unless no
other anchor exists (a relative/sentinel ``TERMINAL_CWD`` would silently anchor
edits to the agent process cwd, e.g. the main repo during a worktree session).
"""

import logging
import os
import posixpath
import sys
import time
from contextlib import suppress
from pathlib import Path, PurePosixPath

from agent.file_safety import names_network_share
from agent.runtime_cwd import process_cwd
from agent.runtime_self_protection import split_entry
from terminal_backends.config import _is_container_backend

logger = logging.getLogger(__name__)

# ``TERMINAL_CWD`` values that mean "not configured" ("." from a stale config;
# "auto"/"cwd" are wizard placeholders). gateway/run.py sanitizes the same set.
_TERMINAL_CWD_SENTINELS = frozenset({"", ".", "./", "auto", "cwd"})
# Backend name inferred from the live environment's class name (first match wins).
_ENV_CLASS_NAME_HINTS = ("local", "ssh", "docker", "modal", "daytona")
# Container task id -> monotonic time of the last failed environment bring-up in path resolution (an SSH
# home, or a plugin sandbox's ``~`` home).
_SSH_HOME_RETRY_AFTER = 30.0
_ssh_home_failed_at: dict[str, float] = {}


def _expand_tilde(path: str, task_id: str = "default") -> str:
    """Expand ``~`` using the effective profile home (``get_subprocess_home``) so
    gateway/cron runs, whose process HOME may differ, agree with interactive CLI sessions.

    This mirrors ``hermes_constants.get_subprocess_home()`` so that ``~`` resolves consistently regardless
    of whether the tool runs interactively or inside a gateway-driven cron job (#48552).
    """
    if not path or "~" not in path:
        return path
    from terminal_backends.hosted_scope import hosted_scope
    if hosted_scope() is not None:
        return _expand_sandbox_tilde(path, task_id)
    try:
        from hermes_constants import get_subprocess_home

        home = get_subprocess_home()
    except Exception:
        home = None
    if home and (path == "~" or path.startswith("~/")):
        return home if path == "~" else os.path.join(home, path[2:])
    return os.path.expanduser(path)


def _expand_sandbox_tilde(path: str, task_id: str = "default") -> str:
    """``~`` of a hosted path: the home the agent's sandbox declared (``plugin_sandbox_home``), never this host's
    HOME, profile home or passwd database. Raises ``ValueError`` for ``~user`` and when the sandbox declared none."""
    if not path.startswith("~"):
        return path
    if path != "~" and not path.startswith("~/"):
        raise ValueError(f"Cannot resolve {path!r} in the sandbox: '~user' paths are not supported. "
                         "Pass an absolute path.")
    from terminal_backends.config import plugin_sandbox_home
    env = _live_or_started_env(task_id)  # the caller's sandbox, as its own call would bring it up
    home = plugin_sandbox_home(env) if env is not None else None
    if home is None:
        raise ValueError(f"Cannot resolve {path!r}: the sandbox declared no home directory. Pass an absolute path.")
    return home + path[1:]


def _hosted_tilde(path: str, task_id: str = "default") -> str:
    """*path* with a hosted ``~`` expanded against the sandbox's home, for a tool that sends the path as given;
    unchanged outside a hosted scope."""
    from terminal_backends.hosted_scope import hosted_scope
    return _expand_sandbox_tilde(path, task_id) if path and hosted_scope() is not None else path


def _device_route(task_id: str):
    """The user's-computer route of a ``device`` task (its paths are that computer's), else None."""
    from tools.user_device.binding import env_route_for_task  # health: allow PLC0415 -- lazy like every tools.* import here
    return env_route_for_task(task_id)


def _bound_env_type(task_id: str) -> str | None:
    from tools.terminal_tool import resolve_task_overrides  # health: allow PLC0415 -- lazy like every tools.* import here
    from terminal_backends.backends import bound_env_type  # health: allow PLC0415 -- backends imports the tools layer
    return bound_env_type(resolve_task_overrides(task_id))


def _terminal_env_type_for_task(task_id: str = "default") -> str:
    """Best-effort terminal backend type for path-resolution decisions. A cached env counts only
    when the task's calls may run in it (``_cached_env_on_backend``): one another terminal policy
    left under the key must not make an ssh task's paths resolve, or be read, on this host."""
    if bound := _bound_env_type(task_id):
        return bound  # another machine's backend (``device``), whatever this host's config says
    try:
        from tools.terminal_tool import (
            _cached_env_on_backend, _env_lock, _get_env_config, _planned_backends,
            _resolve_container_task_id)

        from terminal_backends.hosted_scope import hosted_scope
        try:
            container_key = _resolve_container_task_id(task_id)
        except Exception:
            container_key = task_id
        backends = _planned_backends(task_id)
        with _env_lock:
            env = _cached_env_on_backend(container_key, backends)
            if env is None and hosted_scope() is None:  # a raw task id may name another agent's sandbox
                env = _cached_env_on_backend(task_id, backends)
        if env is not None:
            name = env.__class__.__name__.lower()
            hint = next((h for h in _ENV_CLASS_NAME_HINTS if h in name), None)
            stamped = getattr(env, "_hermes_backend_name", None)
            if hint:
                return hint
            if isinstance(stamped, str) and stamped:
                return stamped
        return str(_get_env_config().get("env_type") or os.getenv("TERMINAL_ENV") or "local").lower()
    except Exception:
        return str(os.getenv("TERMINAL_ENV") or "local").lower()


def _uses_container_paths(task_id: str = "default") -> bool:
    from terminal_backends.hosted_scope import hosted_scope
    if hosted_scope() is not None:
        return True  # a hosted agent's paths name its sandbox: never anchored or dereferenced on this host
    # Another machine's paths (``device``) are never anchored or dereferenced here either.
    return _bound_env_type(task_id) is not None or _is_container_backend(_terminal_env_type_for_task(task_id))


def container_backend_for_task(task_id: str = "default") -> str | None:
    """The task's backend name when its file paths belong to a container, else None."""
    return _terminal_env_type_for_task(task_id) if _uses_container_paths(task_id) else None


def _normalize_without_host_deref(path: str | Path | PurePosixPath) -> PurePosixPath:
    """Normalize path syntax without following host symlinks: container paths are
    meaningful inside the sandbox, and a host-side ``/workspace`` symlink must not rewrite them."""
    return PurePosixPath(posixpath.normpath(str(path)))


def _sentinel_free_abs_cwd(raw: str | None, task_id: str = "default") -> str | None:
    """Return *raw* expanded when it is a non-sentinel ABSOLUTE anchor, else ``None``
    (a relative anchor is exactly the ambiguity that misroutes worktree edits)."""
    raw = str(raw or "").strip()
    if raw.lower() in _TERMINAL_CWD_SENTINELS:
        return None
    try:
        expanded = _expand_tilde(raw, task_id)
    except ValueError:
        from terminal_backends.hosted_scope import hosted_scope
        if hosted_scope() is None:
            raise
        return None  # a hosted ``~`` the sandbox gives no meaning to anchors nothing
    return expanded if os.path.isabs(expanded) else None


def _configured_terminal_cwd(task_id: str = "default") -> str | None:
    """Return ``$TERMINAL_CWD`` only when it names a real (absolute, non-sentinel) anchor.
    Scope-aware: under gateway multiplexing the routed profile's cwd lives in the per-turn scope.
    A hosted scope gets the terminal config's sanitized cwd (``_container_default_cwd``), the directory its terminal
    commands start in, never the raw value the config may have discarded."""
    # See #68559.
    from agent.runtime_cwd import scope_terminal_cwd
    from terminal_backends.hosted_scope import hosted_scope

    if hosted_scope() is not None:
        return _container_default_cwd(task_id)

    return _sentinel_free_abs_cwd(scope_terminal_cwd() or None, task_id)


def _registered_task_cwd_override(task_id: str = "default") -> str | None:
    """Return a registered cwd override keyed by the RAW task id, when available.

    ``terminal_tool`` collapses CWD-only overrides to the shared ``"default"``
    env, but the cwd value stays keyed by the raw session id.
    """
    try:
        from tools.terminal_tool import resolve_task_overrides

        overrides = resolve_task_overrides(task_id)
    except Exception:
        return None

    return _sentinel_free_abs_cwd(overrides.get("cwd"), task_id)


def _authoritative_workspace_root(task_id: str = "default") -> str | None:
    """Best-effort absolute workspace root, or ``None`` when no reliable anchor exists.

    Order: (1) the session's own cwd record (per-session, so one session's
    ``cd`` never leaks into another); (2) a registered raw-keyed cwd override
    (TUI/Desktop/ACP); (3) a sentinel-free absolute ``$TERMINAL_CWD``.
    """
    try:
        from tools.terminal_tool import tool_session_cwd  # health: allow PLC0415 -- lazy like every tools.* import here

        recorded = tool_session_cwd(task_id)
    except Exception:
        recorded = None
    from terminal_backends.hosted_scope import hosted_scope
    if recorded and str(recorded).strip().startswith("~") and hosted_scope() is not None:
        recorded = _sentinel_free_abs_cwd(recorded, task_id)  # the sandbox's home, or no anchor
    return recorded or _registered_task_cwd_override(task_id) or _configured_terminal_cwd(task_id)


def _host_text(text: str, container_paths: bool, task_id: str = "default") -> str:
    """Expand ``~``; on host backends also translate Git Bash ``/c/Users/...`` drive
    paths before Path sees them. Container/WSL Linux paths are never rewritten."""
    if not container_paths:
        from terminal_backends.local import _msys_to_windows_path

        text = _msys_to_windows_path(text)
    return _expand_tilde(text, task_id)


def _anchor(text: str, base, container_paths: bool) -> Path | PurePosixPath:
    """Return *text* as an absolute, normalized path, joining it onto ``base()`` when
    relative. Container: pure-posix, no host deref. Host: resolve() (win32: ntpath normpath)."""
    if container_paths:
        if not posixpath.isabs(text):
            text = posixpath.join(str(base()), text)
        return _normalize_without_host_deref(text)
    if sys.platform == "win32":
        import ntpath

        if not ntpath.isabs(text):
            text = ntpath.join(str(base()), text)
        return Path(ntpath.normpath(text))
    p = Path(text)
    if not p.is_absolute():
        p = Path(base()) / p
    return p.resolve()


def _ssh_remote_anchor(task_id: str) -> str:
    """Working directory on the SSH target, read RAW: ``_authoritative_workspace_root``
    expands ``~`` on the Hermes host, which names a directory the remote does not have.

    Same precedence (session record, registered override, ``$TERMINAL_CWD``); a
    value that is neither ``~``-prefixed nor POSIX-absolute (a Windows or relative
    host path) is skipped. ``coerce_ssh_remote_cwd`` maps the host subprocess home back to ``~``.
    """
    from agent.runtime_cwd import scope_terminal_cwd
    from tools.terminal_tool import resolve_task_overrides, tool_session_cwd  # health: allow PLC0415 -- lazy like every tools.* import here
    from terminal_backends.config import coerce_ssh_remote_cwd

    for raw in (tool_session_cwd(task_id), resolve_task_overrides(task_id).get("cwd"), scope_terminal_cwd()):
        text = str(raw or "").strip()
        if text.lower() not in _TERMINAL_CWD_SENTINELS and (text.startswith("~") or posixpath.isabs(text)):
            return coerce_ssh_remote_cwd(text, "ssh")
    return "~"


def _live_or_started_env(task_id: str):
    """The task's live terminal environment, else one brought up through the file tools' own creator. A failed
    bring-up is remembered briefly, so one tool call's several path resolutions don't each wait out the
    backend's connect timeout; the tool's own backend call reports the error."""
    from tools.builtin.files.tool import _get_file_ops
    from tools.terminal_tool import _resolve_container_task_id
    from terminal_backends.lifecycle import get_active_env

    key = _resolve_container_task_id(task_id)
    env = get_active_env(task_id)
    if env is None:
        if time.monotonic() - _ssh_home_failed_at.get(key, float("-inf")) < _SSH_HOME_RETRY_AFTER:
            return None
        try:
            env = _get_file_ops(task_id).env
        except Exception:  # health: allow BLE001 -- any backend's connect failure; the tool's own call reports it
            _ssh_home_failed_at[key] = time.monotonic()
            return None
    _ssh_home_failed_at.pop(key, None)
    return env


def _ssh_remote_home(task_id: str) -> str | None:
    """The SSH user's home as detected at connect (``echo $HOME``), else None.

    Brings the environment up through the file tools' own creator (same cwd
    and cache as the call that follows) when none is live: they resolve before
    touching the backend, and a first call keyed ``~/x`` while later ones key
    ``/home/u/x`` splits read tracking and staleness checks for one file. A
    failed bring-up is remembered briefly so one tool call's several
    resolutions don't each wait out the SSH connect timeout; the tool's own
    backend call reports the error.
    """
    env = _live_or_started_env(task_id)
    if env is None:
        return None
    # A guessed /home/<user> (``echo $HOME`` failed) must not stand in for the real home.
    home = getattr(env, "_remote_home", None) if getattr(env, "_remote_home_detected", False) else None
    return home if isinstance(home, str) and posixpath.isabs(home) else None


def _resolve_ssh_path(filepath: str, task_id: str) -> PurePosixPath:
    """Resolve *filepath* in the SSH target's namespace, never via the Hermes host
    (``Path.resolve()`` and ``get_subprocess_home()`` both name host directories).

    ``~`` becomes the remote home once the live environment has detected it, so the
    result is absolute and the write guards see the real target. Before that it stays
    ``~``-prefixed for the remote shell; ``~user`` always does.
    """
    text = str(filepath or "").strip()
    if not text.startswith("~") and not posixpath.isabs(text):
        text = posixpath.join(_ssh_remote_anchor(task_id), text)
    if text == "~" or text.startswith("~/"):
        home = _ssh_remote_home(task_id)
        text = home + text[1:] if home else text
    if not text.startswith("~"):
        return _normalize_without_host_deref(text)
    head, _, tail = text.partition("/")
    tail = posixpath.normpath(tail) if tail else "."
    return PurePosixPath(head if tail == "." else f"{head}/{tail}")


def _ssh_path_escapes_home(resolved: str) -> bool:
    """True for a still-``~``-relative SSH path that climbs above ``~``: its absolute
    target is unknown until the remote home is, so no path guard can classify it."""
    tail = resolved.partition("/")[2] if resolved.startswith("~") else ""
    return tail == ".." or tail.startswith("../")


def _resolve_base_dir(
    task_id: str = "default", *, container_paths: bool | None = None) -> Path | PurePosixPath:
    """Return the ABSOLUTE base directory for resolving relative paths:
    ``_authoritative_workspace_root``, else the process cwd as a last resort.

    SSH resolves in the remote namespace (callers passing *container_paths* have
    already ruled SSH out).
    """
    if container_paths is None:
        if _terminal_env_type_for_task(task_id) == "ssh":
            return _resolve_ssh_path(".", task_id)
        container_paths = _uses_container_paths(task_id)
    root = _authoritative_workspace_root(task_id) or (_container_default_cwd(task_id) if container_paths else None)
    from terminal_backends.hosted_scope import hosted_scope
    if hosted_scope() is not None:
        # The process cwd is this host's directory, never the sandbox's: with no absolute in-sandbox anchor a
        # relative path has nothing to resolve against.
        text = _host_text(root, container_paths, task_id) if root else ""
        if not posixpath.isabs(text):
            raise ValueError("Cannot resolve a relative path: the sandbox's working directory is not known. "
                             "Pass an absolute path.")
        return _anchor(text, os.getcwd, container_paths)
    # A backend's relative cwd is anchored to the process cwd once, here; a deleted process
    # cwd (removed worktree) falls back to home, like the terminal tool's _safe_getcwd.
    def _cwd() -> str:
        return process_cwd() or os.path.expanduser("~")
    return _anchor(_host_text(root or _cwd(), container_paths, task_id), _cwd, container_paths)


def _container_default_cwd(task_id: str = "default") -> str | None:
    """A container backend's configured working directory (already sanitized to the backend default) when the
    session recorded none: the cwd its terminal commands start in (``_resolve_command_cwd``'s default). The process
    cwd is a host directory (``/opt/data`` in the Docker image) the sandbox does not have. The live env's cwd is NOT
    used: a shared env's cwd is wherever ANOTHER session last ``cd``'d."""
    try:
        from tools.terminal_tool import _get_env_config

        cwd = _get_env_config().get("cwd")
        if cwd == "~":
            # A plugin backend's sandbox home is known once its environment connects: bring it up as the
            # call that follows would, and use the home THAT environment resolved. When it can't connect,
            # relative paths fall back to the process cwd below; the file operation itself then fails on
            # the same connection, so nothing is read or written on the host.
            from terminal_backends.config import plugin_sandbox_home

            env = _live_or_started_env(task_id)
            cwd = plugin_sandbox_home(env) if env is not None else None
        if isinstance(cwd, str) and posixpath.isabs(cwd):
            return cwd
    except Exception:
        # Path resolution must not fail on a broken terminal config; the caller falls back to the process cwd.
        logger.debug("container default cwd unavailable for task %s", task_id, exc_info=True)
    return None


def _resolve_path_for_task(filepath: str, task_id: str = "default") -> Path | PurePosixPath:
    """Resolve *filepath* against the task's absolute base directory
    (absolute inputs are returned resolved-but-unanchored)."""
    if _terminal_env_type_for_task(task_id) == "ssh":
        return _resolve_ssh_path(filepath, task_id)
    if (route := _device_route(task_id)) is not None:
        from tools.terminal_tool import tool_session_cwd  # health: allow PLC0415 -- lazy like every tools.* import here
        from tools.user_device.paths import device_path  # health: allow PLC0415 -- lazy like every tools.* import here
        return device_path(filepath, route.descriptor, tool_session_cwd(task_id))
    container_paths = _uses_container_paths(task_id)
    return _anchor(_host_text(filepath, container_paths, task_id),
                   lambda: _resolve_base_dir(task_id, container_paths=container_paths), container_paths)


def lookup_contacts_share(filepath: str, task_id: str = "default", *, args: object = None,
                          windows: bool = os.name == "nt") -> bool:
    """Whether looking *filepath* up on this Windows host would contact a network share, for a task whose files
    live on another backend: this host's own ``~`` or project folder can be on one. Text only. The local backend
    keeps its shares; a hosted path is never looked up here. Callers around the tool pass its ``args``: a
    ``device`` call runs on that machine, whatever the task's backend."""
    from terminal_backends.hosted_scope import hosted_scope  # health: allow PLC0415 -- lazy like every hosted_scope import here
    from tools.user_device.descriptor import remote_device_name  # health: allow PLC0415 -- lazy like every tools.* import here
    if not windows or hosted_scope() is not None:
        return False
    if not remote_device_name(args) and _terminal_env_type_for_task(task_id) == "local":
        return False
    if names_network_share(_expand_tilde(filepath, task_id)):
        return True
    with suppress(OSError, ValueError, RuntimeError):  # unresolvable: the tool reports it
        return names_network_share(str(_resolve_path_for_task(filepath, task_id)))  # a ``//`` working directory
    return False


def network_share_error(filepath: str, task_id: str = "default", *, verb: str = "Access", args: object = None,
                        windows: bool = os.name == "nt") -> str | None:
    """Refuse a network share on a Windows host whose task files live on another backend. The host's
    device check and denylists follow links, which would contact the server for a path only the
    backend should open. A path that is a share only through this host's home or project folder is
    judged where the backend opens it; a check that still looks it up here asks ``lookup_contacts_share``."""
    from tools.user_device.descriptor import remote_device_name  # health: allow PLC0415 -- lazy like every tools.* import here
    if not lookup_contacts_share(filepath, task_id, args=args, windows=windows):
        return None
    backend = remote_device_name(args)
    if not names_network_share(filepath.removeprefix("~/")):  # joining ``~///server/share`` onto a home drops the home
        if backend:
            return None  # before dispatch: that machine's folder and home are only known to the tool itself
        if _terminal_env_type_for_task(task_id) == "ssh" or _device_route(task_id) is not None:
            with suppress(OSError, ValueError, RuntimeError):
                resolved = str(_resolve_path_for_task(filepath, task_id))
                if not resolved.startswith("~") and not names_network_share(resolved):  # ``~``: remote home unknown
                    return None
    return (f"{verb} denied: '{filepath}' names a network share, and this session's files are in the "
            f"{backend or _terminal_env_type_for_task(task_id)} backend. Use the file's path there, starting with a single slash.")


def _resolve_entry_for_task(filepath: str, task_id: str = "default") -> Path | PurePosixPath:
    """``_resolve_path_for_task`` for an operation on the directory entry itself (delete,
    rename): the parent is resolved, but a symlink in the last component is kept, since
    resolving it aims the operation at the file the link points to."""
    parent, name = split_entry(filepath)
    if name in ("", ".", "..") or (not parent and name.startswith("~")):
        return _resolve_path_for_task(filepath, task_id)
    return _resolve_path_for_task(parent or ".", task_id) / name



def _path_resolution_warning(filepath: str, resolved: Path | PurePosixPath, task_id: str = "default") -> str | None:
    """Warn when a RELATIVE path resolved OUTSIDE the task's workspace root (the
    edit is about to land in a different checkout than the terminal's cwd).
    ``None`` for absolute paths, an unknown root, or a path under the root.
    SSH compares in the remote namespace, as ``_resolve_path_for_task`` resolved it."""
    try:
        if _device_route(task_id) is not None:
            return None  # resolved against the device task's own directory, its only workspace
        if _terminal_env_type_for_task(task_id) == "ssh":
            if filepath.startswith("~") or posixpath.isabs(filepath):
                return None
            root = _resolve_ssh_path(".", task_id)
        else:
            if Path(_expand_tilde(filepath, task_id)).is_absolute():
                return None
            workspace_root = _authoritative_workspace_root(task_id)
            if not workspace_root:
                return None
            if _uses_container_paths(task_id):
                root = _normalize_without_host_deref(Path(_expand_tilde(workspace_root, task_id)))
            else:
                root = Path(_expand_tilde(workspace_root)).resolve()
        if resolved.is_relative_to(root):
            return None
        return (
            f"Relative path {filepath!r} resolved to {str(resolved)!r}, which is "
            f"OUTSIDE the active workspace ({str(root)!r}). The edit will land in "
            f"a different directory than the terminal's cwd. If this is not "
            f"intended (e.g. a git-worktree session writing into the main "
            f"checkout), pass an absolute path under the workspace instead.")
    except Exception:
        return None
