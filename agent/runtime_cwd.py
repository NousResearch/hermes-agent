"""Single source of truth for the agent working directory.

`TERMINAL_CWD` is the runtime carrier for the configured working directory (`terminal.cwd`
is bridged to it once at gateway/cron startup; the local CLI leaves it unset and relies on
the launch dir). Reading it in one place keeps the system prompt, tool surfaces, and
context-file discovery agreeing on where the agent lives. Multi-session gateways can pin a
logical cwd via `_SESSION_CWD`.
"""

import logging
import os
import re
from contextvars import ContextVar, Token
from pathlib import Path
from typing import Any

from hermes_cli._startup_fast import project_root_str

logger = logging.getLogger(__name__)

_UNSET: Any = object()

_SESSION_CWD: ContextVar = ContextVar("HERMES_SESSION_CWD", default=_UNSET)

# The package/source root (<root>/agent/runtime_cwd.py). A backend launched from or
# self-spawned into this tree (desktop default) must never let an os.getcwd() fallback
# inject this repo's contributor AGENTS.md as project context.
_PACKAGE_ROOT = Path(project_root_str())

# Backends whose ``terminal.cwd`` names a path inside a container or remote host rather
# than the Hermes host filesystem. Canonical set shared with ``agent.prompt_builder`` so
# local cwd resolution and environment hints never drift apart.
REMOTE_TERMINAL_BACKENDS = frozenset({
    "docker", "modal", "daytona", "ssh", "vercel_sandbox", "managed_modal",
})

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _is_install_tree(p: Path) -> bool:
    """True only when ``p`` IS the package root or sits inside it — ancestors
    (a home dir containing the checkout) are legitimate workspaces."""
    try:
        p = p.resolve()
    except Exception:
        return False
    return p == _PACKAGE_ROOT or _PACKAGE_ROOT in p.parents


def set_session_cwd(cwd: str | None) -> Token:
    """Pin the logical cwd for the current context."""
    return _SESSION_CWD.set((cwd or "").strip())


def clear_session_cwd() -> None:
    _SESSION_CWD.set("")


def scoped_session_cwd() -> str:
    """Return the current session's declared cwd without local path validation.

    Remote and container paths may not exist on the Hermes host. Callers that only need
    logical workspace identity should preserve the declared value instead of resolving it.
    """
    value = _SESSION_CWD.get()
    return "" if value is _UNSET else str(value).strip()


def reset_session_cwd(token: Token) -> None:
    """Restore the logical cwd that was active before the matching ``set_session_cwd``."""
    _SESSION_CWD.reset(token)


def _scope_terminal_env_var(name: str, default: str = "") -> str:
    try:
        from terminal_backends.terminal_scope import terminal_env
    except ImportError:
        return os.environ.get(name, default)
    return terminal_env(name, default)


def scope_terminal_cwd() -> str:
    """Scope-aware TERMINAL_CWD value (may be empty) — every cwd consumer reads through this.

    Under gateway multiplexing the per-turn terminal scope carries the active profile's cwd;
    the process-global env var may hold another profile's. Only an ImportError falls back: an
    active refusal scope must raise, not silently resolve the launch profile's cwd.
    """
    return _scope_terminal_env_var("TERMINAL_CWD", "")


def _docker_mounts_host_cwd(raw: str) -> bool:
    """True when docker binds a host TERMINAL_CWD into the container.

    Mirrors ``gateway.session_policy.terminal_uses_host_cwd`` and
    ``tools.terminal_tool``'s Windows drive-path auto-mount so host workspaces
    stay resolvable while container-only paths stay quiet.
    """
    mounts = (_scope_terminal_env_var("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "") or "").strip().lower()
    return mounts in _TRUTHY_ENV or bool(_WINDOWS_DRIVE_RE.match(raw))


def _is_remote_terminal_backend(backend: str | None = None) -> bool:
    """True when the active terminal scope runs in a container or on a remote host."""
    if backend is None:
        backend = (_scope_terminal_env_var("TERMINAL_ENV", "local") or "local").strip().lower()
    if backend in REMOTE_TERMINAL_BACKENDS:
        return True
    if not backend or backend == "local":
        return False
    try:
        from agent.terminal_env_registry import provider_flag
    except ImportError:
        return False
    return bool(
        provider_flag(backend, "is_remote", False)
        or provider_flag(backend, "is_container", False)
    )


def _existing_dir(raw: str, label: str) -> Path | None:
    p = Path(raw).expanduser()
    if p.is_dir():
        return p
    logger.warning("%s does not exist: %s", label, raw)
    return None


def _resolve_configured_cwd(
    *, override_is_final: bool, include_session_override: bool = True,
) -> Path | None:
    """Session override, then TERMINAL_CWD; each validated as a real directory.

    ``override_is_final``: a set-but-missing session override yields None
    instead of falling through to TERMINAL_CWD.
    ``include_session_override``: skip a session cwd known to be a launch artifact
    while still consulting the active profile's TERMINAL_CWD.
    """
    if include_session_override:
        override = _SESSION_CWD.get()
        override = "" if override is _UNSET else str(override).strip()
        if override:
            p = _existing_dir(override, "configured working directory")
            if p is not None or override_is_final:
                return p
    raw = scope_terminal_cwd().strip()
    if not raw:
        return None
    backend = (_scope_terminal_env_var("TERMINAL_ENV", "local") or "local").strip().lower()
    if backend == "docker" and _docker_mounts_host_cwd(raw):
        p = Path(raw).expanduser()
        return p if p.is_dir() else None
    if _is_remote_terminal_backend(backend):
        return None
    return _existing_dir(raw, "TERMINAL_CWD")


def process_cwd() -> str:
    """``os.getcwd()``, or ``""`` when the process cwd is gone (deleted worktree/temp dir) or
    unreadable (macOS TCC). The one crash-proof process-cwd read every tool falls back through;
    other OSErrors still propagate so callers see the real problem."""
    try:
        return os.getcwd()
    except (FileNotFoundError, PermissionError):
        return ""


def resolve_agent_cwd() -> Path:
    """Configured cwd, else the launch dir (os.getcwd()'s OSError on a deleted cwd deliberately propagates)."""
    return _resolve_configured_cwd(override_is_final=False) or Path(os.getcwd())


def resolve_context_cwd(*, include_session_override: bool = True) -> Path | None:
    """Configured cwd for context-file discovery, or None (build_context_files_prompt then falls back to the
    launch dir). An existing configured path is honored verbatim — including the Hermes source tree, a
    legitimate workspace when developing Hermes; fallback-directory policy lives in the caller.

    Launch-artifact callers can skip the session override while still honoring the active profile's
    TERMINAL_CWD.
    """
    return _resolve_configured_cwd(
        override_is_final=True, include_session_override=include_session_override,
    )
