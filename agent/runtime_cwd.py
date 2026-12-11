"""Single source of truth for the agent working directory.

`TERMINAL_CWD` is the runtime carrier for the configured working directory (`terminal.cwd`
is bridged to it once at gateway/cron startup; the local CLI leaves it unset and relies on
the launch dir). Reading it in one place keeps the system prompt, tool surfaces, and
context-file discovery agreeing on where the agent lives. Multi-session gateways can pin a
logical cwd via `_SESSION_CWD`.
"""

import logging
import os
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


def scope_terminal_cwd() -> str:
    """Scope-aware TERMINAL_CWD value (may be empty) — every cwd consumer reads through this.

    Under gateway multiplexing the per-turn terminal scope carries the active profile's cwd;
    the process-global env var may hold another profile's. Only an ImportError falls back: an
    active refusal scope must raise, not silently resolve the launch profile's cwd.
    """
    try:
        from terminal_backends.terminal_scope import terminal_env
    except ImportError:
        return os.environ.get("TERMINAL_CWD", "")
    return terminal_env("TERMINAL_CWD", "")


def _existing_dir(raw: str, label: str) -> Path | None:
    p = Path(raw).expanduser()
    if p.is_dir():
        return p
    logger.warning("%s does not exist: %s", label, raw)
    return None


def _translate_container_cwd(raw: str) -> Path | None:
    """Map a container-side cwd back to its host bind-mount source.

    Returns None on a non-Docker backend or when no writable mount covers
    *raw*, leaving the caller's original fallback behaviour intact.
    """
    try:
        from tools.container_paths import to_host_dir
    except Exception:
        return None
    try:
        host = to_host_dir(raw)
    except Exception:
        logger.debug("container cwd translation failed for %s", raw, exc_info=True)
        return None
    if not host:
        return None
    logger.debug("translated container cwd %s to host %s", raw, host)
    return Path(host)


def _resolve_configured_cwd(
    *, override_is_final: bool, include_session_override: bool = True,
    translate_container: bool = False,
) -> Path | None:
    """Session override, then TERMINAL_CWD; each validated as a real directory.

    ``override_is_final``: a set-but-missing session override yields None
    instead of falling through to TERMINAL_CWD.
    ``include_session_override``: skip a session cwd known to be a launch artifact
    while still consulting the active profile's TERMINAL_CWD.
    ``translate_container``: a TERMINAL_CWD that does not exist host-side is
    retried through the bind mount (context discovery only; see
    resolve_context_cwd).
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
    if translate_container and not Path(raw).expanduser().is_dir():
        # A sandboxed gateway configures terminal.cwd as the path the AGENT sees
        # (/workspace), which does not exist on the host. Context-file discovery
        # runs host-side, so without translating that back through the bind mount
        # it finds nothing and every AGENTS.md on the Docker backend is silently
        # dead. Translate before giving up.
        translated = _translate_container_cwd(raw)
        if translated is not None:
            return translated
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
        translate_container=True,
    )
