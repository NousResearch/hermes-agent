"""Per-turn terminal scope: profile-scoped TERMINAL_* policy.

Multiplexed surfaces (gateway, dashboard/TUI, cron) serve several profiles from one process;
mirroring terminal settings into ``os.environ`` let the first profile pin its backend onto
everyone else (sandbox escape). The ``terminal`` field of the runtime scope state
(``hermes_scope``) holds the active profile's COMPLETE ``TERMINAL_*`` policy; while bound, ``terminal_env`` resolves ONLY from it
(omitted keys -> defined default, never ambient env). If the policy cannot be resolved a
*refusal* scope is installed and terminal execution raises :class:`TerminalPolicyUnavailable`.
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional
from hermes_cli import profile_env
from hermes_cli.config_read_errors import FailedConfigRead, _yaml_error_details, format_config_parse_failure
from hermes_cli.terminal_env import (
    TERMINAL_CONFIG_ENV_MAP,
    normalize_terminal_mapping,
    terminal_config_value_is_bridgeable,
    terminal_env_value,
)
from hermes_constants import get_hermes_home_override

logger = logging.getLogger(__name__)
_TERMINAL_TASK: ContextVar[str | None] = ContextVar("terminal_task", default=None)


def bound_terminal_task() -> str | None:
    """The task ID supplied to this turn's tools, not its durable session ID."""
    return _TERMINAL_TASK.get()


@contextmanager
def bind_terminal_task(task_id: str | None) -> Iterator[None]:
    """Scope terminal-backed file lookup to the turn that owns this task."""
    token = _TERMINAL_TASK.set(task_id)
    try:
        yield
    finally:
        _TERMINAL_TASK.reset(token)

# The policy is the ``terminal`` field of the runtime scope state (``hermes_scope``):
# None = no scope bound (process-env behavior); dict = complete policy; Refusal = resolution failed.

# Keys whose default lives in terminal_tool.py, not DEFAULT_CONFIG (which wins on overlap);
# without them the projection is not total.
_TOOL_LEVEL_DEFAULTS: dict[str, Any] = {
    "cwd": ".", "ssh_host": "", "ssh_user": "", "ssh_port": 22, "ssh_key": "",
    "docker_orphan_reaper": True, "docker_persist_across_processes": True,
    "sandbox_dir": "", "lifetime_seconds": 300, "docker_shared_container_key": "",
    "home_mode": "auto",
}


class TerminalPolicyUnavailable(Exception):
    """The routed profile's ``.env``/``config.yaml`` exists but cannot be read/parsed."""


class TerminalPolicyRefusal(dict[str, str]):
    """Marker scope (empty dict subclass) installed when policy resolution failed."""

    def __init__(self, reason: str) -> None:
        super().__init__()
        self.reason = reason


def set_terminal_scope(mapping: Optional[dict[str, str]], *, profile_home: Any = None):
    """Install *mapping* as the current context's terminal policy; returns a token for
    :func:`reset_terminal_scope`.

    *profile_home* declares whose policy it is (a session's frozen policy belongs to the profile
    that owns the session). With no scope bound it is not needed. Inside a bound scope the mapping
    must belong to the bound agent (a local scope whose agent is *profile_home*); anything else,
    including clearing the policy, raises ``ScopeSwitchRefused``, since the scope's home and secrets
    would stay with a policy that is not theirs. To run under another profile's policy, bind that
    profile (``agent.runtime_scope.bind_profile_scope``)."""
    from hermes_scope import ScopeSwitchRefused, current_scope, push_state
    scope = current_scope()
    if scope is not None:
        from agent.runtime_scope import owns_bound_scope
        if mapping is None or not owns_bound_scope(profile_home):
            raise ScopeSwitchRefused(
                f"set_terminal_scope inside scope (tenant={scope.tenant!r}, agent={scope.agent!r}) needs "
                f"a policy owned by that agent, got profile_home={profile_home!r}"
                + (" and no policy" if mapping is None else ""))
    return push_state(terminal=mapping)


def reset_terminal_scope(token) -> None:
    token.reset()


class DeferredTerminalPolicy:
    """A profile's terminal policy built on its first read, not when the scope is bound.

    A legacy setter that names another profile moves the whole scope there
    (``agent.runtime_scope.legacy_switch``). Most such callers only redirect file paths: a credential
    reader selecting the profile's ``auth.json``, a migration step, a log-routing probe. Building the
    policy at the switch reads that profile's config, and when the caller is itself part of that
    config's first load (Remote Config resolves the plane credential inside the fetch), the read
    waits on its own load. Built on first read, the policy is the same, and a caller that never runs
    a terminal never reads config. Never raises: a policy that cannot be resolved is the refusal."""

    __slots__ = ("_build", "_lock", "_value")

    def __init__(self, build: Callable[[], Any]) -> None:
        self._build, self._lock, self._value = build, threading.Lock(), None

    def resolve(self) -> Any:
        with self._lock:
            if self._value is None:
                self._value = self._build()
            return self._value


def get_terminal_scope() -> Optional[dict[str, str]]:
    """The active scope mapping/refusal, or ``None`` when no scope is bound."""
    from hermes_scope import current_state
    policy = current_state().terminal
    return policy.resolve() if isinstance(policy, DeferredTerminalPolicy) else policy


def _refuse_lost_launch_config() -> None:
    """Raise when no scope is bound and nothing says where commands run: config.yaml exists, cannot be
    parsed and has no good copy, and neither the environment nor the managed config names a backend. The
    file may have selected a sandbox, so the default (this host) is no safe guess (#61882). Bridges
    again on every call, so a repaired file counts at once."""
    if "TERMINAL_ENV" in os.environ:
        return
    # health: allow PLC0415 -- only a process in which nothing named a backend needs the config loader
    from hermes_cli.config import apply_terminal_config_to_env, get_config_path, load_config_readonly

    try:
        config = load_config_readonly()
        if get_hermes_home_override() is None:  # never another profile's terminal.* in the process env
            apply_terminal_config_to_env()
    except Exception:  # only a lost file refuses; any other config problem keeps the terminal usable
        logger.debug("terminal backend check could not read the config", exc_info=True)
        return
    if "TERMINAL_ENV" not in os.environ and isinstance(config, FailedConfigRead) and config.fallback == "defaults":
        error = config.read_error
        assert isinstance(error, Exception)
        raise TerminalPolicyUnavailable(
            f"terminal policy unavailable, so commands, code and file tools are off: "
            f"{format_config_parse_failure(get_config_path(), error)} Details: {_yaml_error_details(error)}")


def enforce_no_refusal(overrides: Optional[dict[str, Any]] = None) -> None:
    """Raise when the active scope is a refusal scope (fail closed).

    Execution paths (terminal tool, execute_code) call this before spawning anything: under a refusal scope
    the profile's terminal policy could not be resolved, and running with the launch process's ambient
    policy is exactly the authority leak this module closes (#68559 requires refusal, not fallback).
    Policy-scoped contexts pass silently; a non-scoped one is refused only by
    :func:`_refuse_lost_launch_config`, and not when the task's *overrides* bind it to another machine
    (the user's computer, a saved SSH machine): config.yaml does not choose that backend.
    """
    scope = get_terminal_scope()
    if scope is None and "TERMINAL_ENV" not in os.environ:
        # health: allow PLC0415 -- backends imports this package's environments, which import this module
        from terminal_backends.backends import bound_env_type
        if bound_env_type(overrides or {}) is None:
            _refuse_lost_launch_config()
    if isinstance(scope, TerminalPolicyRefusal):
        raise TerminalPolicyUnavailable(
            f"terminal policy unavailable for this profile: {scope.reason}")


def terminal_env(name: str, default: str = "") -> str:
    """Authoritative read of a ``TERMINAL_*`` variable.

    No scope: process env, then *default*. Refusal scope: raise. Policy scope: ONLY the
    policy; a missing key yields *default*, never os.environ.
    """
    scope = get_terminal_scope()
    if scope is None:
        return os.environ.get(name, default)
    enforce_no_refusal()
    value = scope.get(name)
    return default if value is None else str(value)


def _apply_terminal_mapping(scope: dict[str, str], mapping: dict[str, Any]) -> None:
    # Keep cwd unexpanded here: hosted scopes resolve `~` inside the agent's sandbox,
    # never against this host's HOME (see tools/terminal_tool.py:928-933).
    normalized = normalize_terminal_mapping(mapping)
    for cfg_key, value in normalized.items():
        if not terminal_config_value_is_bridgeable(cfg_key, value):
            continue
        scope[TERMINAL_CONFIG_ENV_MAP[cfg_key]] = terminal_env_value(value)


def _code_default_terminal_scope() -> dict[str, str]:
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    scope: dict[str, str] = {}
    _apply_terminal_mapping(scope, {**_TOOL_LEVEL_DEFAULTS, **(DEFAULT_CONFIG.get("terminal") or {})})
    return scope


def default_terminal_scope() -> dict[str, str]:
    """``TERMINAL_*`` policy a profile-bypassing session freezes instead of reading ``.env``/
    ``config.yaml``: the code defaults, then managed-scope ``terminal:``. Bypassing the user's
    config never bypasses the administrator's pins (a managed docker backend must not become local)."""
    from hermes_cli import managed_scope

    scope = _code_default_terminal_scope()
    managed_terminal = managed_scope.apply_managed_overlay({}).get("terminal")
    if isinstance(managed_terminal, dict):
        _apply_terminal_mapping(scope, managed_terminal)
        if managed_terminal.get("docker_image") is not None:
            scope["TERMINAL_DOCKER_IMAGE_PINNED"] = "1"
    return scope


def build_profile_terminal_scope(
    hermes_home: Any, *, env_overlay: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Build the COMPLETE effective ``TERMINAL_*`` policy for a profile home.

    Projection: ``DEFAULT_CONFIG['terminal']`` <- profile ``.env`` TERMINAL_* <- *env_overlay*
    <- profile ``config.yaml`` ``terminal:`` <- managed-scope ``terminal:``. Total by construction,
    so a bound scope never widens back to ambient authority. Raises :class:`TerminalPolicyUnavailable`
    if a present file is unreadable, except a ``.env`` that refuses reads while managed scope pins
    ``terminal.backend``.

    *env_overlay* is a TRUSTED ``TERMINAL_*`` mapping captured from the launch process before
    multiplexing began (``tui_gateway/launch_profile_policy.py``): the launch profile's
    env-only policy (``TERMINAL_ENV=ssh`` from systemd, ``op run``, a launcher bridge) has no
    file to rebuild it from, and reading live ``os.environ`` here is the leak this module
    closes. It sits where the process env sits in the standalone bridge — explicit YAML keys
    still win (``apply_terminal_config_to_env``).
    """
    from hermes_cli import managed_scope
    from hermes_cli.config import _deep_merge
    from hermes_cli.config_backend import config_exists

    home = Path(hermes_home)
    scope = _code_default_terminal_scope()
    default_image = scope.get("TERMINAL_DOCKER_IMAGE")
    env_path = home / ".env"
    if env_path.exists():
        # load_env_file swallows OSError by design (secret scope fails soft); an unreadable
        # profile .env must fail closed here, unless managed scope pins the backend: a sandbox
        # launcher withholds the .env and pins the backend there, and load_env_file reads it as {}.
        try:
            env_path.read_bytes()
        except Exception as exc:
            if not isinstance(exc, PermissionError) or managed_scope.pinned_terminal_backend() is None:
                raise TerminalPolicyUnavailable(f"cannot read {env_path}: {exc}") from exc

        dotenv = profile_env.load_env_file(env_path)
        scope.update((k, str(v)) for k, v in dotenv.items() if k.startswith("TERMINAL_"))
        # Provenance, not value: an image WRITTEN in the profile's .env is the user's choice even when
        # it spells the default (same rule apply_terminal_config_to_env applies to a set env var).
        image_pinned = "TERMINAL_DOCKER_IMAGE" in dotenv
    else:
        image_pinned = False
    if env_overlay:
        scope.update((k, str(v)) for k, v in env_overlay.items()
                     if k.startswith("TERMINAL_") and k != "TERMINAL_DOCKER_IMAGE_PINNED")
        # The overlay is the LAUNCHER's environment: its pin verdict is about the launcher's profile and
        # is never inherited, and the bridge backfills TERMINAL_DOCKER_IMAGE for defaults too, so only a
        # value that differs from the default can prove a choice made there.
        if env_overlay.get("TERMINAL_DOCKER_IMAGE") not in (None, default_image):
            image_pinned = True
    # Read config.yaml directly, not via read_raw_config() (which collapses "missing" and
    # "unparseable" into {}): present-but-unparseable must fail closed.
    config_path = home / "config.yaml"
    try:
        has_config = config_exists(config_path)
    except Exception as exc:
        raise TerminalPolicyUnavailable(f"cannot resolve terminal config in {home}: {exc}") from exc
    raw_terminal = None
    if has_config:
        from hermes_cli.config_backend import read_config_doc_readonly

        try:
            # Signature-cached: a scope is rebuilt per routed turn/poll, the file rarely changes.
            raw = read_config_doc_readonly(config_path)
        except Exception as exc:
            raise TerminalPolicyUnavailable(f"cannot parse {config_path}: {exc}") from exc
        if raw and not isinstance(raw, dict):  # the loaders read it as {}: every setting lost
            raise TerminalPolicyUnavailable(f"cannot parse {config_path}: top-level YAML is not a mapping")
        raw_terminal = raw.get("terminal") if isinstance(raw, dict) else None
        if isinstance(raw_terminal, dict):
            _apply_terminal_mapping(scope, raw_terminal)
            image_pinned = image_pinned or raw_terminal.get("docker_image") is not None
    managed_terminal = managed_scope.apply_managed_overlay({}).get("terminal")
    if isinstance(managed_terminal, dict):
        # Managed scope applies last, merged per key into the profile's mapping as load_config() merges
        # them, so a managed docker_env entry keeps the profile's other entries. A null value pins nothing.
        _apply_terminal_mapping(
            scope, _deep_merge(raw_terminal if isinstance(raw_terminal, dict) else {}, managed_terminal))
        image_pinned = image_pinned or managed_terminal.get("docker_image") is not None
    scope["TERMINAL_DOCKER_IMAGE_PINNED"] = "1" if image_pinned else "0"
    _resolve_scope_cwd_placeholder(scope)
    return scope


def _resolve_scope_cwd_placeholder(scope: dict[str, str]) -> None:
    """Give a scope with no explicit ``terminal.cwd`` the same resolved ``TERMINAL_CWD`` a standalone
    gateway computes at import (``gateway/run.py``: local backend → ``$HOME``; docker with the
    workspace mount → the host cwd signal; other backends → unset). Without it a routed turn's
    ``resolve_agent_cwd()`` falls back to the multiplexer PROCESS cwd (wherever ``hermes gateway``
    was launched), so the system prompt, context-file discovery and the local terminal all run in
    a directory the profile's standalone gateway would never have used."""
    if scope.get("TERMINAL_CWD"):
        return
    from gateway.cwd_placeholder import resolve_placeholder_terminal_cwd

    resolved = resolve_placeholder_terminal_cwd(
        configured_cwd="", terminal_backend=scope.get("TERMINAL_ENV", ""),
        messaging_cwd=None,
        docker_mount_cwd_to_workspace=scope.get(
            "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "false").strip().lower() in {"true", "1", "yes"},
        home_fallback=str(Path.home()),
    )
    if resolved:
        scope["TERMINAL_CWD"] = resolved


def prepare_profile_terminal_scope(
    hermes_home: Any, *, env_overlay: Optional[dict[str, str]] = None) -> dict[str, str]:
    """The scope ``install_profile_terminal_scope`` installs: the profile's policy, or the refusal scope
    when it cannot be resolved. Never raises. Reads the profile files (the managed-scope overlay under the
    current context's home override); the result can be built in a worker and installed on the loop with
    ``install_and_reset_profile_terminal_scope(prepared=...)``."""
    try:
        return build_profile_terminal_scope(hermes_home, env_overlay=env_overlay)
    except TerminalPolicyUnavailable as exc:
        logger.warning("terminal policy unavailable: %s", exc)
        return TerminalPolicyRefusal(str(exc))


def install_profile_terminal_scope(hermes_home: Any, *, env_overlay: Optional[dict[str, str]] = None):
    """Build AND install a profile's policy (the refusal scope on failure); returns a token.

    Legacy setter: new code binds a scope (``agent.runtime_scope.bind_profile_scope``). With a
    scope bound, a call for another profile moves the whole scope to it (local) or raises
    ``ScopeSwitchRefused`` (hosted)."""
    from hermes_scope import current_scope, push_state
    if current_scope() is not None:
        from agent.runtime_scope import legacy_switch
        switched = legacy_switch(hermes_home, env_overlay=env_overlay)
        if switched is not None:
            return switched
    return push_state(terminal=prepare_profile_terminal_scope(hermes_home, env_overlay=env_overlay))


@contextmanager
def install_and_reset_profile_terminal_scope(
    hermes_home: Any, *, prepared: Optional[dict[str, str]] = None) -> Iterator[None]:
    """Install the profile's terminal policy for a bounded turn/fire. Never raises. *prepared* is a
    ``prepare_profile_terminal_scope`` result built earlier (off the loop); without it the policy is
    built here."""
    token = (set_terminal_scope(prepared, profile_home=hermes_home) if prepared is not None
             else install_profile_terminal_scope(hermes_home))
    try:
        yield
    finally:
        reset_terminal_scope(token)
