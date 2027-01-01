"""Executable lookup and launch-env policy for ``external_process`` (ACP) providers.

A GUI/service launch (LaunchAgent, Desktop backend, Desktop over SSH) has a bare PATH, so the
profile's command resolves through PATH, then the user-local bin, then Claude Code's install
prefixes."""

from __future__ import annotations

import logging
import os
import shlex
from typing import Optional

logger = logging.getLogger(__name__)

# (provider, stale command) pairs already warned about: a stale override fails on every turn, so the
# warning must not repeat per turn.
_stale_override_warned: set[tuple[str, str]] = set()


def external_process_command(profile) -> str:
    """The command a launch uses: the first set ``process_command_env_vars`` override, else the profile's
    ``process_command``. ``profile`` may be None."""
    overrides = (os.getenv(var, "").strip() for var in (getattr(profile, "process_command_env_vars", ()) or ()))
    return next((v for v in overrides if v), "") or str(getattr(profile, "process_command", "") or "")


def external_process_args(profile) -> list[str]:
    """The provider's launch argv, honoring its configured environment override."""
    args_env_var = str(getattr(profile, "process_args_env_var", "") or "")
    raw_args = os.getenv(args_env_var, "").strip() if args_env_var else ""
    return shlex.split(raw_args) if raw_args else list(getattr(profile, "process_args", ()) or [])


def external_process_launch(provider: str) -> tuple[Optional[str], list[str]]:
    """``(command, args)`` an agent on ``provider`` launches, and its subagents inherit; ``(None, [])`` for a
    provider that is not a process. Credentials are not touched."""
    from hermes_cli.runtime_provider_backends import _is_external_process_provider
    if not _is_external_process_provider(provider):
        return None, []
    from providers import get_provider_profile
    profile = get_provider_profile(provider)
    command, resolved = external_process_command_and_path(profile)
    return resolved or command or None, external_process_args(profile)


def resolve_external_process_command(command: str) -> Optional[str]:
    """Absolute path of the provider CLI ``command``, or ``None`` when nothing executable matches."""
    if not command:
        return None
    from hermes_platform.resolver import locate_command
    from hermes_platform.resolver.known_dirs import user_local_bin

    lookup = command
    if os.sep in command or (os.altsep and os.altsep in command):
        # An operator-configured relative path (./bin/agent) means the launch cwd, as it did
        # under shutil.which; anchor it so the resolver's absolute-only explicit check accepts it.
        lookup = os.path.abspath(os.path.expandvars(os.path.expanduser(command)))
    found = locate_command(lookup, known_dirs=user_local_bin()).command
    if found:
        # Known dirs are written with "/" (%USERPROFILE%/.local/bin); normalize so a Windows hit
        # reads as one native path in status and in the spawned argv.
        return os.path.normpath(found[0])
    from agent.anthropic_adapter import find_claude_code_cli

    return find_claude_code_cli(command)


def external_process_command_and_path(profile) -> tuple[str, Optional[str]]:
    """``(command, resolved)`` a launch uses, retrying the profile's default when a pinned override
    stops resolving.

    A ``process_command_env_vars`` override is executable authority while it resolves. Once its
    target is gone — the CLI moved between installs (mise -> a distro dispatcher, brew -> system) —
    the provider must keep launching the profile's ``process_command`` instead of failing every turn
    (#164760). The stale pair is warned about once per process.
    """
    command = external_process_command(profile)
    resolved = resolve_external_process_command(command)
    if resolved:
        return command, resolved
    default = str(getattr(profile, "process_command", "") or "")
    if not default or default == command:
        return command, None
    fallback = resolve_external_process_command(default)
    if not fallback:
        return command, None
    name = str(getattr(profile, "name", "") or "")
    if (name, command) not in _stale_override_warned:
        _stale_override_warned.add((name, command))
        logger.warning(
            "External-process provider %r: the configured command %r does not resolve; "
            "falling back to %r (%s)", name, command, default, fallback)
    return default, fallback


def missing_command_message(profile, provider_id: str) -> str:
    """The refusal when an external-process provider's CLI resolves nowhere: what is missing, then the
    next step (the profile's own install sentence when it declares one). A pinned override that points
    nowhere is named, because unsetting it is part of the fix."""
    from hermes_constants import display_hermes_home

    label = str(getattr(profile, "display_name", "") or provider_id)
    default = str(getattr(profile, "process_command", "") or "") or "(none configured)"
    env_vars = tuple(getattr(profile, "process_command_env_vars", ()) or ())
    stale = next(((var, os.getenv(var, "").strip()) for var in env_vars if os.getenv(var, "").strip()), None)
    hint = profile.missing_command_hint() if callable(getattr(profile, "missing_command_hint", None)) else None
    if not hint:
        hint = (f"Install it, or set {env_vars[0]} to its full path, then try again." if env_vars
                else "Install it, then try again.")
    if stale:
        var, value = stale
        return (f"{var} points at {value}, which isn't there, and Hermes can't find `{default}` either. "
                f"Remove {var} from {display_hermes_home()}/.env (or point it at the new path). {hint}")
    return f"{label} needs the `{default}` command, and Hermes can't find it. {hint}"


def external_process_launch_env_names() -> frozenset[str]:
    """Env names that choose an external-process provider's executable or argv, from every registered
    profile's ``process_command_env_vars`` and ``process_args_env_var``: executable authority, so the
    generic env writers (dashboard, MCP/connector installs, ``save_env_value``) must refuse them."""
    from providers import list_providers

    return frozenset(name for profile in list_providers() if profile.auth_type == "external_process"
                     for name in (*profile.process_command_env_vars, profile.process_args_env_var) if name)


def env_writer_launch_denylist() -> frozenset[str]:
    """:func:`external_process_launch_env_names` plus every left-core row's ``launch_env``: a plugin that is
    not loaded (absent, disabled, failed, quarantined) registers no profile to declare them."""
    from hermes_cli.left_core_migration import launch_env_names

    return external_process_launch_env_names() | launch_env_names()
