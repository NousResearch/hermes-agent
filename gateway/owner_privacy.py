"""Opt-in ``privacy.*`` settings that keep the owner's own data in the owner's private chat.

``privacy.private_account_usage`` (``/usage``, ``/billing``) and ``privacy.private_memory`` (MEMORY.md and
USER.md) share one reader and one owner rule, ``GatewayStatusCommandsMixin._is_private_owner_chat``.
"""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Callable

logger = logging.getLogger("gateway.run")


def privacy_setting_on(key: str, scope: Callable[[], AbstractContextManager] = nullcontext) -> bool:
    """``privacy.<key>`` of the profile *scope* binds (default: the one already bound). An absent file or
    key is off; a config that cannot be read (user file, managed overlay or config backend) or a
    non-boolean value fails closed (on), so a broken config never exposes the owner's data."""
    from gateway.run import _gateway_config_home
    from hermes_cli import managed_scope
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.config_effective import load_user_config_effective

    try:
        with scope():
            # The effective loader drops a malformed managed overlay silently; an administrator's
            # pinned setting must not vanish with it, so the managed file is read strictly first.
            managed_scope.load_managed_config(strict=True)
            config = load_user_config_effective(_gateway_config_home() / "config.yaml",
                                                fail_closed=True, backup=False)
        privacy = config.get("privacy")
        value = privacy.get(key) if isinstance(privacy, dict) else None
    # ConfigBackendUnavailable is a SystemExit, which ``except Exception`` would let escape.
    except (ConfigBackendUnavailable, Exception):  # health: allow BLE001 -- any unreadable config withholds
        logger.warning("privacy.%s unreadable; treating it as on", key, exc_info=True)
        return True
    if value is None or isinstance(value, bool):
        return value is True
    logger.warning("privacy.%s is not a boolean (%r); treating it as on", key, value)
    return True


def withholds_saved_memory(runner: Any, source: Any) -> bool:
    """Whether an agent built for *source* must not carry MEMORY.md / USER.md (``privacy.private_memory``).
    Call it inside the profile scope the agent is built in. A turn another gateway's group room sent here
    arrives as an API "dm", but its reply goes to the room."""
    if not privacy_setting_on("private_memory"):
        return False
    from gateway.session_api_turn import api_execution
    execution = api_execution.get()
    if execution is not None and execution["settings"].get("room_dispatch") is not None:
        return True
    return not runner._is_private_owner_chat(source)


def forkable_agent(runner: Any, source: Any, session_key: str) -> Any:
    """The cached agent a command may fork, else None: one built before ``privacy.private_memory`` applied
    to this chat still carries the owner's memory, and only the next turn replaces it."""
    agent = runner._cached_agent_for(session_key)
    if agent is None or getattr(agent, "withhold_saved_memory", False) is True:
        return agent
    return None if withholds_saved_memory(runner, source) else agent
