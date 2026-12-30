"""Opt-in ``privacy.*`` settings that keep the owner's own data in the owner's private chat.

``privacy.private_account_usage`` (``/usage``, ``/billing``) and ``privacy.private_memory`` (MEMORY.md and
USER.md) share one reader and one owner rule, ``GatewayStatusCommandsMixin._is_private_owner_chat``.
"""

from __future__ import annotations

import copy
import logging
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Callable, Optional

from hermes_constants import hermes_home_key

logger = logging.getLogger("gateway.run")

# A gateway in proxy mode sends this with a turn whose chat it withholds the saved memory from, so the API
# server that runs the turn does too. It can only take the memory away, never grant it.
WITHHOLD_MEMORY_HEADER = "X-Hermes-Withhold-Memory"


def privacy_setting_on(key: str, scope: Callable[[], AbstractContextManager] = nullcontext, *,
                       blank_is_off: bool = False) -> bool:
    """``privacy.<key>`` of the profile *scope* binds (default: the one already bound). An absent file or
    key is off; a config that cannot be read (user file, managed overlay or config backend) or a
    non-boolean value, a blank one included unless *blank_is_off*, fails closed (on), so a broken config
    never exposes the owner's data."""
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
        value = privacy.get(key, False) if isinstance(privacy, dict) else False
    # ConfigBackendUnavailable is a SystemExit, which ``except Exception`` would let escape.
    except (ConfigBackendUnavailable, Exception):  # health: allow BLE001 -- any unreadable config withholds
        logger.warning("privacy.%s unreadable; treating it as on", key, exc_info=True)
        return True
    if isinstance(value, bool) or (value is None and blank_is_off):
        return value is True
    logger.warning("privacy.%s is not a boolean (%r); treating it as on", key, value)
    return True


def withholds_saved_memory(runner: Any, source: Any) -> bool:
    """Whether an agent built for *source* must not carry MEMORY.md / USER.md (``privacy.private_memory``).
    Call it inside the profile scope the agent is built in. A turn of a Group Chat member or for
    another agent (A2A) arrives as a local or API "dm", but somebody else reads its reply; a turn Hermes opened
    itself (a handoff) belongs to its chat."""
    from gateway.session_api_turn import api_execution
    from gateway.session_policy import policy_for_source
    execution = api_execution.get()
    settings = execution["settings"] if execution is not None else {}
    if settings.get("withhold_saved_memory") is True:  # the gateway in front decided, by its own setting
        return True
    if not privacy_setting_on("private_memory"):
        return False
    if settings.get("room_dispatch") is not None:
        return True
    policy = policy_for_source(runner, source)  # not ``active_policy``: a proxied turn never enters its scope
    if policy is not None and policy.source in ("bot_room", "a2a"):
        return True
    if str(source.user_id or "").startswith("system:"):
        return not known_owner_chat(runner, source.platform.value, source.chat_id)
    return not runner._is_private_owner_chat(source)


def withhold_memory_headers(runner: Any, source: Any) -> dict[str, str]:
    """What a proxied turn tells the API server that runs it (``WITHHOLD_MEMORY_HEADER``)."""
    return {WITHHOLD_MEMORY_HEADER: "1"} if withholds_saved_memory(runner, source) else {}


def _names_no_person(source: Any) -> bool:
    return str(getattr(source, "user_id", None) or "system:").startswith("system:")


def known_owner_chat(runner: Any, platform: str, chat_id: Any, person: Optional[str] = None) -> bool:
    """Whether this profile's sessions in a chat all belong to the owner's private chat, for a turn or job that
    does not come from a person. Sessions Hermes opened itself (a handoff, a cron delivery) say what kind of
    chat it is but not whose: they count for *person*, who is known to have written there, and only when no
    session names anyone. A chat the gateway does not know is nobody's."""
    chat = (platform.lower(), str(chat_id))
    sources = [
        runner._restored_source(entry) for entry in runner.session_store.list_sessions()
        if entry.origin is not None and entry.origin.platform is not None
        and (entry.origin.platform.value, str(entry.origin.chat_id)) == chat]
    own = [source for source in sources if _served_by_this_profile(runner, source)]
    named = [source for source in own if not _names_no_person(source)]
    if not named and person:
        named = [copy.copy(source) for source in own]
        for source in named:
            source.user_id = person
    # Nobody to go by: without an admin list every direct chat is an owner's, with one these are not.
    named = named or own
    return bool(named) and all(runner._is_private_owner_chat(source) for source in named)


def _served_by_this_profile(runner: Any, source: Any) -> bool:
    """Another profile's bot may serve the same chat under its own admin list; it says nothing about this one."""
    from gateway.profile_routing import ProfileRouteRejected
    try:
        home = runner._profile_scope_key_for_source(source)
    except ProfileRouteRejected:  # a session left by a profile this gateway no longer serves
        return False
    return home is None or hermes_home_key(home) == hermes_home_key()


def forkable_agent(runner: Any, source: Any, session_key: str) -> Any:
    """The cached agent a command may fork, else None: one built before ``privacy.private_memory`` applied
    to this chat still carries the owner's memory, and only the next turn replaces it."""
    agent = runner._cached_agent_for(session_key)
    if agent is None or getattr(agent, "withhold_saved_memory", False) is True:
        return agent
    return None if withholds_saved_memory(runner, source) else agent
