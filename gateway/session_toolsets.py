"""``select_session_toolsets``: let a plugin narrow a new messaging conversation's toolsets, once.

A messaging conversation runs every toolset its platform enables, and each of their tool schemas is
sent on every API call. A plugin that can tell from the opening message what the conversation is about
may name the subset it needs. The choice is taken before the first agent is built and stored on the
session, and every later turn replays it: ``tools[]`` never changes mid-conversation, so the cached
prompt prefix holds across turns, a gateway restart, compression and ``/branch``. ``/new`` asks again.

It only ever narrows: a toolset the platform does not enable is dropped, on replay as well, so turning
one off in ``config.yaml`` still wins over a stored choice; if none of the choice is left, the platform's
remaining toolsets run. Fail-open: a callback that raises, times out or names nothing usable leaves the
platform's own toolsets. Local sessions keep their launch policy (``gateway/session_policy.py``) and
never reach the hook.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Sequence

from gateway.config import Platform
from gateway.turn_setup_io import read_display_settings
from persistence.conversation.sessions import SESSION_TOOLSETS_KEY

logger = logging.getLogger(__name__)

SELECT_TOOLSETS_HOOK = "select_session_toolsets"


def narrowed(enabled: Sequence[str], chosen: Any) -> list[str]:
    """*enabled* cut down to the names in *chosen*; all of *enabled* when that leaves nothing."""
    names = {name for name in chosen if isinstance(name, str)} if isinstance(chosen, (list, tuple)) else set()
    return [name for name in enabled if name in names] or list(enabled)


def _store(runner: Any, source: Any) -> Any:
    """The open store holding a messaging conversation's choice; None for a local session or no session store."""
    if source.platform == Platform.LOCAL or getattr(runner, "session_store", None) is None:
        return None
    return runner.persistence


def stored_toolsets(runner: Any, source: Any, session_id: str, enabled: Sequence[str]) -> list[str]:
    """The toolsets *session_id*'s next turn runs, for a caller that builds its own agent off the loop."""
    if (store := _store(runner, source)) is None:
        return list(enabled)
    return narrowed(enabled, store.sessions.get_model_config_value(session_id, SESSION_TOOLSETS_KEY))


async def read_turn_settings(
    runner: Any, source: Any, session_id: str, session_key: str | None, *,
    opening: str | None = None, message_id: str | None = None,
) -> Any:
    """The turn's display settings, with ``enabled_toolsets`` narrowed to the conversation's own choice.

    *opening* is the text of the message that opens the conversation, None on a later or synthetic turn.
    The hook is asked only for a delivered opening message (one with a *message_id*), so a conversation
    that began without a choice never changes its tools later."""
    settings = await read_display_settings(runner, source)
    if (store := _store(runner, source)) is None:
        return settings
    sessions, enabled = store.aio.sessions, settings.enabled_toolsets
    chosen = await sessions.get_model_config_value(session_id, SESSION_TOOLSETS_KEY)
    if chosen is None and opening and message_id:
        chosen = await _ask(enabled, source, session_id=session_id, session_key=session_key or "",
                            message_id=message_id, text=opening)
        if chosen is not None:
            await sessions.patch_model_config_at_tip(session_id, {SESSION_TOOLSETS_KEY: chosen})
    if chosen is None:
        return settings
    return dataclasses.replace(settings, enabled_toolsets=narrowed(enabled, chosen))


async def _ask(enabled: Sequence[str], source: Any, **facts: str) -> list[str] | None:
    """The first usable plugin choice as a subset of *enabled*, or None to keep them all."""
    from hermes_cli.lifecycle import ainvoke_hook, hook_known_unused

    if hook_known_unused(SELECT_TOOLSETS_HOOK):
        return None
    try:
        results = await ainvoke_hook(
            SELECT_TOOLSETS_HOOK, platform=source.platform.value, source=source.to_dict(),
            enabled_toolsets=list(enabled), **facts,
        )
    except Exception:
        logger.warning("%s failed; keeping the platform's toolsets", SELECT_TOOLSETS_HOOK, exc_info=True)
        return None
    for result in results:
        names = result.get("toolsets") if isinstance(result, dict) else None
        if not isinstance(names, (list, tuple)):
            continue
        kept = [name for name in enabled if name in names]
        if kept:
            logger.info("%s: session %s runs %d of %d toolsets", SELECT_TOOLSETS_HOOK, facts["session_id"],
                        len(kept), len(enabled))
            return kept
        logger.warning("%s named no toolset this platform enables; ignoring it", SELECT_TOOLSETS_HOOK)
    return None
