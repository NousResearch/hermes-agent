"""A /loop tick's turn runs only while its loop still holds the tick's claim.

A tick is claimed with a token (``LoopState.queued_turn``) that names the turn it runs as: the admission
identity ``["loop-tick", route, <token>]``. Under a session authority that turn may wait in the
durable FIFO behind a running reply; a ``/loop stop``, ``off``, ``clear`` or a replacing ``/loop`` drops
the claim meanwhile, and the turn must then never run. The admitted turn carries the identity as its
``message_id``; the adapter path (no authority) carries the token in ``metadata[LOOP_TICK_METADATA]``.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

logger = logging.getLogger("gateway.run")

LOOP_TICK_METADATA = "loop_tick_id"


def loop_tick_id(event: Any) -> Optional[str]:
    """The loop-tick claim token *event* runs as, or None for any other turn."""
    if event is None:
        return None
    token = (getattr(event, "metadata", None) or {}).get(LOOP_TICK_METADATA)
    if isinstance(token, str) and token:
        return token
    return claim_of_identity(getattr(event, "message_id", None))


def claim_of_identity(identity: Any) -> Optional[str]:
    """The claim token in a ``["loop-tick", route, <token>]`` admission identity, else None."""
    if not isinstance(identity, str) or not identity.startswith('["loop-tick"'):
        return None
    try:
        parts = json.loads(identity)
    except ValueError:
        return None
    return parts[2] if isinstance(parts, list) and len(parts) == 3 and isinstance(parts[2], str) else None


async def loop_tick_is_current(runner: Any, event: Any, session_id: str) -> bool:
    """False when *event* is a loop tick whose loop no longer holds its claim (stopped, replaced, paused),
    or one that reaches its turn under ``hermes pause``: it was queued before the pause, and as an
    internal turn it skips the inbound estop gate. That claim is released without spending a run, so
    the tick stays due for the watcher after ``hermes resume``."""
    tick = loop_tick_id(event)
    if tick is None:
        return True
    from agent.estop import check_paused

    paused = check_paused("loop", logger)

    def owned() -> bool:
        from hermes_cli.loops import LoopManager
        ids = dict.fromkeys(filter(None, (session_id, (getattr(event, "metadata", None) or {}).get("gateway_session_id"))))
        for sid in ids:
            mgr = LoopManager(session_id=sid)
            if mgr.owns_tick(tick):
                # A queued check may have spent its entire budget behind a user reply.
                # Release it unspent; the watcher owns the final notice on its next scan.
                if paused or (mgr.state is not None and mgr.state.expired()):
                    mgr.abandon_tick(keep_due=True)
                    return False
                return True
        return False

    if await runner._run_in_executor_with_context(owned):
        return True
    if not paused:
        logger.info("Dropping a /loop tick whose loop expired, stopped or was replaced before it ran (%s)", tick)
    return False
