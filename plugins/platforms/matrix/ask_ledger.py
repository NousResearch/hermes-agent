"""Learn ask-thread roots this Matrix account posted without the adapter (t_05dbe1d3).

The REQUESTS-room sender script files an approval ask with the SAME Matrix account
the profile's adapter signs in with, but straight against the client API. The
adapter never sees that send, so the root's event id never enters the persistent
``ThreadParticipationTracker``, and ``_requests_room_may_hear`` reads the
authority's later plain thread reply as a foreign thread and drops it silently
(live loss: event $Ma75i7K3_EfQhMMse8Q51M4nGG846fLpROHa-63SdaM, 2026-12-11
23:11:02 UTC — the verdict existed, the asking seat never woke).

Matrix ``/sync`` echoes events sent by our own other sessions back as ordinary
timeline events. This ledger harvests that echo: an own-account ``m.room.message``
seen in the requests room marks its thread root (or its own event id when the
event IS the root) in the tracker. From then on "a thread this adapter
participates in" means exactly what it claims — a thread this ACCOUNT speaks in —
no matter which client spoke, and only for the account that spoke (the echo only
reaches that account's sync, so the verdict still wakes exactly the asking seat).

Scope guards keep the blast radius at zero elsewhere: learning runs only when
requests-room deafness is armed and only inside the requests room; reactions
(``m.annotation``) and edits (``m.replace``) annotate, they never root; and an
unresolved own MXID never learns (``_is_self_sender`` fails closed by claiming
every sender is us until whoami resolves — ownership is never guessed). The
marking records event ids only: it wakes no session, adds no relay path, and
non-authority senders stay deaf because the hearing rule still checks the
authority first.

Module contract (same as echo_guard.py): import nothing from the adapter; the
adapter passes itself in explicitly.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


async def learn_own_ask_root(adapter: Any, event: Any, room_id: str) -> None:
    """Record the thread identity of an own-account message seen in the requests room.

    Called from the adapter's self-sender drop branch — the /sync echo of a send
    this account performed (out-of-band or not). ``root`` is the ``m.thread``
    target when the echo is an in-thread reply, else the echo's own id (any event
    can be a thread root); edits and reactions carry other relation types and are
    skipped so their ids never pollute the tracker.
    """
    if not adapter._requests_deaf or not adapter._user_id:
        return
    if room_id != adapter._requests_room_id:
        return
    content = getattr(event, "content", None)
    if content is None:
        return
    if not isinstance(content, dict):
        content = content.serialize() if hasattr(content, "serialize") else None
    if not isinstance(content, dict) or content.get("msgtype") == "m.reaction":
        return
    relates_to = content.get("m.relates_to")
    relates_to = relates_to if isinstance(relates_to, dict) else {}
    rel_type = relates_to.get("rel_type")
    if rel_type == "m.thread":
        root = str(relates_to.get("event_id") or "")
    elif rel_type:
        return  # m.replace (edit) or m.annotation: they annotate, they are not roots
    else:
        root = str(getattr(event, "event_id", "") or "")
    if not root:
        return
    await adapter._threads.mark_async(root)
    logger.debug("Matrix: learned own ask root %s in %s (out-of-band send echo)", root, room_id)
