"""Relay egress discriminators a cron fire carries from its persisted job origin."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def stamp_origin_discriminators(t: Any, route_metadata: dict, media_metadata: dict) -> None:
    """Stamp the origin's ``scope_id`` / ``user_id`` onto a live send's metadata.

    Relay egress is fail-closed on a discriminator and the RelayAdapter's caches are cold after every
    boot, so the persisted origin supplies them. Origin targets only (a fan-out target's recipient is not
    the origin's author); ``setdefault`` never overrides router or home stamping; ``user_id`` is read by
    relay transports only.
    """
    discriminators = (
        ("scope_id", t.origin.get("scope_id") if t.origin_target else None),
        ("user_id", t.origin_user_id if t.is_relay else None),
    )
    for key, value in discriminators:
        if value:
            route_metadata.setdefault(key, str(value))
            media_metadata.setdefault(key, str(value))


def forget_dead_origin_thread(job: dict, requested_thread_id: Any) -> None:
    """Drop a dead topic from the job's origin after the adapter confirmed it was gone.

    A chat-only target adopts ``origin.thread_id`` on every fire while the platform has no
    staleness heuristic (Telegram DM topics, #170778): the send keeps hitting the deleted topic,
    falls back to the chat root and records a delivery error forever. Clear the thread from the
    origin so the next fire resolves to the chat. Under the jobs lock, re-read the stored origin
    and clear only while its thread id is still the rejected one — another writer (a profile
    distribution merge importing the job) may have moved it during this fire, and its newer value
    must not be overwritten with the origin this fire was handed. A stored job/origin that disappeared
    is left alone rather than resurrected from this fire's stale in-memory copy. A dead thread that is
    not the origin's (an explicitly addressed lane) leaves the origin alone. Never raises.
    """
    origin = job.get("origin")
    if not isinstance(origin, dict) or origin.get("thread_id") is None:
        return
    if str(origin["thread_id"]) != str(requested_thread_id):
        return
    try:
        from cron.jobs import _jobs_lock, get_job, update_job
        with _jobs_lock():
            stored = get_job(job["id"])
            if stored is None or not isinstance(stored.get("origin"), dict):
                # The stored job or its origin was removed by another writer during this fire: its
                # newer state wins — never write this fire's stale in-memory origin back.
                return
            current = stored["origin"]
            if str(current.get("thread_id")) != str(requested_thread_id):
                job["origin"] = current
                return
            updated = {key: value for key, value in current.items() if key != "thread_id"}
            job["origin"] = updated
            update_job(job["id"], {"origin": updated})
    except Exception:
        logger.debug("Job '%s': could not clear dead origin thread", job.get("id"), exc_info=True)
