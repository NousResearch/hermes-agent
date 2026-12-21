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


def _note_target_error(job: dict, msg: str, errors: list) -> None:
    """Log a per-target delivery failure as a WARNING and record it in ``errors``."""
    logger.warning("Job '%s': %s", job["id"], msg)
    errors.append(msg)


def _note_thread_fallback(t: Any, raw: dict, delivery_errors: list, *, delivered: bool = True) -> None:
    """Record a dead-topic fallback reported by a send result and forget it from the origin.

    Shared by the live-adapter, standalone and media lanes: whichever lane delivered the report,
    a ``thread_fallback`` on the origin's own thread drops that thread from the job's origin so the
    next fire resolves to the chat instead of re-adopting the dead topic. ``delivered`` distinguishes
    a chat-root delivery from a failed/unconfirmed one so run status does not claim a delivery.
    """
    if not t.thread_id or not isinstance(raw, dict) or not raw.get("thread_fallback"):
        return
    requested_thread_id = raw.get("requested_thread_id") or t.thread_id
    outcome = "fell back to the chat root" if delivered else "delivery via chat root unconfirmed"
    _note_target_error(
        t.job,
        f"configured thread_id {requested_thread_id} for {t.where} was not found; {outcome}",
        delivery_errors)
    forget_dead_origin_thread(t.job, requested_thread_id if t.origin_target else None)


def _cron_delivery_notify_enabled(cfg: Any) -> bool:
    """Resolve ``cron.delivery.notify`` (default True). Only an explicit ``False`` disables; a
    missing/malformed section keeps the default so a typo cannot silently mute briefs."""
    try:
        cron_cfg = (cfg or {}).get("cron")
        delivery_cfg = cron_cfg.get("delivery") if isinstance(cron_cfg, dict) else None
        return not isinstance(delivery_cfg, dict) or delivery_cfg.get("notify", True) is not False
    except Exception:
        return True
