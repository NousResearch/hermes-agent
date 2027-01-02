"""What a cron fire reads from its persisted job origin: the DM shape and relay egress discriminators."""

from __future__ import annotations

import contextlib
import logging
from typing import Any, Optional


def _is_origin_chat(origin: dict, platform_name: str, chat_id) -> bool:
    return (str(origin.get("platform", "")).lower() == str(platform_name).lower()
            and str(origin.get("chat_id", "")) == str(chat_id))


def target_is_dm(origin: dict, platform_name: str, chat_id) -> bool:
    """Whether a delivery target is a DM, for the seed's chat_type and the in_channel gate. The
    origin's chat_type decides when the target is the origin's chat (any thread in it); any other
    target, and every target of an origin-less job (a manifest-defined or explicitly targeted
    one), reads its own id: Slack DM ids start with "D", and a Telegram private chat's id is the
    user's, always positive (groups and channels are negative). A wrong answer seeds a row the
    reply never resolves to: ``group`` for a DM-topic reply, ``dm`` for a group-topic one."""
    from gateway.delivery import looks_like_telegram_private_chat_id
    origin = origin or {}
    origin_chat_type = str(origin.get("chat_type") or "").lower()
    if origin_chat_type and _is_origin_chat(origin, platform_name, chat_id):
        return origin_chat_type == "dm"
    if str(chat_id).startswith("D"):
        return True
    return (str(platform_name).lower() == "telegram"
            and looks_like_telegram_private_chat_id(str(chat_id)))


def inchannel_seed_allowed(*, is_dm: bool, user_id: Optional[str]) -> bool:
    """Whether the flat in_channel seed may run. Group keys are user-isolated
    (``…:group:<chat_id>:<user_id>``): seeding without a real user_id creates an orphan session no
    reply resolves to — worse than no seed. DM keys omit user_id, so DMs are always seedable."""
    return bool(is_dm or user_id)


def flat_dm_seedable(origin: dict, chat_id) -> bool:
    """Whether a DM that is not the job's origin may get the ``in_channel`` flat seed. The seed takes
    its workspace from the origin and replaces a stopped session, so a job from a group leaves
    another chat's DM to the plain mirror; so does an id that does not say it is a Slack DM."""
    origin_chat_type = str(origin.get("chat_type") or "").lower()
    return origin_chat_type == "dm" or (not origin_chat_type and str(chat_id).startswith("D"))


def _reply_scope_id(t: Any) -> Optional[str]:
    """Workspace id a reply in the target chat carries; None when unknown or claimed by several.
    The origin's own id says nothing about another chat."""
    scope = t.origin.get("scope_id") if _is_origin_chat(t.origin, t.platform_name, t.chat_id) else None
    resolver = getattr(t.runtime_adapter, "scope_id_for_chat", None)
    if not scope and callable(resolver):
        with contextlib.suppress(Exception):
            scope = resolver(str(t.chat_id))
    return scope if isinstance(scope, str) and scope else None


def _per_user_threads(t: Any) -> bool:
    """``thread_sessions_per_user`` as the session store keys it. On a gateway serving several
    profiles that is the launch profile's value, not the job profile's."""
    store_config = getattr(getattr(t.runtime_adapter, "_session_store", None), "config", None)
    value = getattr(store_config, "thread_sessions_per_user", None)
    if isinstance(value, bool):
        return value
    extra = getattr(t.pconfig, "extra", None) or {}
    # The top-level setting reaches platform extras only on adapters the runner starts, not on this config.
    return bool(extra.get("thread_sessions_per_user") or getattr(t.config, "thread_sessions_per_user", False))


def named_thread_seed_kwargs(t: Any, seed_kwargs: dict) -> Optional[dict]:
    """Seed arguments that key a named thread/topic target exactly like its reply, or None to leave
    the brief to the plain mirror, which only appends and so loses it when the thread has no session
    yet (#157965): when the reply's key cannot be known, and when the mirror already
    finds the thread's session (it appends without touching it). Known are Telegram, Slack and
    Discord threads, and a Matrix room only through an origin that names its type (a room id does
    not). Per-user threads key on the replier, so the seed carries the scheduling user."""
    platform = str(t.platform_name).lower()
    if platform == "matrix":
        if (not _is_origin_chat(t.origin, platform, t.chat_id)
                or str(t.origin.get("chat_type") or "").lower() not in ("dm", "group")):
            return None
    elif platform not in ("telegram", "slack", "discord"):
        return None
    kwargs = {**seed_kwargs, "scope_id": _reply_scope_id(t), "keep_existing": True}
    if platform == "slack" and not kwargs["scope_id"]:
        return None
    if platform == "telegram":
        if not str(t.chat_id).lstrip("-").isdigit():
            return None  # an @name target: its replies key on the numeric id
        if t.is_dm_target:
            kwargs["user_id"] = str(t.chat_id)  # a private chat's id is its user's; /topic mode is stored per user
    if not t.is_dm_target and _per_user_threads(t):
        if not t.origin_user_id:
            return None
        kwargs["user_id"] = str(t.origin_user_id)
        return kwargs  # the mirror would settle for another member's session here
    from gateway.mirror import _find_session_id
    if _find_session_id(platform, str(t.chat_id), thread_id=str(t.thread_id), user_id=t.origin_user_id):
        return None
    return kwargs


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


def _route_thread(value: Any) -> Optional[str]:
    return None if value in (None, "") else str(value)


def origin_route_identity(origin: Any) -> tuple:
    """The destination a persisted origin names: normalized platform, chat, thread and scope.

    A thread/topic number is chat-local, and a workspace/server scope distinguishes chats that
    share an id across workspaces, so the number alone is not the lane a fire was sent to. Two
    origins name the same lane only when every one of these fields matches. ``user_id`` is the
    origin's author rather than the destination, and descriptive fields (``chat_name``) do not
    move the lane: they stay out so a same-route rename still clears a genuinely dead topic.
    """
    if not isinstance(origin, dict):
        return ("", "", None, "")
    scope = origin.get("scope_id")
    return (
        str(origin.get("platform") or "").strip().lower(),
        str(origin.get("chat_id") or "").strip(),
        _route_thread(origin.get("thread_id")),
        "" if scope in (None, "") else str(scope).strip(),
    )


def forget_dead_origin_thread(job: dict, requested_thread_id: Any,
                              attempted_origin: Optional[dict] = None) -> None:
    """Drop a dead topic from the job's origin after the adapter confirmed it was gone.

    A chat-only target adopts ``origin.thread_id`` on every fire while the platform has no
    staleness heuristic (Telegram DM topics, #170778): the send keeps hitting the deleted topic,
    falls back to the chat root and records a delivery error forever. Clear the thread from the
    origin so the next fire resolves to the chat. Under the jobs lock, re-read the stored origin
    and clear only while its route is still the route this send was attempted on: the full
    normalized platform/chat/thread/scope identity (``attempted_origin``, the snapshot the target
    was prepared from; defaults to the in-memory origin), not just the chat-local topic number.
    Another writer (a profile distribution merge importing the job) may have moved it during
    this fire, including moving the same topic number into another chat: that newer route never
    saw the rejected send, so its topic is not spent and the in-memory origin is refreshed from
    the store instead of being cleared. Unrelated fields imported onto a matching route are
    preserved. A stored job/origin that disappeared is left alone rather than resurrected from
    this fire's stale in-memory copy. A dead thread that is not the origin's (an explicitly
    addressed lane) leaves the origin alone. Never raises.
    """
    origin = attempted_origin if isinstance(attempted_origin, dict) else job.get("origin")
    if not isinstance(origin, dict) or origin.get("thread_id") is None:
        return
    if str(origin["thread_id"]) != str(requested_thread_id):
        return
    attempted_route = origin_route_identity(origin)
    try:
        from cron.jobs import _jobs_lock, get_job, update_job
        with _jobs_lock():
            stored = get_job(job["id"])
            if stored is None or not isinstance(stored.get("origin"), dict):
                # The stored job or its origin was removed by another writer during this fire: its
                # newer state wins — never write this fire's stale in-memory origin back.
                return
            current = stored["origin"]
            if origin_route_identity(current) != attempted_route:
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
    forget_dead_origin_thread(
        t.job, requested_thread_id if t.origin_target else None, t.origin)


def _cron_delivery_notify_enabled(cfg: Any) -> bool:
    """Resolve ``cron.delivery.notify`` (default True). Only an explicit ``False`` disables; a
    missing/malformed section keeps the default so a typo cannot silently mute briefs."""
    try:
        cron_cfg = (cfg or {}).get("cron")
        delivery_cfg = cron_cfg.get("delivery") if isinstance(cron_cfg, dict) else None
        return not isinstance(delivery_cfg, dict) or delivery_cfg.get("notify", True) is not False
    except Exception:
        return True
