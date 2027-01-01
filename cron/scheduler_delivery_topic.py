"""Topic configuration and Telegram routing-binding lookup for cron delivery."""

from __future__ import annotations

import contextlib
import logging
from typing import Optional


logger = logging.getLogger("cron.scheduler")


def resolve_cron_surface_mode(pconfig, logical_platform_name: str) -> str:
    """Return ``"in_channel"`` or ``"thread"`` (default) for a platform config.

    Native: flat ``platforms.<p>.extra.cron_continuable_surface``. Relay-fronted:
    ``platforms.relay.extra.<logical>.cron_continuable_surface`` (same sub-block as the relay's
    Slack knobs); the sub-block wins and is scoped to its logical platform. Unlike
    _relay_slack_extra, a sub-block that omits the knob falls back to the flat key (deliberate —
    the flat key must keep working), so a flat value applies to EVERY platform the relay fronts.
    """
    with contextlib.suppress(Exception):
        extra = getattr(pconfig, "extra", None) or {}
        sub = extra.get(str(logical_platform_name or "").lower())
        raw = sub.get("cron_continuable_surface") if isinstance(sub, dict) else None
        if raw is None:
            raw = extra.get("cron_continuable_surface")
        if raw is not None and str(raw).strip().lower() == "in_channel":
            return "in_channel"
    return "thread"


def fresh_thread_overrides_origin_topic(pconfig) -> bool:
    """``platforms.<p>.extra.cron_fresh_thread_per_run: true``: a continuable job created inside a
    topic/thread opens a fresh thread per run instead of delivering back to its origin topic
    (#76548). Off by default; any value but a boolean ``true`` keeps the origin topic and warns."""
    extra = getattr(pconfig, "extra", None) or {}
    raw = extra.get("cron_fresh_thread_per_run", False) if isinstance(extra, dict) else False
    if isinstance(raw, bool):
        return raw
    logger.warning("cron_fresh_thread_per_run must be true or false, got %r; keeping the origin topic", raw)
    return False


def telegram_dm_topic_binding_exists(origin: dict) -> Optional[bool]:
    """Return True/False when the routing table confirms/denies a Telegram DM-topic binding,
    or None when the binding cannot be checked. ``None`` means "unknown" — callers fail open.

    Only a CONFIRMED missing binding in an ENABLED DM topic-mode chat is treated as gone
    (returns False). A missing binding when topic mode is not enabled (or unknown) means the
    thread is not a managed DM topic binding (e.g. normal DM thread, handoff, profile mismatch)
    and must NOT be treated as stale — return None so callers fail open.

    The routing table (``telegram_dm_topic_bindings`` / ``telegram_dm_topic_mode``) is the
    authoritative record: the adapter prunes a row when the Bot API reports the topic gone.
    Scoped to private chats (positive IDs); forum/supergroup topics use negative IDs and are
    not tracked as DM topic bindings.

    The row lives in the routing-process home store (the gateway's shared store, e.g.
    ``~/.hermes/state.db``), NOT the job-owning profile's own store — topic bindings are a
    routing table keyed by the routed profile name inside that one store (see
    ``persistence/gateway/routing.py`` and the adapter prune in
    ``plugins/platforms/telegram/adapter.py``). Reading the job profile's store would miss the
    table/rows and falsely report a live topic as pruned.
    """
    if str(origin.get("platform") or "").lower() != "telegram" or not origin.get("thread_id"):
        return None
    # Explicit non-private chat types are never DM topic bindings.
    chat_type = str(origin.get("chat_type") or "").lower()
    if chat_type in {"group", "supergroup", "channel"}:
        return None
    chat_id = str(origin.get("chat_id") or "")
    # DM topic bindings only exist for private chats (positive IDs). Forum/supergroup topics
    # (negative IDs) are not tracked in telegram_dm_topic_bindings.
    if not chat_id.lstrip("-").isdigit() or chat_id.startswith("-"):
        return None
    try:
        from hermes_cli.profiles import get_active_profile_name
        from hermes_constants import get_routing_process_hermes_home
        from persistence.gateway.routing import normalize_topic_profile_name
        from persistence_assembly import open_persistence, profile_scope

        # Store: the routing-process home (gateway's shared store) — where the adapter
        # writes/prunes. Profile label: the routed (job-owning) profile that the row was
        # stamped with, not the store selector. Mirrors the adapter's prune resolution:
        # metadata hermes_profile -> adapter profile name -> "default"; the cron worker
        # runs with the job-owning profile active, so get_active_profile_name() matches.
        profile_name = normalize_topic_profile_name(get_active_profile_name())
        routing_home = get_routing_process_hermes_home()
        with open_persistence(profile_scope(home=routing_home)) as store:
            # Only treat a missing binding as stale when topic mode is ENABLED for this
            # (profile_name, chat_id, user_id). is_topic_mode_enabled returns False (never
            # raises) without topic tables or on OperationalError — a non-enabled/unknown chat
            # is not a pruned DM topic, so return None (fail open, keep thread).
            user_id = str(origin.get("user_id") or chat_id)
            if not store.routing.is_topic_mode_enabled(
                    chat_id=chat_id, user_id=user_id, profile_name=profile_name):
                return None
            binding = store.routing.get_topic_binding(
                chat_id=chat_id,
                thread_id=str(origin["thread_id"]),
                profile_name=profile_name,
            )
        return binding is not None
    except Exception:
        logger.debug(
            "Could not confirm Telegram DM topic binding for chat=%s thread=%s; keeping origin thread",
            chat_id, origin.get("thread_id"), exc_info=True)
        return None
