"""Restart-completion notices for GatewayRunner: the requester's "restarted" reply and its replay.

Split out of ``gateway/run_notifications.py``; ``GatewayNotificationsMixin`` inherits it, so these
stay bound onto ``GatewayRunner`` through the MRO. ``gateway.run`` internals are imported lazily
inside method bodies (import cycle), so ``patch("gateway.run.X")`` keeps intercepting them.

A notice that could not be sent yet is kept, never consumed (#66589). Telegram refuses sends with
``send_path_degraded`` until its first getUpdates of the polling generation succeeds, and a platform
can still be down when the boot pass runs. The ``.restart_notify.json`` marker used to be unlinked
in ``finally`` either way, so the /restart confirmation was lost. Both markers (this one and the
planned-restart ``.restart_pending.json``) are now replayed when the platform reconnects and when an
adapter's send path heals in place (``_schedule_restart_notice_replay``). A kept requester marker
expires after ``_RESTART_NOTICE_TTL_SECONDS``, so a chat whose platform never comes back cannot leave
it behind for good (it also arms the redelivered-/restart guard of the next boot).
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import time
from typing import Any, Callable, Optional

from agent.i18n import t
from gateway.config import Platform
from gateway.run_shutdown import _send_error, _send_failed

logger = logging.getLogger("gateway.run")

# Long enough for a slow drain plus a platform's reconnect ladder; short enough that a requester
# whose platform never comes back is not answered hours later.
_RESTART_NOTICE_TTL_SECONDS = 30 * 60


def _notice_expired(path) -> bool:
    try:
        return time.time() - path.stat().st_mtime > _RESTART_NOTICE_TTL_SECONDS
    except OSError:
        return True


class GatewayRestartNoticeMixin:
    """``_send_restart_notification`` and the replay that retries it (and the planned-restart notice)."""

    _restart_notice_lock: Optional[asyncio.Lock] = None
    _restart_notice_context: Optional[contextvars.Context] = None
    _restart_notice_claimed: Optional[str] = None  # the requester marker the boot pass read

    def _note_restart_notice_boot(self) -> None:
        """The boot pass reached a restart notice: from here on, replays may run, in this context."""
        if self._restart_notice_context is None:
            self._restart_notice_context = contextvars.copy_context()

    async def _send_restart_notification(self, *, replay: bool = False) -> Optional[tuple[str, str, Optional[str]]]:
        """Notify the chat that initiated /restart that the gateway is back.

        The marker is consumed when the notice is delivered, suppressed, or provably undeliverable.
        It is kept while the requester's platform has no live transport or refuses the send because its
        send path is not ready (Telegram's ``send_path_degraded`` before its first getUpdates),
        so the reconnect / send-path-healed replay can deliver it. One lock serializes the boot pass
        against a replay, so the notice cannot go out twice. A ``replay`` only answers the marker the
        boot pass read: a newer one belongs to a /restart this process has not performed yet."""
        from gateway.run import _hermes_home
        if self._restart_notice_lock is None:
            self._restart_notice_lock = asyncio.Lock()
        if not replay:
            self._note_restart_notice_boot()
        async with self._restart_notice_lock:
            notify_path = _hermes_home / ".restart_notify.json"
            if not notify_path.exists():
                return None
            keep = True  # a send cancelled mid-flight (shutdown) is not proof of delivery: keep it
            try:
                raw = notify_path.read_text(encoding="utf-8-sig")
                if not replay:
                    self._restart_notice_claimed = raw
                elif raw != self._restart_notice_claimed:
                    return None  # the next /restart's marker: not ours to answer or consume
                if _notice_expired(notify_path):
                    logger.warning("Restart notification dropped: still undelivered after %d minutes",
                                   _RESTART_NOTICE_TTL_SECONDS // 60)
                    keep = False
                    return None
                target, keep = await self._deliver_restart_notification(json.loads(raw))
                return target
            except Exception:  # health: allow BLE001 -- moved boundary: a failed notice never breaks the boot pass
                keep = False
                logger.warning("Restart notification failed", exc_info=True)
                return None
            finally:
                if not keep:
                    notify_path.unlink(missing_ok=True)

    async def _deliver_restart_notification(self, data: dict) -> tuple[Optional[tuple[str, str, Optional[str]]], bool]:
        """One send of the requester notice: ``(delivered target or None, keep the marker)``."""
        from gateway.delivery import resolve_delivery_transport
        from gateway.run import _async_profile_runtime_scope, _non_conversational_metadata
        platform_str = data.get("platform")
        chat_id = data.get("chat_id")
        thread_id = data.get("thread_id")
        if not platform_str or not chat_id:
            return None, False
        platform = Platform(platform_str)
        profile = self._marker_profile(data)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        # The REQUESTER's policy: a served profile's own config, else the launch profile's.
        caller_cfg = (getattr(self, "_profile_configs", None) or {}).get(profile) if profile else None
        platform_cfg = (caller_cfg or self.config).platforms.get(platform)
        if platform_cfg is not None and not platform_cfg.gateway_restart_notification:
            logger.info("Restart notification suppressed: %s has gateway_restart_notification=false", platform_str)
            return None, False
        # Relay-aware transport over the REQUESTER'S profile adapter map; ``self.adapters`` is the
        # default profile's, so a secondary's "restarted" notice would leave through the wrong bot.
        adapters, resolve_cfg = self._adapters_for_profile(profile), self.config
        if caller_cfg is not None:
            adapters = self._served_requester_adapters(profile, platform, caller_cfg, adapters, data)
            own = ((getattr(self, "_profile_adapters", None) or {}).get(profile) or {}).get(platform)
            if own is not None and adapters.get(platform) is own:
                resolve_cfg = caller_cfg  # its OWN bot answers to its own config; a lent one to the primary's
        transport = resolve_delivery_transport(platform, resolve_cfg, adapters)
        if transport is None:
            logger.info("Restart notification pending: no live transport for %s yet", platform_str)
            return None, True
        metadata = self._pending_marker_metadata(platform, chat_id, data, transport.adapter)
        if data.get("delivered_via_upstream_relay") is True:
            metadata = dict(metadata or {})
            for field in ("user_id", "scope_id"):
                if data.get(field):
                    metadata[field] = str(data[field])
        owner_home = self._routed_profile_home(profile) if profile else None  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        async with self._async_scope_or_null(_async_profile_runtime_scope, owner_home):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            result = await transport.send(
                platform, str(chat_id), t("gateway.startup.restarted"),
                metadata=_non_conversational_metadata(metadata, platform=platform),
            )
        # adapter.send() catches provider errors (e.g. "Chat not found") and returns
        # SendResult(success=False) rather than raising, so inspect the result before claiming success.
        if _send_failed(result):
            # Kept only for the refusal the delivery ledger also leaves to a reconnect (the same decider):
            # ``retryable`` alone also covers permanent refusals such as "chat not found".
            from gateway.delivery_ledger import is_reconnect_only
            keep = is_reconnect_only(_send_error(result))
            logger.warning(
                "Restart notification to %s:%s was not delivered: %s%s", platform_str, chat_id,
                _send_error(result), " (kept; retried when the platform's send path is ready)" if keep else "",
            )
            return None, keep
        logger.info("Sent restart notification to %s:%s", platform_str, chat_id)
        return (str(platform_str), str(chat_id), str(thread_id) if thread_id else None), False

    def _served_requester_adapters(self, profile, platform, caller_cfg, adapters, data) -> dict:
        """A served requester's candidates: its map minus any Relay it does not own (the layered
        shared-bot map already lends the primary's), plus the process Relay only for a /restart that
        arrived over it, on a platform the profile owns no bot on (connected or not), while its OWN
        config keeps the Relay on (no ``platforms.relay`` block inherits the host's; only an explicit
        ``enabled: false`` opts out). Only the primary's map holds the Relay on a shared host."""
        own = (getattr(self, "_profile_adapters", None) or {}).get(profile) or {}
        owned = {*own, *((getattr(self, "_profile_bot_platforms", None) or {}).get(profile) or ())}
        candidates = {p: a for p, a in adapters.items() if p is not Platform.RELAY or a is own.get(p)}
        caller_relay = caller_cfg.platforms.get(Platform.RELAY)
        relay = self._primary_adapters().get(Platform.RELAY)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if (relay is not None and data.get("delivered_via_upstream_relay") is True and platform not in owned
                and Platform.RELAY not in candidates and (caller_relay is None or caller_relay.enabled)):
            candidates[Platform.RELAY] = relay
        return candidates

    async def _replay_restart_notices(self) -> None:
        await self._send_restart_notification(replay=True)
        await self._replay_pending_planned_restart_notification()

    def _schedule_restart_notice_replay(self) -> None:
        """Replay the owed restart notices (requester + planned-restart home channels) in the
        background: after a reconnect, and when an adapter's send path heals in place.

        Delivery must not hold up adapter recovery or other platforms' reconnects. The task runs in
        the boot pass's context (``_restart_notice_context``, captured when the boot pass reaches a notice):
        both markers are host-wide (they span every served profile and pick each target's own bot), and
        the trigger may fire inside a secondary profile's adapter task, whose scope must not leak in."""
        from gateway.run import _planned_restart_notification_pending, _restart_notification_pending
        context = self._restart_notice_context
        # Before the boot pass the markers are its to send: it reads ``_booted_from_restart`` from them, and
        # the planned-restart fan-out needs every served profile loaded. While this process is going down
        # for a restart, a marker on disk is the NEXT boot's.
        if context is None or getattr(self, "_restart_requested", False) or getattr(self, "_draining", False):
            return
        if not (_restart_notification_pending() or _planned_restart_notification_pending()):
            return
        task = self._retain_background_task(asyncio.get_running_loop().create_task(
            self._replay_restart_notices(), context=context.copy()))
        task.add_done_callback(self._late_failure_callback("restart notification replay failed"))
