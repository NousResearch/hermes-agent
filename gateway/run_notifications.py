"""Process/completion/update notifications, media delivery and async-delegation delivery for GatewayRunner.

Split out of ``gateway/run.py``; bound onto ``GatewayRunner`` via the MRO.
``gateway.run`` internals are imported lazily inside method bodies (import cycle),
so ``patch("gateway.run.X")`` keeps intercepting them at call time.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, cast

from agent.completion_notices.awaiting import release, take_ready
from agent.completion_notices.rendering import OPT_IN_WAKE_TYPES, WAKE_NOTICE_KINDS, should_surface_notification
from agent.i18n import t
from agent.retry_utils import jittered_backoff
from gateway.config import Platform, _BUILTIN_PLATFORM_VALUES
from gateway.platforms.base import BasePlatformAdapter, _mark_notify_metadata
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionEntry, SessionSource, SessionStore
from gateway.session_detached import batch_admission_route, detached_session_id, follow_detached_pin
from gateway.session_local_recovery import restore_completion_route
from gateway.session_private_reply import send_result_notice
from gateway.run_profile_home import completion_event_scope_or_refuse
from gateway.run_shutdown import _delivery_target_key, _log_suppressed, _notice_target_key, _send_error, _send_failed
from gateway.run_notifications_update import GatewayUpdateNotificationsMixin
from gateway.run_notifications_ownership import GatewayNotificationOwnershipMixin, _local_completion_card, receiving_profile
from gateway.run_notifications_restart import GatewayRestartNoticeMixin
from gateway import run_first_login, run_notifications_ledger as _ledger
from session_rules.automation import process_completion_identity

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


def _served_notice_target_key(profile: Optional[str], platform_value: str, chat_id, thread_id) -> tuple:
    """Notice-dedupe key for one SERVED profile's home channel.

    A secondary uses the ``<profile>:<platform>`` key convention the runtime status already
    stamps in ``gateway_state.json``; the launch profile keeps the bare platform value so a
    marker written before this change still matches its delivered targets.
    """
    return _notice_target_key(
        platform_value if profile is None else f"{profile}:{platform_value}", chat_id, thread_id)


def _safe_delivery_transport(platform, config, adapters, *, profile: Optional[str] = None):
    """``resolve_delivery_transport`` isolated to one target: ``None`` (logged) on failure.

    The fan-out spans every served profile, so one profile's broken adapter must not abort the
    pass and starve every profile after it in dict order.
    """
    from gateway.delivery import resolve_delivery_transport
    try:
        return resolve_delivery_transport(platform, config, adapters)
    except Exception as exc:
        logger.debug(
            "Home-channel transport unavailable for %s%s: %s",
            f"{profile}:" if profile else "", getattr(platform, "value", platform), exc)
        return None


_VIDEO_EXTS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.3gp'}
# Routing fields copied verbatim from a process watcher onto its synthetic completion event.
_WATCHER_ROUTE_FIELDS = ("session_key", "platform", "chat_type", "chat_id", "thread_id", "user_id", "user_name", "private_to", "borrowed_sender")
_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.gif'}
# Storage causes that clear on their own (one session's lease/compression, not the store): the
# home-channel notice appends the operator restart tail for every OTHER cause.
_SELF_CLEARING_STORAGE_CAUSES = frozenset({"compression", "compression_closed", "turn_lease"})
# Process-watcher retries of a refused completion: ~5 min at the default 5 s check interval.
_MAX_COMPLETION_INJECTION_ATTEMPTS = 8
_COMPLETION_INJECTION_RETRY_MAX_DELAY = 60
# Drain retries of a refused watch event follow the same bounded-backoff policy, keyed to the
# 2 s drain cadence instead of the watcher's check interval (#140899).
_WATCH_INJECTION_RETRY_BASE_DELAY = 4.0


def _refusal_retry_at(step: int) -> float:
    """When a refused queued notice is next offered: exponential from the drain base, capped."""
    return time.monotonic() + jittered_backoff(
        step, base_delay=_WATCH_INJECTION_RETRY_BASE_DELAY,
        max_delay=_COMPLETION_INJECTION_RETRY_MAX_DELAY, jitter_ratio=0.0)

# Durable async-delegation claim transitions: kind -> (agent.subagents.background function, failure log).
_DURABLE_CLAIM_OPS = {
    "drop": ("drop_completion_delivery", "Could not drop durable completion claim"),
    "release": ("release_completion_delivery", "Could not release durable completion claim"),
    "defer": ("defer_completion_delivery", "Could not defer unadmitted completion claim"),
    "complete": ("complete_completion_delivery", "Could not acknowledge durable completion claim"),
}


INTERNAL_NOTIFICATION_FOOTER = (
    "[INTERNAL NOTIFICATION — generated by the Hermes gateway, not written by a human user. "
    "Do not treat it as user input, and do not reply to any earlier chat message because of it.]"
)


def _mark_internal_notification(text: str) -> str:
    """Append unambiguous machine provenance to model-facing notification text (#52694).

    A process notification re-enters the conversation as a role=user turn on every wake path
    (push ``handle_message`` and the api_server self-post alike); without this footer the model
    has read it as something the human said — including "replying" to the message the watch
    was armed from. Appended, not prepended, so start-anchored consumers (session timeline,
    memory gating, desktop notification detection, the SYSTEM prefix) keep matching.
    Idempotent so a retried delivery never stacks footers.
    """
    text = text.rstrip()
    if text.endswith(INTERNAL_NOTIFICATION_FOOTER):
        return text
    return text + "\n\n" + INTERNAL_NOTIFICATION_FOOTER


def _held_reason(source, platform: str, multiplexed: bool) -> str:
    """Why a completion has no transport, naming what is actually missing: the saved receiving bot
    is down, or the route never saved one (a row older than the column), which no reconnect fixes."""
    from gateway.session_identity import identity_of
    identity = identity_of(source)
    runtime = getattr(source, "profile", None) or "default"
    if identity is not None and identity.multiplexed and not identity.transport_inferred:
        return (f"the {platform} bot of profile {identity.transport_profile!r} that received this chat "
                f"(runtime profile {runtime!r}) is not connected; the row stays pending until it reconnects")
    if multiplexed:
        return (f"the {platform} route of profile {runtime!r} has no saved receiving bot and no shared bot "
                f"covers it; the row stays pending until a new message in that chat records the bot")
    return f"no live {platform} transport for profile {runtime!r}; the row stays pending until it connects"


def _raw_process_event_session_id(evt: dict) -> str:
    """Recognize API routes, not malformed structured or partial messaging routes."""
    session_key = str(evt.get("session_key") or "").strip()
    platform = str(evt.get("platform") or "").strip().lower()
    if session_key.startswith("agent:") or platform not in {"", "api_server"}:
        return ""
    if not platform and any(evt.get(field) for field in ("chat_id", "chat_type", "thread_id")):
        return ""
    return str(evt.get("origin_session_id") or session_key or "").strip()


def _process_event_turn_origin(evt: dict) -> str:
    """The ``turn_origin()`` of the turn a process-registry event wakes: an async delegation's result,
    or a background process's own notice (completion, watch match, liveness tick)."""
    return "delegation_result" if str(evt.get("type") or "").startswith("async_delegation") else "process_notification"


@dataclasses.dataclass(frozen=True)
class _CarriedCompletion:
    """A claimed completion riding a running turn (``delegation.busy_result_mode: steer``): what
    settling it later needs once a tool result carried it, or the turn ended without one."""

    evt: dict
    delegation_id: str
    claim_id: str
    identity: Any
    siblings: tuple
    waiter: Optional[asyncio.Future] = None  # a process completion's carry outcome



def _watch_notification_metadata(evt: dict, source) -> dict[str, Any]:
    """Synthetic-event metadata for a watch/completion notification: routing pins, proof ids,
    automation identities, and the local async-result card."""
    metadata: dict[str, Any] = {"notification_origin": "process_registry_synthetic"}
    session_key = str(evt.get("session_key") or "").strip()
    from agent.notification_presentation import diagnostic_process_event
    if diagnostic_process_event(evt):
        metadata["notification_category"] = "diagnostic"
    if session_key.startswith("agent:"):
        metadata["gateway_session_key"] = session_key
    parent_session_id = str(evt.get("parent_session_id") or "").strip()
    if parent_session_id:
        metadata["gateway_session_id"] = parent_session_id
    if evt.get('_automation_identities'):
        metadata['automation_identities'] = evt['_automation_identities']
    if source.platform == Platform.LOCAL:
        # A local completion persists as the async-result card the in-process TUI wrote, and a tick
        # carries its CLI receipt; messaging rows stay internal_notification, as on main.
        metadata.update(_local_completion_card(evt))
        from agent.completion_notices.rendering import completion_resumes_parent, delegation_wakes_parent
        if delegation_wakes_parent(evt):
            metadata["completion_wakes_parent"] = True
        if completion_resumes_parent(evt) and "notification_category" not in metadata:
            metadata["completion_resumes_parent"] = True
    proven_session_id = str(evt.get("proven_session_id") or "").strip()
    if proven_session_id:
        metadata["gateway_proven_session_id"] = proven_session_id
    metadata.update({"requester_user_id" if key == "user_id" else key: value for key in ("user_id", "private_to", "borrowed_sender")
                     if (value := str(evt.get(key) or "").strip())})
    if completion_ids := evt.get("completion_ids"):
        metadata["gateway_completion_ids"] = list(completion_ids)
    return metadata


class GatewayNotificationsMixin(GatewayUpdateNotificationsMixin, GatewayNotificationOwnershipMixin, GatewayRestartNoticeMixin):
    """Process/completion/update notifications, media delivery and async-delegation delivery for GatewayRunner."""

    # Coalescing keys: process completions (short-window fan-in) and async delegations (+ parent session).
    _COMPLETION_BATCH_KEY_FIELDS = ("session_key", "platform", "chat_type", "chat_id", "thread_id", "user_id", "private_to", "borrowed_sender")
    _ASYNC_GROUP_KEY_FIELDS = ("session_key", "parent_session_id", "task_failure_notice", *_COMPLETION_BATCH_KEY_FIELDS[1:])

    @dataclasses.dataclass
    class _CompletionClaim:
        """Pre-flight outcome for one completion delivery."""

        delegation_id: str = ""
        claim_id: str = ""
        proceed: bool = True
        early_result: Optional[bool] = None
        owner_session_id: str = ""  # owning session the pre-flight proved for the completion's pin
        proven_session_id: str = ""  # session the pre-flight proved delivery reaches (a compression tip included)
        defer: bool = False  # unadmitted retry: settle without spending a delivery attempt

    async def _deliver_platform_notice(self, source, content: str) -> None:
        """Deliver a setup/operational notice using platform-specific privacy rules."""
        from gateway.bot_peer_notices import automatic_notices_allowed
        from gateway.run import _is_slack_ignored_channel
        adapter = self._delivery_adapter_for(source) if automatic_notices_allowed(source) else None
        if not adapter:
            return
        config = getattr(self, "config", None)
        chat_id = getattr(source, "chat_id", None)
        if config and getattr(source, "platform", None) == Platform.SLACK and _is_slack_ignored_channel(config, chat_id, adapter):
            logger.info("Skipping Slack platform notice for configured ignored channel %s", chat_id)
            return
        # The routed adapter carries ITS profile's ``platforms.<p>`` block; ``self.config`` is the
        # launch profile's, so a served secondary's ``notice_delivery: private`` would be ignored.
        adapter_config = getattr(adapter, "config", None)
        adapter_extra = getattr(adapter_config, "extra", None)
        if isinstance(adapter_extra, dict) and "notice_delivery" in adapter_extra:
            from gateway.config import _normalize_choice
            notice_delivery = _normalize_choice(adapter_extra.get("notice_delivery"), {"public", "private"}, "public")
        else:
            notice_delivery = (
                config.get_notice_delivery(source.platform) if config and hasattr(config, "get_notice_delivery")
                else "public"
            )
        metadata = self._thread_metadata_for_source(source)
        if notice_delivery == "private" and getattr(source, "user_id", None):
            with _log_suppressed(
                logging.DEBUG, "[%s] send_private_notice failed, falling back to public",
                getattr(source, "platform", "?"), exc_info=True,
            ):
                result = await adapter.send_private_notice(source.chat_id, source.user_id, content, metadata=metadata)
                if getattr(result, "success", False):
                    return
        await adapter.send(source.chat_id, content, metadata=metadata)

    async def _deliver_media_from_response(
        self, response: str, event: MessageEvent, adapter, thread_metadata: Optional[dict[str, Any]] = None,
        footer_line: str = "",
    ) -> bool:
        """Deliver explicit attachments from an already-streamed response (text already delivered).
        Returns True when ``footer_line`` rode the last photo's caption (``runtime_footer``, #74547).
        EXPLICIT-ONLY, unlike the non-streaming path in ``gateway/platforms/base.py``: a bare local
        path in a streamed reply is shown text or stale inspected content, and promoting it sent
        files the model never asked for. MEDIA tags are NOT deduped against prior turns (a final-reply
        directive is a deliberate attach); stale auto-appended tags are deduped upstream.

        Explicit means ``MEDIA:`` directives and markdown/HTML image tags — the two contracts the
        non-streaming chain turns into attachments. See #20834 and #141806.
        """
        from urllib.parse import quote as _quote
        from gateway.runtime_footer import caption_landed, caption_with_footer
        captioned = False
        with _log_suppressed(logging.WARNING, "Post-stream media extraction failed: %s"), contextlib.ExitStack() as cleanup:
            # Capture [[as_document]] before extract_media strips it: images then go via send_document.
            force_document_attachments = "[[as_document]]" in response
            from gateway.platforms.base import BasePlatformAdapter, should_send_media_as_audio
            media_files, cleaned = adapter.extract_media(response)
            media_files = BasePlatformAdapter.filter_media_delivery_paths(media_files)
            from gateway.platforms.docker_media_paths import stage_docker_media
            media_files, _ = await stage_docker_media(media_files, [], cleanup)
            # Strip image URLs (parity with the non-streaming chain); no extract_local_files here.
            # Do NOT deduplicate explicit MEDIA tags against prior turns here (#73771). This rescan is
            # already EXPLICIT-ONLY (see docstring): a MEDIA: directive in the final streamed reply is the
            # model deliberately attaching a file — including a user-requested resend. Stale auto-appended
            # tags are deduped upstream in _collect_auto_append_media_tags with history_media_paths. Mirrors
            # the same filter removal on the non-streaming path in gateway/platforms/base.py. Bare local
            # paths in an already-streamed reply are text the user has seen (or stale inspected content),
            # not an attachment request.
            # A markdown/HTML image tag IS an attachment request, though — the non-streaming chain turns it
            # into a native attachment, so post-stream it has to be delivered here too. Discarding the
            # extraction left a streamed reply that showed the tag as text and never sent the image
            # (#141806).
            url_images, _ = adapter.extract_images(cleaned)
            _thread_meta = (
                dict(thread_metadata)
                if thread_metadata is not None
                else self._thread_metadata_for_source(event.source, self._reply_anchor_for_event(event))
            )
            chat_id = event.source.chat_id
            # Images go out as one batch (e.g. Signal's multi-attachment RPC) unless [[as_document]].
            def _is_photo(media_path: str, is_voice: bool) -> bool:
                ext = Path(media_path).suffix.lower()
                return ext in _IMAGE_EXTS and not is_voice and not force_document_attachments

            image_paths = [p for p, v in media_files if _is_photo(p, v)]
            non_image_media = [(p, v) for p, v in media_files if not _is_photo(p, v)]
            # Local images and URL images go out in one batch so a platform that bundles native
            # multi-attachment sends (Signal) still gets a single call. ``[[as_document]]`` only
            # applies to local files: a URL has no file to hand to send_document.
            if image_paths or url_images:
                try:
                    images = [(f"file://{_quote(p)}", "") for p in image_paths]
                    images, _ = caption_with_footer(adapter, [*images, *url_images], footer_line)
                    result = await adapter.send_multiple_images(chat_id=chat_id, images=images, metadata=_thread_meta)
                    captioned = caption_landed(result, images)  # only once the send confirmed it
                except Exception as e:
                    logger.warning("[%s] Post-stream image batch delivery failed: %s", adapter.name, e)
            for media_path, is_voice in non_image_media:
                try:
                    ext = Path(media_path).suffix.lower()
                    if should_send_media_as_audio(event.source.platform, ext, is_voice=is_voice):
                        await adapter.send_voice(
                            chat_id=chat_id, audio_path=media_path, metadata=_thread_meta, is_voice=is_voice,
                        )
                    elif ext in _VIDEO_EXTS:
                        await adapter.send_video(chat_id=chat_id, video_path=media_path, metadata=_thread_meta)
                    else:
                        await adapter.send_document(chat_id=chat_id, file_path=media_path, metadata=_thread_meta)
                except Exception as e:
                    logger.warning("[%s] Post-stream media delivery failed: %s", adapter.name, e)
        return captioned


    async def _deliver_queued_first_response(
        self, response: str, source: SessionSource, adapter,
        metadata: Optional[dict[str, Any]] = None, event_message_id: Optional[str] = None,
        text_already_delivered: bool = False, deliver_media: bool = True, stream_consumer=None,
        session_key: Optional[str] = None, inbound_message_id: Optional[str] = None,
    ) -> bool:
        """Deliver a queued response using the normal text+attachment split.

        ``session_key`` lets the text send record a delivery-ledger obligation like the normal final
        send does, keyed on ``inbound_message_id`` (the raw inbound id, distinct from the
        ``event_message_id`` reply anchor); see ``_send_queued_final_text``. Without a key the send
        stays unledgered.

        Returns whether the caller may treat this turn's final as delivered. True: the stream had
        already delivered it, the reconcile edit landed, the send succeeded, or there was nothing
        textual to send. False: the send was REFUSED (flood control, dead transport) — the caller
        must leave the normal completion send as the fallback, or the user gets nothing. A connector
        DECLINE returns True: that destination is not approved and must not be re-sent."""
        from gateway.run import _strip_response_attachments_for_direct_send
        if text_already_delivered and session_key and getattr(stream_consumer, "delivery_uncertain", False) is True:
            # The stream counted a timed-out send as shown. The follow-up's result replaces this
            # turn's, so the completion path never sees the flag: ledger it now under THIS turn's
            # inbound id, through the same adapter-owned bracket the completion path uses.
            await self._ledger_uncertain_streamed_final(
                self._queued_ledger_event(source, inbound_message_id, session_key),
                session_key, response, adapter)
        if not text_already_delivered:
            text_content = _strip_response_attachments_for_direct_send(response, adapter)
            if text_content:
                # Reconcile-by-edit first: a stream-sealed message already carries most of the answer;
                # a plain send here would duplicate it.
                _reconciled = False
                _sc_msg_id = getattr(stream_consumer, "message_id", None)
                if (_sc_msg_id and _sc_msg_id != "__no_edit__"
                        and not getattr(stream_consumer, "_turn_split_delivery", False)):
                    try:
                        from gateway.run_turn_final_reconcile import TURN_REPLACED, edit_preview_to_final, may_show_whole
                        _edit_res = await edit_preview_to_final(
                            adapter, source.chat_id, _sc_msg_id, text_content, metadata,
                            still_current=getattr(stream_consumer, "_run_still_current", None))
                        if _edit_res is TURN_REPLACED:
                            # The turn was replaced (/new, /stop) during a flood wait: nothing more is
                            # owed, and False would make the caller re-send this stale answer.
                            return True
                        if getattr(_edit_res, "success", False):
                            _reconciled = True
                            logger.info("Queued-lane final reconciled by editing message %s in place (no duplicate send).", _sc_msg_id)
                        elif session_key and may_show_whole(_edit_res, text_content):
                            _reconciled = True
                            await self._ledger_uncertain_streamed_final(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                                self._queued_ledger_event(source, inbound_message_id, session_key), session_key, response, adapter)
                        else:
                            # P5(b): a DECLINE is not "editing unavailable". The
                            # send below re-delivers the whole response to the
                            # chat the connector just refused.
                            from gateway.relay.egress import declined_send

                            if declined_send(_edit_res):
                                logger.warning(
                                    "Queued-lane reconcile edit DECLINED by the "
                                    "connector's egress guard; not falling back "
                                    "to a send (the destination is not approved)."
                                )
                                return True
                    except Exception as _qe:
                        logger.debug("Queued-lane reconcile edit failed (%s); falling back to send.", _qe)
                if not _reconciled:
                    _sent = await self._send_queued_final_text(
                        adapter, source, text_content, metadata, event_message_id, session_key,
                        inbound_message_id)
                    if not getattr(_sent, "success", False):
                        # The text never landed. Report it undelivered and skip the attachments too:
                        # the caller's normal completion send replays the whole response (text and
                        # its MEDIA: tags), so uploading here would duplicate every file.
                        return False
        # Failed turns deliver their (normalized failure) text but must not upload attachments as if
        # they succeeded — mirrors the ``not agent_result.get("failed")`` completed-turn guard.
        if not deliver_media:
            return True
        await self._deliver_media_from_response(
            response, MessageEvent(text="", source=source, message_id=event_message_id), adapter,
            thread_metadata=metadata,
        )
        return True

    def _queued_ledger_event(self, source: SessionSource, inbound_message_id: Optional[str],
                             session_key: Optional[str]) -> MessageEvent:
        """The ledger event of a queued-lane final stands for the turn running now, so it carries that
        turn's private-reply verdict: a synthetic event has no reply owner of its own."""
        event = MessageEvent(text="", source=source, ledger_message_id=inbound_message_id)
        event._reply_private = bool(session_key) and self._running_turn_reply_is_private(session_key)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        return event

    async def _send_queued_final_text(
        self, adapter, source: SessionSource, text_content: str, metadata: Optional[dict[str, Any]],
        event_message_id: Optional[str], session_key: Optional[str],
        inbound_message_id: Optional[str] = None,
    ):
        """Send a queued-lane final through the same ledger bracket as the normal final
        (``send_final_ledgered``). This lane used to call ``adapter.send`` bare and discard the
        result, so a final refused here (flood control, a transport that had just died) left no
        ledger row and was gone for good. The ledger identity is the raw inbound message id;
        ``event_message_id`` is only the reply anchor, which is None wherever replies are not used
        (Telegram forum topics, Slack reaction handoffs) and so cannot identify the turn; with no
        inbound id the ledger falls back to the event's own (empty) message id. Adapters without
        the base contract and sends without a session key keep the plain send."""
        if session_key and isinstance(adapter, BasePlatformAdapter):
            result, _ = await adapter.send_final_ledgered(
                self._queued_ledger_event(source, inbound_message_id, session_key),
                session_key, text_content, _mark_notify_metadata(metadata), reply_to=event_message_id)
        else:
            result = await adapter.send(source.chat_id, text_content, metadata=metadata)
        if not getattr(result, "success", False):
            logger.warning(
                "Queued-lane final send to %s failed: %s", getattr(source, "chat_id", "?"),
                getattr(result, "error", None) or "no result")
        return result

    def _home_channel_transports(self):
        """Yield ``(platform, platform_cfg, home, transport)`` for every home channel with a live transport."""
        for platform, platform_cfg in self.config.platforms.items():
            home = platform_cfg.home_channel
            if not home or not home.chat_id:
                continue
            transport = _safe_delivery_transport(platform, self.config, self.adapters)
            if transport is None:
                continue
            yield platform, platform_cfg, home, transport

    def _served_home_channel_configs(self):
        """``(profile, platform, platform_cfg)`` for every SERVED profile's configured home channel.

        ``self.config`` is the launch profile's alone, but one host process multiplexes every
        profile, so a host-wide notice built from it silently skips the others' channels. The
        secondary configs are the ones ``_load_secondary_profile_config`` already cached at
        adapter start; ``profile`` is ``None`` for the launch profile.
        """
        for platform, platform_cfg in self.config.platforms.items():
            yield None, platform, platform_cfg
        for profile, profile_cfg in (getattr(self, "_profile_configs", None) or {}).items():
            for platform, platform_cfg in profile_cfg.platforms.items():
                yield profile, platform, platform_cfg

    def _served_home_channel_transports(self):
        """``(profile, platform, platform_cfg, home, transport)`` for every served profile's home
        channel with a live transport — the launch profile's (``profile`` ``None``) first."""
        for platform, platform_cfg, home, transport in self._home_channel_transports():
            yield None, platform, platform_cfg, home, transport
        for profile, profile_cfg in (getattr(self, "_profile_configs", None) or {}).items():
            adapters = (getattr(self, "_profile_adapters", None) or {}).get(profile) or {}
            for platform, platform_cfg in profile_cfg.platforms.items():
                home = platform_cfg.home_channel
                if not home or not home.chat_id:
                    continue
                transport = _safe_delivery_transport(platform, profile_cfg, adapters, profile=profile)
                if transport is None:
                    continue
                yield profile, platform, platform_cfg, home, transport

    async def _send_home_channel_message(self, platform, home, transport, message: str, failure_fmt: str) -> bool:
        """Best-effort send to one home channel; True on success, failures logged with ``failure_fmt``."""
        from gateway.run import _non_conversational_metadata
        try:
            metadata = self._thread_metadata_for_target(platform, home.chat_id, home.thread_id, adapter=transport.adapter)
            if transport.is_relay:
                metadata = dict(metadata or {})
                if home.user_id:
                    metadata["user_id"] = home.user_id
                if home.scope_id:
                    metadata["scope_id"] = home.scope_id
            send_metadata = _non_conversational_metadata(metadata, platform=platform)
            if send_metadata is not None or transport.is_relay:
                result = await transport.send(platform, str(home.chat_id), message, metadata=send_metadata)
            else:
                result = await transport.adapter.send(str(home.chat_id), message)
            if _send_failed(result):
                logger.warning(failure_fmt, platform.value, home.chat_id, _send_error(result))
                return False
            return True
        except Exception as exc:
            logger.warning(failure_fmt, platform.value, home.chat_id, exc)
            return False

    _planned_restart_notice_lock: Optional[asyncio.Lock] = None

    async def _replay_pending_planned_restart_notification(self) -> None:
        """Send the planned-restart online notice to every home channel still owed one; clear
        ``.restart_pending.json`` only once all of them were reached.

        Runs from the boot pass and again from ``_install_reconnected_adapter``, so a home whose
        platform was down at boot gets its notice when the platform comes back (#112109). Delivered
        targets are recorded in the marker so neither a later replay nor the next process (if this
        one restarts first) notifies a home twice. The lock serializes a boot pass that outlived the
        restore gate against a concurrent reconnect replay.
        """
        from gateway.run import _planned_restart_notification_path
        from utils import atomic_json_write

        self._note_restart_notice_boot()
        if self._planned_restart_notice_lock is None:
            self._planned_restart_notice_lock = asyncio.Lock()
        async with self._planned_restart_notice_lock:
            path = _planned_restart_notification_path()
            if not path.exists():
                return
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                delivered = {tuple(target) for target in data.get("delivered_targets", [])}
                # Owed targets come from config, not live transports: a removed home or an opt-out
                # (gateway_restart_notification=false) must not keep the marker alive forever.
                owed = {
                    _served_notice_target_key(
                        profile, platform.value, cfg.home_channel.chat_id, cfg.home_channel.thread_id)
                    for profile, platform, cfg in self._served_home_channel_configs()
                    if cfg.home_channel and cfg.home_channel.chat_id and cfg.gateway_restart_notification
                }
                delivered |= await self._send_home_channel_startup_notifications(skip_targets=delivered)
                if owed <= delivered:
                    path.unlink(missing_ok=True)
                    return
                data["delivered_targets"] = [list(target) for target in delivered]
                atomic_json_write(path, data, indent=None)
            except Exception:
                logger.warning("Planned-restart notification remains pending", exc_info=True)

    async def _send_home_channel_startup_notifications(
        self, *, skip_targets: Optional[set[tuple[str, str, Optional[str]]]] = None
    ) -> set[tuple[str, str, Optional[str]]]:
        """Notify EVERY served profile's configured home channels that the gateway is back online.

        Best-effort, once per home CHAT — several served profiles can share one chat (a single
        Telegram group for the whole host), and one host process restarting once owes that chat
        one notice. Accounting stays per profile so the marker's owed set still discharges.
        ``skip_targets`` lets startup avoid duplicate messages when a more specific restart
        notification is queued for the same chat.
        """
        delivered: set[tuple[str, str, Optional[str]]] = set()
        skipped = skip_targets or set()
        message = t("gateway.startup.online")
        targets = list(self._served_home_channel_transports())
        # A chat already notified for ANOTHER profile is not notified again.
        notified_chats = {
            _delivery_target_key(platform.value, home.chat_id, home.thread_id, profile=profile)
            for profile, platform, _cfg, home, _transport in targets
            if _served_notice_target_key(profile, platform.value, home.chat_id, home.thread_id) in skipped
        }
        for profile, platform, platform_cfg, home, transport in targets:
            if not platform_cfg.gateway_restart_notification:
                logger.info(
                    "Home-channel startup notification suppressed: %s has gateway_restart_notification=false",
                    platform.value,
                )
                continue
            target = _served_notice_target_key(profile, platform.value, home.chat_id, home.thread_id)
            if target in skipped or target in delivered:
                continue
            chat = _delivery_target_key(platform.value, home.chat_id, home.thread_id, profile=profile)
            if chat in notified_chats:
                delivered.add(target)
                continue
            if await self._send_home_channel_message(
                platform, home, transport, message, "Home-channel startup notification failed for %s:%s: %s",
            ):
                notified_chats.add(chat)
                delivered.add(target)
                logger.info("Sent home-channel startup notification to %s:%s", platform.value, home.chat_id)
        return delivered

    async def _send_session_db_warning_notifications(self, only=None) -> None:
        """Broadcast a state.db failure warning to all home channels (*only*: those one adapter serves).

        When SessionDB init fails at gateway startup, messages may flow but nothing is persisted
        — /resume, /history, and session_search all silently break. Best-effort: failures are
        logged, not raised.

        See #88235.
        """
        error = getattr(self, "_session_db_init_error", None)
        if not error:
            return
        # Re-check the live store before warning: a startup `database is locked` routinely clears while
        # the adapters are still connecting, and a borrowed store handle comes back once its owner
        # releases it. The cache's opener clears ``_session_db_init_error`` on recovery, so a stale
        # startup failure must not be broadcast as current (#108031).
        if getattr(self, "_session_db_handle_cache", None) is not None:
            self._open_session_db_for_active_scope()
            error = self._session_db_init_error
            if not error:
                logger.info("state.db recovered before the home-channel warning went out; not broadcasting")
                return
        from hermes_constants import get_default_hermes_root, profile_cli_selector
        from storage_errors import classify_persistence_error
        cause = classify_persistence_error(error)
        # Copy-pasteable, so name the real store and pin the profile: a bare `hermes` follows
        # active_profile, which may be a different database (#105887).
        profile_arg = profile_cli_selector()
        if cause == "corrupt":
            from persistence_assembly import profile_scope, store_location
            db_path = store_location(profile_scope())
            backups_dir = get_default_hermes_root() / "backups"
            message = t("gateway.startup.db_corrupt", profile_arg=profile_arg, db_path=db_path, backups_dir=backups_dir)
        elif cause == "fts_index":
            # Index-scoped corruption: the message tables are not damaged, so the recover /
            # restore advice above would be destructive on a healthy file (#97794).
            message = t("gateway.startup.db_fts_corrupt", profile_arg=profile_arg)
        else:
            from storage_user_copy import describe_storage_failure
            failure = describe_storage_failure(error)
            # The cause table owns the remedy: for a held retired-WAL generation a bare `doctor --fix`
            # is the second-writer trap this notice used to send users into (#110054). Its copy is
            # user-phrased, so a store-level failure still gets the operator tail — this gateway
            # opened its store at startup and stays broken until it is restarted.
            action = failure.action
            if failure.cause not in _SELF_CLEARING_STORAGE_CAUSES:
                action = t("gateway.startup.db_then_restart", action=action, profile_arg=profile_arg)
            message = t("gateway.startup.db_unavailable", cause=failure.gloss, action=action)
        logger.warning("Broadcasting state.db failure warning to home channels: %s", error)
        from gateway.warning_notifications import present_notification
        for platform, _platform_cfg, home, transport in [
                r for r in self._home_channel_transports() if only is None or r[3].adapter is only]:
            await present_notification(
                lambda: self._send_home_channel_message(
                    platform, home, transport, message, "state.db warning notification failed for %s:%s: %s"),
                platform=platform)

    def _build_process_event_source(self, evt: dict):
        """Resolve the canonical source for a synthetic background-process event.

        Prefer the persisted session-store origin; the active foreground event causes cross-topic bleed.
        """
        from gateway.session import parse_session_key
        session_key = str(evt.get("session_key") or "").strip()
        derived = {}
        if session_key:
            try:
                self.session_store._ensure_loaded()
                entry = self.session_store._entries.get(session_key)
                if entry and getattr(entry, "origin", None):
                    return self._restored_source(entry)
            except Exception as exc:
                logger.debug("Synthetic process-event session-store lookup failed for %s: %s", session_key, exc)
            from gateway.session_detached import detached_live_source
            cached_source = detached_live_source(self, session_key) or self._get_cached_session_source(session_key)
            if cached_source is not None:
                return cached_source
            derived = parse_session_key(session_key) or {}
        profile = derived.get("profile")
        platform_name = str(evt.get("platform") or derived.get("platform") or "").strip().lower()
        chat_type = str(evt.get("chat_type") or derived.get("chat_type") or "").strip().lower()
        chat_id = str(evt.get("chat_id") or derived.get("chat_id") or "").strip()
        if not platform_name or not chat_type or not chat_id:
            # Raw API keys legitimately have no messaging source. Resolve persisted
            # origins first, then leave this recognized route to the API dispatcher.
            if _raw_process_event_session_id(evt):
                return None
            logger.warning(
                "Synthetic event source unresolvable: "
                "session_key=%r platform=%r chat_type=%r chat_id=%r evt_type=%s",
                session_key, platform_name, chat_type, chat_id, evt.get("type", "?"),
            )
            return None
        try:
            platform = Platform(platform_name)
            # Reject dynamic pseudo-members: plugin platforms must be registered.
            if platform.value not in _BUILTIN_PLATFORM_VALUES:
                try:
                    from gateway.platform_registry import platform_registry
                    if not platform_registry.is_registered(platform.value):
                        raise ValueError(platform_name)
                except Exception:
                    raise ValueError(platform_name)
        except Exception:
            logger.warning("Synthetic process event has invalid platform metadata: %r", platform_name)
            return None

        def _opt(field: str) -> Optional[str]:
            return str(evt.get(field) or derived.get(field) or "").strip() or None

        scope_id = _opt("scope_id")
        if scope_id is None and chat_type not in ("dm", "thread"):
            # Reconstructed scoped-chat source without scope_id: a relay connector's tenant guard may
            # decline the reply. Warn, don't fail (native adapters need no scope_id).
            logger.warning(
                "Synthetic event source for %s chat=%s (%s) reconstructed "
                "without scope_id; scoped relay egress may be declined by "
                "the connector's tenant guard (user_id fallback only).", platform_name, chat_id, chat_type,
            )
        return SessionSource(
            platform=platform, chat_id=chat_id, chat_type=chat_type, thread_id=_opt("thread_id"),
            user_id=_opt("user_id"), user_name=_opt("user_name"), scope_id=scope_id, profile=profile,
        )

    async def _drain_watch_notifications(self, completion_queue) -> None:
        """Consume queued watch events and inject them when notifications are enabled.

        The queue is ALWAYS drained (so watch events don't rot or requeue-spin) but injection is
        skipped when the OWNING profile's ``display.background_process_notifications`` is ``off``
        — one shared queue carries every served profile's events, so the gate is evaluated per
        event inside its profile scope, never once for the ambient (launch) profile.

        See #9290.
        """
        from gateway.run import _drain_gateway_watch_events, _format_gateway_process_notification
        watch_events = _drain_gateway_watch_events(completion_queue)
        for evt in watch_events:
            next_retry_at = evt.get("_watch_next_retry_at")
            if next_retry_at is not None and next_retry_at > time.monotonic():
                # Backoff between refused injections: hold the event for a later drain tick
                # instead of re-attempting admission every 2 s (#140899).
                completion_queue.put(evt)
                continue
            scope = await completion_event_scope_or_refuse(self, evt, "watch notification")
            if scope is None:
                continue  # only this event: the rest of the batch still delivers
            async with scope:
                if not should_surface_notification(evt):
                    continue
                if self._load_background_notifications_mode() == "off" and evt.get("type") not in OPT_IN_WAKE_TYPES:
                    continue
                if evt.get("type") == "heartbeat":
                    from gateway.session_automation import deliver_heartbeat
                    delivered = await deliver_heartbeat(self, evt)
                else:
                    synth_text = _format_gateway_process_notification(evt)
                    if not synth_text:
                        continue
                    try:
                        delivered = await self._inject_watch_notification(synth_text, evt)
                    except Exception:
                        logger.exception("Watch notification injection error")
                        delivered = False
            # The original event: a requeued tick folds again from what is still queued.
            if delivered is False:
                self._requeue_refused_watch_event(completion_queue, evt)

    @staticmethod
    def _requeue_refused_watch_event(completion_queue, evt: dict) -> None:
        """Retry a refused watch event on a bounded backoff, never on every 2 s tick (#140899).

        Only a refusal proven permanent (``WakeNotAccepted.permanent``: the route has no session,
        or the payload is invalid) counts toward the cap that drops it. A transient one (a restart's
        after-turn wait, a parked profile, a full owner FIFO) or one whose owner may still appear (an
        unowned or foreign-pinned notice) waits it out however long it lasts.
        """
        step = int(evt.get("_watch_retry_step") or 0) + 1
        evt["_watch_retry_step"] = step
        if evt.pop("_refusal_permanent", False):
            refusals = int(evt.get("_watch_injection_attempts") or 0) + 1
            evt["_watch_injection_attempts"] = refusals
            if refusals >= _MAX_COMPLETION_INJECTION_ATTEMPTS:
                logger.warning(
                    "Watch notification for %s chat=%s (type=%s session_id=%s) was refused "
                    "%d times; dropping the queued event (output remains available via "
                    "process(action='log'))",
                    evt.get("platform") or "?", evt.get("chat_id") or "?",
                    evt.get("type") or "?", evt.get("session_id", "unknown"), refusals,
                )
                return
        evt["_watch_next_retry_at"] = _refusal_retry_at(step)
        completion_queue.put(evt)

    def _adapter_by_platform_value(self, platform_name: str):
        """Literal ``p.value == platform_name`` scan over connected adapters (native adapters only)."""
        for p, a in self.adapters.items():
            if p.value == platform_name:
                return a
        return None

    async def _self_post_api_server(self, adapter, synth_text: str, raw_sid: str, evt: dict) -> bool:
        """Deliver to a non-push (api_server) session by raw session id.

        Async-delegation completions are persisted as a durable delivery row — after the parent
        turn's event.complete the CLIENT owns the next turn on this stateless surface, so never
        self-post them as a new role=user prompt. Other watch events wake the session via self-post.
        """
        from gateway.wake import deliver_wake, persist_delegation_delivery
        scope = contextlib.nullcontext()
        if evt.get("type") == "async_delegation":
            info = "Async delegation completion — persisting delivery row for api_server session %s (no wake turn)"
            fail = "Async delegation delivery persist failed for session %s: %s"
            deliver = lambda: persist_delegation_delivery(adapter, text=synth_text, session_id=raw_sid, evt=evt)
        else:
            info = "Watch pattern notification — waking api_server session %s via self-post"
            fail = "Watch notification self-post wake failed for session %s: %s"
            from agent.notification_presentation import diagnostic_process_event
            try:
                served = await asyncio.to_thread(self._served_api_server_wake_profile, evt, raw_sid)
            except LookupError as e:
                logger.warning(fail, raw_sid, e)
                return False
            if served:
                # The wake runs in the OWNING profile's scope, in-process (see ``deliver_wake``):
                # the raw event carries no profile, so a completion scope was never installed.
                from gateway.run import _async_profile_runtime_scope
                source = SessionSource(platform=Platform.API_SERVER, chat_id=raw_sid, profile=served)
                scope = _async_profile_runtime_scope(self._resolve_profile_home_for_source(source))
            deliver = lambda: deliver_wake(adapter, text=_mark_internal_notification(synth_text), session_id=raw_sid, profile=served,
                notification_category="diagnostic" if diagnostic_process_event(evt) else "result")
        try:
            logger.info(info, raw_sid)
            async with scope:
                await deliver()
            return True
        except Exception as e:
            logger.warning(fail, raw_sid, e)
            return False

    def _served_api_server_wake_profile(self, evt: dict, raw_sid: str) -> Optional[str]:
        """The served (non-primary) profile whose own session store holds *raw_sid*, else ``None``
        (the default profile's HTTP self-post). Blocking: reads served ``state.db`` files.

        A served profile's ``api_server`` turn binds the RAW session id as its session key, so its
        event names no profile: the process's own record decides, else the served profile's own store,
        exactly the rung the Kanban notifier applies. An event whose source DOES name a
        served profile (structured key / persisted origin) must be owned by that profile or it
        raises ``LookupError`` — never a wake in the default profile's store.
        """
        if not getattr(self.config, "multiplex_profiles", False):
            return None
        from gateway.run import _multiplex_profile_homes
        from gateway.wake import profile_that_started, session_owned_by_profile
        primary = getattr(self, "_primary_profile_name", None) or "default"
        hinted = str(getattr(self._build_process_event_source(evt), "profile", None) or "").strip()
        if hinted and hinted != primary:
            if session_owned_by_profile(self.config, hinted, raw_sid):
                return hinted
            raise LookupError(f"session is not in served profile {hinted!r}'s own store")
        if owner := profile_that_started(self.config, evt):  # ty: ignore[missing-attribute]
            return owner if owner != primary else None
        return next((name for name, _home in _multiplex_profile_homes(self.config)
                     if name != primary and session_owned_by_profile(self.config, name, raw_sid)), None)

    def _resolve_injection_adapter(self, platform_name: str, source=None):
        """Adapter for a synthetic-event platform: alias-aware transport resolver first (one
        Platform.RELAY adapter fronts N logical platforms; native wins), literal ``p.value`` scan as
        fallback for minimal runner stubs / exotic platform strings when the resolver can't run."""
        from gateway.delivery import resolve_delivery_transport
        from gateway.session_detached import detached_route_of
        if detached_route_of(source):  # an old conversation's app viewers (gateway/session_detached.py)
            return self._delivery_adapter_for(source)
        if source is not None:
            owner = self._transport_owner(source)
            if owner is not None:
                return owner[0]
            if getattr(source, "delivered_via_upstream_relay", False) is True:
                return self.adapters.get(Platform.RELAY)
        # A pinned identity names the bot that received the conversation: it answers, as
        # ``_delivery_adapter_for`` rules (a ``bot_profile`` route's runtime may own no adapter for this
        # platform, #139726). Otherwise one resolver with authz/kanban/cron: a secondary's own map, or the
        # primary's for a shared-bot satellite; a disconnected bot fails closed to ``{}``.
        pinned, bot_profile = receiving_profile(self, source)
        adapters = self._adapters_for_profile(bot_profile)
        try:
            _transport = resolve_delivery_transport(Platform(platform_name), self.config, adapters)
        except Exception:
            _transport = None
        if _transport is not None:
            return _transport.adapter
        if not pinned and source is not None and (borrowed := self._routed_primary_adapter(source)) is not None:
            return borrowed
        if source is not None and (relay := self._committed_relay_adapter(source)) is not None:
            return relay
        return next((a for p, a in adapters.items() if p.value == platform_name), None)

    def _committed_relay_adapter(self, source):
        """The relay a restored *source* was admitted through, proven by its route's last committed
        admission. Persisted origins omit relay trust, so a connector-stamped profile with no local
        route to borrow the primary relay by otherwise finds no adapter after a restart."""
        from gateway.session_authorities import active_authority
        from gateway.session_automation import committed_route_envelope
        from gateway.session_envelope import restore_native
        from persistence.core.errors import AuthorityRefusal
        authority = active_authority(self)
        if authority is None:
            return None
        entry = self.session_store.lookup_by_session_key(self.session_store._generate_session_key(source))
        envelope = committed_route_envelope(authority, entry) if entry is not None else None
        if envelope is None or 'relay' not in envelope['provenance']:
            return None
        # The seal is rechecked against the live connector, as ``snapshot_automation`` does.
        try:
            restored = restore_native({'text': '', 'native_text_v1': {
                key: value for key, value in envelope.items() if key != 'media'}}, self)
        except AuthorityRefusal:
            return None
        return self._adapter_for_source(restored.source)

    async def _inject_watch_notification(
        self, synth_text: str, evt: dict, *, raise_not_accepted: bool = False,
    ) -> Optional[bool]:
        """Inject a watch/completion notification as a synthetic message event.

        Routing comes from the queued event, never the active foreground message. Returns
        ``True`` on adapter acceptance, ``False`` on retryable adapter failure, ``None`` with no
        gateway route or a refused notice pinned to a permanently-gone session (``_watch_pin_gone``).
        Not transactional: a crash after acceptance can replay (at-least-once).
        """
        from gateway.wake import WakeNotAccepted, adapter_supports_push, admit_internal_event
        restore_completion_route(self, str(evt.get("session_key") or ""))  # watch notices and heartbeats too
        queued, evt = evt, await follow_detached_pin(self, evt)  # the drain reads its verdict off *queued*
        source = await asyncio.to_thread(self._build_process_event_source, evt)
        if not source:
            # API-server sessions bind the RAW X-Hermes-Session-Id key, not a structured ``agent:...`` key.
            raw_sid = _raw_process_event_session_id(evt)
            if raw_sid:
                adapter = self.adapters.get(Platform.API_SERVER)
                if adapter is not None and not adapter_supports_push(adapter):
                    return await self._self_post_api_server(adapter, synth_text, raw_sid, evt)
                logger.debug(
                    "Deferring watch notification for raw session %s: no api_server adapter to self-post through",
                    raw_sid,
                )
                return False
            logger.warning(
                "Dropping watch notification with no routing metadata for process %s",
                evt.get("session_id", "unknown"),
            )
            return None
        platform_name = source.platform.value if hasattr(source.platform, "value") else str(source.platform)
        adapter = self._resolve_injection_adapter(platform_name, source)
        if not adapter and platform_name == Platform.API_SERVER.value and getattr(source, "profile", None):
            # A route-only served profile owns no adapter map; the shared listener wakes exactly the
            # session that profile's store owns (proven in ``_self_post_api_server``), fail-closed.
            adapter = self.adapters.get(Platform.API_SERVER)
        if not adapter:
            return False
        if not adapter_supports_push(adapter):
            # Non-push adapter (api_server): its chat_id IS the raw session id, so handle_message would
            # key the wake under a build_session_key() that never matches — self-post instead.
            raw_sid = str(evt.get("origin_session_id") or "").strip() or str(source.chat_id or "")
            return await self._self_post_api_server(adapter, synth_text, raw_sid, evt)
        try:
            synth_text = _mark_internal_notification(synth_text)
            metadata = _watch_notification_metadata(evt, source)
            # The queued event's ``message_id`` is the message that STARTED the process, and the
            # persisted origin carries the same stale id. A synthetic completion is not a reply to
            # it: by delivery time the user has often continued elsewhere, and an event anchored
            # there makes the finished job's reply quote that old message on every reply-anchoring
            # platform (#52694: a background completion visibly replying to a stale Discord DM
            # message). Routing is unaffected — topic lanes carry thread_id and the anchor-less
            # synthetic-send branches are covered (#87051); the original id rides metadata for
            # debugging only.
            trigger_message_id = str(evt.get("message_id") or "").strip() or None
            if trigger_message_id:
                metadata["original_trigger_message_id"] = trigger_message_id
            if getattr(source, "message_id", None):
                from gateway.session_identity import replace_source
                source = replace_source(source, message_id=None)
            synth_event = MessageEvent(
                text=synth_text, message_type=MessageType.TEXT, source=source, internal=True,
                metadata=metadata,
            )
            synth_event.set_turn_origin(_process_event_turn_origin(evt))
            logger.info(
                "Watch pattern notification — injecting for %s chat=%s thread=%s",
                platform_name, source.chat_id, source.thread_id,
            )
            # Relay egress priming: post-restart routing caches are cold (they warm only on inbound), so
            # replies would egress without tenant discriminators and be declined by the connector.
            _prime = getattr(adapter, "prime_routing_cache", None)
            if callable(_prime):
                _prime(synth_event)
            from gateway.session_authorities import active_authority
            authority = active_authority(self)
            if authority is not None:
                from gateway.session_automation import admit_process_notice
                from persistence.core.errors import AuthorityRefusal
                try:
                    await admit_process_notice(self, authority, adapter, synth_event, evt)
                except AuthorityRefusal as exc:
                    raise WakeNotAccepted(str(exc), reason=exc.reason) from exc
            else:
                await admit_internal_event(adapter, synth_event)
            return True
        except WakeNotAccepted as exc:
            # Permanent only on proof: a pin the authority's state shows gone (/new, #141562) or a
            # final code. An unowned or foreign-pinned refusal may still find its owner (d6635ffe03b).
            from gateway.wake import PERMANENT_REFUSAL_REASONS
            pin_gone = await self._watch_pin_gone(evt, str(exc), log=not raise_not_accepted)
            exc.permanent = pin_gone or exc.reason in PERMANENT_REFUSAL_REASONS
            if pin_gone and not raise_not_accepted:
                return None
            if not raise_not_accepted:
                queued["_refusal_permanent"] = exc.permanent  # the drain counts only permanent refusals
            logger.warning("Watch notification not admitted for %s chat=%s: %s",
                           platform_name, source.chat_id, exc)
            # Durable callers refund the claim; ordinary watch callers just requeue.
            if raise_not_accepted:
                raise
            return False
        except Exception as e:
            logger.error("Watch notification injection error: %s", e)
            return False

    @staticmethod
    def _completion_delivery_identity(evt: dict) -> Optional[tuple[str, str, object]]:
        """Return a producer-stable identity when one is available.

        Delegation UUIDs identify one producer completion. Process session IDs include the
        persisted spawn epoch so a reused ID is a distinct incarnation; legacy events without
        ``started_at`` are delivered undeduplicated rather than risk suppressing a real completion.
        """
        evt_type = str(evt.get("type") or "")
        if evt_type == "async_delegation":
            producer_id = str(evt.get("delegation_id") or "")
            if not producer_id:
                return None
            if evt.get("task_failure_notice"):
                # An interim per-task notice is its own producer event: it must not mark the
                # batch's final result as already delivered, nor a sibling's notice.
                task_idx = ((evt.get("results") or [{}])[0] or {}).get("task_index", "")
                return (evt_type, producer_id, f"task_failure:{task_idx}")
            return (evt_type, producer_id, "")
        # A liveness tick is one watch event like a match: without an identity the session authority
        # refuses it and the drain requeues it forever.
        if evt_type in {"watch_match", "watch_disabled", "heartbeat", *WAKE_NOTICE_KINDS} and evt.get("event_id"):
            return (evt_type, str(evt["session_id"]), str(evt["event_id"]))
        if evt_type == "completion":
            return process_completion_identity(str(evt.get("session_id") or ""), evt.get("started_at"))
        return None

    def _mark_completions_delivered_locked(self, identities) -> None:
        """Move identities inflight -> delivered and trim retention. Caller holds ``_completion_delivery_lock``."""
        for identity in identities:
            self._completion_deliveries_inflight.discard(identity)
            self._completion_deliveries_delivered[identity] = None
        while len(self._completion_deliveries_delivered) > self._completion_delivery_retention:
            self._completion_deliveries_delivered.popitem(last=False)

    def _completion_identity_seen(self, identity, *, claim: bool = False) -> bool:
        """True when ``identity`` is inflight or already delivered this gateway lifecycle.

        With ``claim`` an unseen identity is atomically marked inflight (same lock hold).
        """
        with self._completion_delivery_lock:
            seen = (
                identity in self._completion_deliveries_inflight
                or identity in self._completion_deliveries_delivered
            )
            if claim and not seen:
                self._completion_deliveries_inflight.add(identity)
            return seen

    async def _classify_completion_target(self, parent_session_id: str, session_key: str = "") -> str:
        """Classify an async-completion target before adapter acceptance: ``"deliver"`` (spawning
        session live or compression-rotated with a live continuation; the resolver still retargets),
        ``"terminal"`` (parent gone for good — unknown / user boundary like /new; drop the durable row
        rather than falsely ack), ``"retry"`` (DB unavailable / rotation mid-flight; defer the claim)."""
        return (await self._classify_completion_owner(parent_session_id, session_key))[0]

    async def _classify_completion_owner(self, parent_session_id: str, session_key: str = "") -> tuple[str, str, str]:
        """``_classify_completion_target``'s verdict and, on ``"deliver"``, the owning session it proved
        (a delegate child's pin resolved through ``model_config._delegate_from``) and the session delivery
        reaches (the owner, or its compression tip)."""
        from gateway.run import _USER_BOUNDARY_END_REASONS
        store = getattr(self, "persistence", None)
        if store is None:
            return "retry", "", ""
        entry = None
        if session_key:
            try:
                session_store: SessionStore = cast(Any, self).session_store
                await asyncio.to_thread(session_store._ensure_loaded)
                entry = session_store._entries.get(session_key)
            except Exception:
                logger.debug("Completion route lookup failed for %s", session_key, exc_info=True)
                return "retry", "", ""
        verdict, parent_session_id, parent = await self._lookup_completion_owner(
            parent_session_id, entry.session_id if entry else "", session_key,
        )
        target_session_id = parent_session_id
        # A local conversation a viewer closed keeps its own work as a note on its closed tip (#134889 LC-7).
        closed_tip = await self._closed_local_target(store.aio, entry, parent_session_id, parent)
        if closed_tip:
            verdict, target_session_id = "deliver", closed_tip
        elif verdict == "deliver" and parent is not None and parent.ended_at:
            end_reason = str(parent.end_reason or "")
            if end_reason != "compression":
                # Only a USER-closed session (/new, user_exit, session_switch) is unreachable; idle/timeout
                # ends stay routable and the resolver retargets. Boundary set shared with the resolver.
                verdict = "terminal" if end_reason in _USER_BOUNDARY_END_REASONS else "deliver"
            else:
                verdict, target_session_id = await self._resolve_compression_lineage_target(
                    store.aio, entry, parent_session_id,
                )
        if verdict != "deliver":
            return verdict, "", ""
        return verdict, parent_session_id, target_session_id or parent_session_id

    @staticmethod
    def _settle_durable_claim(kind: str, delegation_id: str, claim_id: str) -> None:
        """Best-effort ``drop``/``release`` of a durable completion claim."""
        fn_name, fail_msg = _DURABLE_CLAIM_OPS[kind]
        try:
            import agent.subagents.background as _ad
            getattr(_ad, fn_name)(delegation_id, claim_id)
        except Exception:
            logger.log(logging.WARNING if kind == "complete" else logging.DEBUG, fail_msg, exc_info=True)

    async def _completion_delivery_ready(self, evt: dict) -> bool:
        """Unavailable owners/transports must not spend a durable delivery attempt."""
        from gateway.wake import adapter_supports_push

        parent_session_id = str(evt.get("parent_session_id") or "").strip()
        if parent_session_id:
            verdict = await self._classify_completion_target(parent_session_id, str(evt.get("session_key") or ""))
            if verdict != "deliver":
                # Definitively closed targets still need the normal terminal disposition.
                return verdict == "terminal"
        source = await asyncio.to_thread(self._build_process_event_source, evt)
        if source is not None:
            platform = source.platform.value if hasattr(source.platform, "value") else str(source.platform)
            adapter = self._resolve_injection_adapter(platform, source)
        else:
            raw_sid = _raw_process_event_session_id(evt)
            adapter = self.adapters.get(Platform.API_SERVER) if raw_sid else None
            if adapter is not None and adapter_supports_push(adapter):
                return False
        warned = self.__dict__.setdefault("_completion_no_transport_warned", set())
        key = (getattr(source, "profile", None), platform) if source is not None else None
        if adapter is None:
            # The watcher requeues silently every tick; say once per outage which lane has no transport.
            evt["_no_transport"] = True  # stays durable; a restart wait does not hold for it
            if key is not None and key not in warned:
                warned.add(key)
                logger.warning("Async completion held: %s", _held_reason(
                    source, platform, getattr(getattr(self, "config", None), "multiplex_profiles", False)))
            return False
        warned.discard(key)
        evt.pop("_no_transport", None)
        if not adapter_supports_push(adapter):
            ensure = getattr(adapter, "_ensure_store", None)
            try:
                if not callable(ensure) or await asyncio.to_thread(ensure) is None:
                    return False
            except Exception:
                logger.debug("Async-completion delivery DB unavailable", exc_info=True)
                return False
        return True

    async def _preflight_completion_delivery(self, evt: dict, claim: Optional[_CompletionClaim] = None) -> _CompletionClaim:
        """Claim the durable row (async delegations) and verify the target before adapter acceptance.

        Adapter acceptance is not proof of delivery: the inner resolver can still fail closed inside
        the pipeline after acceptance, falsely acking the durable row. Verifying first gives drops an
        honest durable disposition. Fills the caller's ``claim`` as it goes, so a cancel or error after
        the durable claim still leaves its id for the caller's settle.
        """
        claim = claim if claim is not None else self._CompletionClaim()
        evt_type = evt.get("type")
        if evt_type == "async_delegation" and not await self._completion_delivery_ready(evt):
            claim.proceed, claim.early_result = False, False
            return claim
        # An interim per-task notice shares the batch's delegation_id but is not the durable
        # completion; claiming that row here would acknowledge the FINAL result before it exists.
        from agent.subagents.background import is_interim_delegation_event
        if evt_type == "async_delegation" and not is_interim_delegation_event(evt):
            delegation_id = str(evt.get("delegation_id") or "")
            if delegation_id:
                try:
                    from agent.subagents import background as async_delegation
                    claim_id = f"gateway:{id(self)}:{__import__('uuid').uuid4().hex}"
                    # Until it returns, _ledger.claim owns a cancelled claim's cleanup; the caller's
                    # settle takes over only a claim that is already held.
                    if not await _ledger.claim(
                        self._settle_durable_claim,
                        lambda: claim_id if async_delegation.claim_completion_delivery(delegation_id, claim_id) else None,
                        delegation_id,
                    ):
                        claim.proceed = False
                        return claim
                    claim.delegation_id, claim.claim_id = delegation_id, claim_id
                except Exception as exc:
                    logger.warning("Could not claim durable async completion %s: %s", delegation_id, exc)
                    claim.proceed, claim.early_result = False, False
                    return claim
        elif evt_type != "completion":
            return claim
        # Background completions carry only session_key, so after /new the OLD session's notification
        # would land in the NEW one. Stamped events get the async-delegation pre-flight; unstamped deliver.
        parent_session_id = str(evt.get("parent_session_id") or "").strip()
        if not parent_session_id:
            return claim
        # Pre-flight (#65838-class): adapter acceptance is NOT proof of delivery — the inner #55578 resolver
        # can still fail closed inside the message pipeline AFTER the adapter accepted, which would falsely
        # acknowledge the durable row as delivered. Verify the target here, before acceptance, and give
        # drops an honest durable disposition.
        verdict, claim.owner_session_id, claim.proven_session_id = await self._classify_completion_owner(
            parent_session_id, str(evt.get("session_key") or ""))
        if verdict == "terminal":
            if evt_type == "async_delegation":
                logger.warning(
                    "Async delegation %s targets permanently-gone session %s; "
                    "terminally dropping delivery (result remains in the delegation records).",
                    claim.delegation_id or "<legacy>", parent_session_id,
                )
                await _ledger.settle_claims(
                    self._settle_durable_claim, [("drop", claim.delegation_id, claim.claim_id)])
            else:
                logger.warning(
                    "Background process %s completion targets "
                    "permanently-gone session %s (user boundary such as "
                    "/new); dropping notification (output remains available via process(action='log')).",
                    evt.get("session_id") or "<unknown>", parent_session_id,
                )
            claim.proceed = False
        elif verdict == "retry":
            # Transient uncertainty before admission: re-poll without spending a delivery attempt.
            claim.proceed, claim.early_result, claim.defer = False, False, True
        return claim

    def _completion_event_scope(self, evt: dict):
        """Bind the event's profile before the pre-flight, admission and durable-ledger reads: recovered
        and supervised watchers start in launch scope, where a served profile's session looks gone."""
        from gateway.run import _async_profile_runtime_scope
        from hermes_constants import get_hermes_home_override
        source = self._build_process_event_source(evt)
        # A detached key names its profile with no live mount (a restart) or chat fields; scope only.
        key = str(evt.get("session_key") or "").strip()
        if not getattr(source, "profile", None) and (sid := detached_session_id(key)):
            if profile := cast(Any, self).session_store._named_profile_for_key(key):
                source = SessionSource(platform=Platform.LOCAL, chat_id=sid, profile=profile)
        if source is None or not getattr(source, "profile", None):
            raw_sid = _raw_process_event_session_id(evt)
            if raw_sid and getattr(getattr(self, "config", None), "multiplex_profiles", False):
                return self._served_api_server_event_scope(evt, raw_sid)
            # No routed profile: the launch profile's own completion. Bind ITS scope once the
            # process multiplexes — unscoped, a fail-closed ledger read raises on a legitimate
            # launch-profile event (no-op while single-profile).
            from tui_gateway.launch_profile_policy import async_launch_profile_scope_if_multiplexed
            return async_launch_profile_scope_if_multiplexed()
        profile_home = self._resolve_profile_home_for_source(source)
        if get_hermes_home_override() == str(profile_home):
            return contextlib.nullcontext()  # already inside this profile's scope
        return _async_profile_runtime_scope(profile_home)

    @contextlib.asynccontextmanager
    async def _served_api_server_event_scope(self, evt: dict, raw_sid: str):
        """Scope of the served profile whose own store holds a raw api_server session (its events name no
        profile), else the launch profile's, as for any unrouted event."""
        from gateway.run import _async_profile_runtime_scope
        from tui_gateway.launch_profile_policy import async_launch_profile_scope_if_multiplexed
        served = await asyncio.to_thread(self._served_api_server_wake_profile, evt, raw_sid)
        if served:
            source = SessionSource(platform=Platform.API_SERVER, chat_id=raw_sid, profile=served)
            scope = _async_profile_runtime_scope(self._resolve_profile_home_for_source(source))
        else:
            scope = async_launch_profile_scope_if_multiplexed()
        async with scope:
            yield

    async def _deliver_completion_notification(
        self, synth_text: str, evt: dict, *, sibling_claims=(),
    ) -> Optional[bool]:
        """Acknowledge one admitted batch, refund refusals, or release failed deliveries.

        True means adapter admission, not model execution; None means deduplicated or
        terminal. False remains retryable. Claims are settled together for every sibling.
        """
        scope = await completion_event_scope_or_refuse(self, evt, "completion notification")
        if scope is None:
            return None  # terminal: never retried
        async with scope:
            return await self._deliver_completion_notification_scoped(
                synth_text, evt, sibling_claims=sibling_claims)

    async def _deliver_completion_notification_scoped(
        self, synth_text: str, evt: dict, *, sibling_claims=(),
    ) -> Optional[bool]:
        from gateway.wake import WakeNotAccepted
        from agent.completion_notices.rendering import should_surface_notification
        if not should_surface_notification(evt):
            return None  # Suppressed noise is terminal, not a consumed process result.
        restore_completion_route(self, str(evt.get("session_key") or ""))
        evt = await follow_detached_pin(self, evt)
        identity = self._completion_delivery_identity(evt)
        claim = self._CompletionClaim()
        accepted = identity_claimed = refused = carried = False
        try:
            claim = await self._preflight_completion_delivery(evt, claim)
            if not claim.proceed:
                return claim.early_result
            if getattr(self, 'session_authority', None) is not None:
                from gateway.session_automation import committed_completion
                if await committed_completion(self, evt) is not None:
                    accepted = True  # Lost ACK: finish durable claims, never infer again.
                    return True
            if identity is not None:
                if self._completion_identity_seen(identity, claim=True):
                    return None
                identity_claimed = True
            if claim.owner_session_id:
                # Admission settles the durable claim, so the resolver starts from the owner proven here.
                evt = {**evt, "parent_session_id": claim.owner_session_id,
                       "proven_session_id": claim.proven_session_id}
            # The rows this admission settles: a turn that cannot confirm the owner offers them again.
            completion_ids = [claim.delegation_id] if claim.claim_id else []
            completion_ids += [sibling["delegation_id"] for sibling, claim_id in sibling_claims if claim_id]
            evt = {**evt, "completion_ids": completion_ids}
            carry = self._carry_completion_into_running_turn(synth_text, evt, claim, identity, sibling_claims)
            if carry is True:
                carried = True  # the running turn's tool result delivers it; claims settle there
                return True
            if not carry or not await carry:  # a process completion no tool result carried: queue it
                injection_result = await self._inject_watch_notification(synth_text, evt, raise_not_accepted=True)
                if injection_result is not True:
                    return injection_result
            accepted = True
            if identity is not None:
                with self._completion_delivery_lock:
                    self._mark_completions_delivered_locked((identity,))
            return True
        except WakeNotAccepted as exc:
            # A proven-permanent refusal spends its durable attempt, so the row converges to
            # ``dropped`` across restarts too (#141153); any other (restart wait, full FIFO, an owner
            # not yet proven) is refunded and never drops a completion the owner will take later.
            refused = not exc.permanent
            return False
        finally:
            if not carried:
                if identity_claimed and not accepted:
                    with self._completion_delivery_lock:
                        self._completion_deliveries_inflight.discard(identity)
                operation = "complete" if accepted else "defer" if refused or claim.defer else "release"
                await _ledger.settle_claims(self._settle_durable_claim, [
                    (operation, claim.delegation_id, claim.claim_id),
                    *((operation, str(sibling.get("delegation_id") or ""), claim_id) for sibling, claim_id in sibling_claims),
                ])
                if accepted and sibling_claims:
                    self._record_coalesced_completion_siblings([event for event, _claim_id in sibling_claims])

    def _busy_result_mode(self, evt_type: str) -> str:
        """The profile in scope's busy-result mode for ``evt_type``: ``queue`` (default) or ``steer``."""
        from gateway.run import _load_gateway_config
        from gateway.run_notifications_busy_result import BUSY_RESULT_MODE_KEYS
        from hermes_cli.config import cfg_get
        section, key = BUSY_RESULT_MODE_KEYS[evt_type]
        mode = str(cfg_get(_load_gateway_config(), section, key, default="") or "queue").strip().lower()
        if mode not in ("queue", "steer"):
            logger.warning("%s.%s=%r is not 'queue' or 'steer'; using 'queue'", section, key, mode)
            return "queue"
        return mode

    def _carry_completion_into_running_turn(self, synth_text: str, evt: dict, claim, identity, sibling_claims):
        """``steer`` mode: hand a claimed completion to the session's running agent, which appends it
        to its next tool result (``agent.background_results``), instead of queueing a new turn. A
        delegation returns True and its claims stay held until ``_settle_carried_completions`` sees
        whether a tool batch carried it; a process completion returns that outcome as a future."""
        from gateway.run_notifications_busy_result import BUSY_RESULT_MODE_KEYS, offer_process_completion
        if evt.get("type") not in BUSY_RESULT_MODE_KEYS or evt.get("task_failure_notice") or evt.get("origin_session_id"):
            return False
        from gateway.run import _AGENT_PENDING_SENTINEL
        state = self._peek_session_state(str(evt.get("session_key") or ""))
        agent = state.turn.agent if state is not None else None
        if agent is None or agent is _AGENT_PENDING_SENTINEL or not callable(getattr(agent, "steer", None)):
            return False
        if self._busy_result_mode(evt["type"]) != "steer":
            return False
        from agent.background_results import offer
        carried = _CarriedCompletion(evt, claim.delegation_id, claim.claim_id, identity, tuple(sibling_claims))
        self.__dict__.setdefault("_carrying_agents", {})[id(agent)] = agent
        if evt["type"] == "completion":
            return offer_process_completion(agent, carried, synth_text)
        offer(agent, carried, synth_text)
        logger.info("Carrying async delegation %s into the running turn of %s",
                    claim.delegation_id or "<legacy>", evt.get("session_key"))
        return True

    async def _settle_carried_completions(self, agent: Any = None, *, final: bool = False) -> None:
        """Acknowledge completions a tool result carried; at turn end (``final``) hand the rest back
        to the completion queue (claims deferred, no attempt spent) so they arrive as the next turn."""
        try:
            await self._settle_carried_completions_unguarded(agent, final=final)
        except Exception:  # health: allow BLE001 -- runs in a turn's cleanup; the claim lease re-offers anything unsettled
            logger.warning("Could not settle carried subagent completions", exc_info=True)

    async def _settle_carried_completions_unguarded(self, agent: Any, *, final: bool) -> None:
        from agent.background_results import take_delivered, take_outcome
        agents = self.__dict__.get("_carrying_agents") or {}
        if agent is not None and id(agent) not in agents:
            return
        for current in [agent] if agent is not None else list(agents.values()):
            if final:
                agents.pop(id(current), None)
                delivered, undelivered = take_outcome(current)
            else:
                delivered, undelivered = take_delivered(current), []
            for carried in delivered:
                await self._settle_carried_completion(carried, "complete")
            for carried, _text in undelivered:
                await self._settle_carried_completion(carried, "defer")

    async def _settle_carried_completion(self, carried: _CarriedCompletion, operation: str) -> None:
        from tools.process_registry import process_registry as _pr
        if carried.waiter is not None:  # a process completion: its waiting delivery call settles it
            if not carried.waiter.done():
                carried.waiter.set_result(operation == "complete")
            return
        async with self._completion_event_scope(carried.evt):
            if carried.claim_id:
                self._settle_durable_claim(operation, carried.delegation_id, carried.claim_id)
            for sibling, claim_id in carried.siblings:
                if claim_id:
                    self._settle_durable_claim(operation, sibling["delegation_id"], claim_id)
        if operation == "complete":
            if carried.identity is not None:
                with self._completion_delivery_lock:
                    self._mark_completions_delivered_locked((carried.identity,))
            if carried.siblings:
                self._record_coalesced_completion_siblings([event for event, _claim_id in carried.siblings])
            return
        if carried.identity is not None:
            with self._completion_delivery_lock:
                self._completion_deliveries_inflight.discard(carried.identity)
        evt = {k: v for k, v in carried.evt.items() if k != "completion_ids"}
        for event in (evt, *(sibling for sibling, _claim_id in carried.siblings)):
            _pr.completion_queue.put(event)

    @staticmethod
    def _event_route_key(evt: dict, fields: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(str(evt.get(field) or "") for field in fields)

    @staticmethod
    def _format_coalesced_process_completions(entries: list[tuple[str, dict, asyncio.Future]]) -> str:
        """Build one bounded synthetic event from several redacted completions."""
        from gateway.run import _redact_gateway_user_facing_secrets
        lines = [
            f"[IMPORTANT: {len(entries)} background processes completed for this session.",
            "Treat these results as one completion batch and send at most one "
            "consolidated user-facing response.",
        ]
        shown = entries[:10]
        for _text, evt, _future in shown:
            session_id = str(evt.get("session_id") or "unknown")
            exit_code = evt.get("exit_code")
            reason = str(evt.get("completion_reason") or "exited")
            # Unconditional gateway redaction floor (the producer-seam redactor is configurable). Redact
            # BEFORE slicing: truncating first can leave a credential fragment the patterns miss.
            output = _redact_gateway_user_facing_secrets(str(evt.get("output") or "")).strip()
            if len(output) > 800:
                output = f"[… truncated …]\n{output[-800:]}"
            lines.append(f"\n- {session_id}: exit_code={exit_code}, reason={reason}")
            if output:
                lines.append(output)
        omitted = len(entries) - len(shown)
        if omitted:
            lines.append(
                f"\n- … and {omitted} more completion(s); inspect them with "
                "the process tool if they affect the conclusion."
            )
        lines.append("If a result does not change the current conclusion, absorb it silently.]")
        return "\n".join(lines)

    def _record_coalesced_completion_siblings(self, events: list[dict]) -> None:
        """Extend a successful primary delivery claim to its batched siblings."""
        identities = [i for i in map(self._completion_delivery_identity, events) if i is not None]
        with self._completion_delivery_lock:
            self._mark_completions_delivered_locked(identities)

    async def _flush_process_completion_batch(self, key: tuple[str, ...]) -> None:
        """Deliver one short-window completion batch and resolve its waiters."""
        current_task = asyncio.current_task()
        entries: list[tuple[str, dict, asyncio.Future]] = []
        delivered: Optional[bool] = False
        try:
            await asyncio.sleep(self._completion_notification_batch_window)
            entries = self._completion_notification_batches.pop(key, [])
            # Detach before delivery so a completion arriving mid-flight can schedule the next flush.
            if self._completion_notification_batch_tasks.get(key) is current_task:
                self._completion_notification_batch_tasks.pop(key, None)
            if not entries:
                return
            delivered = None
            entries_to_deliver = entries
            if getattr(self, 'session_authority', None) is not None:
                from gateway.session_automation import committed_completion, producer_identity
                first = entries[0][1]
                scope = await completion_event_scope_or_refuse(self, first, "process completion batch")
                if scope is None:
                    return
                async with scope:
                    route = await batch_admission_route(self, first, len(entries))
                    entries_to_deliver = [item for item in entries
                                          if await committed_completion(self, item[1], route=route) is None]
                if not entries_to_deliver:
                    delivered = True
                    return
            synth_text = (entries_to_deliver[0][0] if len(entries_to_deliver) == 1
                          else self._format_coalesced_process_completions(entries_to_deliver))
            from agent.completion_notices.rendering import completion_succeeded, process_completion_display_text
            batch = [evt for _text, evt, _future in entries_to_deliver]
            facts = {"_display_text": process_completion_display_text(batch), "_all_succeeded": all(map(completion_succeeded, batch))}
            # A duplicate primary returns None from the dedupe seam; try the next identity so a fresh sibling is kept.
            for _text, candidate_evt, _future in entries_to_deliver:
                candidate_evt = dict(candidate_evt, **facts, _batch_session_ids=[evt.get("session_id") for evt in batch])
                if getattr(self, 'session_authority', None) is not None:
                    candidate_evt = dict(candidate_evt, _automation_identities=[producer_identity(self, evt) for evt in batch])
                delivered = await self._deliver_completion_notification(synth_text, candidate_evt)
                if delivered is not None:
                    break
            if delivered is True and len(entries) > 1:
                self._record_coalesced_completion_siblings([evt for _text, evt, _future in entries])
        except asyncio.CancelledError:
            # Shutdown cancellation: recover undetached entries and resolve every waiter as retryable.
            delivered = False
            if not entries:
                entries = self._completion_notification_batches.pop(key, [])
            raise
        except Exception:
            logger.exception("Coalesced process completion delivery failed")
            delivered = False
        finally:
            # Never strand watcher futures: False = retry; None = terminal (deduped, suppressed, no route, unserved).
            self._settle_batch_waiters(entries, delivered)
            # Do not remove a newer flush task that reused the same route key.
            if self._completion_notification_batch_tasks.get(key) is current_task:
                self._completion_notification_batch_tasks.pop(key, None)

    @staticmethod
    def _settle_batch_waiters(entries, result) -> None:
        for _text, _evt, future in entries:
            if not future.done():
                future.set_result(result)

    async def _cancel_process_completion_batch_tasks(self) -> None:
        """Settle pending completion batches before adapter teardown."""
        self._completion_notification_batches_stopping = True
        tasks = {
            task
            for task in getattr(self, "_completion_notification_batch_flush_tasks", set())
            if not task.done()
        }
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # Defensive cleanup for an orphaned queue with no live flush task.
        batches = getattr(self, "_completion_notification_batches", {})
        for entries in batches.values():
            self._settle_batch_waiters(entries, False)
        batches.clear()
        getattr(self, "_completion_notification_batch_tasks", {}).clear()
        getattr(self, "_completion_notification_batch_flush_tasks", set()).clear()

    async def _enqueue_process_completion_notification(self, synth_text: str, evt: dict) -> Optional[bool]:
        """Fan in policy-admitted process completions with compatible pinned owners."""
        # Filter each event before it can contaminate (or suppress) a foreground batch.
        # The shared queue may be drained outside the owning profile's runtime scope.
        scope = await completion_event_scope_or_refuse(self, evt, "process completion")
        if scope is None:
            return None
        async with scope:
            from agent.completion_notices.rendering import should_surface_notification
            if not should_surface_notification(evt):
                return None
        # Lazy defaults: lifecycle tests build GatewayRunner via object.__new__.
        for attr, default in (
            ("_completion_notification_batches", dict), ("_completion_notification_batch_tasks", dict),
            ("_completion_notification_batch_flush_tasks", set),
            ("_completion_notification_batch_window", lambda: 0.1),
            ("_completion_notification_batches_stopping", lambda: False), ("_background_tasks", set),
        ):
            if not hasattr(self, attr):
                setattr(self, attr, default())
        if self._completion_notification_batches_stopping:
            return False
        # A route key alone is not ownership: /new can leave old and new pins
        # in the same queue, and two profiles can share an API session's id. Never settle one on another's acceptance.
        key = self._event_route_key(evt, (*self._COMPLETION_BATCH_KEY_FIELDS, "parent_session_id", "origin_session_id", "owner_home"))
        future = asyncio.get_running_loop().create_future()
        self._completion_notification_batches.setdefault(key, []).append((synth_text, evt, future))
        if key not in self._completion_notification_batch_tasks:
            task = asyncio.create_task(self._flush_process_completion_batch(key))
            self._completion_notification_batch_tasks[key] = task
            # Keep the flush alive under the gateway's normal lifecycle accounting.
            self._retain_background_task(task)
            self._track_task_in(self._completion_notification_batch_flush_tasks, task)
        return await future

    def _enrich_async_delegation_routing(self, evt: dict) -> None:
        """Fill platform/chat_id/thread_id/chat_type on an async-delegation event.

        Such events only carry ``session_key`` (the daemon worker lacks per-message routing
        metadata). Best-effort: a CLI-origin event (empty session_key) is left as-is and won't route.
        """
        from gateway.session import parse_session_key
        if evt.get("platform"):
            return  # already enriched
        parsed = parse_session_key(evt.get("session_key", "") or "")
        if not parsed:
            return
        evt["platform"] = parsed.get("platform", "")
        evt["chat_type"] = parsed.get("chat_type", "")
        evt["chat_id"] = parsed.get("chat_id", "")
        evt.update({slot: parsed[slot] for slot in ("scope_id", "thread_id") if parsed.get(slot)})

    async def _deliver_async_delegation_group(self, group: list[dict]) -> Optional[bool]:
        """Deliver a same-session batch of async completions as ONE turn: the primary carries the
        consolidated text of every sibling THIS runner claimed (siblings owned elsewhere are excluded;
        their claims are acked only after adapter acceptance). True after acceptance, False to requeue
        the group, None when nothing is deliverable here (retry siblings requeued)."""
        # The group shares one session_key, hence one profile: scope the pre-checks and sibling claims too.
        scope = await completion_event_scope_or_refuse(self, group[0], "async delegation completions")
        if scope is None:
            return None  # dropped from the queue, not requeued: no retry storm
        async with scope:
            return await self._deliver_async_delegation_group_scoped(group)

    async def _deliver_async_delegation_group_scoped(self, group: list[dict]) -> Optional[bool]:
        from gateway.run import _format_gateway_process_notification
        from terminal_backends.process_registry import process_registry as _pr
        route = await batch_admission_route(self, group[0], len(group))
        # API delivery does not start a model turn, so there is nothing to coalesce.
        # Keep each unit's stable identity with its row across partial delivery/retry.
        if group and group[0].get("origin_session_id"):
            outcomes = []
            for evt in group:
                text = _format_gateway_process_notification(evt)
                if text:
                    outcomes.append(await self._deliver_completion_notification(text, evt))
            return False if False in outcomes else True
        deliverable: list[tuple[dict, str]] = []
        acknowledged = False
        for evt in group:
            synth_text = _format_gateway_process_notification(evt)
            if not synth_text:
                continue
            if getattr(self, 'session_authority', None) is not None:
                from gateway.session_automation import committed_completion
                if await committed_completion(self, evt, route=route) is not None:
                    acknowledged = await self._deliver_completion_notification(synth_text, evt) is True or acknowledged
                    continue
            parent = str(evt.get("parent_session_id") or "")
            if parent and await self._classify_completion_target(parent, str(evt.get("session_key") or "")) == "terminal":
                await self._deliver_completion_notification(synth_text, evt)
                continue
            identity = self._completion_delivery_identity(evt)
            if identity is not None and self._completion_identity_seen(identity):
                continue
            deliverable.append((evt, synth_text))
        if not deliverable:
            return True if acknowledged else None
        if len(deliverable) == 1:
            evt, synth_text = deliverable[0]
            return await self._deliver_completion_notification(synth_text, evt)
        # Check the entire group before claiming ANY row: an unavailable sibling must
        # not exhaust its budget just because the primary has a usable route.
        for evt, _text in deliverable:
            if not await self._completion_delivery_ready(evt):
                return False
        primary_evt, primary_text = deliverable[0]
        claimed = await _ledger.claim_async_delegation_siblings(self, deliverable[1:])
        if claimed is None:
            return False
        siblings = [(evt, claim_id) for evt, _text, claim_id in claimed]
        blocks = [primary_text, *(text for _evt, text, _claim_id in claimed)]
        if not siblings:
            return await self._deliver_completion_notification(primary_text, primary_evt)
        header = (
            f"[IMPORTANT: {len(blocks)} background subagent delegations "
            "completed for this session. Treat these results as one "
            "completion batch and send at most one consolidated user-facing "
            "response. If a result does not change the current conclusion, absorb it silently.]"
        )
        consolidated = "\n\n".join([header, *blocks])
        if getattr(self, 'session_authority', None) is not None:
            from gateway.session_automation import producer_identity
            from agent.completion_notices.rendering import completion_resumes_parent, completion_succeeded, delegation_wakes_parent
            batch = [primary_evt, *(e for e, _ in siblings)]
            # One admission carries the whole batch: a failed or carried-on-from sibling wakes the parent too.
            primary_evt = dict(primary_evt, _all_succeeded=all(map(completion_succeeded, batch)), _automation_identities=[
                producer_identity(self, event) for event in batch],
                **({"_sibling_failed": True} if any(delegation_wakes_parent(e) for e, _ in siblings) else {}),
                **({"_sibling_resumes": True} if any(completion_resumes_parent(e) for e, _ in siblings) else {}))
        delivered = await self._deliver_completion_notification(
            consolidated, primary_evt, sibling_claims=siblings,
        )
        if delivered is None:
            # Primary dropped/owned elsewhere: retry the unadmitted siblings.
            for evt, _claim_id in siblings:
                _pr.completion_queue.put(evt)
        return delivered

    def _restore_secondary_completion_ledgers(self, profile_homes) -> None:
        """Re-queue undelivered async completions from every SECONDARY profile's ledger. The process
        registry's ``restore_completions()`` covers only the launch profile's ``state.db``; a
        secondary's rows would otherwise never be replayed after a restart."""
        from agent.subagents.background import restore_undelivered_completions
        from terminal_backends.process_registry import process_registry as _pr
        self._each_secondary_ledger(profile_homes, lambda: restore_undelivered_completions(_pr.completion_queue),
                                    "Restored")

    def _sweep_orphaned_completion_ledgers(self) -> None:
        """Offer completions whose owner process died while this gateway runs (#97202): the launch
        ledger in the launch scope, each served secondary under its own. Startup replay only covers
        owners that were already gone when the gateway started."""
        from agent.subagents.background import sweep_orphaned_completions
        from terminal_backends.process_registry import process_registry as _pr
        sweep = lambda: sweep_orphaned_completions(_pr.completion_queue)
        with _log_suppressed(logging.DEBUG, "Orphaned async completion sweep failed: %s"):
            if count := sweep():
                logger.info("Re-offered %d orphaned async completion(s)", count)
        self._each_secondary_ledger((getattr(self, "_served_profile_homes", None) or {}).items(), sweep,
                                    "Re-offered orphaned")

    def _each_secondary_ledger(self, profile_homes, fn, verb: str) -> None:
        """Run ``fn`` (returns a completion count) once per SECONDARY profile, bound to that profile."""
        from gateway.run import _profile_runtime_scope
        primary = getattr(self, "_primary_profile_name", None)
        for profile_name, profile_home in profile_homes:
            if profile_name == primary:
                continue
            try:
                with _profile_runtime_scope(Path(profile_home)):
                    count = fn()
            except Exception:
                logger.warning("Could not replay async completions for profile %r", profile_name, exc_info=True)
                continue
            if count:
                logger.info("%s %d undelivered async completion(s) for profile %r", verb, count, profile_name)

    async def _async_delegation_watcher(self, interval: float = 2.0) -> None:
        """Drain async completions and pattern notifications even while sessions are idle.

        Background subagents and process pattern events have no per-process notification
        consumer; both must progress without a later foreground turn.
        """
        await asyncio.sleep(3)  # let platforms finish connecting
        from agent.subagents import background as async_delegation
        from terminal_backends.process_registry import process_registry as _pr
        while self._running:
            # Retain the sweep across watcher restarts but exclude it from idle checks.
            sweep = getattr(self, "_orphan_sweep_task", None)
            now = time.monotonic()
            if (sweep is None or sweep.done()) and (
                now - getattr(self, "_orphan_sweep_finished_at", float("-inf")) >= async_delegation.ORPHAN_SWEEP_INTERVAL_S
            ):
                sweep = asyncio.create_task(_ledger.run_orphan_sweep(self, time.monotonic))
                sweep._hermes_supervised_watcher = True  # ty: ignore[missing-attribute]  # asyncio.Task marker
                self._orphan_sweep_task = self._retain_background_task(sweep)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                done, _ = await asyncio.wait({sweep}, timeout=_ledger.WATCHER_WAIT_S)
                if not done:
                    logger.debug("Orphaned async completion sweep still running; continuing queue drain")
            with _log_suppressed(logging.DEBUG, "Async delegation watcher error: %s"):
                # Acknowledge completions a running turn's tool result carried (busy_result_mode: steer).
                await self._settle_carried_completions()
                # Pattern events also need an idle consumer; foreground turns are optional.
                await self._drain_watch_notifications(_pr.completion_queue)
                # Process completions remain owned by their per-process watchers.
                # Every drained completion stays held until it is back on the queue or its batch's
                # delivery ends, so neither a stop gate, the orphan sweep nor an owner reaper sees it gone.
                ready = take_ready(_pr.completion_queue, 0)
                async_events = [evt for evt in ready if evt.get("type") == "async_delegation"]
                requeue = [evt for evt in ready if evt.get("type") != "async_delegation"]
                for evt in requeue:
                    _pr.completion_queue.put(evt)
                release(requeue)
                # A fan-out finishing together yields N completions for one session; group by full route +
                # parent session so each group becomes ONE consolidated turn.
                # A same-tick drain often carries several completions for the SAME originating session (a
                # fan-out of background subagents finishing together). Events for different sessions never
                # coalesce. See #70300.
                # Delivery runs as one retained task so a ledger claim stuck behind a held SQLite lock
                # (#160366) holds only its own batch: later ticks keep draining pattern notices, and
                # completions that arrive meanwhile wait on the queue for the next batch.
                delivery = getattr(self, "_async_delivery_task", None)
                if delivery is not None and not delivery.done():
                    for evt in async_events:
                        _pr.completion_queue.put(evt)
                    release(async_events)
                    # Give the batch still in delivery up to WATCHER_WAIT_S of this tick.
                    await asyncio.wait({delivery}, timeout=_ledger.WATCHER_WAIT_S)
                elif async_events:
                    delivery = _ledger.start_async_delivery(self, async_events, _pr, time.monotonic)
                    # Not a supervised watcher: a batch in delivery is live work, so it keeps a scale-to-zero
                    # gateway awake until the result is delivered.
                    self._async_delivery_task = self._retain_background_task(delivery)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                    await asyncio.wait({delivery}, timeout=_ledger.WATCHER_WAIT_S)
            await asyncio.sleep(interval)
        # A stop lets the batch already in delivery finish, for up to 5 s.
        delivery = getattr(self, "_async_delivery_task", None)
        if delivery is not None and not delivery.done():
            await asyncio.wait({delivery}, timeout=5.0)

    @staticmethod
    def _delegation_ledger_ops_live(budget: float) -> int:
        """Delegation-ledger ops (claims, settles, late defers, the orphan sweep) still running after up to
        ``min(budget, 1 s)``; they write through the shared store writer, so shutdown keeps state.db open (#101093)."""
        return _ledger.quiesce(min(budget, 1.0))

    @staticmethod
    def _back_off_refused_completions(group: list[dict]) -> None:
        """Space out an undelivered async group's retries instead of re-offering it every 2 s pass.
        The backoff only paces; the durable ledger decides when a row gives up (a permanent refusal
        spends a delivery attempt there, so the count survives restarts) (#141153)."""
        for evt in group:
            step = int(evt.get("_watch_retry_step") or 0) + 1
            evt["_watch_retry_step"] = step
            evt["_watch_next_retry_at"] = _refusal_retry_at(step)

    @staticmethod
    def _redacted_output_tail(session, limit: int) -> str:
        """Last ``limit`` chars of process output through the secret redactors (unconditional floor)."""
        from gateway.run import _redact_gateway_user_facing_secrets
        from terminal_backends.process_registry import transform_process_output
        from terminal_backends.process_registry_results import chat_hider, output_tail
        new_output = output_tail(session, limit, chat_hider(session, _redact_gateway_user_facing_secrets))
        if new_output:
            from agent.redact import redact_terminal_output
            _command = getattr(session, "command", "") or ""
            new_output = transform_process_output(new_output, command=_command, returncode=session.exit_code,
                                                  task_id=getattr(session, "task_id", "") or "")
            new_output = redact_terminal_output(new_output, _command)
            # redact_terminal_output() is unforced (raw when security.redact_secrets is off); this goes
            # straight to the adapter, so apply the same unconditional floor as agent-notify.
            new_output = _redact_gateway_user_facing_secrets(new_output)
        return new_output

    async def _launching_turn_active(self, platform_name: str, watcher: dict) -> bool:
        """Whether the session that launched *watcher*'s process is still inside a turn on its
        adapter (``_active_sessions`` is the base adapter's busy guard)."""
        session_key = str(watcher.get("session_key") or "").strip()
        if not session_key:
            return False
        source = await asyncio.to_thread(self._build_process_event_source, watcher)
        adapter = self._resolve_injection_adapter(platform_name, source)
        return session_key in (getattr(adapter, "_active_sessions", None) or {})

    async def _send_watcher_message(self, platform_name: str, chat_id, thread_id, message_text: str, watcher: dict) -> None:
        from gateway.run import _non_conversational_metadata
        source = await asyncio.to_thread(self._build_process_event_source, watcher)
        await run_first_login.first_login_or_timeout(self, receiving_profile(self, source)[1], platform_name)
        adapter = self._resolve_injection_adapter(platform_name, source)
        if platform_name == "webhook" and adapter and adapter.replies_on_github(chat_id):
            return  # process receipts are runtime text: never a public PR comment
        if adapter and chat_id:
            with _log_suppressed(logging.ERROR, "Watcher delivery error: %s"):
                meta = _non_conversational_metadata({"thread_id": thread_id} if thread_id else None, platform=platform_name)
                await send_result_notice(adapter, source, watcher.get("private_to"), chat_id, message_text, metadata=meta)

    @staticmethod
    def _build_process_completion_event(watcher: dict, session, session_id: str) -> dict:
        """Build the synthetic ``completion`` event for an agent-notify watcher."""
        from gateway.run import _redact_gateway_user_facing_secrets
        from agent.redact import redact_terminal_output
        from terminal_backends.process_registry import COMPLETION_OUTPUT_CHARS, transform_process_output
        from terminal_backends.process_registry_results import chat_hider, output_tail
        _command = getattr(session, "command", "") or ""
        _raw = output_tail(session, len(session.output_buffer),
                           chat_hider(session, _redact_gateway_user_facing_secrets))
        _raw = transform_process_output(_raw, command=_command, returncode=session.exit_code,
                                        task_id=getattr(session, "task_id", "") or "") if _raw else _raw
        _raw = redact_terminal_output(_raw, _command)
        # Mask before cutting: a window that starts inside a credential hides its prefix from the masker.
        _raw = _redact_gateway_user_facing_secrets(_raw)
        # Sized like the spawner asked: when the output IS the payload (a bot DM reply) the process
        # carries a larger completion_output_chars, same budget as the registry's completion (#115334).
        _LIMIT = getattr(session, "completion_output_chars", 0) or COMPLETION_OUTPUT_CHARS
        # Truncate at line boundaries so notifications never start mid-line (fixes #23284). Keep the last
        # _LIMIT chars but snap to the nearest preceding newline, then prepend a truncation marker when
        # output was cut.
        if len(_raw) > _LIMIT:
            _tail = _raw[-_LIMIT:]
            _nl = _tail.find("\n")
            # The snap targets a *preceding* newline (#23284). When the only
            # newline in the window merely terminates it (single-line JSON /
            # results), nothing but that terminator follows, so slicing would
            # empty the tail (#131786) — keep the full window instead.
            if _nl != -1 and _tail[_nl + 1:].strip():
                _tail = _tail[_nl + 1:]
            _out = f"[… output truncated — showing last {len(_tail)} chars]\n{_tail}"
        else:
            _out = _raw
        return {
            "type": "completion",
            "session_id": session_id,
            **{k: watcher.get(k, "") for k in _WATCHER_ROUTE_FIELDS},
            "owner_task_id": getattr(session, "owner_task_id", "") or "", "owner_home": getattr(session, "owner_home", "") or "",
            "task_id": getattr(session, "task_id", "") or "",
            "message_id": str(watcher.get("message_id") or "").strip() or None,
            "started_at": getattr(session, "started_at", None),
            "command": _redact_gateway_user_facing_secrets(_command),
            "exit_code": session.exit_code,
            "completion_reason": getattr(session, "completion_reason", "exited"),
            "termination_source": getattr(session, "termination_source", ""),
            "output": _redact_gateway_user_facing_secrets(_out),
            # Spawning session-db id: lets pre-flight drop this completion if the user /new'd first.
            "parent_session_id": (
                watcher.get("parent_session_id") or getattr(session, "parent_session_id", "") or ""
            ),
        }

    def _format_process_final_message(self, session_id: str, session, notify_mode: str) -> str:
        """Human-facing completion message. Every mode shares the one-line status header; the
        raw-output modes (all/result/error) append the bounded output tail under it instead of the
        old bracketed ``[Background process proc_… finished~ …]`` debug wrapper (#54266)."""
        from gateway.run import _format_concise_process_notification, _redact_gateway_user_facing_secrets
        new_output = self._redacted_output_tail(session, 1000)
        _started = getattr(session, "started_at", None)
        _dur = max(0.0, time.time() - _started) if isinstance(_started, (int, float)) else None
        command = _redact_gateway_user_facing_secrets(getattr(session, "command", "") or "")
        if notify_mode == "concise":
            return _format_concise_process_notification(session_id, command, session.exit_code, new_output,
                                                        duration_seconds=_dur)
        header = _format_concise_process_notification(session_id, command, session.exit_code, "", duration_seconds=_dur)
        return t("gateway.background.final_output", header=header, output=new_output.strip()) if new_output.strip() else header

    def _format_process_running_message(self, session) -> str:
        from gateway.run import _redact_gateway_user_facing_secrets, _shorten_command_for_display
        new_output = self._redacted_output_tail(session, 500)
        short_cmd = _shorten_command_for_display(_redact_gateway_user_facing_secrets(getattr(session, "command", "") or ""))
        header = t("gateway.background.still_running") + (f" — `{short_cmd}`" if short_cmd else "")
        return t("gateway.background.recent_output", header=header, output=new_output.strip()) if new_output.strip() else header

    def arm_process_watcher(self, watcher: dict) -> bool:
        """Start ``_run_process_watcher`` for a watcher registered mid-turn, from the agent's
        tool thread. Waiting for the post-turn drain leaves a process that finishes while its
        launching turn is still running with no watcher at all (#112033). False = the gateway
        is not serving (startup, shutdown): the caller keeps the descriptor in
        ``pending_watchers`` for the startup / post-turn drain.

        The watcher starts in an empty context, as a recovered watcher does: scheduling copies the
        CALLING thread's context, and the turns its completion admits inherit the watcher's. Armed
        from a delegate child, a process handed to the parent completed into a parent turn that ran
        as that child (its own notify watchers downgraded, sudo refused, the board fenced). Delivery
        binds the owning profile's scope itself (``_completion_event_scope``)."""
        loop = getattr(self, "_gateway_loop", None)
        if not getattr(self, "_running", False) or loop is None or not loop.is_running():
            return False
        from agent.async_utils import safe_schedule_threadsafe
        future = contextvars.Context().run(
            safe_schedule_threadsafe, self._run_process_watcher(watcher), loop, logger=logger,
            log_message="Live process watcher arming failed",
        )
        return future is not None

    async def _run_process_watcher(self, watcher: dict) -> None:
        """Run :meth:`_watch_process` inside the owning profile's scope, start to finish. A watcher starts
        in an empty context (live-armed from a tool thread, or recovered at startup), and the output it
        prepares runs that profile's own ``transform_terminal_output`` hooks before any delivery."""
        # A restart waits for these: the process's completion delivers a new turn (restart_when_idle).
        live = self.__dict__.setdefault("_live_process_watchers", set())
        live.add(watcher["session_id"])
        try:
            scope = await completion_event_scope_or_refuse(self, watcher, "process watcher")
            if scope is None:
                return
            async with scope:
                await self._watch_process(watcher)
        finally:
            live.discard(watcher["session_id"])

    async def _watch_process(self, watcher: dict) -> None:
        """Poll a background process and push updates until it exits. Mode
        (``display.background_process_notifications``): concise (default one-liner; failures append
        the output tail) / all (running updates + final raw) / result (final raw) / error (final raw
        if exit != 0) / off."""
        from terminal_backends.process_registry import process_registry
        from agent.completion_notices.rendering import format_process_notification, should_surface_notification
        from agent.completion_notices.offload import built_with_siblings
        from gateway.session_finite import held_for_finite_turn
        session_id = watcher["session_id"]
        interval = watcher["check_interval"]
        platform_name = watcher.get("platform", "")
        chat_id = watcher.get("chat_id", "")
        thread_id = watcher.get("thread_id", "")
        agent_notify = watcher.get("notify_on_complete", False)
        notify_mode = self._load_background_notifications_mode()  # the owning profile's (scope bound above)
        logger.debug("Process watcher started: %s (every %ss, notify=%s, agent_notify=%s)",
                      session_id, interval, notify_mode, agent_notify)
        silent = notify_mode == "off" and not agent_notify
        last_output_len = 0
        completion_attempts = 0
        retry_interval = interval
        while True:
            await asyncio.sleep(retry_interval)
            session = process_registry.get(session_id)
            if session is None:
                break
            surface = should_surface_notification({
                "owner_task_id": getattr(session, "owner_task_id", ""),
                "task_id": getattr(session, "task_id", ""),
            })
            if not surface:
                # Recheck live ownership next tick: handoff retains notification intent.
                if session.exited:
                    break
                continue
            if silent:
                # Still wait for the process to exit so we can log it, but don't push any messages.
                if session.exited:
                    break
                continue
            current_output_len = len(session.output_buffer)
            has_new_output = current_output_len > last_output_len
            last_output_len = current_output_len
            if session.exited and held_for_finite_turn(session_id):
                continue  # the finite turn that started it takes the completion; recheck once it ends
            if session.exited:
                # Agent-notify: inject a synthetic message unless the agent already consumed the result via
                # wait/log (poll() is read-only and deliberately does NOT mark consumed).
                if agent_notify and not process_registry.is_completion_consumed(session_id):
                    completion_evt = await built_with_siblings(
                        self.__dict__.setdefault("_completion_builds", {}), [watcher.get(k) for k in _WATCHER_ROUTE_FIELDS],
                        self._build_process_completion_event, watcher, session, session_id)
                    synth_text = format_process_notification(completion_evt)
                    if not synth_text or process_registry.is_completion_consumed(session_id):
                        break
                    # Captured before injection: afterwards the key is busy either way (the injected
                    # turn itself installs the guard).
                    turn_busy = await self._launching_turn_active(platform_name, watcher)
                    delivered = await self._enqueue_process_completion_notification(synth_text, completion_evt)
                    if delivered is not False:
                        # The agent normally reports the result itself, so the chat gets no separate
                        # receipt. While the launching turn is still running the injection only queues a
                        # follow-up, and the chat would stay mute for as long as that turn lasts
                        # (#112033): send the concise receipt now.
                        if turn_busy and (notify_mode in {"concise", "all", "result"} or (
                            notify_mode == "error" and session.exit_code not in {0, None}
                        )):
                            message_text = self._format_process_final_message(session_id, session, "concise")
                            await self._send_watcher_message(platform_name, chat_id, thread_id, message_text, watcher)
                        break
                    # A refusal may clear (adapter reconnecting, store draining), so retry with backoff
                    # for a few minutes, then fall through to the plain notice instead of dropping it.
                    completion_attempts += not await run_first_login.waited_for_login(self, watcher, platform_name)
                    if completion_attempts < _MAX_COMPLETION_INJECTION_ATTEMPTS:
                        retry_interval = jittered_backoff(
                            completion_attempts, base_delay=max(interval, 1) * 2,
                            max_delay=_COMPLETION_INJECTION_RETRY_MAX_DELAY, jitter_ratio=0.0)
                        continue
                    if (getattr(self, 'session_authority', None) is not None
                            and self._completion_delivery_identity(completion_evt) is not None):
                        from gateway.session_automation import committed_completion
                        try:
                            # The owning profile's authority, as on the delivery path.
                            async with self._completion_event_scope(completion_evt):
                                committed = await committed_completion(self, completion_evt) is not None
                        except Exception:
                            # Failing open sends the notice; a dead watcher would send nothing.
                            logger.debug("Process watcher: admission recheck failed for %s", session_id,
                                         exc_info=True)
                            committed = False
                        if committed:
                            break  # The last refusal was a lost ACK: the turn is committed.
                    logger.warning(
                        "Process watcher: completion for %s was refused %d times; falling back to the "
                        "notify_mode=%s notice", session_id, completion_attempts, notify_mode,
                    )
                # Text-only notification; skip when already consumed via wait/log (the agent_notify branch
                # FALLS THROUGH here, hence the re-check).
                if process_registry.is_completion_consumed(session_id):
                    logger.debug(
                        "Process watcher: completion for %s already consumed "
                        "via wait/log — skipping raw notification (#65379)", session_id,
                    )
                    break
                if notify_mode in {"concise", "all", "result"} or (
                    notify_mode == "error" and session.exit_code not in {0, None}
                ):
                    message_text = self._format_process_final_message(session_id, session, notify_mode)
                    from gateway.warning_notifications import present_notification
                    # Non-zero exit is the automatic diagnostic; a clean completion is the requested result.
                    await present_notification(
                        lambda: self._send_watcher_message(platform_name, chat_id, thread_id, message_text, watcher),
                        platform=platform_name, diagnostic=session.exit_code not in {0, None})
                break
            elif has_new_output and notify_mode == "all" and not agent_notify:
                # New output — deliver a status update (only in "all" mode; agent_notify watchers
                # only care about completion).
                await self._send_watcher_message(
                    platform_name, chat_id, thread_id, self._format_process_running_message(session), watcher,
                )
        logger.debug("Process watcher ended%s: %s", " (silent)" if silent else "", session_id)
