"""Transport layer of GatewayStreamConsumer: native frames, drafts, edit/send.

Mixin methods use only ``self`` state; see gateway/stream_consumer.py for the
state model and the drain loop that calls into these."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from typing import Any, Callable, Optional

from gateway.platforms.base import BasePlatformAdapter as _BasePlatformAdapter
from gateway.stream_consumer_fences import ensure_closed_code_fences
from hermes_cli.observability.shared_metrics_gateway import stops_reply_clock

logger = logging.getLogger("gateway.stream_consumer")

# Longest interim-edit interval flood backoff may reach. Interim edits are skipped (not slept)
# until the interval elapses, so honouring a 30s Telegram retry_after costs nothing but a
# stale preview; anything longer is left to the strike counter and the fallback send path.
_MAX_EDIT_BACKOFF_SECS = 30.0


class StreamTransportMixin:
    """Send/edit/frame primitives and the transport-ordered ``_send_or_edit``."""

    _MIN_NEW_MSG_CHARS = 4
    # Provided by GatewayStreamConsumer.
    adapter: Any
    cfg: Any
    _len_fn: Callable[[str], int]
    _raw_message_limit: Callable[[], int]
    _grow_only: bool
    _last_sent_text: str
    _native_final: Optional[str]
    _native_prefix_stable: Callable[[], bool]
    _remember_uncertain_slice: Callable[..., None]

    def _remember_rejected_tail(self: Any, result, text: str, final_text: str) -> bool:
        """Keep only a refused or never-sent suffix, excluding acknowledged slices."""
        raw = getattr(result, "raw_response", None)
        if (not result or result.success or not self._suffix_only_recovery()
                or not isinstance(raw, dict) or raw.get("delivery_uncertain")
                or not (raw.get("delivery_rejected") is True or raw.get("delivery_not_sent") is True)):
            return False
        prefix = raw.get("delivered_prefix", "")
        # An edit failure can leave a visible preview even without sealed heads.
        if not (prefix or self._fallback_prefix or self._turn_split_delivery
                or self._uncertain_prefix_owned() or self._fallback_preserve_partial_messages):
            return False
        if not isinstance(prefix, str) or not text.startswith(prefix):
            return False
        missing = self._native_remainder(prefix, text[len(prefix):])
        if not missing.strip():
            return False
        self._rejected_final_tail = missing
        self._rejected_final_source = self._clean_for_display(final_text)
        self._rejected_final_error = result.error
        return True

    def take_delivery_fallback(self: Any, final_text: str) -> Optional[dict]:
        """Transfer a rejected tail once; acknowledged/uncertain prefixes remain stream-owned."""
        missing = getattr(self, "_rejected_final_tail", None)
        if not missing or self._clean_for_display(final_text) != self._rejected_final_source:
            return None
        self._rejected_final_tail = None
        self._mark_final_delivered(record=final_text)
        return {"delivery_fallback_text": "Correction: The remaining reply was not delivered earlier.\n\n" + missing,
                "delivery_error": self._rejected_final_error}

    async def _edit_message(self, *, message_id: str, content: str, finalize: bool = False):
        """Edit via the adapter, passing routing metadata when supported."""
        # Contract: adapters must accept finalize= even when False (test-guarded).
        kwargs = dict(chat_id=self.chat_id, message_id=message_id, content=content,
                      finalize=finalize)
        if self.metadata:
            try:
                params = inspect.signature(self.adapter.edit_message).parameters
                if "metadata" in params or any(
                    param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()):
                    kwargs["metadata"] = self.metadata
            except (TypeError, ValueError):
                pass
        return await self.adapter.edit_message(**kwargs)

    async def _try_seed_frame(self, fail_log: str, *, exc_info: bool = False) -> bool:
        """Open a native stream with an empty seed frame (typing indicator before any token) as a
        bool; a raise logs ``fail_log`` at DEBUG (error formatted in, or the traceback when
        ``exc_info``) and reads as False."""
        seed = self.adapter.send_stream_frame(
            "", chat_id=self.chat_id, reply_to=self._initial_reply_to_id, turn_id=self._turn_id)
        return await self._try_frame(seed, fail_log, exc_info=exc_info)

    @staticmethod
    async def _try_frame(coro, fail_log: str, *, exc_info: bool = False) -> bool:
        """Await a frame send as a bool; a raise logs ``fail_log`` at DEBUG and reads as False."""
        try:
            return bool(await coro)
        except Exception as e:
            if exc_info:
                logger.debug(fail_log, exc_info=True)
            else:
                logger.debug(fail_log, e)
            return False

    async def _send_frame(self, text: str, *, finalize: bool):
        """One native-stream frame; every frame carries the same chat/reply/turn routing.

        The one place that keeps a ``NATIVE_STREAM_PREFIX_STABLE`` bubble growing: each frame starts with the
        text the platform last accepted. An empty close repeats that text. Another text is held back, and as a
        close it only closes the bubble as shown and reports failure."""
        frame, grows = text, True
        if self._grow_only:
            frame = text.strip() or self._last_sent_text  # outer blank lines: a final loses them too
            grows = frame.startswith(self._last_sent_text)
            if not finalize and (not grows or frame == self._last_sent_text):
                return True
        ok = await self.adapter.send_stream_frame(
            frame if grows else self._last_sent_text, finalize=finalize, chat_id=self.chat_id,
            reply_to=self._initial_reply_to_id, turn_id=self._turn_id)  # ty: ignore[missing-attribute]
        if self._grow_only and ok:
            self._last_sent_text = frame if grows else self._last_sent_text
            self._native_stream_opened = self._native_stream_opened and not finalize
        return ok and grows

    def _close_native_state(self) -> None:
        """Mark the native stream closed (next content re-seeds or falls back)."""
        self._native_stream_opened = False
        self._native_last_pushed_len = 0

    async def _close_empty_native_bubble(self, fail_log: str) -> None:
        """Best-effort empty finalize frame to close an open typing bubble, then mark closed."""
        await self._try_frame(self._send_frame("", finalize=True), fail_log)
        self._close_native_state()
        self._reopen_seeded_eagerly = False

    def _degrade_native_to_buffered_send(self) -> None:
        """Leave native mode; buffer_only so post-boundary output is ONE send() at got_done
        (mid-stream flushes would create multiple messages on non-editable platforms)."""
        self._use_native_streaming = False
        self._close_native_state()
        self.cfg.buffer_only = True

    def _draft_metadata(self) -> dict | None:
        """Draft-frame metadata: same reply_to_message_id as the final send, because the
        relay adapter keys draft/seal state on it (flat DMs have no thread metadata)."""
        md = dict(self.metadata) if self.metadata else {}
        if self._initial_reply_to_id:
            md.setdefault("reply_to_message_id", self._initial_reply_to_id)
        return md or None

    def _stale_preview_ids(self, *, segment_only: bool = False) -> set:
        """Preview ids a fresh final replaces; ``segment_only`` spares finalized preambles."""
        stale_ids = set(self._segment_preview_message_ids if segment_only
                        else self._preview_message_ids)
        if self._message_id and self._message_id != "__no_edit__":
            stale_ids.add(str(self._message_id) if segment_only else self._message_id)
        return stale_ids

    async def _delete_previews(self, stale_ids, *, skip=None, label: str,
                               retry_on_false: bool = False, skip_sentinel: bool = True) -> None:
        """Best-effort delete of stale previews; never the message just sent (``skip``)."""
        delete_fn = getattr(self.adapter, "delete_message", None)
        if delete_fn is None:
            return
        for stale_id in stale_ids:
            if not stale_id or stale_id == skip or (skip_sentinel and stale_id == "__no_edit__"):
                continue
            try:
                deleted = await delete_fn(self.chat_id, stale_id)
                if retry_on_false and deleted is False:
                    # Telegram's delete_message reports failure by returning False, not raising. The same
                    # flood window that broke the finalize edit can reject this delete too, leaving the
                    # preview bubble next to the fresh final (#71047 Problem B). One short bounded retry
                    # clears the common transient case; a second failure stays best-effort.
                    await asyncio.sleep(1.0)
                    await delete_fn(self.chat_id, stale_id)
            except Exception as e:
                logger.debug("%s preview cleanup failed (%s): %s", label, stale_id, e)

    def _resolve_draft_streaming(self) -> bool:
        """cfg.transport "draft"/"auto" → the adapter's supports_draft_streaming probe
        ("draft" logs the downgrade); "edit"/"off" → False."""
        transport = (self.cfg.transport or "edit").lower()
        # MagicMock test adapters default to edit.
        if transport in ("edit", "off") or not isinstance(self.adapter, _BasePlatformAdapter):
            return False
        probe_kwargs = dict(chat_type=self.cfg.chat_type or None, metadata=self.metadata)
        try:
            try:
                # Per-chat probe (relay adapters resolve through the CHAT's
                # descriptor); older adapters without the kwarg keep the legacy probe.
                supported = self.adapter.supports_draft_streaming(chat_id=self.chat_id,
                                                                  **probe_kwargs)
            except TypeError:
                supported = self.adapter.supports_draft_streaming(**probe_kwargs)
        except Exception:
            logger.debug("supports_draft_streaming probe raised", exc_info=True)
            supported = False
        if not supported and transport == "draft":
            logger.debug("Draft streaming requested but unsupported (chat=%s, type=%r) — "
                         "falling back to edit", self.chat_id, self.cfg.chat_type)
        return bool(supported)

    def _resolve_native_streaming(self) -> bool:
        """Native streaming (send_stream_frame for ALL frames): a BasePlatformAdapter with
        class-level SUPPORTS_NATIVE_STREAMING and a truthy supports_native_streaming probe."""
        if not (isinstance(self.adapter, _BasePlatformAdapter)
                and getattr(type(self.adapter), "SUPPORTS_NATIVE_STREAMING", False)):
            return False
        probe = getattr(self.adapter, "supports_native_streaming", None)
        if probe is None:
            return False
        try:
            return bool(probe(chat_type=self.cfg.chat_type or None, metadata=self.metadata))
        except Exception:
            logger.debug("supports_native_streaming probe raised", exc_info=True)
            return False

    def _should_push_draft(self) -> bool:
        """Client animation consumes snapshots; a full buffer must never bypass cadence."""
        now = time.monotonic()
        return bool(self._accumulated) and now >= self._draft_retry_until and (
            self._last_edit_time == 0.0
            or now - self._last_edit_time >= self._current_edit_interval)

    async def _send_draft_frame(self, text: str) -> bool:
        """Emit a draft frame; budget deferrals and flood cooldowns keep drafts enabled.
        Drafts have no message_id and clear on the client when the final send lands."""
        if self._draft_id is None:
            # Should never happen (set in tandem with _use_draft_streaming in run()).
            self._use_draft_streaming = False
            return False
        try:
            result = await self.adapter.send_draft(
                chat_id=self.chat_id, draft_id=self._draft_id, content=text,
                metadata=self._draft_metadata())
        except Exception as e:
            logger.debug("send_draft raised, disabling draft transport for this run: %s", e)
        else:
            if getattr(result, "success", False):
                raw_response = getattr(result, "raw_response", None)
                if isinstance(raw_response, dict) and raw_response.get("skipped"):
                    self._defer_draft_retry(result)
                    return True
                self._last_sent_text = text  # parity with the edit-based no-op skip
                self._draft_retry_until = 0.0
                return True
            # P5(b): an AUTHORIZATION decline is terminal for the whole run, not
            # merely "drafts are unusable". Disabling drafts alone routes the
            # turn-final to _first_send — a plain send into the chat the
            # connector just refused. Verified: ops were ['draft', 'send'].
            from gateway.relay.egress import declined_send

            if declined_send(result):
                logger.warning(
                    "send_draft DECLINED by the connector's egress guard; "
                    "suppressing every later send for this run (the destination "
                    "is not approved for this connection)"
                )
                self._egress_declined = True
            elif self._defer_draft_retry(result):
                return True
            logger.debug("send_draft returned success=False, disabling draft transport: %s",
                         getattr(result, "error", "unknown"))
        self._draft_failures += 1
        self._use_draft_streaming = False
        return False

    def _defer_draft_retry(self, result) -> bool:
        """Keep the latest snapshot pending during a server-requested cooldown."""
        retry_after = getattr(result, "retry_after", None)
        if not isinstance(retry_after, (int, float)) or retry_after <= 0:
            return False
        self._draft_retry_until = max(
            self._draft_retry_until, time.monotonic() + float(retry_after))
        return True

    async def _abandon_native_stream(self) -> None:
        """Seal an orphaned draft stream on turn death (stale exit / cancel): else the live
        indicator stays forever and armed interception state leaks into the next turn.
        Never sets delivery flags. The edit transport has no draft to seal, but its preview still
        ends in the live cursor: re-edit the text already on screen without it."""
        if not self._use_draft_streaming:
            if self.cfg.cursor and self.cfg.cursor in (self._last_sent_text or ""):
                await self._try_strip_cursor()
            return
        if getattr(type(self.adapter), "abandon_open_draft", None) is None:
            return
        try:
            await self.adapter.abandon_open_draft(
                self.chat_id, self._last_sent_text or self._clean_for_display(self._accumulated),
                metadata=self._draft_metadata())
        except Exception as e:
            logger.debug("abandon_open_draft failed (best-effort): %s", e)

    def _has_real_preview(self) -> bool:
        """A real (editable, deletable) preview message id is on screen."""
        return bool(self._message_id) and self._message_id != "__no_edit__"

    def _should_send_fresh_final(self) -> bool:
        """True when fresh-final is enabled and a real preview has been visible ≥ threshold.

        Ported from openclaw/openclaw#72038.
        """
        threshold = getattr(self.cfg, "fresh_final_after_seconds", 0.0) or 0.0
        if threshold <= 0 or not self._has_real_preview() or self._message_created_ts is None:
            return False
        return time.monotonic() - self._message_created_ts >= threshold

    def _track_preview_id(self, message_id: Optional[str]) -> None:
        """Record a real preview message id for finalization cleanup."""
        if message_id and message_id != "__no_edit__":
            message_id = str(message_id)
            self._preview_message_ids.add(message_id)
            self._segment_preview_message_ids.add(message_id)

    def _track_preview_ids_from_result(self, result: Any) -> None:
        """Record the primary id plus any continuation ids from an oversized split."""
        raw = getattr(result, "raw_response", None) or {}
        raw_ids = raw.get("message_ids") if isinstance(raw, dict) else None
        for mid in (getattr(result, "message_id", None),
                    *(getattr(result, "continuation_message_ids", None) or ()), *(raw_ids or ())):
            self._track_preview_id(mid)
        self._ceiling_observe(result)

    def _adapter_prefers_fresh_final(self, text: str) -> bool:
        """Adapter's prefers_fresh_final_streaming hook (Telegram's richer send path);
        False without a real preview / hook, or on any error."""
        fn = getattr(self.adapter, "prefers_fresh_final_streaming", None)
        if fn is None or not self._has_real_preview():
            return False
        try:
            try:
                # chat_id lets relay adapters decide via THIS chat's platform;
                # otherwise a Slack-primary relay misroutes fronted chats through the
                # fresh-send lane (duplicates: no delete op).
                result = fn(text, metadata=self.metadata, chat_id=self.chat_id)
            except TypeError:
                try:
                    result = fn(text, metadata=self.metadata)  # single-platform signature
                except TypeError:
                    result = fn(text)  # test doubles without the metadata kwarg
        except Exception as e:
            logger.debug("prefers_fresh_final_streaming check failed: %s", e)
            return False
        # ``is True`` keeps MagicMock auto-children from enabling fresh-final.
        return result is True

    async def _try_fresh_final(self, text: str, *, is_turn_final: bool = True) -> bool:
        """Send ``text`` fresh and best-effort delete the preview(s); False on any failure so
        the caller falls back to edit.  ``is_turn_final=False`` leaves the delivery flag unset.

        ``is_turn_final`` is False when finalizing an interim segment at a tool boundary (a preamble) rather
        than the turn-final answer; the final-delivery flag is then left unset so the gateway still delivers
        the real answer from the next API call (#29346).
        Ported from openclaw/openclaw#72038.
        """
        # Replacing every preview is only sound while ``text`` holds the whole answer;
        # after a split, deleting sealed heads would erase delivered text.
        if self._turn_split_delivery:
            return False
        stale_ids = self._stale_preview_ids()
        try:
            result = await self.adapter.send(
                chat_id=self.chat_id, content=text, metadata=self._metadata_for_send(final=True))
        except Exception as e:
            logger.debug("Fresh-final send failed, falling back to edit: %s", e)
            if not await self._uncertain_send_fully_shown(e):
                return False
            result = e  # a raised timeout may have landed too: same handling as a returned one
        if not getattr(result, "success", False):
            if not await self._uncertain_send_fully_shown(result):
                return False
            # The fresh final may be on screen with no id: editing the preview up to the same
            # text would show the answer twice. Keep the preview (no id to clean up against).
            logger.warning("Fresh-final send may have landed; not re-delivering it by edit")
            self._edit_supported = False
            self._delivery_ambiguous = is_turn_final
            stale_ids, result = (), None
        new_message_id = getattr(result, "message_id", None)
        self._ceiling_observe(result)
        if stale_ids:  # best-effort preview cleanup; never delete the message just sent
            await self._delete_previews(stale_ids, skip=new_message_id, label="Fresh-final")
            self._preview_message_ids = set()
        self._adopt_message_id(new_message_id)
        self._already_sent = True
        self._last_sent_text = text
        if is_turn_final:
            self._final_response_sent = True
            self._record_turn_final_payload(text)
        return True

    def _adopt_message_id(self, message_id) -> None:
        """Retarget edits at ``message_id``; None → "__no_edit__" sentinel so we never edit it."""
        if message_id:
            self._message_id = message_id
            self._message_created_ts = time.monotonic()
        else:
            self._message_id = "__no_edit__"
            self._message_created_ts = None

    @stops_reply_clock
    async def _send_or_edit(self, text: str, *, finalize: bool = False, is_turn_final: bool = True,
                            redacted: bool = False) -> bool:
        """Send or edit the streaming message; True if delivered.  ``finalize`` marks the
        last edit.  Transport order: native frame → draft frame → edit existing → first
        send; a transport returns None to fall through to the next.  ``redacted``: an interim
        frame already redacted up to its settled boundary; a finalize is redacted whole regardless."""
        clean = self._display_text if redacted and not finalize else self._clean_for_display  # ty: ignore[missing-attribute]
        text = clean(text, self._grow_only and self._use_native_streaming)
        # Stream-is-the-message draft frames must stay prefix-stable: a closing ```
        # on a mid-code-block frame makes frame N not a prefix of N+1 and the
        # connector re-appends the whole snapshot.  The final is still fence-closed.
        pre_fence_text = text
        text = ensure_closed_code_fences(text)
        if (not finalize and getattr(type(self.adapter), "STREAM_FRAME_FITS_SMALL_LIMIT", False) is True
                and self._len_fn(text) > self._raw_message_limit()):
            # A long closing fence can exceed the normal reserve. Defer this preview: if the
            # adapter split it, the next edit would repeat its content in the last post.
            return False
        # A bare cursor renders as a stray tofu box on some clients.
        visible_stripped = (text.replace(self.cfg.cursor, "") if self.cfg.cursor else text).strip()
        if not visible_stripped:
            # Native streams MUST still get a finalize frame (placeholder) to close
            # the thinking bubble, e.g. for a MEDIA-only response.
            if (finalize and self._use_native_streaming and self._native_stream_opened
                    and await self._try_frame(self._send_frame("" if self._grow_only else "✅", finalize=True),
                                              "Finalize empty stream failed: %s")):
                self._mark_final_delivered()
            return True  # cursor-only / whitespace-only update
        # Don't open a new message for 1-2 tokens + cursor (rapid tool-calling): if
        # the cursor-strip edit is then rate-limited, "X ▉" stays forever.
        # A segment-break finalize never carries the cursor, so gate it too or a 1-2 token
        # preamble lands durably at every tool boundary and resets the progress anchor
        # (#99026).  Turn finals are exempt: a short complete answer must be delivered.
        # Tradeoff: on non-cumulative transports the held preamble is DROPPED, not
        # carried — _end_segment sees update_visible=True and resets the segment.
        preamble_finalize = finalize and not is_turn_final
        if (self._message_id is None and len(visible_stripped) < self._MIN_NEW_MSG_CHARS
                and (preamble_finalize or (self.cfg.cursor and self.cfg.cursor in text))):
            # Mid-stream: accumulate more.  Segment-break finalize: dropped (see above).
            return True

        # A failed native/draft transport disables itself and falls through so the
        # accumulated text still reaches the user via edit/send.
        if self._use_native_streaming:
            frame = text
            if self._grow_only and not (finalize and is_turn_final):
                frame = pre_fence_text.removesuffix(self.cfg.cursor) if self.cfg.cursor else pre_fence_text
            ok = await self._native_push(frame, finalize=finalize, is_turn_final=is_turn_final)
            if ok is not None:
                return ok
        if self._use_draft_streaming and self._message_id is None:
            ok = await self._draft_push(text, pre_fence_text, finalize=finalize,
                                        is_turn_final=is_turn_final)
            if ok is not None:
                return ok
        self._last_edit_overflowed = False
        try:
            if self._message_id is None:
                if not self._edit_supported and not finalize:
                    # A failed send disabled edits: a preview sent now could never be updated and
                    # would stay on screen truncated next to the final reply. Send only the final.
                    return False
                return await self._first_send(text, finalize=finalize, raw_text=pre_fence_text)
            if not self._edit_supported:
                return False  # edits unsupported; fallback path sends the final
            return await self._edit_existing(text, finalize=finalize, is_turn_final=is_turn_final)
        except Exception as e:
            logger.error("Stream send/edit error: %s", e)
            return False

    async def _native_push(self, text: str, *, finalize: bool, is_turn_final: bool,
                           ) -> Optional[bool]:
        """Native streaming: every frame goes through send_stream_frame(); lazy re-seed after
        a boundary.  None when native was disabled (seed/frame failure) → caller falls through."""
        if not self._native_stream_opened and text:
            if not await self._try_seed_frame("Re-seed failed, disabling native streaming: %s"):
                self._use_native_streaming = False
                return None
            self._native_stream_opened = True
            self._awaiting_reopen_after_boundary = False
            # Paired with the boundary-finalize INFO: typing-reappear latency.
            logger.info("[latency] Re-opened native stream after boundary "
                        "(turn=%s, waited for first delta)", self._turn_id)

        # WeCom renders each finalize as a separate bubble: only the turn-final and
        # boundaries close the stream, not segment breaks.
        finalize = finalize and is_turn_final
        if not finalize and text == self._last_sent_text:
            return True  # unchanged — skip
        if finalize and self._grow_only and not text.strip().startswith(self._last_sent_text):
            # Another text than the bubble shows: only close it. Nothing is marked delivered and nothing is sent
            # here, so whenever this is cancelled the gateway still sends the final, and is the only one to.
            self._use_native_streaming = False
            await self._try_frame(self._send_frame("", finalize=True), "Closing the shown stream failed: %s")
            self._close_native_state()
            return False

        # Mark a finalize frame delivered OPTIMISTICALLY, before the ack wait: WeCom
        # renders the bytes before the ack, so a gateway join-cancel mid-wait must not
        # strand final_content_delivered=False and duplicate the send (docs/rca-wecom-
        # stream-final-ack-timeout-duplicate.md).  A definitive failure rolls it back.
        if finalize:
            self._mark_final_delivered(record=self._native_final or text)  # recorded: stale frame can't suppress
        if await self._try_frame(self._send_frame(text, finalize=finalize),
                                 "send_stream_frame raised, disabling native streaming: %s"):
            self._already_sent = True
            if not self._grow_only:  # there ``_send_frame`` records what was accepted
                self._last_sent_text = text
            self._native_last_pushed_len = len(text)
            if finalize:
                self._mark_final_delivered()
            return True

        # Definitive failure: roll back the optimistic mark so the edit/send
        # fallback delivers exactly once.
        if finalize:
            self._final_response_sent = False
            self._final_content_delivered = False
            self._delivered_final_text = None
        # Subsequent frames take the edit/send fallback; the adapter marks the chat
        # expired so it doesn't retry the dead stream.
        self._use_native_streaming = False
        # Best-effort close of an opened bubble (the seed frame has zero length but
        # still opens it).  DO NOT mark delivered: the frame closes the bubble but
        # WeCom may not render the content (errcode 6000 race).
        if self._native_stream_opened:
            try:
                await self._send_frame("" if self._grow_only else text, finalize=True)
                logger.debug("Native fallback: finalized stream (best-effort close)")
            except Exception as e:
                logger.debug("Native fallback: failed to finalize stream: %s", e)
        # ``text`` repeats what the bubble showed before the last tool: the gateway sends the final alone.
        return False if self._native_final else None

    async def _draft_push(self, text: str, pre_fence_text: str, *, finalize: bool,
                          is_turn_final: bool) -> Optional[bool]:
        """Draft frame while no message_id exists; None = not applicable / drafts just failed.
        Skipped when finalizing (the real send clears the draft), EXCEPT stream-is-the-message
        adapters keep ONE stream per turn: a segment-break finalize must not become a real
        send (it would seal at every tool boundary)."""
        stream_is_msg = self._stream_is_message()
        if finalize and not (stream_is_msg and not is_turn_final):
            return None
        # An adapter that previews drafts as raw text (Telegram ``plain_drafts``) gets the
        # pre-fence text too: a synthetic closing fence would make each frame a non-prefix.
        preserve_prefix = stream_is_msg or (
            getattr(self.adapter, "DRAFT_STREAM_PREFIX_STABLE", False) is True)
        # Strip the cursor BEFORE any display fence closes: native streams render their own
        # indicator, and "...text▉" is never a prefix of "...text more▉", which forces the
        # connector's whole-text re-append on EVERY tick (stacked copies). Inside an open code
        # block the closed text ends in the fence, so a later strip left the cursor in the frame.
        frame_text = pre_fence_text
        if self.cfg.cursor and frame_text.endswith(self.cfg.cursor):
            frame_text = frame_text[: -len(self.cfg.cursor)]
        if not preserve_prefix and text != pre_fence_text:
            frame_text = ensure_closed_code_fences(frame_text)
        if frame_text == self._last_sent_text:
            return True
        # Deliberately NOT _already_sent on success: the gateway's fallback final
        # send must still fire so the user gets a real message.
        return True if await self._send_draft_frame(frame_text) else None

    async def _first_send(self, text: str, *, finalize: bool, raw_text: Optional[str] = None,
                          ) -> bool:
        """First send, threaded to the user's message (correct topic/thread). ``raw_text`` is
        ``text`` before display-only fence closing."""
        if getattr(self, "_egress_declined", False):
            # The connector refused this destination earlier in the run (see
            # _send_draft_frame). This is where every fallback path converges,
            # so the check belongs here rather than at each caller.
            logger.warning(
                "suppressing the plain-send fallback: the connector already "
                "declined this destination for this run"
            )
            return False
        try:
            result = await self.adapter.send(
                chat_id=self.chat_id, content=text, reply_to=self._initial_reply_to_id,
                metadata=self._metadata_for_send(final=finalize, expect_edits=not finalize))
        except Exception as exc:
            logger.error("Stream first send error: %s", exc, exc_info=True)
            if await self._uncertain_send_fully_shown(exc, final=finalize):
                self._remember_uncertain_slice(text, exc, raw_text)
                return self._hold_ambiguous_first_send(text, raw_text, finalize=finalize)
            self._edit_supported = False
            return False
        if not result.success:
            if tail := self._unattempted_suffix(result, text):  # ty: ignore[missing-attribute] - StreamFallbackMixin
                # Even on the final tick, hold only the attempted prefix as a preview. The
                # existing fallback then sends the unseen suffix and owns any rejection.
                self._delivery_uncertain = True
                self._remember_uncertain_slice(text, result)
                self._hold_ambiguous_first_send(text[:-len(tail)], None, finalize=False)
                return False
            if await self._uncertain_send_fully_shown(result, final=finalize):
                self._remember_uncertain_slice(text, result, raw_text)
                return self._hold_ambiguous_first_send(text, raw_text, finalize=finalize)
            # When a known part of it landed, got_done then sends only the unseen tail.
            partial = self._adopt_partial_head(result, text)  # ty: ignore[missing-attribute]
            if not partial and finalize and self._turn_split_delivery:
                self._remember_rejected_tail(result, text, self._stream_ledger or text)  # ty: ignore[missing-attribute] - GatewayStreamConsumer state
            self._edit_supported = False
            return False
        self._already_sent = True
        self._last_sent_text = text
        if result.message_id:
            self._adopt_message_id(result.message_id)
            self._track_preview_ids_from_result(result)
        else:
            # No editable id: fallback mode + sentinel so we don't re-enter first-send.
            self._ceiling_note_unknown()
            self._enter_fallback_mode(self._visible_prefix())
            self._message_id = "__no_edit__"
        self._notify_new_message()
        return True

    async def _edit_existing(self, text: str, *, finalize: bool, is_turn_final: bool) -> bool:
        """Edit the live preview (or replace it via fresh-final when finalizing)."""
        # REQUIRES_EDIT_FINALIZE adapters need the finalize=True edit even when
        # unchanged; everyone else short-circuits.
        if text == self._last_sent_text and not (finalize and self._adapter_requires_finalize):
            return True
        # Fresh-final: replace a long-lived preview with a fresh message, or whenever
        # the adapter prefers it (Telegram's send path renders richer markdown).  An
        # explicit hook returning False must NOT be overridden by the time threshold
        # (delete is best-effort; both messages would stay on screen).  Check the
        # CLASS (MagicMock auto-creates attrs) plus instance __dict__ (test doubles).
        has_prefers_hook = (
            hasattr(type(self.adapter), "prefers_fresh_final_streaming")
            or "prefers_fresh_final_streaming" in getattr(self.adapter, "__dict__", {}))
        prefers_fresh = self._adapter_prefers_fresh_final(text)  # probed every edit (hook contract)
        if finalize and (
            prefers_fresh or (not has_prefers_hook and self._should_send_fresh_final())
        ) and await self._try_fresh_final(text, is_turn_final=is_turn_final):
            return True
        result = await self._edit_message(message_id=self._message_id, content=text,
                                          finalize=finalize)
        if not result.success:
            return await self._on_edit_failure(result, text, finalize=finalize,
                                               is_turn_final=is_turn_final)
        raw_response = getattr(result, "raw_response", None)
        if isinstance(raw_response, dict) and raw_response.get("skipped"):
            # Adapter deferred the edit (Telegram's shared send+edit slot was busy): nothing
            # changed on screen, so the visible prefix and flood state stay as they were and the
            # next tick retries with the newer text.
            return True
        self._already_sent = True
        self._track_preview_ids_from_result(result)
        # Oversized edit split across continuations: message_id is now the LAST
        # continuation, which holds only the final chunk — retarget edits and reset
        # skip-if-same.  getattr keeps SimpleNamespace test mocks working.
        if ((getattr(result, "continuation_message_ids", ()) or ())
                and result.message_id and result.message_id != self._message_id):
            self._last_edit_overflowed = True
            self._turn_split_delivery = True
            self._adopt_message_id(str(result.message_id))
            self._last_sent_text = ""
            self._notify_new_message()
        else:
            self._last_sent_text = text
        self._flood_strikes = 0
        return True

    def _hold_ambiguous_first_send(self, text: str, raw_text: Optional[str], *, finalize: bool,
                                   ) -> bool:
        """A first send failed in a way that may still have landed: count ``text`` as shown and
        never open a second message with it. A preview leaves only its unseen tail for got_done;
        a final is the turn's delivery, and ``_delivery_ambiguous`` keeps the gateway's normal
        final send from repeating it."""
        logger.warning("Stream send may have landed (timed out after the request left); "
                       "treating it as shown instead of sending it again")
        self._ceiling_note_unknown()
        self._last_sent_text = text
        if finalize:
            self._delivery_ambiguous = True
        else:
            self._preview_uncertain = True
            # The seen prefix is the RAW stream: a fence closed only for display is not in the
            # final, so a prefix carrying it never matches and the whole answer would go again.
            raw = raw_text if raw_text is not None else text
            if self.cfg.cursor and raw.endswith(self.cfg.cursor):
                raw = raw[: -len(self.cfg.cursor)]
            self._enter_fallback_mode(raw)
        self._edit_supported = False
        self._already_sent = True
        # Sentinel so a later finalize does not call _first_send again.
        self._message_id = "__no_edit__"
        return True

    def _enter_fallback_mode(self, prefix: str) -> None:
        """Edits are over for this stream: send only the missing tail at got_done."""
        self._fallback_prefix = prefix
        self._fallback_final_send = True
        self._edit_supported = False
        self._already_sent = True

    @staticmethod
    def _edit_landed_partly(result, text: str) -> bool:
        """True when a failed edit reports that only part of ``text`` replaced the message, so what the
        message showed before is gone. The reported prefix decides; without one, any delivered id does."""
        raw = getattr(result, "raw_response", None)
        if not (isinstance(raw, dict) and raw.get("partial_overflow")):
            return False
        prefix = raw.get("delivered_prefix")
        if isinstance(prefix, str) and prefix:
            return prefix != text
        return bool(raw.get("delivered_message_ids") or getattr(result, "continuation_message_ids", ()))

    async def _on_edit_failure(self, result, text: str, *, finalize: bool, is_turn_final: bool,
                               ) -> bool:
        """Classify a failed edit: partial overflow, flood backoff, or fallback mode.  Always
        False; the caller's finalize path may still deliver the tail."""
        # P5(b): an AUTHORIZATION decline is terminal for the run. Every branch
        # below treats a failed edit as "editing is unavailable" and hands the
        # unseen tail to the fallback, which SENDS it as a new message to the
        # chat the connector just refused. Measured: ops were
        # ['edit', 'edit', 'send'].
        from gateway.relay.egress import declined_send

        if declined_send(result):
            logger.warning(
                "edit DECLINED by the connector's egress guard; suppressing "
                "every later send for this run (the destination is not "
                "approved for this connection)"
            )
            self._egress_declined = True
            self._edit_supported = False
            return False
        raw_response = getattr(result, "raw_response", None)
        if isinstance(raw_response, dict) and raw_response.get("chat_moved"):
            # The preview stayed in the chat Telegram replaced: the whole answer goes to the new one.
            self._message_id, self._last_sent_text = "__no_edit__", ""
            self._enter_fallback_mode("")
            return False
        turn_final = finalize and is_turn_final
        if (turn_final and not self._edit_landed_partly(result, text) and self.cfg.cursor and self._last_sent_text.endswith(self.cfg.cursor)
                and self._visible_prefix() == text):
            # Cosmetic final edit was rate-limited but the full answer is already on
            # screen (cursor stuck): mark delivered so the gateway doesn't send it
            # twice, and record the on-screen payload.
            self._final_content_delivered = True
            self._record_turn_final_payload(text)
        # ``text`` is already cleaned/fence-closed here and equals the visible prefix — the on-screen
        # content IS this finalize payload (#71643). Record it on split turns too: post-#78541 an unrecorded
        # split reads as a mismatch and would re-send this already-visible answer, reintroducing the
        # duplicate #45517 fixed (#36965 / #25349).
        raw_response = getattr(result, "raw_response", None)
        if isinstance(raw_response, dict) and raw_response.get("partial_overflow"):
            # Some overflow chunks landed but not the whole response: preserve the
            # visible prefix so got_done sends the missing tail.
            self._message_id = str(raw_response.get("last_message_id") or result.message_id
                                   or self._message_id)
            delivered_prefix = raw_response.get("delivered_prefix")
            # A prefix that counts a timed-out part as shown is a guess: the ledger owns redelivery,
            # and when that part was the last one nothing is resent (``_fallback_when_nothing_unseen``).
            if raw_response.get("delivery_uncertain"):
                self._remember_uncertain_slice(text, result)
                self._delivery_uncertain = self._preview_uncertain = True
            if finalize and raw_response.get("ambiguous"):
                # The final edit may have replaced the whole message: count ``text`` as shown, so its tail
                # is not posted beside it. The ledger's marked redelivery covers an edit that never landed.
                # A preview edit is no such case: its unconfirmed text stays unseen for the fallback send.
                self._last_sent_text, delivered_prefix = text, None
            if isinstance(delivered_prefix, str) and delivered_prefix:
                self._last_sent_text = delivered_prefix
                self._fallback_preserve_partial_messages = text.startswith(delivered_prefix)
                self._enter_fallback_mode(delivered_prefix)
            else:
                self._fallback_preserve_partial_messages = False
                self._enter_fallback_mode(self._visible_prefix())
            if getattr(result, "continuation_message_ids", ()):
                self._notify_new_message()
            return False

        # Flood control: adaptive backoff (double the interval, or the server's own
        # retry_after when Telegram hands one back — the penalty is usually 9s+, so
        # doubling 0.8s → 1.6s → 3.2s burns all strikes inside it); disable edits only
        # after _MAX_FLOOD_STRIKES in a row.
        immediate_final_fallback = False
        if self._is_flood_error(result):
            self._flood_strikes += 1
            backoff = min(self._current_edit_interval * 2, 10.0)
            retry_after = getattr(result, "retry_after", None)
            if isinstance(retry_after, (int, float)) and retry_after > 0:
                backoff = max(backoff, min(float(retry_after), _MAX_EDIT_BACKOFF_SECS))
            self._current_edit_interval = backoff
            logger.debug("Flood control on edit (strike %d/%d), backoff interval → %.1fs",
                         self._flood_strikes, self._MAX_FLOOD_STRIKES, self._current_edit_interval)
            immediate_final_fallback = (
                turn_final and getattr(self.adapter, "FALLBACK_ON_FINAL_EDIT_FLOOD", False) is True)
            if self._flood_strikes < self._MAX_FLOOD_STRIKES and not immediate_final_fallback:
                self._last_edit_time = time.monotonic()  # honor the new interval
                return False
            if immediate_final_fallback:
                logger.debug("Turn-final edit hit flood control; entering fallback immediately")

        logger.debug("Edit failed (strikes=%d), entering fallback mode", self._flood_strikes)
        self._enter_fallback_mode(self._visible_prefix())
        # A turn-final flood skips the cosmetic cursor strip: it would burn the same
        # flood budget and delay the answer.
        if not immediate_final_fallback:
            await self._try_strip_cursor()
        return False
