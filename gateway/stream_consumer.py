"""Gateway streaming consumer — bridges sync agent callbacks to async platform delivery.

on_delta() queues deltas from the agent's worker thread; the async run() task buffers,
rate-limits and progressively edits one platform message (send, then editMessageText;
draft/native transports are optional per adapter).
Credit: jobless0x (#774, #1312), OutThisLife (#798), clicksingh (#697).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import logging
import queue
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any, Callable, Optional

from agent.redact_phone_policy import redact_for_chat_egress as _redact_for_egress
from gateway.platforms.base import BasePlatformAdapter as _BasePlatformAdapter
from gateway.platforms.base import _custom_unit_to_cp
from gateway.platforms.event import TextReply
from gateway.config import (
    DEFAULT_STREAMING_EDIT_INTERVAL as _DEFAULT_STREAMING_EDIT_INTERVAL,
    DEFAULT_STREAMING_BUFFER_THRESHOLD as _DEFAULT_STREAMING_BUFFER_THRESHOLD,
    DEFAULT_STREAMING_CURSOR as _DEFAULT_STREAMING_CURSOR)
from gateway.response_filters import (
    is_intentional_silence_response as _is_intentional_silence_response,
    is_partial_silence_marker as _is_partial_silence_marker,
    ends_with_partial_silence_marker as _ends_with_partial_silence_marker,
    strip_trailing_silence_marker as _strip_trailing_silence_marker)
from gateway.stream_consumer_directives import has_pending_media_directive, strip_image_tags_for_display, strip_media_in_place
from gateway.stream_consumer_fences import ensure_closed_code_fences
from gateway.stream_consumer_redact import redact_settled, redact_to_fixpoint
from gateway.stream_consumer_transport import StreamTransportMixin
from gateway.stream_consumer_fallback import StreamFallbackMixin
from gateway.stream_consumer_think import StreamThinkFilterMixin
from gateway.stream_consumer_ceiling import StreamCeilingMixin
from gateway.platforms.helpers import fence_opener_after, reply_file_off

logger = logging.getLogger("gateway.stream_consumer")

# Queue sentinels (see _drain_queue()).  Bare: _DONE, _NEW_SEGMENT (finalize, start a
# fresh message), _REOPEN_SEED (EAGER native re-seed after a clarify answer — WeCom
# typing is driven by the seed frame; lazy re-seed measured 48s of dead air).  Tuples:
# (_COMMENTARY, text); (_TOOL_PROGRESS, line) native-bubble overlay; (_FINAL_TEXT, text)
# authoritative final_response incl. post-stream augmentation, queued just before _DONE;
# (_FLUSH, threading.Event) barrier; (_APPROVAL_BOUNDARY, future, cancelled_flag).
_DONE = object()
_NEW_SEGMENT = object()
_COMMENTARY = object()
_TOOL_PROGRESS = object()
_FINAL_TEXT = object()
_FLUSH = object()
_APPROVAL_BOUNDARY = object()
_REOPEN_SEED = object()
_FUTURE_TYPES = (asyncio.Future, concurrent.futures.Future)

# Boundary finalize text when nothing has accumulated yet (overridable per boundary).
_DEFAULT_BOUNDARY_PLACEHOLDER = "⏸ 等待审批中..."



@dataclass
class StreamConsumerConfig:
    """Runtime config for a single stream consumer instance."""
    edit_interval: float = _DEFAULT_STREAMING_EDIT_INTERVAL
    buffer_threshold: int = _DEFAULT_STREAMING_BUFFER_THRESHOLD
    cursor: str = _DEFAULT_STREAMING_CURSOR
    buffer_only: bool = False
    # >0: final goes out as a fresh message once the preview has been visible this
    # long (timestamp reflects completion); 0 = always edit in place.
    # This makes the platform's visible timestamp reflect completion time instead of first-token time for
    # long-running responses (e.g. reasoning models that stream slowly). Ported from
    # openclaw/openclaw#72038. The gateway enables this selectively per-platform.
    fresh_final_after_seconds: float = 0.0
    # "auto"/"draft": native drafts when adapter+chat support it, else "edit"
    # (progressive editMessageText).  "off" is handled by the gateway.
    transport: str = "edit"
    chat_type: str = ""  # originating chat type; gates platform-specific drafts


@dataclass
class _Tick:
    """Everything one drain of the queue decided."""
    got_done: bool = False
    got_segment_break: bool = False
    got_flush: bool = False
    flush_event: Any = None
    got_reopen_seed: bool = False
    approval_boundary: Optional[tuple] = None  # (future, cancelled_flag)
    commentary_text: Optional[str] = None
    # Set by _push_update for _finalize_turn / _end_segment.
    update_visible: bool = False
    draft_final_fresh_send: bool = False

    @property
    def is_interim(self) -> bool:
        """Mid-stream tick: not finalizing, not a segment break, no commentary."""
        return not self.got_done and not self.got_segment_break and self.commentary_text is None


def _matches_but_for_cut_seams(shown: str, final: str) -> bool:
    """``final`` is ``shown`` with, at most, the newline a continued cut stream's join puts between two
    non-space characters (``_join_truncated_parts``); any other difference, whitespace included, is a
    correction the user has not seen."""
    i = j = 0
    while i < len(final):
        if j < len(shown) and final[i] == shown[j]:
            i, j = i + 1, j + 1
        elif final[i] == "\n" and 0 < i < len(final) - 1 and not final[i - 1].isspace() and not final[i + 1].isspace():
            i += 1
        else:
            return False
    return j == len(shown)


class GatewayStreamConsumer(StreamTransportMixin, StreamFallbackMixin, StreamThinkFilterMixin, StreamCeilingMixin):
    """Async consumer that progressively edits a platform message with streamed tokens.
    Usage: ``agent.stream_delta_callback = consumer.on_delta``; ``create_task(consumer.run())``;
    after the agent finishes ``consumer.finish()`` then ``await task`` for the final edit."""

    _MAX_FLOOD_STRIKES = 3  # consecutive flood failures before edits are disabled

    # Class-wide monotonic draft-id counter (Telegram animates a draft only when the
    # same non-zero draft_id is reused).  RANDOM seed: draft_id keys the relay
    # connector's sealed-stream tombstones, which outlive this process — a replayed id
    # is answered out of the OLD tombstone and dropped.  49 bits stays inside JS 2^53.
    _draft_id_counter: int = secrets.randbits(49)

    def __init__(
        self,
        adapter: Any,
        chat_id: str,
        config: Optional[StreamConsumerConfig] = None,
        metadata: Optional[dict] = None,
        on_new_message: Optional[callable] = None,
        on_before_finalize: Optional[Callable[[], Any]] = None,
        initial_reply_to_id: Optional[str] = None,
        run_still_current: Optional[Callable[[], bool]] = None):
        self.adapter = adapter
        self.chat_id = chat_id
        self.cfg = config or StreamConsumerConfig()
        self.metadata = metadata
        # Hooks (exceptions swallowed): on_new_message per fresh content bubble (next
        # tool-progress bubble goes BELOW it); on_before_finalize once (pause typing).
        self._on_new_message = on_new_message
        self._on_before_finalize = on_before_finalize
        self._initial_reply_to_id = initial_reply_to_id
        self._turn_id = str(uuid.uuid4())  # keys send_stream_frame() per concurrent consumer
        # Returns False after /new or /stop; run() then abandons the stream.
        self._run_still_current = run_still_current or (lambda: True)
        # Whether this consumer is fed the final reply's stream deltas. A consumer built only to
        # relay interim commentary (text streaming off, ``display.interim_assistant_messages`` on)
        # never receives the final's deltas, so the duplicate-risk diagnostic in
        # ``_run_agent_mark_streamed_delivery`` must not fire for it (#105341). Default True: every
        # other construction site (incl. the proxy path) creates consumers only when streaming is on.
        self.stream_deltas_enabled = True
        # Only platforms needing an explicit finalize call (e.g. AI Cards) force a
        # redundant final edit; ``is True`` keeps MagicMock adapters out.
        self._adapter_requires_finalize = getattr(adapter, "REQUIRES_EDIT_FINALIZE", False) is True
        self._grow_only = getattr(type(adapter), "NATIVE_STREAM_PREFIX_STABLE", False) is True
        # Telegram bounds edit retries at 5s; a fallback must not wait longer.
        self._max_fallback_flood_retry_seconds = 5.0

        self._queue: queue.Queue = queue.Queue()
        # finish() wakes the run loop's tick sleep: the turn's cleanup awaits this task, so the
        # reply's terminal frame must not wait out a whole poll interval.
        self._done_wake = asyncio.Event()
        self._run_loop_ref: asyncio.AbstractEventLoop | None = None
        # _DONE is queued and not drained yet: a drain that stopped at an earlier control item
        # (segment break, commentary, flush, approval boundary) must not sleep before reaching it.
        self._done_queued = False
        # Every real preview id on screen this response (fresh-final deletes them all);
        # the per-segment set holds only the active segment so failure recovery never
        # deletes an earlier finalized preamble/commentary.
        # Wall-clock timestamp (time.monotonic) when ``_message_id`` was first assigned from a successful
        # first-send. Used by the fresh-final logic to detect long-lived previews whose edit timestamps
        # would be stale by completion time. Ported from openclaw/openclaw#72038.
        self._preview_message_ids: set[str] = set()
        self._already_sent = False
        self._edit_supported = True  # False once progressive edits stop working
        self._last_edit_time = 0.0
        self._last_edit_overflowed = False  # last _send_or_edit split into continuations
        self._flood_strikes = 0
        self._current_edit_interval = self.cfg.edit_interval  # adaptive backoff
        self._delivered_commentary_texts: list[str] = []
        self._delivered_segment_texts: list[str] = []  # finalized text per past segment
        self._last_segment_delivery: Optional[tuple[str, Optional[float], str, set[str]]] = None
        self._superseded_reply_ids: set[str] = set()
        self._in_think_block = False  # think-tag filter state (mirrors CLI _stream_delta)
        self._think_buffer = ""
        self._before_finalize_notified = False
        self._reset_message_state()

        # Transports, resolved in run().  Draft: animated frames via adapter.send_draft;
        # the final still uses first-send; a terminal failure disables drafts.  Native
        # (WeCom msgtype "stream"): the ONLY channel — any failure falls back to edit/send.
        self._use_draft_streaming = False
        self._draft_id: Optional[int] = None
        self._draft_failures = 0
        self._draft_retry_until = 0.0
        # TERMINAL authorization refusal for THIS RUN (see _send_draft_frame).
        # Per-run state, constructed fresh each turn, so a refusal can never
        # mute a healthy destination on a later turn.
        self._egress_declined = False
        self._use_native_streaming = False
        self._native_stream_opened = False  # seed sent: bubble open, zero content
        self._native_last_pushed_len = 0    # throttle under WeCom's 30 frames/min
        # Boundary state from close_for_approval_prompt() (boundaries are processed
        # serially).  reopen=True (clarify) keeps native enabled so post-prompt output
        # re-opens a fresh stream; approval degrades to send().
        self._boundary_placeholder = _DEFAULT_BOUNDARY_PLACEHOLDER
        self._boundary_reason = "Approval"
        self._boundary_reopen = False
        # Reopen requested but nothing re-seeded: got_done must not open a stream just
        # to emit a lone "✅"; an EAGER re-seed opened a bubble that got_done MUST close.
        self._awaiting_reopen_after_boundary = False
        self._reopen_seeded_eagerly = False

    def _reset_message_state(self) -> None:
        """Per-message (segment) state: fresh at construction and after each segment break."""
        self._message_id: Optional[str] = None
        self._message_created_ts: Optional[float] = None  # fresh-final age
        # ``_stream_ledger`` mirrors ``_accumulated`` but is NOT truncated when
        # overflow splits seal head chunks (reconcilable turn-final payload).
        self._accumulated = self._stream_ledger = ""
        # Raw source covered by the latest visible frame/head; split fence decorations are not source.
        self._attempted_ledger: Optional[str] = None
        self._uncertain_parts: list[str] = []
        self._uncertain_gaps: set[int] = set()
        self._rejected_final_tail: Optional[str] = None
        self._redacted_prefix = ""   # settled, redacted head of _accumulated (see redact_settled)
        self._settled_for = ""       # the _accumulated _redacted_prefix was computed for
        self._last_sent_text = ""    # skip redundant edits
        # Prefix-stable native stream: where each text between tools starts, and the final the bubble shows.
        self._native_segments: list[int] = [0]
        self._native_final: Optional[str] = None
        self._fallback_final_send = False
        self._fallback_prefix = ""
        # Fallback sends only the missing tail after a partial overflow delivery.
        self._fallback_preserve_partial_messages = False
        self._segment_preview_message_ids: set[str] = set()
        # The preview send timed out after the request left: it may be on screen, but unlike an
        # acknowledged preview there is no id to edit or delete, so nothing can replace it.
        self._preview_uncertain = False
        # Tool-progress overlay (native only): shown in the bubble until text arrives.
        self._tool_progress_lines: list[str] = []
        self._tool_progress_active: bool = False
        self._clear_turn_final_flags()
        self._reset_ceiling()  # one reply = one segment: its message count and file handoff

    def _clear_turn_final_flags(self) -> None:
        """Reset every turn-final delivery flag to "nothing delivered yet".
        ``_delivered_final_text`` is the cleaned turn-final payload the gateway compares to
        the completed final_response before trusting the flags (a successful finalize edit
        may carry a stale preview); None = legacy trust.  A payload-less
        ``_turn_split_delivery`` must NOT inherit legacy trust; ``_delivery_ambiguous`` (a
        full-final send timed out but MAY have landed) is the only case that does."""
        # #29346: a tool/segment boundary means what we delivered was an interim preamble, not the final
        # answer — clear the flags so a premature setter can't fool the gateway. Safe: got_done returns
        # before any reset, and run.py reads these only after the consumer task exits.
        self._final_response_sent = False
        self._final_content_delivered = False  # content landed even if the cosmetic edit failed
        self._delivered_final_text: Optional[str] = None
        self._turn_split_delivery = False
        # True when a full-final send timed out in a way that MAY have reached the platform
        # (``_send_empty_fallback_final`` → "ambiguous"). The only case where a payload-less delivery flag
        # keeps legacy trust in ``delivered_final_matches`` (#95382 tightening) — re-sending there risks a
        # duplicate rather than recovering a loss.
        self._delivery_ambiguous = False
        # A send of this answer was counted as shown although it timed out (it may be lost).
        self._delivery_uncertain = False
        # A final send of it was refused for good, part of it maybe visible: nothing is owed later.
        self._delivery_refused = False

    def _stream_is_message(self) -> bool:
        """Whether THIS chat's transport treats the stream as the message: per-chat probe
        first (a relay adapter's class attribute only reflects its primary identity), else
        the legacy attribute; both on the CLASS (MagicMock-safe)."""
        probe = getattr(type(self.adapter), "stream_is_message_for_chat", None)
        if not callable(probe):
            return getattr(self.adapter, "draft_stream_is_message", False) is True
        try:
            return probe(self.adapter, str(self.chat_id)) is True
        except Exception:
            return False

    @property
    def accepts_tool_progress(self) -> bool:
        """True only when native streaming is active (gates in-stream tool progress). A tool line in
        the bubble goes away again, which a prefix-stable stream cannot show."""
        return self._use_native_streaming and not self._native_prefix_stable()

    def _native_prefix_stable(self) -> bool:
        """The native bubble only ever grows (QQ C2C): each frame must start with the previous one, so
        frames carry the raw text, with no tool lines and no closing fence until the final one."""
        return self._use_native_streaming and self._grow_only

    def on_tool_progress(self, line: str, *, replace: bool = False) -> None:
        """Thread-safe: overlay a tool-progress line in the native bubble until the next delta.
        ``replace``: instead of the lines already there."""
        if line:
            self._queue.put((_TOOL_PROGRESS, line, replace))

    def _compose_frame_content(self, text: str) -> str:
        """Native frame content: ``text`` (already redacted), with any tool-progress lines below a rule."""
        progress = _redact_for_egress("\n".join(self._tool_progress_lines))
        return "\n\n---\n".join(p for p in (text, progress) if p)

    def _metadata_for_send(self, *, final: bool = False, expect_edits: bool = False) -> dict | None:
        """Per-send metadata.  ``final`` → notify=True (Mattermost treats notify-worthy sends
        as final when a broken thread root may fall back flat); ``expect_edits`` keeps
        editable previews on Telegram's legacy send path."""
        meta = dict(self.metadata) if self.metadata else {}
        if self._initial_reply_to_id:
            meta["reply_to_message_id"] = self._initial_reply_to_id
        if expect_edits:
            meta["expect_edits"] = True
        if final:
            meta["notify"] = True
        return meta or None

    # Read-only views for the gateway (flag semantics: see _clear_turn_final_flags).
    already_sent = property(lambda self: self._already_sent)
    final_response_sent = property(lambda self: self._final_response_sent)
    message_id = property(lambda self: self._message_id)
    final_content_delivered = property(lambda self: self._final_content_delivered)
    delivery_uncertain = property(lambda self: self._delivery_uncertain and not self._delivery_refused)

    @property
    def uncertain_delivery_text(self) -> str:
        """Only the posts whose acknowledgements were lost, without position counters."""
        if not self.delivery_uncertain:
            return ""
        parts = self._uncertain_parts
        if not parts:
            return ""
        # Consecutive plain slices may split a URL. Never splice across a confirmed post.
        text = [parts[0]]
        for index, (left, right) in enumerate(pairwise(parts), 1):
            separate = index in self._uncertain_gaps or left.endswith("```") or right.startswith("```")
            if separate and not (left.endswith("\n") or right.startswith("\n")):
                text.append("\n")
            text.append(right)
        payload = "".join(text)
        return TextReply(payload) if any(isinstance(part, TextReply) for part in parts) else payload

    def _remember_split_post(self, source: str, post: str, index: int, total: int) -> None:
        # Only the prepared post has both fences. A raw slice can turn code into a silence
        # marker or an attachment. Plain source retains the splitter's consumed whitespace.
        if "```" in post:
            if post != source:
                post = post.removesuffix(f" ({index + 1}/{total})")
                # A closed block may be followed by prose. Restore its exact split separator.
                if not post.endswith("```"):
                    post = post.rstrip() + source[len(source.rstrip()):]
            self._uncertain_parts.append(TextReply(post))
        else:
            self._uncertain_parts.append(source)

    async def _notify_before_finalize(self) -> None:
        """Run the pre-finalize hook exactly once, swallowing hook errors."""
        if self._before_finalize_notified:
            return
        self._before_finalize_notified = True
        if self._on_before_finalize is not None:
            with contextlib.suppress(Exception):
                result = self._on_before_finalize()
                if inspect.isawaitable(result):
                    await result

    def _append_accumulated(self, text: str) -> None:
        """Append to the live buffer and the split-stable stream ledger."""
        if not text:
            return
        if self._tool_progress_lines:  # real text overwrites the overlay
            self._tool_progress_lines.clear()
            self._tool_progress_active = False
        if not getattr(self, "_ceiling_hit", False):  # a reply being handed off as a file shows nothing more
            self._accumulated += text
        self._stream_ledger += text

    def _extend_shown_text(self, final_raw: str) -> str:
        """The turn's final as a prefix-stable bubble can show it: behind the text shown before the last tool. It
        continues the bubble when it starts with the text after that tool, or when the shown text already ends in
        exactly this paragraph (a redirect's fresh answer, an earlier answer reused after a silent tool). Any other
        final is returned as it is: ``_native_push`` closes the bubble as shown and the gateway sends the final."""
        final = self._clean_for_display(final_raw).strip()
        if not self._native_prefix_stable() or _is_intentional_silence_response(final):
            return final_raw
        text, starts = self._accumulated, self._native_segments
        shown = self._clean_for_display(text).strip()
        silent = not text[starts[-1]:].strip()  # no text since the last tool
        segment = text[starts[-2 if silent and len(starts) > 1 else -1]:]
        if shown == final or shown.endswith("\n\n" + final):
            grown = text
        elif final.startswith(self._clean_for_display(segment).strip()):
            grown = text[:len(text) - len(segment.lstrip())] + final_raw.strip()
        elif silent:
            grown = text.rstrip() + "\n\n" + final_raw.strip()
        else:
            return final_raw
        self._native_final = final_raw
        return grown

    def grow_only_final_shown(self, final_text: str) -> bool:
        """A prefix-stable platform already shows exactly ``final_text``, even if a plugin transformed it:
        there is no message to edit, so sending it again would only repeat it."""
        return (self._grow_only
                and self._final_content_delivered and self.delivered_final_matches(final_text) is True)

    def _mark_skip_redundant_finalize(self) -> None:
        """Mark the turn final as delivered by a prior mid-stream edit.  Records what was
        ACKED on the wire, not ``_accumulated``: a throttled stream's last ack may be an
        older cursor-suffixed preview, which must not suppress the corrective send."""
        acked = self._last_sent_text or self._accumulated
        if self.cfg.cursor and acked.endswith(self.cfg.cursor):
            acked = acked[: -len(self.cfg.cursor)]
        self._mark_final_delivered(record=acked)

    def _mark_final_delivered(self, record: Optional[str] = None) -> None:
        """Set both turn-final flags; ``record`` also records the delivered payload."""
        self._final_response_sent = True
        # Only claim final delivery if the sealed chunks and final tail actually landed. ``_already_sent``
        # may be True from prior progress/fallback state (#10748).
        # The final clean-up edit failed, but the complete answer is already visible from the last streaming
        # frame (usually with only the cursor still stuck on screen). Mark the content delivered so the
        # gateway suppresses its normal full final send; otherwise users see the same long answer twice when
        # Telegram/Discord rate-limit this cosmetic final edit (#36965, #25349).
        self._final_content_delivered = True
        if record is not None:
            self._record_turn_final_payload(record)

    def _display_payload(self, text: str) -> str:
        """Normalize like ``_send_or_edit`` output: directive strip + fence close + strip."""
        return ensure_closed_code_fences(self._clean_for_display(text or "")).strip()

    def _record_turn_final_payload(self, text: str) -> None:
        """Record what the user actually saw as this turn's final answer.  On a split ``text``
        is only the trailing chunk, so the un-truncated ``_stream_ledger`` is recorded — else
        the gateway sees a mismatch and re-sends an answer the user already received."""
        if self._turn_split_delivery and self._stream_ledger:
            text = self._stream_ledger
        self._delivered_final_text = self._display_payload(text)

    def delivered_final_matches(self, final_text: str) -> Optional[bool]:
        """Tri-state reconcile of the recorded turn-final payload against ``final_text`` (a
        *successful* finalize edit can still carry a stale preview, so call success alone
        must not confirm delivery).  True: recorded payload (or an earlier segment /
        commentary) matches.  False: payload differs, or payload-less split.  None: nothing
        recorded on a legacy/ambiguous path (caller trusts flags)."""
        target = self._display_payload(final_text)
        if not target:
            return None
        if self._delivered_final_text is not None:
            # A segment break / commentary may have delivered it under another record.
            return (_matches_but_for_cut_seams(self._delivered_final_text.strip(), target)
                    or self.has_delivered_text(final_text))
        if self._turn_split_delivery:
            return False
        # No recorded payload: judge against the FINAL content, not the flag.
        # ``_already_sent`` gates the match: draft frames set ``_last_sent_text`` but
        # deliberately not ``_already_sent``.
        # #95382 / #98552 class fix: a delivery flag with NO recorded payload must still be judged against
        # the FINAL content, not trusted blindly. Every internal flag-setting site records a payload; a
        # record-less consumer whose visible/streamed text does not contain the completed response has
        # demonstrably NOT delivered it (first-edit prefix, mid-stream truncation) — the flag alone must not
        # suppress the corrective send. ``_already_sent`` gates the visible-text match: draft frames set
        # ``_last_sent_text`` for dedupe but are ephemeral (they deliberately do not set ``_already_sent``),
        # so draft-only visibility must not count as durable delivery.
        if self._already_sent and self.has_delivered_text(final_text):
            return True
        # Only a timed-out full-final send that MAY have landed keeps legacy trust.
        return None if self._delivery_ambiguous else False

    def has_delivered_text(self, text: str) -> bool:
        """Return True if *text* was already delivered as visible chat content."""
        return self._shown_as(text, (self._visible_prefix(), *self._delivered_commentary_texts,
                                     *self._delivered_segment_texts))

    def _shown_as(self, text: str, seen) -> bool:
        """Whether ``text`` renders exactly as one delivered message. Both sides are compared as
        displayed: a code fence the display closed is what the user saw, not unseen text."""
        target = self._display_payload(text)
        return bool(target) and any(self._display_payload(sent) == target for sent in seen)

    def has_durably_delivered_text(self, text: str) -> bool:
        """``has_delivered_text`` restricted to deliveries that outlive the turn: commentary and
        finalized segments always count; the visible prefix only once ``_already_sent`` (a draft frame
        sets ``_last_sent_text`` but is ephemeral — a failed finalize send after it must still fall
        back to the gateway's real final send, same gate as ``delivered_final_matches``)."""
        seen = [*self._delivered_commentary_texts, *self._delivered_segment_texts]
        if self._already_sent:
            seen.append(self._visible_prefix())
        return self._shown_as(text, seen)

    def on_segment_break(self) -> None:
        """Finalize the current stream segment and start a fresh message."""
        self._queue.put(_NEW_SEGMENT)

    def close_for_approval_prompt(
        self, placeholder: str | None = None, reason: str = "Approval", reopen: bool = False,
    ) -> asyncio.Future | concurrent.futures.Future | tuple[asyncio.Future | concurrent.futures.Future, dict[str, bool]]:
        """Queue an interaction boundary (approval / clarify prompt) from sync context.
        run() finalizes the current native stream (``placeholder`` when empty), then per
        ``reopen``: False (approval; unbounded waits) degrades to one send() at got_done;
        True (clarify) keeps native enabled so post-prompt output re-opens a fresh stream.
        Returns (Future, cancelled_flag); the Future resolves True once processed
        (cancelled_flag is legacy, no longer read).  Without native streaming returns a
        bare, already-resolved Future."""
        loop = None
        with contextlib.suppress(RuntimeError):
            loop = asyncio.get_running_loop()
        boundary_future = loop.create_future() if loop else concurrent.futures.Future()
        if not self._use_native_streaming:
            boundary_future.set_result(True)
            return boundary_future
        # Instance attributes are race-free: boundaries are processed one at a time.
        self._boundary_placeholder = placeholder or _DEFAULT_BOUNDARY_PLACEHOLDER
        self._boundary_reason = reason or "Approval"
        self._boundary_reopen = bool(reopen)
        cancelled_flag = {"cancelled": False}
        self._queue.put((_APPROVAL_BOUNDARY, boundary_future, cancelled_flag))
        return boundary_future, cancelled_flag

    def on_commentary(self, text: str) -> None:
        """Queue a completed interim assistant commentary message."""
        if text:
            self._queue.put((_COMMENTARY, text))

    def flush_pending_sync(self, timeout: float = 5.0) -> bool:
        """Block the agent worker thread until everything queued so far is delivered:
        ``(_FLUSH, Event)`` barrier — run() drains earlier items (FIFO), finalizes the
        segment, sets the event.  False on timeout (consumer task may not be running)."""
        evt = threading.Event()
        try:
            self._queue.put((_FLUSH, evt))
        except Exception:
            return False
        return evt.wait(timeout=max(0.0, float(timeout)))

    def _reopen_seed_pending(self) -> bool:
        """Native stream, reopen requested after a boundary, nothing open yet."""
        return (self._use_native_streaming and self._awaiting_reopen_after_boundary
                and not self._native_stream_opened)

    def request_reopen_seed(self) -> None:
        """Thread-safe: request an EAGER native re-seed after a clarify answer.  No-op unless
        reopen-pending, so a stray call can't open a spurious bubble mid-stream or on approval."""
        if self._reopen_seed_pending():
            self._queue.put(_REOPEN_SEED)

    def _notify_new_message(self) -> None:
        """Fire the on_new_message callback, swallowing any errors."""
        try:
            if self._on_new_message is not None:
                self._on_new_message()
        except Exception:
            logger.debug("on_new_message callback error", exc_info=True)

    @staticmethod
    def _signal_flush(flush_event) -> None:
        """Wake a thread blocked in flush_pending_sync(), swallowing errors.  Every loop path
        that consumed a ``_FLUSH`` barrier (incl. early ``continue``) must call this; a
        missed set stalls the caller for the full timeout."""
        if flush_event is not None:
            with contextlib.suppress(Exception):
                flush_event.set()

    def _reset_segment_state(self, *, preserve_no_edit: bool = False) -> None:
        # Text before a boundary is interim, never the final answer: an unsure send of it must
        # not get the clean final redelivered as "may be a duplicate". Cleared even when the
        # no-edit sentinel keeps the rest of the segment state.
        self._delivery_uncertain = self._delivery_refused = False
        # A lost preview on an editable adapter belongs to the old segment, not the next answer.
        if preserve_no_edit and self._message_id == "__no_edit__" and not self._uncertain_prefix_owned():
            return
        # Retain the segment's visible text so has_delivered_text still matches.
        finalized = self._clean_for_display(self._last_sent_text).strip()
        if finalized:
            self._delivered_segment_texts.append(finalized)
            self._last_segment_delivery = None
            if self._message_id and self._message_id != "__no_edit__":
                self._last_segment_delivery = (
                    self._message_id, self._message_created_ts, self._last_sent_text,
                    self._stale_preview_ids(segment_only=True),
                )
        # Also clears the final flags: what we delivered was an interim preamble.  Safe:
        # got_done returns before any reset; run.py reads flags after the task exits.
        self._reset_message_state()
        # Telegram-shaped drafts: bump draft_id so the next segment animates as a fresh
        # preview below the tool-progress bubbles.  Stream-is-the-message adapters keep
        # ONE stream per turn — a bump there left one frozen message per segment.
        if self._use_draft_streaming and not self._stream_is_message():
            self._bump_draft_id()

    def _bump_draft_id(self) -> None:
        type(self)._draft_id_counter += 1
        self._draft_id = type(self)._draft_id_counter

    async def _handle_approval_boundary(self, boundary_future, cancelled_flag=None) -> None:
        """Serially process an interaction boundary dequeued by run().  The stream is never
        kept open across a prompt: the WeCom finalize ack only confirms server receipt, and
        after a long idle gap the client may stop tracking the stream."""
        _reason = self._boundary_reason or "Approval"
        try:
            boundary_ok = True
            if self._native_stream_opened:
                boundary_ok = await self._finalize_boundary_stream(_reason)
            if self._boundary_reopen:
                # Clarify: keep native enabled (NOT buffer_only); the closed stream
                # makes the next post-prompt delta re-open via the lazy re-seed.  The
                # gap to the "Re-opened native stream" INFO is the typing latency.
                self._close_native_state()
                self._awaiting_reopen_after_boundary = True
            else:
                # Approval: post-approval output goes via one send() at got_done.
                self._degrade_native_to_buffered_send()
            self._reset_segment_state()
            if self._boundary_reopen:
                logger.info("[latency] Clarify boundary finalized, awaiting first "
                            "post-answer delta to re-seed (chat=%s, turn=%s)",
                            self.chat_id, self._turn_id)
        except Exception as e:
            logger.warning("%s boundary processing failed: %s", _reason, e)
            boundary_ok = False
        finally:
            with contextlib.suppress(Exception):
                if isinstance(boundary_future, _FUTURE_TYPES) and not boundary_future.done():
                    boundary_future.set_result(boundary_ok)

    async def _finalize_boundary_stream(self, _reason: str) -> bool:
        """Close the open native stream at a boundary; send() the pre-prompt text if that
        fails.  False only when both finalize and the fallback send failed."""
        finalize_text = self._clean_for_display(self._accumulated, self._grow_only) or self._boundary_placeholder
        try:
            if await self._send_frame(finalize_text, finalize=True):
                logger.debug("%s boundary: finalized stream (chat=%s, turn=%s)",
                             _reason, self.chat_id, self._turn_id)
                return True
        except Exception as e:
            logger.warning("%s boundary: finalize failed: %s", _reason, e)
        # Typing bubble may still show partial content; deliver via send().
        logger.warning("%s boundary: finalize not confirmed, "
                       "falling back to send() for pre-prompt text (chat=%s)",
                       _reason, self.chat_id)
        try:
            if getattr(await self.adapter.send(self.chat_id, finalize_text), "success", False):
                return True
        except Exception as send_err:
            logger.warning("%s boundary: fallback send also failed: %s", _reason, send_err)
        logger.error("%s boundary: both finalize and fallback send failed "
                     "(chat=%s) — pre-prompt text may not have been delivered",
                     _reason, self.chat_id)
        return False

    def on_delta(self, text: str) -> None:
        """Thread-safe callback from the agent's worker thread.  ``None`` signals a tool
        boundary: the current message is finalized and subsequent text goes out as a new
        message below any tool-progress messages."""
        if text:
            self._queue.put(text)
        elif text is None:
            self.on_segment_break()

    def finish(self, final_text: Optional[str] = None) -> None:
        """Signal stream completion.  ``final_text`` is the AUTHORITATIVE completed
        final_response (incl. post-stream augmentation the accumulator never saw); the drain
        loop adopts it as the finalize payload.  Interrupt/error paths call ``finish()`` bare."""
        if final_text is not None:
            self._queue.put((_FINAL_TEXT, final_text))
        self._done_queued = True  # before the put: the drain that takes _DONE clears it
        self._queue.put(_DONE)
        if (loop := self._run_loop_ref) is not None:
            with contextlib.suppress(RuntimeError):  # the loop already closed: nothing waits on the tick
                loop.call_soon_threadsafe(self._done_wake.set)

    async def _tick(self) -> None:
        """The poll interval between drains; ``finish()`` cuts one short. The wake is consumed, so a
        loop that keeps polling after it (a drain that could not finish) sleeps again, never spins.
        No sleep while ``_DONE`` is still queued behind a control item the last drain stopped at."""
        if self._done_queued and not self._queue.empty():
            # Only with something left to drain, and always yielding: a flag that outlived its _DONE
            # falls through to the wake wait (finish() sets the wake after its put), never a spin.
            self._done_wake.clear()
            await asyncio.sleep(0)
            return
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(0.05):
                await self._done_wake.wait()
        self._done_wake.clear()

    async def run(self) -> None:
        """Async task that drains the queue and edits the platform message. Its sends are pieces of
        one reply the consumer counts itself, so the adapter never files one on its own."""
        self._run_loop_ref = asyncio.get_running_loop()
        with reply_file_off():
            await self._run_loop()

    async def _run_loop(self) -> None:
        self._len_fn, self._safe_limit = self._resolve_length_budget()
        await self._start_transports()
        try:
            while True:
                # Session reset (/new, /stop): abandon rather than deliver stale deltas.
                if not self._run_still_current():
                    await self._abandon_native_stream()
                    return
                tick = self._drain_queue()

                # Boundary produces its own finalize and resets state, so it must
                # run before got_done/segment_break processing.
                if tick.approval_boundary is not None:
                    await self._handle_approval_boundary(*tick.approval_boundary)
                    continue
                if tick.got_reopen_seed:
                    await self._eager_reopen_seed()
                    continue

                if tick.got_done:
                    self._flush_think_buffer()
                    # A bare intentional-silence marker (NO_REPLY / [SILENT]): the
                    # gateway's whole-response filter runs too late for a streamed
                    # preview, so retract it here instead of finalizing.
                    if _is_intentional_silence_response(self._clean_for_display(self._accumulated)):
                        await self._suppress_silence_marker()
                        return
                    # Drop a closing marker before any overflow split: cut off on its own, it
                    # would read as a bare marker the cleaner keeps. The transcript keeps it.
                    self._accumulated = _strip_trailing_silence_marker(self._accumulated)

                if self._should_edit(tick) and (
                    self._accumulated or (self._use_native_streaming and self._tool_progress_active)
                ):
                    # Seal first: it clears the message id, so a remainder still over the limit
                    # is split again below. A plain first send would let the adapter split it and
                    # adopt only the LAST chunk as the preview; the next seal then overwrites that
                    # chunk with the head of the whole remainder (duplicated + lost text, #25349).
                    sent_heads = await self._seal_overflow_heads(
                        final=tick.got_done, done=self._tick_ends_text(tick))
                    if sent_heads and self._turn_reset():  # the sealing edit awaited: no split for a dead turn
                        await self._abandon_native_stream()
                        return
                    # Overflow split.  Native streaming bypasses this: the adapter
                    # truncates against the stream protocol's own limit.
                    if not self._use_native_streaming and self._first_send_overflows():
                        if await self._split_first_send(tick):
                            return
                        sent_heads = True
                    # Each sealed or split head awaited a send: /stop or /new may have landed.
                    if sent_heads and self._turn_reset():
                        await self._abandon_native_stream()
                        return
                    if not self._use_native_streaming and self._first_send_overflows():
                        # A head send failed: keep the full text for the fallback final, and
                        # skip the boundary reset below that would clear it. Still yield: the
                        # buffer stays over the debounce threshold, so `continue` alone re-enters
                        # the split on every pass and spins the loop without ever sleeping.
                        self._signal_flush(tick.flush_event)
                        await asyncio.sleep(0.05)
                        continue
                    # The split tail goes out now, so a commentary or tool boundary drained in
                    # this tick still lands after it instead of being dropped.
                    await self._push_update(tick)
                    # /stop or /new may invalidate the turn while adapter I/O is awaited.
                    # Never retry a refused final send for the dead generation.
                    if self._turn_reset():
                        await self._abandon_native_stream()
                        return

                if tick.got_done:
                    await self._finalize_turn(tick)
                    return

                if tick.commentary_text is not None:
                    await self._deliver_commentary(tick.commentary_text)
                if tick.got_segment_break:
                    await self._end_segment(tick)

                # Done last so the waiter unblocks only once everything queued
                # before the barrier is on screen.
                if tick.got_flush:
                    self._signal_flush(tick.flush_event)

                await self._tick()  # Small yield to not busy-loop

        except asyncio.CancelledError:
            await self._on_cancelled()
        except Exception as e:  # health: allow BLE001 -- the run loop's existing boundary, moved into _run_loop
            logger.error("Stream consumer error: %s", e)
        finally:
            self._wake_flush_waiters()

    # ── run() collaborators ─────────────────────────────────────────────

    def _resolve_length_budget(self) -> tuple[Callable[[str], int], int]:
        """Per-chat length function (relay adapters differ per chat, e.g. utf16) + budget.
        isinstance gate: MagicMock auto-attributes aren't callables; test doubles use len."""
        # Shares the guarded ladder with the fallback path: a git pull while the gateway
        # runs can pair new consumer code with an old in-memory adapter lacking
        # message_len_fn_for_chat (#72628), which then falls back to message_len_fn.
        len_fn, _ = self._fallback_len_budget()
        raw_limit, cursor = self._raw_message_limit(), len_fn(self.cfg.cursor)
        floor = 500  # keeps tiny limits usable
        if raw_limit >= 500 and getattr(type(self.adapter), "STREAM_FRAME_FITS_SMALL_LIMIT", False) is True:
            # Opt-in (Mattermost accepts 500): a frame plus its cursor and display-closing fence
            # and inline backtick (5 total) must still fit one message near the floor.
            if raw_limit - cursor < 100:
                # Drop an oversized decoration locally rather than starving the Markdown splitter.
                self.cfg = replace(self.cfg, cursor="")
                cursor = 0
            floor = min(500, raw_limit - cursor - 5)
        return len_fn, max(floor, raw_limit - cursor - 100)

    async def _start_transports(self) -> None:
        """Resolve native/draft transport; native wins (adapters declaring it can't edit).
        The empty seed frame shows "typing" before the first token; on failure → edit path."""
        self._use_native_streaming = self._resolve_native_streaming()
        if self._use_native_streaming:
            logger.debug("Stream consumer using native-stream transport (chat=%s)", self.chat_id)
            if await self._try_seed_frame("Native streaming seed frame raised; disabling native",
                                          exc_info=True):
                self._native_stream_opened = True
                self._use_draft_streaming = False
                return
            self._use_native_streaming = False
        self._use_draft_streaming = self._resolve_draft_streaming()
        # Native draft streaming: bump the draft_id so the next text segment animates as a fresh preview
        # below the tool-progress bubbles, not over the prior segment's already-finalized draft. This is how
        # we avoid the "inter-tool-call text leak" failure mode openclaw documented in their issue #32535 —
        # each text block becomes its own visible message via the finalize, then a new draft animates for
        # the next one.
        if self._use_draft_streaming:
            self._bump_draft_id()
            logger.debug("Stream consumer using native-draft transport (chat=%s draft_id=%s)",
                         self.chat_id, self._draft_id)

    def _drain_queue(self) -> _Tick:
        """Drain everything queued so far into one tick.  Control sentinels stop the drain
        (they take effect this tick); _FINAL_TEXT / _TOOL_PROGRESS / text deltas fold into
        state so simultaneous items batch."""
        tick = _Tick()
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return tick
            if item is _DONE:
                self._done_queued = False
                tick.got_done = True
                return tick
            if item is _NEW_SEGMENT:
                tick.got_segment_break = True
                return tick
            if item is _REOPEN_SEED:
                tick.got_reopen_seed = True
                return tick
            kind = item[0] if isinstance(item, tuple) and item else None
            if kind is _FINAL_TEXT:
                self._adopt_final_text(item[1])
            elif kind is _TOOL_PROGRESS:  # keep draining to batch simultaneous lines
                if self._use_native_streaming:
                    if item[2]:
                        self._tool_progress_lines.clear()
                    self._tool_progress_lines.append(item[1])
                    self._tool_progress_active = True
            elif kind is _APPROVAL_BOUNDARY:
                tick.approval_boundary = (item[1], item[2])
                return tick
            elif kind is _COMMENTARY:
                tick.commentary_text = item[1]
                return tick
            elif kind is _FLUSH:
                # Barrier: finalize like a tool boundary, signal at the end of the tick.
                tick.got_flush = tick.got_segment_break = True
                tick.flush_event = item[1]
                return tick
            else:
                self._filter_and_accumulate(item)

    def _adopt_recovered_reply(self, final_raw: str) -> bool:
        """Reconcile a marker-followed reply against its own prior segment, not older commentary."""
        if (self._message_id or self._cumulative_transport() or self._last_segment_delivery is None
                or not _is_intentional_silence_response(self._clean_for_display(self._accumulated))
                or _is_intentional_silence_response(self._clean_for_display(final_raw))):
            return False
        message_id, created_ts, prior_text, prior_ids = self._last_segment_delivery
        if len(prior_ids) == 1 and self._display_payload(prior_text) == self._display_payload(final_raw):
            self._accumulated = self._stream_ledger = ""
            self._mark_final_delivered(record=final_raw)
            return True
        # The final may be transformed or augmented. Reopen its own message so the
        # normal edit/fallback path replaces it; retire old split heads only after success.
        self._message_id, self._message_created_ts = message_id, created_ts
        self._last_sent_text = prior_text
        self._already_sent = True
        self._segment_preview_message_ids = {message_id}
        # Every replacement path, including fresh-final, owns only this segment.
        self._preview_message_ids = set(prior_ids)
        self._superseded_reply_ids = prior_ids - {message_id}
        self._delivered_segment_texts.pop()
        self._last_segment_delivery = None
        self._accumulated = self._stream_ledger = final_raw
        return True

    def _adopt_final_text(self, final_raw: str) -> None:
        """Adopt the authoritative final (see finish()) as the finalize content — only if this
        consumer streamed something (a no-stream turn keeps the gateway's final-send
        ownership).  Split delivery: wholesale adoption would repeat sealed heads, refusing
        makes the gateway resend the ENTIRE body — so append only the suffix when the final
        strictly prefix-extends the ledger."""
        if self._ceiling_adopt_final(final_raw) or not (self._accumulated or self._message_id or self._last_sent_text):
            return
        if self._adopt_recovered_reply(final_raw):
            return
        if not self._turn_split_delivery:
            final_payload = self._clean_for_display(final_raw)
            if final_payload and final_payload != self._clean_for_display(self._accumulated):
                self._accumulated = self._stream_ledger = self._extend_shown_text(final_raw)
            elif final_payload and self._grow_only:
                self._native_final = final_raw
            return
        ledger = self._stream_ledger
        owned = self._uncertain_prefix_owned()
        attempted = self._attempted_source(ledger) if owned else ledger
        shown = self._clean_for_display(attempted) if owned else ""
        if shown.strip() and not self._clean_for_display(final_raw).strip().startswith(shown.strip()):
            # An unacknowledged sealed head may show text this final rewrote: edits end, and the
            # fallback final makes the one labelled correction (see _continuation_text).
            self._accumulated = self._stream_ledger = final_raw
            self._message_id = self._message_id or "__no_edit__"
            self._enter_fallback_mode(shown)
            return
        if attempted != ledger and final_raw.startswith(attempted):
            # Only text never sent differs: the active tail takes the final's version of it.
            unseen = len(ledger) - len(attempted)
            self._accumulated = self._accumulated[:-unseen] + final_raw[len(attempted):]
            self._stream_ledger = final_raw
            return
        if ledger and final_raw.startswith(ledger) and len(final_raw) > len(ledger):
            self._accumulated += final_raw[len(ledger):]
            self._stream_ledger = final_raw

    def _attempted_source(self, ledger: str) -> str:
        """The ledger prefix whose sends were attempted: sealed heads plus the active message's shown
        text. Deltas after the last frame never left; when that cannot be mapped, the whole ledger."""
        if (self._attempted_ledger is not None and ledger.startswith(self._attempted_ledger)
                and not self._fallback_preserve_partial_messages):
            # A newer partial-delivery receipt owns its own prefix instead of this earlier frame.
            return self._attempted_ledger
        shown = self._fallback_prefix or self._visible_prefix()
        if not ledger.endswith(self._accumulated) or not self._accumulated.startswith(shown):
            return ledger
        return ledger[:len(ledger) - len(self._accumulated) + len(shown)]

    async def _eager_reopen_seed(self) -> None:
        """Eager re-seed after a clarify answer (gate re-checked: state may have advanced).
        Trade-off: WeCom's ~6-minute stream limit (errcode 846608, from the FIRST frame)
        now starts at the reply instant; on expiry we degrade to send()."""
        if not self._reopen_seed_pending():
            return
        if await self._try_seed_frame("Eager reopen seed raised, disabling native: %s"):
            self._native_stream_opened = True
            self._native_last_pushed_len = 0
            self._awaiting_reopen_after_boundary = False
            self._reopen_seeded_eagerly = True
            logger.info("[latency] Eager re-seed after clarify answer "
                        "(typing bubble reopened immediately, turn=%s)", self._turn_id)
        else:
            # Degrade to a single buffered send(), like the approval path.
            self._degrade_native_to_buffered_send()

    def _should_edit(self, tick: _Tick) -> bool:
        """Decide whether this tick flushes an edit/frame."""
        if not tick.is_interim:
            return True
        if self.cfg.buffer_only:
            return False
        if self._use_native_streaming:
            # No platform edit-rate limit: push every delta immediately.
            should_edit = bool(self._accumulated) or self._tool_progress_active
        elif self._use_draft_streaming:
            should_edit = self._should_push_draft()
        else:
            elapsed = time.monotonic() - self._last_edit_time
            # buffer_threshold is a codepoint debounce heuristic, not a
            # platform-limit check (_len_fn is for overflow).  It must not
            # override an active flood backoff: while a refusal is being
            # waited out, only the (server-requested) interval may fire an edit.
            should_edit = bool((elapsed >= self._current_edit_interval and self._accumulated)
                               or (len(self._accumulated) >= self.cfg.buffer_threshold
                                   and not self._flood_strikes))
        # Defer mid-stream edits while the buffer could still resolve to a silence
        # marker ("NO"→"NO_REPLY"), or a reply's last line could still become a trailing one
        # ("answer\n\nNO"); got_done always resolves the buffer.
        # Likewise defer while a MEDIA:/[[…]] directive is still being typed: the cleaner
        # only strips complete deliverable tags, so a half-streamed one would be shown, and
        # a media-only reply cleans to "" at finish, which never edits the bubble away.
        cleaned = self._display_text(self._accumulated)
        # The frame is the settled prefix: it can end inside a directive the buffer has completed.
        settled = self._redact_settled_text(done=False)
        frame = self._display_text(self._accumulated[:settled])
        return (should_edit and not _is_partial_silence_marker(cleaned)
                # Raw buffer: the cleaner already drops a COMPLETE trailing marker, but an interim
                # frame carries the cursor after it, which hides the marker from the cleaner.
                and not _ends_with_partial_silence_marker(self._accumulated)
                and not has_pending_media_directive(cleaned) and not has_pending_media_directive(frame))

    def _first_send_chunks(self, head: str) -> tuple[list[str], list[int]]:
        """Rendered chunks and, for suffix-only recovery, the source end of each sealed head."""
        mapped = self._suffix_only_recovery()
        if self._len_fn(head) <= self._safe_limit:
            # Only the held tail overflows; seal the settled text whole.
            return [head, ""], [len(head)] if mapped else []
        if mapped:
            ends: list[int] = []
            chunks = self.adapter.truncate_message(head, self._safe_limit, len_fn=self._len_fn, source_ends=ends)
            # The splitter can consume a trailing whitespace-only remainder with the head.
            return (chunks, ends[:-1]) if len(chunks) > 1 else ([*chunks, ""], ends)
        chunks = self._truncate_for_stream(head, self._safe_limit, self._len_fn)
        if len(chunks) <= 1:
            chunks = self._split_text_chunks(head, self._safe_limit, self._len_fn)
        return chunks, []

    async def _split_first_send(self, tick: _Tick) -> bool:
        """No message to edit yet and the buffer overflows: seal only the head chunks; the
        tail stays in _accumulated as the active preview later deltas edit in place.
        True when the turn finished here (the run loop returns)."""
        if (handed_off := await self._ceiling_split_first_send(tick)) is not None:
            return handed_off
        settled = self._redact_settled_text(done=self._tick_ends_text(tick))
        # Only settled text is split: the held tail rides on as the live preview, so no head is
        # sealed with a key (or a label whose value is still arriving) cut in two (#56039).
        head, held = self._accumulated[:settled], self._accumulated[settled:]
        if not head.strip():
            return False  # nothing settled yet: wait for the held text to complete
        chunks, sealed_ends = self._first_send_chunks(head)
        reply_to = self._initial_reply_to_id
        heads_delivered = len(chunks) > 1
        suffix_only = self._suffix_only_recovery()
        for index, chunk in enumerate(chunks[:-1]):
            if index and self._turn_reset():
                return False  # /stop or /new landed during the previous head's send: run() exits
            new_id = await self._send_new_chunk(chunk, reply_to, final=tick.got_done, first=index == 0)
            if new_id == "__partial__":
                # The first head landed in part: edits are over, got_done sends only the unseen tail.
                if tick.got_done:
                    await self._send_fallback_final(self._accumulated)
                return tick.got_done
            if new_id is None or new_id == reply_to:
                if suffix_only and not index and tick.got_done and not self._uncertain_prefix_owned():
                    # Nothing landed. Leave the whole send to the gateway, not both owners.
                    return True
                if index and suffix_only:
                    # Confirmed heads need the same protection from replay as unacknowledged heads.
                    # Keep their source prefix and send only the missing continuation.
                    self._message_id = self._message_id or "__no_edit__"
                    self._fallback_preserve_partial_messages = True
                    self._enter_fallback_mode(self._clean_for_display(head[:sealed_ends[index - 1]]))
                    if tick.got_done:
                        await self._send_fallback_final(self._accumulated)
                    return tick.got_done
                heads_delivered = False  # keep the full text intact for the gateway fallback
                break
            if new_id == "__no_edit__" and sealed_ends:
                start = sealed_ends[index - 1] if index else 0
                source = head[start:sealed_ends[index]]
                # Use the same attachment cleanup as the post, retaining the splitter's exact separator.
                cleaned = self._clean_for_display(source).rstrip() + source[len(source.rstrip()):]
                self._remember_split_post(cleaned, self._last_sent_text, index, len(chunks))
            elif sealed_ends:
                self._uncertain_gaps.add(len(self._uncertain_parts))
            reply_to = None if new_id == "__no_edit__" else new_id

        if heads_delivered:
            self._keep_split_tail(head, held, chunks, sealed_ends)
            # Flag BEFORE the tail send: fresh-final replaces every tracked preview
            # with one message, which is only valid while the active message holds
            # the whole answer — deleting sealed heads drops delivered text.
            self._turn_split_delivery = True
        # Heads are sealed (or a later head failed): never edit a sealed message with
        # the unsplit payload — the tail is sent fresh, or the fallback path retries.
        self._message_id = None
        self._message_created_ts = None
        self._last_sent_text = ""
        self._last_edit_time = time.monotonic()
        if len(chunks) > 1 and self._turn_reset():
            return False  # a head was sent: run() abandons the dead turn instead of the tail
        if tick.got_done:
            await self._finish_first_split(heads_delivered, suffix_only)
            return True
        if tick.got_segment_break:
            self._fallback_final_send = False
            self._fallback_prefix = ""
        return False

    async def _finish_first_split(self, heads_delivered: bool, suffix_only: bool) -> None:
        """Settle a done-tick tail without handing a sealed head back to the gateway."""
        tail_delivered = (not self._accumulated
                          or await self._send_or_edit(self._accumulated, finalize=True))
        if not tail_delivered and self._fallback_final_send:
            await self._send_fallback_final(self._accumulated)  # only the tail's start landed
            return
        if heads_delivered and not tail_delivered and suffix_only and not self._uncertain_prefix_owned():
            # A definite rejection belongs to the ordinary final lane. Don't also send it here.
            if not getattr(self, "_rejected_final_tail", None):
                await self._send_fallback_final(self._accumulated)
            return
        if heads_delivered and not tail_delivered and self._uncertain_prefix_owned():
            # A gateway full send would replay the unconfirmed head: the turn stays settled,
            # uncertain (the delivery ledger owns any marked redelivery), as in _send_fallback_final.
            self._delivery_uncertain = tail_delivered = True
        # ``_already_sent`` may be True from prior state — only heads + tail count.
        self._final_response_sent = heads_delivered and tail_delivered
        if self._final_response_sent:
            self._turn_split_delivery = True
            self._mark_final_delivered(record=self._accumulated)

    def _keep_split_tail(self, head: str, held: str, chunks: list[str], sealed_ends: list[int]) -> None:
        # Only the last chunk remains editable. Strip its generated position marker.
        self._accumulated = chunks[-1].removesuffix(f" ({len(chunks)}/{len(chunks)})") + held
        if sealed_ends:
            # Include every attempted head, even if a later tail is rejected.
            offset = len(self._stream_ledger) - len(held) - len(head)
            self._attempted_ledger = self._stream_ledger[:offset + sealed_ends[-1]]

    def _tick_ends_text(self, tick: _Tick) -> bool:
        """No more text joins this message: the turn or segment ends, or commentary resets it."""
        return (tick.got_done or tick.got_segment_break
                or (tick.commentary_text is not None and not self._cumulative_transport()))

    def _redact_settled_text(self, *, done: bool) -> int:
        """Redact _accumulated up to its settled boundary, in place; returns where that ends.

        Every mid-stream egress (frames, sealed heads, split points) stops there: past it the
        text may still be or complete a secret, which a pattern cannot see yet (#56039)."""
        if not done and self._accumulated == self._settled_for:
            return len(self._redacted_prefix)  # several checks per tick, one scan
        self._accumulated, settled = redact_settled(self._accumulated, self._redacted_prefix, done=done)
        self._redacted_prefix = self._accumulated[:settled]
        self._settled_for = "" if done else self._accumulated
        return settled

    def _overflows(self) -> bool:
        return self._len_fn(self._accumulated) > self._safe_limit

    def _first_send_overflows(self) -> bool:
        return self._message_id is None and self._overflows()

    async def _seal_overflow_heads(self, *, final: bool = False, done: bool = False) -> bool:
        """Existing message overflowing: seal it with the head, start a new message for the rest.
        True when a head was sent; stops once /stop or /new invalidated the turn mid-seal.
        ``done``: no more text joins this message (``final`` implies it)."""
        if final and self._ceiling_final_cut():
            return False  # the final edit would pass the reply's message cap: it goes out as a file
        sent = False
        while self._overflows() and self._message_id is not None and self._edit_supported:
            if sent and self._turn_reset():
                break
            settled = self._redact_settled_text(done=done or final)
            cp_budget = _custom_unit_to_cp(self._accumulated, self._safe_limit, self._len_fn)
            split_at = self._accumulated.rfind("\n", 0, cp_budget)
            if split_at < cp_budget // 2:
                split_at = cp_budget
            split_at = min(split_at, settled)  # never seal text that is not settled yet
            if not self._accumulated[:split_at].strip():
                break
            if self._ceiling_seal_cut(split_at, final=final):
                break  # past the reply's message cap: it goes out as a file once complete
            chunk = self._accumulated[:split_at]
            # finalize=True: the sealed chunk is never edited again, so it needs its
            # rich-text pass now.  is_turn_final=False: a split head is not the
            # answer, so fresh-final must not mark the turn delivered on it.
            ok = await self._send_or_edit(chunk, finalize=True, is_turn_final=False)
            sent = True
            if self._fallback_final_send or not ok:
                break  # keep the full text intact for the fallback final send
            self._attempted_ledger = self._stream_ledger[:len(self._stream_ledger) - len(self._accumulated[split_at:])]
            self._uncertain_gaps.add(len(self._uncertain_parts))
            tail = self._accumulated[split_at:]
            # The edit closed a display-only fence. Carry its exact opener to the next post.
            opener = fence_opener_after(chunk) if self._suffix_only_recovery() else None
            self._accumulated = (f"{opener}\n" + tail.removeprefix("\n") if opener else tail.lstrip("\n"))
            self._message_id = None
            self._last_sent_text = ""
            self._turn_split_delivery = True
        return sent

    async def _push_update(self, tick: _Tick) -> None:
        """Send/edit this tick's visible text (cursor-suffixed unless finalizing).  Mid-segment
        frames carry only the settled, redacted text (see _redact_settled_text)."""
        settled = self._redact_settled_text(done=self._tick_ends_text(tick))  # rewrites _accumulated
        display_text = self._accumulated[:settled]
        if tick.is_interim:
            if self._use_native_streaming:
                display_text = self._compose_frame_content(display_text)
                if display_text and self.cfg.cursor:
                    display_text += self.cfg.cursor
            else:
                display_text += self.cfg.cursor

        # A got_done FRESH send via the draft transport already carries finalize=True,
        # unlike an EDIT, which REQUIRES_EDIT_FINALIZE adapters still need a pass for.
        tick.draft_final_fresh_send = (tick.got_done and self._use_draft_streaming
                                       and self._message_id is None)
        # Segment break finalizes so platforms needing explicit closure (e.g. AI
        # Cards) don't leave the segment stuck loading; it closes a preamble, not the
        # answer.
        previous_text = self._last_sent_text
        tick.update_visible = await self._send_or_edit(
            display_text, finalize=tick.got_done or tick.got_segment_break,
            is_turn_final=tick.got_done, redacted=True)
        if tick.update_visible and self._last_sent_text != previous_text:
            # Only the held suffix is unsent. Counting backwards from the raw ledger keeps the
            # boundary exact even when splitting has added fence openers/closers to the live tail.
            self._attempted_ledger = self._stream_ledger[:len(self._stream_ledger) - len(self._accumulated[settled:])]
        self._last_edit_time = time.monotonic()
        # Lines stay in _tool_progress_lines for the next compose.
        self._tool_progress_active = False

    async def _finalize_turn(self, tick: _Tick) -> None:
        """got_done: final edit without cursor, or one continuation send if edits failed."""
        if await self._ceiling_finish(tick):
            return
        if self._accumulated or self._message_id is not None or self._already_sent:
            await self._notify_before_finalize()
        if self._reopen_seed_pending() and not self._accumulated:
            # Lazy reopen, no post-prompt content: nothing is open on screen, so
            # don't re-seed just to emit a lone "✅".
            logger.debug("Clarify reopen boundary with no post-prompt content "
                         "— skipping lone-placeholder finalize (turn=%s)", self._turn_id)
        elif (self._reopen_seeded_eagerly and self._native_stream_opened
              and not self._accumulated and not tick.update_visible):
            # Eager seed, no content: the typing bubble IS on screen and would hang
            # forever — close it with an empty finalize.  Delivery flags untouched.
            await self._close_empty_native_bubble("Eager-seed empty finalize failed: %s")
            logger.debug("Eager reopen seed but no post-answer content — "
                         "closed empty typing bubble (turn=%s)", self._turn_id)
        elif self._use_native_streaming:
            # Native streams MUST close with finish=true even when empty (tool-only
            # turns) — placeholder if needed.
            if not tick.update_visible and not self._accumulated and self._native_prefix_stable():
                # Nothing was shown: no "✅" bubble next to the answer the gateway sends itself.
                await self._close_empty_native_bubble("Empty finalize failed: %s")
            elif not tick.update_visible:
                await self._finalize_edit(self._accumulated or "✅", record=False)
            else:
                self._mark_final_delivered()
        elif self._accumulated:
            await self._finalize_edit_path(tick)
            if self._turn_split_delivery and self._uncertain_prefix_owned() and not self._final_content_delivered:
                # A tail rejected again at finish must not trigger replay of a lost-ack interim head.
                self._delivery_uncertain = True
                self._mark_final_delivered(record=self._accumulated)
        if self._final_content_delivered and self._superseded_reply_ids:
            await self._delete_previews(self._superseded_reply_ids, skip=self._message_id,
                                        label="Recovered reply")
            self._superseded_reply_ids.clear()

    async def _finalize_edit_path(self, tick: _Tick) -> None:
        """Edit-transport finalize (the non-native got_done branches, in priority order)."""
        if self._fallback_final_send:
            await self._send_fallback_final(self._accumulated)
        elif self._final_response_sent:
            # Fresh-final already delivered; a second finalize would duplicate.
            self._mark_final_delivered(record=self._accumulated)
        elif tick.update_visible and (not self._adapter_requires_finalize
                                      or self._last_edit_overflowed or tick.draft_final_fresh_send):
            # The update already delivered the final.  A second finalize would re-edit
            # it (Telegram: editMessageText after sendRichMessage falls back to the
            # legacy formatter) or overflow-split again, duplicating chunks.
            self._mark_skip_redundant_finalize()
        elif self._message_id:
            # No visible update this tick, or the adapter needs explicit finalize=True.
            # The edit may exhaust flood strikes → fallback mode: send the unsent tail.
            if not await self._finalize_edit(self._accumulated) and self._fallback_final_send:
                await self._send_fallback_final(self._accumulated)
        elif not self._already_sent:
            # Retry after the finalize tick failed.  finalize=True keeps stream-is-the-
            # message adapters out of the draft-frame branch, whose dedupe against the
            # last UNSEALED frame would report success with no transport call.
            if not await self._finalize_edit(self._accumulated) and self._fallback_final_send:
                await self._send_fallback_final(self._accumulated)

    async def _finalize_edit(self, text: str, *, record: bool = True) -> bool:
        """finalize=True send_or_edit; on success mark the turn delivered (+ record payload)."""
        self._final_response_sent = await self._send_or_edit(text, finalize=True)
        if self._final_response_sent:
            self._mark_final_delivered(record=text if record else None)
        return self._final_response_sent

    def _cumulative_transport(self) -> bool:
        """Stream-is-the-message drafts and WeCom native: one append-only stream per turn."""
        stream_draft = self._stream_is_message() and self._use_draft_streaming
        return stream_draft or self._use_native_streaming

    async def _deliver_commentary(self, commentary_text: str) -> None:
        """Post commentary as its own message.  Cumulative transports keep the stream going —
        resetting _accumulated would break the append-only invariant / lose text."""
        cumulative = self._cumulative_transport()
        if not cumulative:
            await self._ceiling_segment_end()  # a reply being handed off as a file is complete here
            self._reset_segment_state()
        await self._send_commentary(commentary_text)
        self._last_edit_time = time.monotonic()
        if not cumulative:
            self._reset_segment_state()

    async def _end_segment(self, tick: _Tick) -> None:
        """Tool boundary: edit-based transports reset so the next chunk is a fresh message.
        Cumulative transports must NOT reset — clearing _accumulated makes the next frame a
        non-prefix snapshot and the connector re-appends the whole answer.  preserve_no_edit:
        "__no_edit__" (platform never returned a real id — Signal, github_comment webhook)
        must keep its sentinel or every tool boundary posts a new message; the
        continuation goes out once via _send_fallback_final."""
        if self._cumulative_transport():
            if self._accumulated[self._native_segments[-1]:].strip():
                self._native_segments.append(len(self._accumulated))
            return
        await self._ceiling_segment_end(tick)
        # If the segment-break edit or send didn't land (flood control / fallback mode, or a
        # failed first send of a split tail with no message id yet), _accumulated holds unseen
        # pre-boundary text — flush it before the reset clears it.
        if (self._accumulated and not tick.update_visible
                and self._message_id != "__no_edit__"):
            await self._flush_segment_tail_on_edit_failure()
        self._reset_segment_state(preserve_no_edit=True)

    async def _on_cancelled(self) -> None:
        """Best-effort final edit on task cancel: finalize=True so REQUIRES_EDIT_FINALIZE
        platforms apply formatting; is_turn_final=False because this handler owns the flags.
        Only a successful edit confirms delivery — a partial send may be just "Let me
        search…", not the answer."""
        if await self._ceiling_cancelled():
            return
        best_effort_ok = False
        if self._accumulated and self._message_id:
            with contextlib.suppress(Exception):
                best_effort_ok = bool(await self._send_or_edit(
                    self._accumulated, finalize=True, is_turn_final=False))
        elif self._message_id is None:
            # Draft path keeps _message_id=None; seal in place (else the stream stays
            # visibly live and the adapter keeps armed interception state).
            await self._abandon_native_stream()
        if best_effort_ok and not self._final_response_sent:
            self._mark_final_delivered(record=self._accumulated)

    def _wake_flush_waiters(self) -> None:
        """Wake still-queued _FLUSH waiters so a consumer dying mid-flush
        doesn't stall flush_pending_sync() for its full timeout."""
        with contextlib.suppress(Exception):
            while True:
                item = self._queue.get_nowait()
                if isinstance(item, tuple) and len(item) == 2 and item[0] is _FLUSH:
                    self._signal_flush(item[1])

    @staticmethod
    # Strip MEDIA:<path> tags before display. Uses the shared anchored MEDIA_TAG_CLEANUP_RE from
    # gateway/platforms/base.py — only tags whose path ends in a deliverable extension are removed, so an
    # unknown-extension path stays visible instead of being silently dropped (issue #34517). Streaming and
    # non-streaming paths share the same regex, so a tag is treated identically whichever path delivered the
    # text.
    def _clean_for_display(text: str, in_place: bool = False) -> str:
        """Hide MEDIA:<path> / [[audio_as_voice]] directives and markdown/HTML image tags; both are
        delivered post-stream as native attachments.

        Image tags are the ones the non-streaming path's ``extract_images`` split attaches: once a
        tag becomes an attachment it must not also render as text — on Discord ``![alt](url)``
        shows as ``!alt`` plus an unfurl (#141806). The tag is removed without trimming the text
        around it, so interim frames stay prefix-stable. A silence marker closing the reply on its own
        line is dropped (``strip_trailing_silence_marker``); a bare marker is left for the silence check.

        Every consumer egress (preview, edit, sealed head, native/draft frame, fallback send) passes
        through here, so this is where streamed text gets the same forced secret redaction the
        non-streamed final send applies in ``_sanitize_gateway_final_response`` (#56039).
        """
        return redact_to_fixpoint(GatewayStreamConsumer._display_text(text, in_place))

    @staticmethod
    def _display_text(text: str, in_place: bool = False) -> str:
        """``_clean_for_display`` without the redaction: for per-tick checks and for frames
        already redacted incrementally (``_redact_settled_text``). ``in_place``: for a prefix-stable bubble."""
        strip_media = strip_media_in_place if in_place else _BasePlatformAdapter.strip_media_directives_for_display
        return _strip_trailing_silence_marker(strip_image_tags_for_display(strip_media(text)))
