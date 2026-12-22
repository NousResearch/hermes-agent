"""Streaming / interim-message delivery for ``AIAgent``.

Single-writer stream ownership, delta/reasoning hook fan-out, and interim assistant text dedup.
Extracted from ``run_agent.py``; every method resolves through ``AIAgent``'s MRO unchanged.
"""
import contextlib
import logging
import re
import threading
from typing import Any, Dict, List

from agent.memory_context import StreamingContextScrubber, fence_recalled_context
from agent.think_scrubber import StreamingThinkScrubber
from session_rules.turns import (
    _HANDOFF_MARKER_PREFIX, _MERGED_PRIOR_CONTEXT_HEADER, flatten_message_text, sanitize_context,
)
from agent.history_commentary import COMMENTARY_WITHHELD, commentary_items, visible_commentary
from agent.stream_diag import note_first_output
from agent.stream_single_writer import REFUSED_WRITER_TOKEN

# Model-only compaction frames a reply must never open with: the handoff and the merged carrier's header.
ECHOED_FRAMES = (_HANDOFF_MARKER_PREFIX, _MERGED_PRIOR_CONTEXT_HEADER)

# Same logger name as the origin module so log records / caplog filters are unchanged.
logger = logging.getLogger("run_agent")


def withhold_held_row(agent: Any, assistant_msg: dict[str, Any]) -> dict[str, Any]:
    """Type a held turn's model row ``display_kind="hidden"`` when it has visible text; returns it.

    Every row ``_build_assistant_message`` makes passes here before its first flush, so commentary,
    continuation fragments, codex incomplete partials and an answer a stop gate sent back never reach
    a history load; ``finish_text_response`` publishes the one row the user gets
    (``publish_held_final_row``). The key never reaches the wire: the model's context and its cached
    prefix are unchanged.

    The test is on the stored text before the memory-context fence: the fence decides what interim
    delivery shows, and a row whose commentary fences to nothing can still hold a partial answer."""
    metadata = assistant_msg.get('display_metadata') or {}
    silence_owned = assistant_msg.get('display_kind') == 'hidden' and metadata.get('pending_silence_turn')
    if (getattr(agent, "_hold_stream", False) is not True
            or assistant_msg.get("display_kind") and not silence_owned):
        return assistant_msg
    texts = [*_codex_commentary_texts(agent, assistant_msg), flatten_message_text(assistant_msg.get("content"))]
    if any(agent._strip_think_blocks(text).strip() for text in texts):
        assistant_msg["display_kind"] = "hidden"
        if silence_owned:
            # The security hold supersedes the presentation hold, never vice versa.
            metadata.pop('pending_silence_turn', None)
            metadata.pop('silence_admission_id', None)
    return assistant_msg


def publish_held_final_row(agent: Any, final_msg: dict[str, Any], final_response: Any, joined: bool) -> None:
    """The held turn's final row shows what the user got: visible again, without the Codex
    commentary the transform never saw, and carrying the whole stitched reply when
    length-continuation fragments (hidden above) were joined into it."""
    if getattr(agent, "_hold_stream", False) is not True:
        return
    if final_msg.get("display_kind") == "hidden":
        del final_msg["display_kind"]
    if commentary_items(final_msg):  # Codex commentary rides the row's items, for replay only
        final_msg["display_metadata"] = {**(final_msg.get("display_metadata") or {}), COMMENTARY_WITHHELD: True}
    if joined and final_msg.get("content") and final_msg["content"] != final_response:
        final_msg.setdefault("api_content", final_msg["content"])  # the model keeps the piece it wrote
        final_msg["content"] = final_response


class HandoffStreamHold:
    """Hold a response's visible text while it may be a compaction frame the model echoed: the
    handoff (#132934) or the merged carrier's prior-context header (#131104).

    Text is held only while the response so far is a prefix of one of those frames or opens with it;
    anything else passes straight through. The held text waits for the completed reply's
    classification (``release`` delivers it, ``reset`` drops it). One hold per model response."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._held = ""
        self._passing = False

    def feed(self, text: str) -> str:
        if self._passing:
            return text
        self._held += text
        head = self._held.lstrip()
        if not head or any(frame.startswith(head) or head.startswith(frame) for frame in ECHOED_FRAMES):
            return ""
        return self.release()

    def release(self) -> str:
        """The held text; everything after it in this response passes through."""
        held, self._held, self._passing = self._held, "", True
        return held


def _handoff_hold(agent: Any) -> HandoffStreamHold | None:
    """The agent's hold, made on first use (per-response state like the stream scrubbers)."""
    hold = getattr(agent, "_stream_handoff_hold", None)
    if hold is None:
        hold = agent._stream_handoff_hold = HandoffStreamHold()
    return hold if isinstance(hold, HandoffStreamHold) else None


def _feed_handoff_hold(agent: Any, text: str, hold: Any = False) -> str:
    hold = _handoff_hold(agent) if hold is False else hold
    return hold.feed(text) if hold is not None and text else text


# Per-attempt transformation state: each writer claim owns fresh objects of these, published to the agent
# (turn-start reset, request flush and final settle on the turn thread) and pinned on the claimer's TLS.
_STREAM_TRANSFORMS = (("_stream_think_scrubber", StreamingThinkScrubber),
                      ("_stream_context_scrubber", StreamingContextScrubber), ("_stream_handoff_hold", HandoffStreamHold))
_UNSET_TOKEN: Any = object()


def _fresh_stream_transforms(agent: Any) -> tuple:
    _handoff_hold(agent)  # created on first use, as before
    return tuple(kind() if isinstance(getattr(agent, name, None), kind) else getattr(agent, name, None)
                 for name, kind in _STREAM_TRANSFORMS)


def _stream_transforms(agent: Any) -> tuple:
    """(think, context, hold) this thread transforms with: its own claim's, else the agent's current ones."""
    owned = getattr(getattr(agent, "_stream_writer_tls", None), "transforms", None)
    think, ctx, hold = owned if owned is not None else (
        getattr(agent, "_stream_think_scrubber", None), getattr(agent, "_stream_context_scrubber", None),
        _handoff_hold(agent))
    return think, ctx, hold if isinstance(hold, HandoffStreamHold) else None


def settle_handoff_hold(agent: Any, *, deliver: bool) -> None:
    """Deliver (a real reply) or drop (an echoed handoff) the text the hold kept back."""
    pinned = agent._pinned_writer_token()
    entry_gen = getattr(agent, "_stream_writer_token", 0)
    agent._ensure_stream_writer_state()
    with agent._stream_writer_lock:
        if agent._writer_token_superseded(pinned, entry_gen=entry_gen):
            return
        hold = _handoff_hold(agent)
        text = hold.release() if hold is not None else ""
    if not (deliver and text) or agent._writer_token_superseded(pinned, entry_gen=entry_gen):
        return
    if not getattr(agent, "_streamed_assistant_text_parts", None):
        text = text.lstrip("\n")
    agent._deliver_to_stream_callbacks(text, pinned_token=pinned, entry_gen=entry_gen)
    if not agent._writer_token_superseded(pinned, entry_gen=entry_gen):
        agent._enqueue_stream_hook("on_stream_delta", delta=text, kind="text")


def _codex_commentary_texts(agent, assistant_msg: dict[str, Any]) -> list[str]:
    """Raw text of each non-empty ``phase=commentary`` item, before think stripping and fencing."""
    items = assistant_msg.get("codex_message_items") if getattr(agent, "show_commentary", True) else None
    texts: list[str] = []
    for item in items if isinstance(items, list) else ():
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        phase, content_parts = item.get("phase"), item.get("content")
        if not isinstance(phase, str) or phase.strip().lower() != "commentary" or not isinstance(content_parts, list):
            continue
        # Keep whitespace-only parts: a newline can make the next tag a block.
        text = "".join(
            part["text"] for part in content_parts
            if isinstance(part, dict) and part.get("type") == "output_text"
            and isinstance(part.get("text"), str)
        ).strip()
        if text:
            texts.append(text)
    return texts


def capture_stream_hook_identity(agent: Any) -> dict[str, Any]:
    """Snapshot ``agent``'s stream-hook payload on the dispatching thread, before the request runs:
    /stop can return and the next turn begin before a worker emits. Never raises: on failure the
    request still runs but its hooks are skipped (empty identity), never stamped with a later turn."""
    try:
        return agent._stream_hook_base_payload()
    except Exception:
        logger.debug("stream hook identity capture failed; skipping this request's hooks", exc_info=True)
        return {}


@contextlib.contextmanager
def stream_hook_identity(agent: Any, identity: dict[str, Any] | None):
    """Stamp this thread's stream hooks with ``identity`` (see ``capture_stream_hook_identity``),
    restoring the enclosing scope on any exit, KeyboardInterrupt included, so no slot outlives it.
    The writer claim is restored too, identity or not: a request run inline on the turn thread must
    hand the sink back to the turn's owner, not leave its own (later superseded) claim behind."""
    ensure = getattr(agent, "_ensure_stream_writer_state", None)
    if callable(ensure):
        ensure()
    tls = getattr(agent, "_stream_writer_tls", None)
    if not isinstance(tls, threading.local):
        yield
        return
    slots = ("token", "transforms", "hook_identity")
    prior = {k: v for k, v in vars(tls).items() if k in slots}
    if isinstance(identity, dict):
        tls.hook_identity = identity
    try:
        yield
    finally:
        for key in slots:
            if key in prior:
                setattr(tls, key, prior[key])
            else:
                vars(tls).pop(key, None)


class StreamDeliveryMixin:
    """Stream ownership, delta/reasoning hook fan-out and interim-text dedup (see module docstring)."""

    @staticmethod
    def _call_quietly(cb, *args) -> bool:
        """Call ``cb(*args)`` if set, swallowing errors; True when it ran without raising."""
        if cb is None:
            return False
        try:
            cb(*args)
            return True
        except Exception:
            return False

    def _deliver_to_stream_callbacks(
        self, text: str, *, pinned_token: Any = _UNSET_TOKEN, entry_gen: int | None = None,
        primary_only: bool = False, on_delivered: Any = None,
    ) -> bool:
        """Send ``text`` to the display + TTS delta callbacks; True if at least one accepted it.
        Nothing leaves while a ``hold_stream`` plugin holds this turn's reply (``_hold_stream``)."""
        if getattr(self, "_hold_stream", False) or getattr(self, "_hold_silence_reply", False) is True:
            return False
        pinned = self._pinned_writer_token() if pinned_token is _UNSET_TOKEN else pinned_token
        gen = getattr(self, "_stream_writer_token", 0) if entry_gen is None else entry_gen
        # Snapshot the sinks BEFORE validating the writer: a new turn retires earlier writers before it
        # rebinds ``_stream_callback``, so a stale worker either sees itself superseded or holds its own
        # turn's sink, never the next turn's. No lock: a callback already running cannot be recalled.
        callbacks = (
            (getattr(self, "stream_delta_callback", None),)
            if primary_only
            else (getattr(self, "stream_delta_callback", None), getattr(self, "_stream_callback", None))
        )
        delivered = False
        for cb in callbacks:
            if self._writer_token_superseded(pinned, entry_gen=gen):
                self._note_dropped_stream_writer("_deliver_to_stream_callbacks")
                return delivered
            if self._call_quietly(cb, text):
                if not delivered:
                    delivered = True
                    # Publish attempt-local receipt FIRST (before _record_streamed_assistant_text),
                    # so an interrupt owner returning before worker teardown already observes
                    # accepted output even if the worker pauses before shared recording.
                    if on_delivered is not None:
                        on_delivered(text)
                    self._record_streamed_assistant_text(text, pinned_token=pinned, entry_gen=gen)
        return delivered

    def _enqueue_stream_hook(self, event: str, *, label: str | None = None, **fields: Any) -> None:
        """Best-effort plugin stream hook enqueue; never raises into the stream path."""
        try:
            from agent.plugin_stream_hooks import enqueue_plugin_stream_hook

            # A request bound its identity at dispatch: a late worker never borrows the next turn's.
            bound = getattr(getattr(self, "_stream_writer_tls", None), "hook_identity", None)
            if bound == {}:
                return  # dispatch could not capture a trustworthy identity
            enqueue_plugin_stream_hook(event, **(bound or self._stream_hook_base_payload()), **fields)
        except Exception:
            logger.debug("%s plugin hook enqueue failed", label or event, exc_info=True)

    def _reset_stream_delivery_tracking(
        self, *, discard_pending: bool = False, pinned_token: Any = _UNSET_TOKEN,
    ) -> None:
        """Reset tracking for text delivered during the current model response.

        Flushes the think scrubber's benign tail first, routed through the context scrubber (a span
        straddling the boundary must still be caught), then the context scrubber's own tail.
        When ``discard_pending=True`` (failed-attempt retry), buffered partial tags are dropped
        without emitting them to display callbacks.
        """
        pinned = self._pinned_writer_token() if pinned_token is _UNSET_TOKEN else pinned_token
        entry_gen = getattr(self, "_stream_writer_token", 0)
        if self._writer_token_superseded(pinned, entry_gen=entry_gen):  # a superseded attempt owns nothing shared: reset nothing
            self._note_dropped_stream_writer("_reset_stream_delivery_tracking")
            return
        think_scrubber, ctx_scrubber, hold = _stream_transforms(self)
        self._ensure_stream_writer_state()
        with self._stream_writer_lock:
            if self._writer_token_superseded(pinned, entry_gen=entry_gen):
                self._note_dropped_stream_writer("_reset_stream_delivery_tracking")
                return
            # Inline <think> text is forwarded to the reasoning pane only while no native reasoning delta
            # arrived for this model response (#89647).
            self._native_reasoning_streamed = False
            # Next stream re-reads plugins.stream_reasoning_deltas (config edits land per request).
            self._stream_reasoning_hooks_enabled = None
            suppress_secondary = (
                getattr(self, "_suppress_secondary_on_flush_token", None)
                == getattr(self, "_stream_writer_token", 0)
            )
            self._suppress_secondary_on_flush_token = None

        def deliver(tail: str) -> None:
            # Recorded only once shown (as ``_fire_stream_delta``): a held tail must not become an
            # interrupted turn's untransformed partial final. A still-held handoff head keeps its tail.
            tail = _feed_handoff_hold(self, tail, hold)
            if tail and not self._writer_token_superseded(pinned, entry_gen=entry_gen):
                self._deliver_to_stream_callbacks(
                    tail, pinned_token=pinned, entry_gen=entry_gen, primary_only=suppress_secondary,
                )

        # Flush any benign partial-tag tail held by the think scrubber first (#17924): an innocent '<' at
        # the end of the stream that turned out not to be a tag prefix should reach the UI. Then flush the
        # context scrubber. Order matters — the think scrubber's output feeds into the context scrubber's
        # state.
        # Suppress reasoning/thinking blocks via the stateful scrubber (#17924). Earlier versions ran
        # _strip_think_blocks per-delta here, which destroyed downstream state machines when a tag was split
        # across deltas (e.g. MiniMax-M2.7 sends '<think>' and its content as separate deltas — regex case 2
        # erased the first delta, so the CLI/gateway state machine never saw the open tag and leaked the
        # reasoning content as regular response text).
        if discard_pending:
            if think_scrubber is not None:
                think_scrubber.reset()
            if ctx_scrubber is not None:
                ctx_scrubber.reset()
        else:
            if think_scrubber is not None:
                think_tail = think_scrubber.flush()
                deliver(ctx_scrubber.feed(think_tail) if think_tail and ctx_scrubber is not None else think_tail)
            if ctx_scrubber is not None:
                deliver(ctx_scrubber.flush())
        # A hold the finished reply never settled (a tool-call response) is dropped: its text reaches
        # the display as that response's interim message instead.
        if hold is not None:
            hold.reset()
        self._ensure_stream_writer_state()
        with self._stream_writer_lock:
            if not self._writer_token_superseded(pinned, entry_gen=entry_gen):  # superseded mid-flush: the streamed text is the newer attempt's
                self._current_streamed_assistant_text = ""

    @property
    def _current_streamed_assistant_text(self) -> str:
        """Visible assistant text streamed so far this turn. Backed by a list of pieces: ``+=`` on a string
        attribute copies the whole reply on every delta (quadratic). Hot-path emptiness checks look at
        ``_streamed_assistant_text_parts`` so they do not join per token."""
        parts = getattr(self, "_streamed_assistant_text_parts", None)
        return "".join(parts) if parts else ""

    @_current_streamed_assistant_text.setter
    def _current_streamed_assistant_text(self, value: str) -> None:
        self._streamed_assistant_text_parts = [value] if value else []

    def _record_streamed_assistant_text(
        self, text: str, *, pinned_token: Any = _UNSET_TOKEN, entry_gen: int | None = None,
    ) -> None:
        """Accumulate visible assistant text emitted through stream callbacks (superseded writers excluded)."""
        if not isinstance(text, str) or not text:
            return
        pinned = self._pinned_writer_token() if pinned_token is _UNSET_TOKEN else pinned_token
        self._ensure_stream_writer_state()
        with self._stream_writer_lock:
            if self._writer_token_superseded(pinned, entry_gen=entry_gen):
                return
            parts = getattr(self, "_streamed_assistant_text_parts", None)
            if parts is None:
                parts = self._streamed_assistant_text_parts = []
            parts.append(text)

    @staticmethod
    def _normalize_interim_visible_text(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip() if isinstance(text, str) else ""

    def _interim_visible_and_streamed(self, content: str) -> tuple[str, str]:
        """(visible content, streamed text), both think-stripped and whitespace-normalized."""
        normalize = self._normalize_interim_visible_text
        streamed = getattr(self, "_current_streamed_assistant_text", "") or ""
        return normalize(self._strip_think_blocks(content or "")), normalize(self._strip_think_blocks(streamed))

    def _interim_content_was_streamed(self, content: str) -> bool:
        # Prefix match, not equality: the final may be streamed text plus a trailing delta. The
        # reverse (streamed longer) is NOT matched — it could suppress a needed resend.
        visible, streamed = self._interim_visible_and_streamed(content)
        return bool(visible and streamed) and visible.startswith(streamed)

    def _interim_content_fully_streamed(self, content: str) -> bool:
        """Exact-match variant for the gateway interim path: a True verdict finalizes the bubble
        as-is, so a truncated prefix must fall through to a full-text resend (#88954)."""
        visible, streamed = self._interim_visible_and_streamed(content)
        return bool(visible) and visible == streamed

    def _extract_codex_interim_visible_parts(self, assistant_msg: dict[str, Any]) -> list[str]:
        """Visible Codex commentary (``phase=commentary`` items), one string per message item.

        ``phase=analysis`` stays hidden (scratchpad); with ``display.show_commentary=false``
        commentary stays on the reasoning channel.
        """
        visible = (self._visible_commentary(text) for text in _codex_commentary_texts(self, assistant_msg))
        return [text for text in visible if text]

    def _visible_commentary(self, text: str) -> str:
        """Think-stripped, redacted commentary text ("" when nothing visible remains)."""
        return visible_commentary(text, strip_thinking=self._strip_think_blocks)

    def _extract_codex_interim_visible_text(self, assistant_msg: dict[str, Any]) -> str:
        """All visible Codex commentary joined, for comparison/fallback."""
        return "\n\n".join(self._extract_codex_interim_visible_parts(assistant_msg)).strip()

    def _interim_assistant_visible_text(self, assistant_msg: dict[str, Any]) -> str:
        """Assistant text eligible for interim delivery: structured Codex commentary first — a response can
        hold commentary AND a partial final answer while tools are pending, and treating content as
        progress leaks the answer early — else top-level content (may be a parts list)."""
        if _codex_commentary_texts(self, assistant_msg):  # filtered to nothing is still commentary
            return self._extract_codex_interim_visible_text(assistant_msg)
        return fence_recalled_context(self._strip_think_blocks(flatten_message_text(assistant_msg.get("content"))).strip())

    def _interim_text_was_delivered(self, text: str) -> bool:
        normalized = self._normalize_interim_visible_text(text)
        return bool(normalized) and normalized in getattr(self, "_delivered_interim_texts", set())

    def _record_delivered_interim_text(self, text: str) -> None:
        normalized = self._normalize_interim_visible_text(text)
        if normalized:
            if not isinstance(getattr(self, "_delivered_interim_texts", None), set):
                self._delivered_interim_texts = set()
            self._delivered_interim_texts.add(normalized)

    def _deliver_interim(self, visible: str, *, already_streamed: bool, record: list[str],
                         asks_clarify: bool = False, cb: Any = None, fenced: bool = False,
                         pinned_token: Any = _UNSET_TOKEN, entry_gen: int | None = None) -> bool:
        """Hand ``visible`` to ``interim_assistant_callback`` and mark ``record`` delivered; swallows callback errors.
        Commentary is model text ``transform_llm_output`` never sees, so a held turn drops it. With interim
        messages off, prose in the same message as a ``clarify`` call still goes to
        ``clarify_context_callback``: it is what the user is asked to decide on."""
        if getattr(self, "_hold_stream", False):
            return False
        if getattr(self, "_hold_silence_reply", False) is True and not asks_clarify:
            return False
        if cb is None:
            cb = getattr(self, "interim_assistant_callback", None)
            if cb is None and asks_clarify:
                cb = getattr(self, "clarify_context_callback", None)
        if cb is None:
            return False
        pinned = (self._pinned_writer_token() if pinned_token is _UNSET_TOKEN else pinned_token) if fenced else None
        gen = (getattr(self, "_stream_writer_token", 0) if entry_gen is None else entry_gen) if fenced else None
        if fenced and self._writer_token_superseded(pinned, entry_gen=gen):
            self._note_dropped_stream_writer("_fire_streamed_codex_commentary")
            return False
        try:
            cb(visible, already_streamed=already_streamed)
            if fenced:
                self._ensure_stream_writer_state()
                with self._stream_writer_lock:
                    if self._writer_token_superseded(pinned, entry_gen=gen):
                        return True
                    for part in record:
                        self._record_delivered_interim_text(part)
            else:
                for part in record:
                    self._record_delivered_interim_text(part)
            return True
        except Exception:
            logger.debug("interim_assistant_callback error", exc_info=True)
            return False

    def _fire_streamed_codex_commentary(self, text: str) -> None:
        """Deliver a completed live Codex commentary message immediately."""
        pinned = self._pinned_writer_token()
        entry_gen = getattr(self, "_stream_writer_token", 0)
        if self._writer_token_superseded(pinned, entry_gen=entry_gen):
            self._note_dropped_stream_writer("_fire_streamed_codex_commentary")
            return
        cb = getattr(self, "interim_assistant_callback", None)
        if cb is None or not isinstance(text, str):
            return
        visible = self._visible_commentary(text)
        if not visible or visible == "(empty)" or self._interim_text_was_delivered(visible):
            return
        if self._deliver_interim(
            visible, already_streamed=False, record=[visible], cb=cb, fenced=True,
            pinned_token=pinned, entry_gen=entry_gen,
        ):
            if not self._writer_token_superseded(pinned, entry_gen=entry_gen):
                note_first_output(self, "commentary")

    def _emit_interim_assistant_message(self, assistant_msg: dict[str, Any]) -> None:
        """Surface a real mid-turn assistant commentary message to the UI layer. Does NOT set
        ``_response_was_previewed`` ("the final response was shown") — the CLI would then suppress a
        different final summary."""
        if not isinstance(assistant_msg, dict):
            return
        commentary_parts = self._extract_codex_interim_visible_parts(assistant_msg)
        # Dedup within this message and against earlier deliveries, first occurrence wins.
        pending: dict[str, str] = {}
        for part in commentary_parts:
            key = self._normalize_interim_visible_text(part)
            if key and key not in pending and not self._interim_text_was_delivered(part):
                pending[key] = part
        undelivered_parts = list(pending.values())
        asks_clarify = any(isinstance(tc, dict) and (tc.get("function") or {}).get("name") == "clarify"
                           for tc in assistant_msg.get("tool_calls") or ())
        # With interim off, the text beside a clarify call is decision context, not Codex progress.
        # Prefer the draft in content over an unrelated phase=commentary item.
        clarify_fallback = (asks_clarify and getattr(self, "interim_assistant_callback", None) is None
                            and getattr(self, "clarify_context_callback", None) is not None)
        clarify_content = (fence_recalled_context(self._strip_think_blocks(
            flatten_message_text(assistant_msg.get("content"))).strip()) if clarify_fallback else "")
        visible = clarify_content or (
            "\n\n".join(undelivered_parts).strip() if commentary_parts else self._interim_assistant_visible_text(assistant_msg)
        )
        if not visible or visible == "(empty)" or self._interim_text_was_delivered(visible):
            return
        already_streamed = self._interim_content_fully_streamed(visible)
        self._enqueue_stream_hook("on_interim_message", text=visible, already_streamed=already_streamed)
        self._deliver_interim(visible, already_streamed=already_streamed,
                              record=[visible] if clarify_content else undelivered_parts or [visible],
                              asks_clarify=asks_clarify)

    def _ensure_stream_writer_state(self) -> None:
        """Lazily create the single-writer guard fields (#65991).

        The fields are normally set unconditionally in ``agent_init`` (``_STREAM_STATE``), so every
        ``__init__``-built agent shares ONE lock from birth and the lazy path below is never taken by
        two threads. Only agents constructed via ``AIAgent.__new__`` (test doubles, legacy/partially-
        initialized instances) skip that path; claiming/checking the writer must not crash those, so
        initialize the fields on first use.
        """
        if getattr(self, "_stream_writer_lock", None) is None:
            self._stream_writer_lock = threading.Lock()
        if getattr(self, "_stream_writer_tls", None) is None:
            self._stream_writer_tls = threading.local()
        for attr in ("_stream_writer_token", "_stream_writer_dropped"):
            if not hasattr(self, attr):
                setattr(self, attr, 0)

    def _install_stream_writer(self, admit=None, *, retire_turn: bool = False) -> tuple[int, tuple | None]:
        """Check ``admit``, bump the writer token and publish fresh per-attempt transformation state in ONE
        ``_stream_writer_lock`` section (attribute stores only: never held across a callback). ``admit`` runs
        under the writer lock, so callers needing attempt state take their stream-attempt lock FIRST
        (attempt -> writer is the only nesting). Refused: nothing is published (``REFUSED_WRITER_TOKEN``)."""
        self._ensure_stream_writer_state()
        fresh = _fresh_stream_transforms(self)
        with self._stream_writer_lock:
            if admit is not None and not admit():
                return REFUSED_WRITER_TOKEN, None
            if retire_turn:
                self._stream_turn_generation = int(getattr(self, "_stream_turn_generation", 0) or 0) + 1
            self._stream_writer_token = token = self._stream_writer_token + 1
            # Text the superseded attempt's hold or scrubbers kept back dies with it; a superseded attempt
            # still feeding keeps mutating only its own objects.
            for (name, _kind), obj in zip(_STREAM_TRANSFORMS, fresh):
                setattr(self, name, obj)
            if not retire_turn:
                # Fresh admitted attempt owns a clean response slate even if the cancelled
                # predecessor was already superseded before it could flush/reset.
                self._current_streamed_assistant_text = ""
                self._native_reasoning_streamed = False
                self._suppress_secondary_on_flush_token = None
        return token, fresh

    def _claim_stream_writer_admitted(self, admit) -> int:
        """``_claim_stream_writer`` gated by the attempt's own ``admit`` (the declared contract callers look for).
        A subclass overriding only the legacy ``_claim_stream_writer`` keeps it: checked first, then run once."""
        if getattr(self._claim_stream_writer, "__func__", None) is not StreamDeliveryMixin._claim_stream_writer:
            return int(self._claim_stream_writer()) if admit() else REFUSED_WRITER_TOKEN
        return StreamDeliveryMixin._claim_stream_writer(self, admit)

    def _adopt_stream_writer_admitted(self, token: int, admit) -> bool:
        """Pin an existing claim on THIS thread (a replay on a fresh worker) without a bump: only while ``admit``
        holds and ``token`` is still the live writer, so it can never displace a newer one; a later claim or
        retire fences it as usual. Same lock section as a claim; nothing here runs a callback."""
        self._ensure_stream_writer_state()
        with self._stream_writer_lock:
            if token != self._stream_writer_token or not admit():
                return False
            transforms = tuple(getattr(self, name, None) for name, _kind in _STREAM_TRANSFORMS)  # published with token
        self._stream_writer_tls.token, self._stream_writer_tls.transforms = token, transforms
        return True

    def _claim_stream_writer(self, admit=None) -> int:
        """Claim exclusive ownership of the delta sink for this stream attempt; returns its writer token.

        Every attempt (each provider path, each retry) claims right before consuming; claiming bumps
        the shared token, so an earlier attempt still alive on another thread is superseded and its
        late chunks fenced out. Stored per-thread with the attempt's own transformation state: a thread
        that never claimed can never be fenced. A refused claim leaves the live writer and this thread's
        TLS untouched (an inline caller thread keeps delivering its own turn).

        See #65991.
        """
        token, fresh = self._install_stream_writer(admit)
        if fresh is not None:
            self._stream_writer_tls.token, self._stream_writer_tls.transforms = token, fresh
        return token

    def _supersede_stream_writer(self, expected_token: int) -> int | None:
        """Invalidate ``expected_token`` without bumping turn generation (same-turn retry may still claim)."""
        if not expected_token or expected_token == REFUSED_WRITER_TOKEN:
            return None
        self._ensure_stream_writer_state()
        fresh = _fresh_stream_transforms(self)
        with self._stream_writer_lock:
            if self._stream_writer_token == expected_token:
                self._stream_writer_token += 1
                for (name, _kind), obj in zip(_STREAM_TRANSFORMS, fresh):
                    setattr(self, name, obj)
                return self._stream_writer_token
        return None

    def _scrub_active_stream_delta(self, text: str) -> str:
        """Feed ``text`` through the active attempt's think and memory-context scrubbers."""
        if not isinstance(text, str) or not text:
            return ""
        pinned = self._pinned_writer_token()
        entry_gen = getattr(self, "_stream_writer_token", 0)
        self._ensure_stream_writer_state()
        with self._stream_writer_lock:
            if self._writer_token_superseded(pinned, entry_gen=entry_gen):
                return ""
            self._suppress_secondary_on_flush_token = getattr(self, "_stream_writer_token", 0)
            think_scrubber, ctx_scrubber, _hold = _stream_transforms(self)
        clean = think_scrubber.feed(text) if think_scrubber is not None else self._strip_think_blocks(text)  # ty: ignore[missing-attribute]
        hidden = think_scrubber.last_hidden if think_scrubber is not None else ""
        if hidden and not getattr(self, "_native_reasoning_streamed", False):
            self._fire_reasoning_delta(hidden, inline=True, pinned_token=pinned, entry_gen=entry_gen)
        if clean:
            clean = ctx_scrubber.feed(clean) if ctx_scrubber is not None else sanitize_context(clean)
        return clean

    def _deliver_owned_warning_delta(self, text: str, expected_token: int | tuple[int | None, ...] | None) -> bool:
        """Detach ``expected_token``'s scrubbers and emit a terminal warning without flushing them.

        Only delivers when the active writer token matches ``expected_token`` (which may include
        the post-cancel token produced by this attempt's own watchdog supersede, as long as no
        replacement writer or new turn has claimed since).
        """
        candidates = expected_token if isinstance(expected_token, tuple) else (expected_token,)
        valid_tokens = {t for t in candidates if t and t != REFUSED_WRITER_TOKEN}
        if not text or not valid_tokens:
            return False
        self._ensure_stream_writer_state()
        fresh = _fresh_stream_transforms(self)
        # Defense-in-depth scrub through throwaway fresh scrubbers so neither stale buffered
        # tags nor any remaining <think>/<memory-context> tags reach display or TTS callbacks.
        w_think, w_ctx, _w_hold = _fresh_stream_transforms(self)
        clean_text = text
        if w_think is not None:
            clean_text = w_think.feed(clean_text) + w_think.flush()
        if w_ctx is not None:
            clean_text = w_ctx.feed(clean_text) + w_ctx.flush()
        with self._stream_writer_lock:
            if self._stream_writer_token not in valid_tokens:
                return False
            self._stream_writer_token += 1
            delivery_token = self._stream_writer_token
            for (name, _kind), obj in zip(_STREAM_TRANSFORMS, fresh):
                setattr(self, name, obj)
            callbacks = (getattr(self, "stream_delta_callback", None), getattr(self, "_stream_callback", None))
        if not clean_text or getattr(self, "_hold_stream", False) or getattr(self, "_hold_silence_reply", False) is True:
            return False
        delivered = False
        for cb in callbacks:
            if self._stream_writer_token != delivery_token:
                return delivered
            if self._call_quietly(cb, clean_text):
                delivered = True
        if delivered:
            with self._stream_writer_lock:
                if self._stream_writer_token == delivery_token:
                    parts = getattr(self, "_streamed_assistant_text_parts", None)
                    if parts is None:
                        parts = self._streamed_assistant_text_parts = []
                    parts.append(clean_text)
        return delivered

    def _retire_stream_writer(self) -> None:
        """Retire every earlier attempt before a new turn exposes its callbacks (its request may sit in
        transport before claiming). Same install as a claim, but the calling turn thread becomes a
        non-claimer (never fenced, as in worker mode) instead of an owner."""
        self._install_stream_writer(retire_turn=True)
        for name in ("token", "transforms"):
            vars(self._stream_writer_tls).pop(name, None)

    def _stream_writer_is_current(self, token: int) -> bool:
        """True when ``token`` is still the active writer, so a stream loop can bail the instant it is superseded.

        active writer — i.e. no newer stream attempt has claimed the sink since (#65991).
        """
        return token == getattr(self, "_stream_writer_token", token)

    def _pinned_writer_token(self) -> int | None:
        """Originating writer token for the current emission (None for a non-claiming owner)."""
        return getattr(getattr(self, "_stream_writer_tls", None), "token", None)

    def _writer_token_superseded(self, pinned: int | None, *, entry_gen: int | None = None) -> bool:
        """True when ``entry_gen`` has moved on or ``pinned`` was claimed and is no longer active."""
        cur = getattr(self, "_stream_writer_token", pinned if pinned is not None else entry_gen)
        if entry_gen is not None and cur != entry_gen:
            return True
        if pinned is not None:
            return pinned != cur
        return self._stream_writer_superseded()

    def _stream_writer_superseded(self) -> bool:
        """True when this thread claimed the sink but a newer attempt has since claimed it (never for a non-claimer).

        stream attempt has since claimed it — i.e. this thread is a stale writer whose chunks must be
        dropped (#65991).
        """
        token = getattr(getattr(self, "_stream_writer_tls", None), "token", None)
        return token is not None and token != getattr(self, "_stream_writer_token", token)

    def _note_dropped_stream_writer(self, where: str) -> None:
        """Record + log that a superseded stream's delta was discarded."""
        try:
            self._stream_writer_dropped = int(getattr(self, "_stream_writer_dropped", 0)) + 1
        except Exception:
            self._stream_writer_dropped = 1
        # Log sparsely (first drop, then powers of two) so a chatty superseded stream can't flood the log.
        _n = self._stream_writer_dropped
        if _n == 1 or (_n & (_n - 1)) == 0:
            logger.warning(
                "Dropped delta from a superseded stream writer at %s "
                "(discarded=%d this turn) — a stale stream tried to write into "
                "the turn after a retry superseded it.",
                where, _n,
            )

    def _stream_hook_base_payload(self) -> dict[str, Any]:
        return {
            "turn_id": getattr(self, "_current_turn_id", "") or "",
            "iteration": int(getattr(self, "_api_call_count", 0) or 0),
            "session_id": self.session_id or "",
            "model": self.model or "",
            "provider": self.provider or "",
            "surface": self.platform or "cli",
        }

    def _emit_stream_start(self) -> None:
        self._enqueue_stream_hook("on_stream_start")

    def _emit_stream_end(self, *, final_text: str, finished: bool, error: str | None) -> None:
        self._enqueue_stream_hook("on_stream_end", final_text=final_text, finished=finished, error=error)

    def _snapshot_stream_transforms(
        self, pinned: int | None, entry_gen: int | None,
    ) -> tuple[Any, Any, Any] | None:
        """Validate writer ownership and resolve transform references atomically under _stream_writer_lock."""
        self._ensure_stream_writer_state()
        with self._stream_writer_lock:
            if self._writer_token_superseded(pinned, entry_gen=entry_gen):
                return None
            return _stream_transforms(self)

    def _fire_stream_delta(self, text: str) -> str:
        """Fire all registered stream delta callbacks (display + TTS). Returns delivered visible text or ''."""
        tls = getattr(self, "_stream_writer_tls", None)
        on_delivered = getattr(tls, "on_delivered", None) if tls is not None else None
        if on_delivered is not None and tls is not None:
            tls.on_delivered = None  # consume once for THIS emission; reentrant deltas cannot steal it
        pinned = self._pinned_writer_token()
        entry_gen = getattr(self, "_stream_writer_token", 0)
        # A superseded stream must not interleave its tokens alongside the retry that replaced it.
        if self._writer_token_superseded(pinned, entry_gen=entry_gen):
            # See #65991.
            self._note_dropped_stream_writer("_fire_stream_delta")
            return ""
        # One paragraph break before the first text delta after a tool iteration, without
        # stacking blank lines across back-to-back tool iterations.
        prepended_break = bool(getattr(self, "_stream_needs_break", False) and text and text.strip())
        if prepended_break:
            text = "\n\n" + text
        if isinstance(text, str):
            # Stateful scrubbers: per-delta regex stripping destroyed downstream state machines when a
            # tag was split across deltas; memory-context spans split across chunks must not leak to
            # the UI. Legacy callers lack the scrubber attributes and get the whole-string fallbacks.
            # Validate ownership + resolve transform references atomically (#5719): a superseded non-claiming
            # attempt cannot feed its text into a replacement writer's freshly installed scrubbers.
            transforms = self._snapshot_stream_transforms(pinned, entry_gen)
            if transforms is None:
                self._note_dropped_stream_writer("_fire_stream_delta")
                return ""
            think_scrubber, scrubber, hold = transforms
            text = think_scrubber.feed(text) if think_scrubber is not None else self._strip_think_blocks(text)
            # Providers that inline reasoning (MiniMax-M3 <think>…</think>) send no reasoning delta, so the
            # live reasoning pane would stay empty; forward what the scrubber stripped instead (#89647).
            hidden = think_scrubber.last_hidden if think_scrubber is not None else ""
            if hidden and not getattr(self, "_native_reasoning_streamed", False):
                self._fire_reasoning_delta(hidden, inline=True, pinned_token=pinned, entry_gen=entry_gen)
            text = _feed_handoff_hold(self, scrubber.feed(text) if scrubber is not None else sanitize_context(text), hold)
            # Only strip leading newlines on the first delta — mid-stream "\n" is legitimate markdown.
            # Check the parts list, not the joined property (joining per token copies the whole reply).
            if not prepended_break and not getattr(self, "_streamed_assistant_text_parts", None):
                text = text.lstrip("\n")
        # Superseded while transforming (a paused feed or inline reasoning callback): publish nothing.
        if self._writer_token_superseded(pinned, entry_gen=entry_gen):
            self._note_dropped_stream_writer("_fire_stream_delta")
            return ""
        if prepended_break:
            self._ensure_stream_writer_state()
            with self._stream_writer_lock:
                if self._writer_token_superseded(pinned, entry_gen=entry_gen):
                    self._note_dropped_stream_writer("_fire_stream_delta")
                    return ""
                self._stream_needs_break = False
        if not text:
            return ""
        note_first_output(self, "text")  # after the think/context scrubbers: hidden text never counts
        delivered = self._deliver_to_stream_callbacks(
            text, pinned_token=pinned, entry_gen=entry_gen, on_delivered=on_delivered,
        )
        if self._writer_token_superseded(pinned, entry_gen=entry_gen):
            return text if delivered else ""  # superseded before or during sink fan-out: no hook
        self._enqueue_stream_hook("on_stream_delta", delta=text, kind="text")
        return text if delivered else ""

    def _fire_reasoning_delta(
        self, text: str, *, inline: bool = False,
        pinned_token: Any = _UNSET_TOKEN, entry_gen: int | None = None,
    ) -> None:
        """Fire reasoning callback if registered; superseded writers are fenced like content deltas.

        ``inline`` marks text recovered from ``<think>`` blocks in content; any other call is a native
        provider reasoning delta and stops inline forwarding for the rest of this model response."""
        pinned = self._pinned_writer_token() if pinned_token is _UNSET_TOKEN else pinned_token
        entry_gen = getattr(self, "_stream_writer_token", 0) if entry_gen is None else entry_gen
        if self._writer_token_superseded(pinned, entry_gen=entry_gen):
            # Single-writer guard (#65991): fence out a superseded stream's reasoning deltas BEFORE
            # mutating ``_native_reasoning_streamed`` so a late attempt cannot silence active inline
            # ``<think>`` forwarding.
            self._note_dropped_stream_writer("_fire_reasoning_delta")
            return
        if not inline:
            self._ensure_stream_writer_state()
            with self._stream_writer_lock:
                if self._writer_token_superseded(pinned, entry_gen=entry_gen):
                    self._note_dropped_stream_writer("_fire_reasoning_delta")
                    return
                self._native_reasoning_streamed = True
        cb = getattr(self, "reasoning_callback", None)
        if not inline or cb is not None:  # inline <think>: only where shown
            note_first_output(self, "reasoning")
        if self._writer_token_superseded(pinned, entry_gen=entry_gen):
            self._note_dropped_stream_writer("_fire_reasoning_delta")
            return
        self._call_quietly(cb, text)
        if self._writer_token_superseded(pinned, entry_gen=entry_gen):
            self._note_dropped_stream_writer("_fire_reasoning_delta")
            return
        # Resolve the opt-in once per stream, not per token: each lookup took _CONFIG_LOCK and
        # serialized every streaming thread in the process behind a config cache hit.
        enabled = getattr(self, "_stream_reasoning_hooks_enabled", None)
        if enabled is None:
            try:
                from agent.plugin_stream_hooks import stream_reasoning_deltas_enabled

                enabled = stream_reasoning_deltas_enabled()
            except Exception:
                logger.debug("reasoning on_stream_delta plugin hook enqueue failed", exc_info=True)
                return
            self._ensure_stream_writer_state()
            with self._stream_writer_lock:
                if self._writer_token_superseded(pinned, entry_gen=entry_gen):
                    self._note_dropped_stream_writer("_fire_reasoning_delta")
                    return
                self._stream_reasoning_hooks_enabled = enabled
        if enabled and not self._writer_token_superseded(pinned, entry_gen=entry_gen):
            self._enqueue_stream_hook("on_stream_delta", label="reasoning on_stream_delta", delta=text, kind="reasoning")

    def _fire_tool_gen_started(self, tool_name: str) -> None:
        """Notify the display layer that the model is generating tool call arguments (spinner for large payloads)."""
        pinned = self._pinned_writer_token()
        entry_gen = getattr(self, "_stream_writer_token", 0)
        cb = getattr(self, "tool_gen_callback", None)
        if self._writer_token_superseded(pinned, entry_gen=entry_gen):
            self._note_dropped_stream_writer("_fire_tool_gen_started")
            return
        note_first_output(self, "tool")
        if self._writer_token_superseded(pinned, entry_gen=entry_gen):
            self._note_dropped_stream_writer("_fire_tool_gen_started")
            return
        self._call_quietly(cb, tool_name)

    def _has_stream_consumers(self) -> bool:
        """Return True if any streaming consumer is registered."""
        try:
            from agent.plugin_stream_hooks import has_stream_observer_hooks

            if has_stream_observer_hooks():
                return True
        except Exception:
            logger.debug("plugin stream hook consumer check failed", exc_info=True)
        return self.stream_delta_callback is not None or getattr(self, "_stream_callback", None) is not None
