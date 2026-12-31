"""Streaming / interim-message delivery for ``AIAgent``.

Single-writer stream ownership, delta/reasoning hook fan-out, and interim assistant text dedup.
Extracted from ``run_agent.py``; every method resolves through ``AIAgent``'s MRO unchanged.
"""
import logging
import re
import threading
from collections.abc import Callable
from typing import Any, Dict, List

from agent.memory_context import fence_recalled_context
from session_rules.turns import (
    _HANDOFF_MARKER_PREFIX, _MERGED_PRIOR_CONTEXT_HEADER, flatten_message_text, sanitize_context,
)
from agent.history_commentary import COMMENTARY_WITHHELD, commentary_items, visible_commentary
from agent.reply_delivery import reply_held
from agent.stream_diag import note_first_output
from hermes_cli.gc_pace import note_streaming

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


def _feed_handoff_hold(agent: Any, text: str) -> str:
    hold = _handoff_hold(agent)
    return hold.feed(text) if hold is not None and text else text


def settle_handoff_hold(agent: Any, *, deliver: bool) -> None:
    """Deliver (a real reply) or drop (an echoed handoff) the text the hold kept back."""
    hold = _handoff_hold(agent)
    text = hold.release() if hold is not None else ""
    if not (deliver and text) or agent._stream_writer_superseded():
        return
    if not getattr(agent, "_streamed_assistant_text_parts", None):
        text = text.lstrip("\n")
    if agent._deliver_to_stream_callbacks(text):
        agent._record_streamed_assistant_text(text)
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


def _norm_block(text: str) -> str:
    """Normalize whitespace for whole-block equality checks without mutating source text."""
    return re.sub(r"\s+", " ", text or "").strip()


def _blank_line_boundaries(text: str) -> list[tuple[int, int]]:
    """Return ``(end_before_sep, start_after_sep)`` offsets of blank-line boundaries outside code fences."""
    boundaries: list[tuple[int, int]] = []
    fence_char = ""
    fence_len = 0
    pos = 0
    lines = text.splitlines(keepends=True)
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.lstrip(" ")
        if fence_char:
            if (stripped.startswith(fence_char * fence_len)
                    and stripped[fence_len:].strip(fence_char + " \t\r\n") == ""):
                fence_char = ""
                fence_len = 0
        elif stripped.startswith(("```", "~~~")):
            ch = stripped[0]
            k = len(stripped) - len(stripped.lstrip(ch))
            if k >= 3:
                fence_char = ch
                fence_len = k
        if not fence_char and line.strip() == "":
            end_before = pos
            while end_before > 0 and text[end_before - 1] in "\r\n":
                end_before -= 1
            j = i
            sep_end = pos
            while j < n and lines[j].strip() == "":
                sep_end += len(lines[j])
                j += 1
            if end_before > 0 and sep_end < len(text):
                boundaries.append((end_before, sep_end))
            pos = sep_end
            i = j
            continue
        pos += len(line)
        i += 1
    return boundaries


def strip_shown_block_prefix(text: str, shown_blocks: Any) -> str:
    """Slice off leading top-level block(s) from ``text`` matching any block in ``shown_blocks``.

    Slices ``text`` verbatim at blank-line boundaries outside code fences (longest match first),
    preserving indentation, blank lines, and Markdown fences. Returns ``text`` unchanged when
    nothing matches.
    """
    if not text or not text.strip():
        return ""
    shown_norms = {_norm_block(str(b)) for b in (shown_blocks or ()) if _norm_block(str(b))}
    if not shown_norms:
        return text
    if _norm_block(text) in shown_norms:
        return ""
    current = text
    while True:
        matched_after: int | None = None
        for end_before, start_after in reversed(_blank_line_boundaries(current)):
            if _norm_block(current[:end_before]) in shown_norms:
                matched_after = start_after
                break
        if matched_after is None:
            break
        current = current[matched_after:]
        if not current.strip() or _norm_block(current) in shown_norms:
            return ""
    return current


def merge_clarify_blocks(existing: str, additions: list[str]) -> str:
    """Append each non-empty ``context`` block verbatim onto ``existing`` without altering any block.

    Never splits, strips indentation, or deduplicates repeated paragraphs inside a single block.
    A block is skipped only if its whole normalized text already matches ``existing`` or an earlier
    block; if it opens with an already-present whole block at a top-level blank-line boundary, only
    the verbatim remainder after that boundary is appended.
    """
    existing_raw = existing.strip("\r\n") if existing else ""
    parts: list[str] = [existing_raw] if existing_raw.strip() else []
    seen: set[str] = {_norm_block(existing_raw)} if parts else set()
    for block in additions:
        raw = block.strip("\r\n") if block else ""
        if not raw.strip():
            continue
        key = _norm_block(raw)
        if key in seen:
            continue
        trimmed = strip_shown_block_prefix(raw, parts)
        if not trimmed.strip():
            continue
        trimmed_key = _norm_block(trimmed)
        if trimmed_key in seen:
            continue
        seen.add(key)
        seen.add(trimmed_key)
        parts.append(trimmed)
    return "\n\n".join(parts)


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

    def _deliver_to_stream_callbacks(self, text: str) -> bool:
        """Send ``text`` to the display + TTS delta callbacks; True if at least one accepted it.
        Nothing leaves while a ``hold_stream`` plugin holds this turn's reply (``_hold_stream``)."""
        if getattr(self, "_hold_stream", False) or getattr(self, "_hold_silence_reply", False) is True:
            return False
        results = [self._call_quietly(cb, text) for cb in (self.stream_delta_callback, self._stream_callback)]
        return any(results)

    def _enqueue_stream_hook(self, event: str, *, label: str | None = None, **fields: Any) -> None:
        """Best-effort plugin stream hook enqueue; never raises into the stream path."""
        try:
            from agent.plugin_stream_hooks import enqueue_plugin_stream_hook

            enqueue_plugin_stream_hook(event, **self._stream_hook_base_payload(), **fields)
        except Exception:
            logger.debug("%s plugin hook enqueue failed", label or event, exc_info=True)

    def _reset_stream_delivery_tracking(self) -> None:
        """Reset tracking for text delivered during the current model response.

        Flushes the think scrubber's benign tail first, routed through the context scrubber (a span
        straddling the boundary must still be caught), then the context scrubber's own tail.
        """
        think_scrubber = getattr(self, "_stream_think_scrubber", None)
        ctx_scrubber = getattr(self, "_stream_context_scrubber", None)
        # Inline <think> text is forwarded to the reasoning pane only while no native reasoning delta
        # arrived for this model response (#89647).
        self._native_reasoning_streamed = False
        # Next stream re-reads plugins.stream_reasoning_deltas (config edits land per request).
        self._stream_reasoning_hooks_enabled = None

        def deliver(tail: str) -> None:
            # Recorded only once shown (as ``_fire_stream_delta``): a held tail must not become an
            # interrupted turn's untransformed partial final. A still-held handoff head keeps its tail.
            tail = _feed_handoff_hold(self, tail)
            if tail and self._deliver_to_stream_callbacks(tail):
                self._record_streamed_assistant_text(tail)

        # Flush any benign partial-tag tail held by the think scrubber first (#17924): an innocent '<' at
        # the end of the stream that turned out not to be a tag prefix should reach the UI. Then flush the
        # context scrubber. Order matters — the think scrubber's output feeds into the context scrubber's
        # state.
        # Suppress reasoning/thinking blocks via the stateful scrubber (#17924). Earlier versions ran
        # _strip_think_blocks per-delta here, which destroyed downstream state machines when a tag was split
        # across deltas (e.g. MiniMax-M2.7 sends '<think>' and its content as separate deltas — regex case 2
        # erased the first delta, so the CLI/gateway state machine never saw the open tag and leaked the
        # reasoning content as regular response text).
        if think_scrubber is not None:
            think_tail = think_scrubber.flush()
            deliver(ctx_scrubber.feed(think_tail) if think_tail and ctx_scrubber is not None else think_tail)
        if ctx_scrubber is not None:
            deliver(ctx_scrubber.flush())
        # A hold the finished reply never settled (a tool-call response) is dropped: its text reaches
        # the display as that response's interim message instead.
        if (hold := _handoff_hold(self)) is not None:
            hold.reset()
        self._retire_unshown_answer()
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
        if not value:
            self._response_delivered_interim_texts = set()

    def _record_streamed_assistant_text(self, text: str) -> None:
        """Accumulate visible assistant text emitted through stream callbacks (superseded writers excluded)."""
        if isinstance(text, str) and text and not self._stream_writer_superseded():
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
            if not isinstance(getattr(self, "_response_delivered_interim_texts", None), set):
                self._response_delivered_interim_texts = set()
            self._response_delivered_interim_texts.add(normalized)

    def _deliver_interim(self, visible: str, *, already_streamed: bool, record: list[str],
                         asks_clarify: bool = False) -> None:
        """Hand ``visible`` to ``interim_assistant_callback`` and mark ``record`` delivered; swallows callback errors.
        Commentary is model text ``transform_llm_output`` never sees, so a held turn drops it. With interim
        messages off, prose in the same message as a ``clarify`` call still goes to
        ``clarify_context_callback``: it is what the user is asked to decide on."""
        if getattr(self, "_hold_stream", False):
            return
        if getattr(self, "_hold_silence_reply", False) is True and not asks_clarify:
            return
        cb = getattr(self, "interim_assistant_callback", None)
        if cb is None and asks_clarify:
            cb = getattr(self, "clarify_context_callback", None)
        if cb is None:
            return
        try:
            cb(visible, already_streamed=already_streamed)
            for part in record:
                self._record_delivered_interim_text(part)
        except Exception:
            logger.debug("interim_assistant_callback error", exc_info=True)

    def _fire_streamed_codex_commentary(self, text: str) -> None:
        """Deliver a completed live Codex commentary message immediately."""
        if self._stream_writer_superseded():
            self._note_dropped_stream_writer("_fire_streamed_codex_commentary")
            return
        if getattr(self, "interim_assistant_callback", None) is None or not isinstance(text, str):
            return
        visible = self._visible_commentary(text)
        if not visible or visible == "(empty)" or self._interim_text_was_delivered(visible):
            return
        self._deliver_interim(visible, already_streamed=False, record=[visible])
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
        from tools.clarify_tool import extract_clarify_contexts, is_clarify_tool_call

        asks_clarify = any(is_clarify_tool_call(tc) for tc in assistant_msg.get("tool_calls") or ())
        explicit_clarify_contexts = extract_clarify_contexts(assistant_msg.get("tool_calls")) if asks_clarify else []
        has_codex_commentary = bool(_codex_commentary_texts(self, assistant_msg))
        response_delivered = getattr(self, "_response_delivered_interim_texts", set()) or set()
        cleaned_explicit_contexts: list[str] = []
        if explicit_clarify_contexts:
            from types import SimpleNamespace
            from agent.chat_completion_helpers import _assistant_content_for_storage

            for raw_ctx in explicit_clarify_contexts:
                cleaned_ctx = fence_recalled_context(
                    _assistant_content_for_storage(self, SimpleNamespace(content=raw_ctx))
                ).strip("\r\n")
                if cleaned_ctx.strip():
                    cleaned_explicit_contexts.append(cleaned_ctx)
        if asks_clarify and has_codex_commentary and cleaned_explicit_contexts:
            for cleaned_ctx in cleaned_explicit_contexts:
                # Skip or slice off blocks already shown live in THIS response or already queued in
                # pending commentary; a later clarify card in the same turn can reuse the same context.
                shown_in_response = list(response_delivered) + list(pending.values())
                remaining = strip_shown_block_prefix(cleaned_ctx, shown_in_response)
                key = self._normalize_interim_visible_text(remaining)
                if key and key not in pending:
                    pending[key] = remaining
            undelivered_parts = list(pending.values())
        # With interim off, the text beside a clarify call is decision context, not Codex progress.
        # Prefer the draft in content over an unrelated phase=commentary item.
        clarify_fallback = (asks_clarify and getattr(self, "interim_assistant_callback", None) is None
                            and getattr(self, "clarify_context_callback", None) is not None)
        clarify_content = (fence_recalled_context(self._strip_think_blocks(
            flatten_message_text(assistant_msg.get("content"))).strip("\r\n")) if clarify_fallback else "")
        visible = clarify_content or (
            "\n\n".join(undelivered_parts).strip("\r\n")
            if (commentary_parts or undelivered_parts)
            else self._interim_assistant_visible_text(assistant_msg)
        )
        if not visible or not visible.strip() or visible.strip() == "(empty)":
            return
        if not cleaned_explicit_contexts and self._interim_text_was_delivered(visible):
            return
        # When an earlier round already delivered a leading preamble block (distinct from the
        # clarify context itself), slice only that leading block at a top-level blank-line boundary.
        if cleaned_explicit_contexts and (clarify_fallback or not commentary_parts):
            explicit_norm_blocks = {_norm_block(ctx) for ctx in cleaned_explicit_contexts}
            prior_only = [
                blk for blk in (getattr(self, "_delivered_interim_texts", set()) or set())
                if _norm_block(blk) not in explicit_norm_blocks
            ]
            trimmed = strip_shown_block_prefix(visible, prior_only)
            if trimmed and trimmed.strip():
                visible = trimmed
        already_streamed = self._interim_content_fully_streamed(visible)
        if asks_clarify and not already_streamed:
            # When clarify context was appended to an already-streamed preamble, stream only the
            # unstreamed suffix block through the real stream sinks so append-only surfaces never repeat it.
            raw_streamed = getattr(self, "_current_streamed_assistant_text", "") or ""
            streamed = self._strip_think_blocks(raw_streamed).strip("\r\n")  # ty: ignore[unresolved-attribute]
            suffix = strip_shown_block_prefix(visible, [streamed]) if streamed.strip() else ""
            if suffix and suffix.strip() and suffix != visible:
                sep = "" if raw_streamed.endswith("\n\n") else ("\n" if raw_streamed.endswith("\n") else "\n\n")
                delta_text = f"{sep}{suffix}"
                if self._deliver_to_stream_callbacks(delta_text):
                    self._record_streamed_assistant_text(delta_text)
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

    def _claim_stream_writer(self) -> int:
        """Claim exclusive ownership of the delta sink for this stream attempt; returns its writer token.

        Every attempt (each provider path, each retry) claims right before consuming; claiming bumps
        the shared token, so an earlier attempt still alive on another thread is superseded and its
        late chunks fenced out. Stored per-thread: a thread that never claimed can never be fenced.

        See #65991.
        """
        self._ensure_stream_writer_state()
        # A new attempt replaces the old one's response: text the old attempt's hold kept back dies with it.
        if (hold := _handoff_hold(self)) is not None:
            hold.reset()
        with self._stream_writer_lock:
            self._stream_writer_token = token = self._stream_writer_token + 1
        self._stream_writer_tls.token = token
        return token

    def _stream_writer_is_current(self, token: int) -> bool:
        """True when ``token`` is still the active writer, so a stream loop can bail the instant it is superseded.

        active writer — i.e. no newer stream attempt has claimed the sink since (#65991).
        """
        return token == getattr(self, "_stream_writer_token", token)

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

    def _fire_stream_delta(self, text: str) -> None:
        """Fire all registered stream delta callbacks (display + TTS)."""
        # A superseded stream must not interleave its tokens alongside the retry that replaced it.
        if self._stream_writer_superseded():
            # See #65991.
            self._note_dropped_stream_writer("_fire_stream_delta")
            return
        # One paragraph break before the first text delta after a tool iteration, without
        # stacking blank lines across back-to-back tool iterations.
        prepended_break = bool(getattr(self, "_stream_needs_break", False) and text and text.strip())
        if prepended_break:
            self._stream_needs_break = False
            text = "\n\n" + text
        if isinstance(text, str):
            # Stateful scrubbers: per-delta regex stripping destroyed downstream state machines when a
            # tag was split across deltas; memory-context spans split across chunks must not leak to
            # the UI. Legacy callers lack the scrubber attributes and get the whole-string fallbacks.
            think_scrubber = getattr(self, "_stream_think_scrubber", None)
            # See #5719.
            scrubber = getattr(self, "_stream_context_scrubber", None)
            text = think_scrubber.feed(text) if think_scrubber is not None else self._strip_think_blocks(text)
            # Providers that inline reasoning (MiniMax-M3 <think>…</think>) send no reasoning delta, so the
            # live reasoning pane would stay empty; forward what the scrubber stripped instead (#89647).
            hidden = think_scrubber.last_hidden if think_scrubber is not None else ""
            if hidden and not getattr(self, "_native_reasoning_streamed", False):
                self._fire_reasoning_delta(hidden, inline=True)
            text = _feed_handoff_hold(self, scrubber.feed(text) if scrubber is not None else sanitize_context(text))
            # Only strip leading newlines on the first delta — mid-stream "\n" is legitimate markdown.
            # Check the parts list, not the joined property (joining per token copies the whole reply).
            if (not prepended_break and not getattr(self, "_streamed_assistant_text_parts", None)
                    and not getattr(self, "_unshown_answer_parts", None)):
                text = text.lstrip("\n")
        if not text:
            return
        note_first_output(self, "text")  # after the think/context scrubbers: hidden text never counts
        delivered = self._deliver_to_stream_callbacks(text)
        self._enqueue_stream_hook("on_stream_delta", delta=text, kind="text")
        if delivered:
            note_streaming()
            self._record_streamed_assistant_text(text)
        elif not reply_held(self):  # a held reply is withheld on purpose, until its transform
            if not getattr(self, "_unshown_answer_parts", None):
                self._unshown_answer_parts = []
            self._unshown_answer_parts.append(text)

    def _retire_unshown_answer(self) -> None:
        """An attempt ended: keep the longest answer text of this turn's attempts that no display showed (a
        webhook run has none), so a turn whose retries then fail can still post what the model wrote."""
        text = "".join(getattr(self, "_unshown_answer_parts", None) or ())
        turn_id = getattr(self, "_current_turn_id", "") or ""
        if len(text) > len(self._dropped_answer_text()):
            self._dropped_answer = (turn_id, text)
        self._unshown_answer_parts = []

    def _dropped_answer_text(self) -> str:
        """This turn's retired answer text; an earlier turn's never counts."""
        turn_id, text = getattr(self, "_dropped_answer", None) or ("", "")
        return text if turn_id == (getattr(self, "_current_turn_id", "") or "") else ""

    def _fire_reasoning_delta(self, text: str, *, inline: bool = False) -> None:
        """Fire reasoning callback if registered; superseded writers are fenced like content deltas.

        ``inline`` marks text recovered from ``<think>`` blocks in content; any other call is a native
        provider reasoning delta and stops inline forwarding for the rest of this model response."""
        if self._stream_writer_superseded():
            # Single-writer guard (#65991): fence out a superseded stream's reasoning deltas BEFORE
            # mutating ``_native_reasoning_streamed`` so a late attempt cannot silence active inline
            # ``<think>`` forwarding.
            self._note_dropped_stream_writer("_fire_reasoning_delta")
            return
        if not inline:
            self._native_reasoning_streamed = True
        if not inline or getattr(self, "reasoning_callback", None) is not None:  # inline <think>: only where shown
            note_first_output(self, "reasoning")
        if getattr(self, "reasoning_callback", None) is not None:
            note_streaming()
        self._call_quietly(self.reasoning_callback, text)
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
            self._stream_reasoning_hooks_enabled = enabled
        if enabled:
            self._enqueue_stream_hook("on_stream_delta", label="reasoning on_stream_delta", delta=text, kind="reasoning")

    reasoning_started_callback: Callable[[], object] | None = None

    def _fire_reasoning_started(self) -> None:
        """The provider opened a thinking block. Its text can come seconds later in one piece (Claude's summaries)
        or never, so this is the only live proof that the model is working. Not output: no first-token stamp."""
        if self._stream_writer_superseded():
            self._note_dropped_stream_writer("_fire_reasoning_started")
            return
        self._call_quietly(self.reasoning_started_callback)

    turn_finishing_callback: Callable[[], object] | None = None

    def _fire_turn_finishing(self) -> None:
        """The model loop is over and its answer is final; hooks and saving may still take seconds."""
        self._call_quietly(self.turn_finishing_callback)

    def _note_reasoning_start(self, chunk) -> None:
        """Announce the thinking block ``chunk`` opens: a Messages API event, or a chat chunk carrying a process
        provider's ``reasoning_started`` mark (the chat wire has no block events of its own)."""
        if getattr(chunk, "type", None) == "content_block_start":
            opened = getattr(getattr(chunk, "content_block", None), "type", None) in ("thinking", "redacted_thinking")
        else:
            choices = getattr(chunk, "choices", None)
            opened = bool(choices) and getattr(choices[0].delta, "reasoning_started", None) is True
        if opened:
            self._fire_reasoning_started()

    def _fire_tool_gen_started(self, tool_name: str) -> None:
        """Notify the display layer that the model is generating tool call arguments (spinner for large payloads)."""
        if self._stream_writer_superseded():
            self._note_dropped_stream_writer("_fire_tool_gen_started")
            return
        note_first_output(self, "tool")
        self._call_quietly(self.tool_gen_callback, tool_name)

    def _has_stream_consumers(self) -> bool:
        """Return True if any streaming consumer is registered."""
        try:
            from agent.plugin_stream_hooks import has_stream_observer_hooks

            if has_stream_observer_hooks():
                return True
        except Exception:
            logger.debug("plugin stream hook consumer check failed", exc_info=True)
        return self.stream_delta_callback is not None or getattr(self, "_stream_callback", None) is not None
