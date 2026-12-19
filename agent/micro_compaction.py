"""Micro-compaction mixin for ContextCompressor.

Rolling per-exchange summarization that folds old user/assistant exchanges into a single
summary marker between turns. OFF by default: every pass rewrites the prompt prefix and
breaks the provider prompt cache.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

from agent.compaction_events import publish_micro
from agent.context_compressor_telemetry import _safe_int
from agent.conversation_compression_scaffolding import is_user_role_scaffolding
from session_rules.turns import (
    COMPRESSED_SUMMARY_HAS_USER_TURN_KEY, COMPRESSED_SUMMARY_METADATA_KEY, MICRO_COMPACT_MARKER_KEY,
    MODEL_ONLY_DISPLAY_METADATA_KEY, _content_text_for_contains, record_absorbed_message,
)
from agent.message_metadata import data_use_requirement, stamp_data_use, typed_ask_text
from agent.model_metadata import estimate_messages_tokens_rough, estimate_tokens_rough

# Log name parity with the origin module.
logger = logging.getLogger("agent.context_compressor")

# Enough of the user's latest message to name its language; the micro summarizer must not re-summarize it.
_LANGUAGE_REFERENCE_CHARS = 400


def _cc():
    """The origin module, resolved lazily: avoids the import cycle and keeps tests that patch
    ``agent.context_compressor.X`` effective (attributes are read at call time)."""
    from agent import context_compressor
    return context_compressor


def _is_summary_marker(entry: Any) -> bool:
    return isinstance(entry, dict) and bool(entry.get(COMPRESSED_SUMMARY_METADATA_KEY))


def _is_micro_marker(entry: Any) -> bool:
    """True for a summary marker provably absorbed into the rolling summary (micro, not batch)."""
    return _is_summary_marker(entry) and bool(entry.get(MICRO_COMPACT_MARKER_KEY))


class MicroCompactionMixin:
    """Rolling micro-compaction; host must be a ``ContextCompressor``."""

    def _resolve_compact_cursor(self, messages: list[dict[str, Any]], head_end: int, tail_start: int) -> int:
        """Index of the first message not yet absorbed into the rolling summary: the in-memory
        cursor when valid, else just past the last summary marker."""
        if head_end < self._micro_compact_cursor < tail_start:
            return self._micro_compact_cursor
        summaries = (i for i in range(head_end, tail_start) if self._is_context_summary_message(messages[i]))
        last = max(summaries, default=-1)
        cursor = last + 1 if last >= head_end else head_end
        if last >= head_end:
            # Resumed session: rehydrate the rolling summary from the surviving marker so the next
            # pass merges, not replaces.
            recovered = "" if self._micro_compact_rolling_summary.strip() else (
                self._rolling_summary_from_marker(messages[last].get("content"))
            )
            if recovered:
                self._micro_compact_rolling_summary = _cc()._redact_compaction_text(recovered)
                # Rehydration proves containment: this marker (batch or micro) becomes
                # supersede/defrag-eligible; unabsorbed markers never get the key.
                messages[last][MICRO_COMPACT_MARKER_KEY] = True
                logger.info("Micro-compaction: recovered rolling summary from transcript (%d chars)", len(recovered))
        self._micro_compact_cursor = cursor
        return cursor

    def _find_one_exchange(
        self, messages: list[dict[str, Any]], start: int, tail_start: int,
    ) -> Optional[tuple[int, int]]:
        """Find the next complete exchange (full agent turn) starting at *start*; returns
        ``(exchange_start, exchange_end)`` or ``None``. Spans assistant+tool rows up to the next
        user message; user turns are never absorbed (alternation safety, verbatim user text)."""
        limit = min(tail_start, len(messages))

        def _turn_row(idx: int, roles: tuple) -> bool:
            return messages[idx].get("role") in roles and not self._is_context_summary_message(messages[idx])

        # Skip user messages and (assistant-role) summary markers to reach a real assistant message;
        # otherwise a rehydrated cursor could absorb the marker itself.
        idx = start
        while idx < limit and not _turn_row(idx, ("assistant",)):
            idx += 1
        if idx >= limit:
            return None
        exchange_start = idx
        idx += 1
        while idx < limit and _turn_row(idx, ("assistant", "tool")):
            idx += 1

        # Boundary must close the turn: a mid-turn stop at tail_start would put the assistant marker
        # beside assistant/tool rows. Any other role is a safe splice (avoids wedging the cursor).
        boundary = messages[idx] if idx < len(messages) else None
        if not isinstance(boundary, dict) or boundary.get("role") in ("assistant", "tool"):
            return None
        return (exchange_start, idx)

    def _build_micro_summary_prompt(
        self, existing_summary: str, exchange_text: str, language_reference: str = "",
    ) -> list[dict[str, str]]:
        """Build the prompt messages for a single-exchange micro-summary. An exchange holds no user
        row, so *language_reference* (the user's latest message, redacted) carries the language the
        batch summarizer's rule names (#135470)."""
        existing_summary = _cc()._redact_compaction_text(existing_summary)
        exchange_text = _cc()._redact_compaction_text(exchange_text)
        summary_block = existing_summary if existing_summary.strip() else "(No previous summary yet.)"
        language_rule = _cc()._SECTION_INSTRUCTIONS[bool(language_reference)]["language"] + (
            f"The user's latest message, for its language only:\n{language_reference}\n\n" if language_reference
            else "\n\n")
        user_prompt = (
            "You are a summarization agent creating a compact record of an "
            "ongoing conversation.  You are given a running summary and the "
            "next exchange from the conversation.  Merge the exchange's key "
            "decisions, requirements, file paths, and open questions into the "
            "summary.  Preserve the summary's structure.  Drop resolved details "
            "that are no longer relevant.  Add new decisions, file paths, and "
            "open questions.\n\n"
            + language_rule +
            "NEVER include API keys, tokens, passwords, secrets, credentials, "
            "or connection strings in the summary \u2014 replace any that appear "
            f"with [REDACTED].\n\n"
            f"## Current Running Summary\n{summary_block}\n\n"
            f"## Next Exchange to Merge\n{exchange_text}\n\n"
            "Return ONLY the updated summary text, no preamble or explanation. "
            "Do not include this instruction block in your output."
        )
        return [
            {"role": "system", "content": "You are a conversation summarization assistant."},
            {"role": "user", "content": user_prompt},
        ]

    def _micro_summarize_one(self, exchange_text: str) -> Optional[str]:
        """Micro-summarize one exchange into the rolling summary via the aux LLM (None on failure).
        The language reference rides beside the rolling summary on the instance: the caller sets it
        from the transcript this call cannot see."""
        from agent.auxiliary_client import aux_interrupt_protection, call_llm

        call_kwargs = {
            "task": "compression",
            "messages": self._build_micro_summary_prompt(
                self._micro_compact_rolling_summary, exchange_text, getattr(self, "_micro_language_ref", "")),
            "max_tokens": min(1500, self.max_summary_tokens or 1500),
            "temperature": 0.1,
        }
        self._apply_summary_route(call_kwargs)
        if self.model:
            call_kwargs.setdefault("main_runtime", {
                "model": self.model, "provider": self.provider or "", "base_url": self.base_url or "",
                "api_key": self.api_key or "", "api_mode": getattr(self, "api_mode", "") or "",
            })

        try:
            with aux_interrupt_protection():
                response = call_llm(**call_kwargs)
        except Exception as exc:
            logger.info("micro-summarization call failed: %s", exc)
            return None

        # A length stop means a partial merge; leave the exchange unabsorbed so a later pass retries.
        if _cc()._response_finish_reason(response) == "length":
            logger.warning(
                "micro-summarization output hit the token cap (finish_reason=length) — discarding partial summary",
            )
            return None

        message = response.choices[0].message
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", message)
        content = (content if isinstance(content, str) else str(content) if content else "").strip()

        from agent.agent_runtime_helpers import strip_think_blocks
        content = strip_think_blocks(None, content).strip()
        if not content:
            logger.info("micro-summarization returned empty content")
            return None
        if _cc()._is_refusal_response(response, content):
            logger.warning("micro-summarization returned refusal content — discarding unusable summary")
            return None
        return content

    def _needs_defrag(self) -> bool:
        """Return True when the rolling summary is large enough to defrag."""
        return estimate_tokens_rough(self._micro_compact_rolling_summary) >= self._micro_compact_defrag_threshold_tokens

    def _micro_language_reference(self, messages: list[dict[str, Any]]) -> str:
        """The newest real user message (protected tail included: a language switch counts) as the user
        typed it, redacted and capped; "" when none. A ``/skill`` turn's English activation note and
        skill body are not the user's words, so they never fill the sample (``_typed_user_text``)."""
        cc = _cc()
        for message in reversed(messages):
            # The summary input's own test: notices, background results, nudges and snapshots are not the user.
            if not (self._is_real_user_turn(message) and not is_user_role_scaffolding(message)):
                continue
            typed = typed_ask_text(message) or cc._typed_user_text(_content_text_for_contains(message.get("content")))
            if typed.strip():
                return cc._redact_compaction_text(typed.strip())[:_LANGUAGE_REFERENCE_CHARS]
        return ""

    def _summary_language_anchor(self, turns: list[dict[str, Any]]) -> str:
        """The language rule again, with the user's latest typed message as its reference, for the
        END of a batch summary request; "" when *turns* hold no user message. The opening rule alone
        loses to what the model reads last: an English previous summary, English tool output and the
        English section template (#135470)."""
        reference = self._micro_language_reference(turns)
        return (f"\n\n{_cc()._SECTION_INSTRUCTIONS[True]['language']}The user's latest message, for its "
                f"language only:\n{reference}") if reference else ""

    def _defrag_rolling_summary(self, messages: list[dict[str, Any]]) -> bool:
        """Re-summarize the rolling summary text and rewrite the marker in place.
        Transcript-shape-neutral (no splice, no cursor move). Returns True when it rewrote."""
        old_summary = self._micro_compact_rolling_summary
        if not old_summary.strip():
            return False
        # Empty base turns the merge prompt into a rewrite-compactly instruction.
        self._micro_compact_rolling_summary = ""
        self._micro_language_ref = self._micro_language_reference(messages)
        fresh_summary = self._micro_summarize_one(old_summary)
        if not fresh_summary:
            self._micro_compact_rolling_summary = old_summary
            return False
        fresh_summary = _cc()._redact_compaction_text(fresh_summary)
        self._micro_compact_rolling_summary = fresh_summary
        # Rewrite only the newest MICRO marker (resume rehydrates from it); a batch marker holds
        # history we lack.
        entry = next((e for e in reversed(messages) if _is_micro_marker(e)), None)
        if entry is not None:
            entry["content"] = self._render_micro_marker_content(fresh_summary)
            # Content changed: clear the persisted stamp so the DB sync rewrites the row. An
            # in-place pop on a live dict would be identity-skipped by the bounded flush scan;
            # flag the finalizer.
            entry.pop(_cc()._DB_PERSISTED_MARKER, None)
            # Sibling of the finalize_turn pop site (#75170): this pop also strips the marker from a LIVE
            # dict in place, so the bounded flush-scan cursor would identity-skip the rewritten marker and
            # the defragged summary would never reach state.db. The compressor holds no agent reference, so
            # raise a flag the finalizer consumes to invalidate agent._db_flush_scan_prefix. (The pop sites
            # at module scope — fresh copies in strip-marker helpers — break identity and need no flag.)
            self._flush_scan_cursor_invalidated = True
        logger.info(
            "Micro-compaction defrag: rolling summary re-summarized (%d -> %d chars)",
            len(old_summary), len(fresh_summary),
        )
        return True

    def _reset_micro_failure_tracking(self) -> None:
        self._micro_compact_consecutive_failures = 0
        self._micro_compact_last_failure_cursor = -1

    def _micro_compact(
        self, messages: list[dict[str, Any]], *, turn_session_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Run one round of micro-compaction (entry point from ``finalize_turn()``). Returns the
        (possibly modified) list and syncs the session DB via ``archive_and_compact`` (the
        append-only flush alone would double-load on resume). ``turn_session_id`` is the session the
        caller's turn started in; it parents the pass's Relay mark when this session has no scope yet."""
        if not self._micro_compact_enabled:
            return messages

        # Cadence gate: each pass breaks prompt cache once. Counted per invocation so a no-op turn
        # can't wedge it.
        every_n = max(1, int(self._micro_compact_every_n_turns or 1))
        if every_n > 1:
            self._micro_compact_turns_since_pass += 1
            if self._micro_compact_turns_since_pass < every_n:
                return messages
            self._micro_compact_turns_since_pass = 0

        n_messages = len(messages)
        exchange = self._next_exchange(messages) if n_messages >= 4 else None
        if exchange is None:
            return messages
        exchange_start, exchange_end = exchange

        # Telemetry baseline; taken only once an exchange exists so no-op turns don't pay.
        _started_at = time.monotonic()
        _tokens_before = estimate_messages_tokens_rough(messages)
        # The history this pass rewrites, and the store's watermark, before the slow summary call: the commit
        # keeps what another surface or a concurrent write added instead of archiving it unseen. A watermark
        # the store could not answer for leaves the commit unbounded, so the pass does not run at all.
        _held = list(messages)
        _skip, _start_watermark = self._micro_start_watermark(_held)

        def _telemetry(outcome: str, result: list[dict[str, Any]], **extra: Any) -> None:
            self._emit_micro_compaction_telemetry(
                outcome=outcome, messages_before=n_messages, messages_after=len(result),
                tokens_before=_tokens_before, duration_ms=int((time.monotonic() - _started_at) * 1000),
                turn_session_id=turn_session_id, **extra,
            )

        if _skip:  # unanswerable watermark (unbounded archive) or a stale generation (no lease): skip
            _telemetry(_skip, messages, tokens_after=_tokens_before)
            return messages
        # Pre-pass state, restored when the commit finds a compaction landed during the summary call.
        _pre_cursor, _pre_summary = self._micro_compact_cursor, self._micro_compact_rolling_summary
        _pre_flush_invalidated = self._flush_scan_cursor_invalidated

        # Defrag rewrites summary text/marker in place (no splice, no cursor move) instead of
        # absorbing this turn.
        if self._needs_defrag():
            candidate = [dict(e) if _is_micro_marker(e) else e for e in messages]
            defragged = self._defrag_rolling_summary(candidate)
            if defragged:
                persisted = self._sync_micro_compact_to_db(
                    candidate, held=_held, start_watermark=_start_watermark,
                )
                if not persisted:
                    self._micro_compact_rolling_summary = _pre_summary
                    self._flush_scan_cursor_invalidated = _pre_flush_invalidated
                    outcome = "stale_generation" if persisted is False else "persist_failed"
                    _telemetry(outcome, messages, tokens_after=_tokens_before)
                    return messages
                self._reset_micro_failure_tracking()
                # Publish the copied marker only after the commit succeeds.
                messages[:] = candidate
            outcome = "defrag" if defragged else "defrag_failed"
            _telemetry(outcome, messages, tokens_after=estimate_messages_tokens_rough(messages))
            return messages

        # Cumulative iff it subsumes an earlier marker; captured before summarizing.
        _cumulative = bool(self._micro_compact_rolling_summary.strip())

        exchange_text = self._serialize_for_summary(messages[exchange_start:exchange_end])
        _exchange_tokens = estimate_tokens_rough(exchange_text)
        self._micro_language_ref = self._micro_language_reference(messages)
        updated_summary = self._micro_summarize_one(exchange_text)
        if updated_summary is None:
            _outcome = self._record_micro_failure(exchange_start, exchange_end)
            _telemetry(_outcome, messages, tokens_after=_tokens_before, exchange_tokens=_exchange_tokens)
            return messages

        updated_summary = _cc()._redact_compaction_text(updated_summary)
        self._micro_compact_rolling_summary = updated_summary
        self._micro_compact_cursor = exchange_end

        result = self._splice_micro_compact_result(messages, exchange_start, exchange_end, supersede=_cumulative)
        persisted = self._sync_micro_compact_to_db(result, held=_held, start_watermark=_start_watermark)
        if not persisted:
            self._micro_compact_rolling_summary = _pre_summary
            self._micro_compact_cursor = _pre_cursor
            self._flush_scan_cursor_invalidated = _pre_flush_invalidated
            # Only a failed write is a retry strike; a stale generation belongs
            # to the winning writer and must remain a true no-op.
            if persisted is None:
                self._record_micro_failure(exchange_start, exchange_end)
            _telemetry(
                "stale_generation" if persisted is False else "persist_failed",
                messages, tokens_after=_tokens_before, exchange_tokens=_exchange_tokens,
            )
            return messages
        self._reset_micro_failure_tracking()
        self._micro_compact_cursor = self._cursor_after_splice(result, exchange_start + 1)
        _telemetry(
            "absorbed", result, tokens_after=estimate_messages_tokens_rough(result), exchange_tokens=_exchange_tokens,
        )
        return result

    def _record_micro_failure(self, exchange_start: int, exchange_end: int) -> str:
        """Count a summarize failure at this cursor; skip the exchange after too many in a row."""
        # Track consecutive failures at the same cursor to avoid busy-looping every turn.
        same_cursor = exchange_start == self._micro_compact_last_failure_cursor
        self._micro_compact_consecutive_failures = self._micro_compact_consecutive_failures + 1 if same_cursor else 1
        self._micro_compact_last_failure_cursor = exchange_start
        if self._micro_compact_consecutive_failures < _cc()._MICRO_COMPACT_MAX_CONSECUTIVE_FAILURES:
            return "summarize_failed"
        logger.info(
            "Micro-compaction: skipping exchange at cursor %d after %d consecutive failures",
            exchange_start, self._micro_compact_consecutive_failures,
        )
        # Skip the stuck exchange; it stays in the transcript for batch compression/defrag.
        self._micro_compact_cursor = exchange_end
        self._reset_micro_failure_tracking()
        return "exchange_skipped"

    def _next_exchange(self, messages: list[dict[str, Any]]) -> Optional[tuple[int, int]]:
        """The next un-absorbed exchange inside the compressible window, or None."""
        compress_start = self._align_boundary_forward(messages, self._protect_head_size(messages))
        compress_end = self._find_tail_cut_by_tokens(messages, compress_start, allow_split_turn=False)
        if compress_start >= compress_end:
            return None
        cursor = self._resolve_compact_cursor(messages, compress_start, compress_end)
        return None if cursor >= compress_end else self._find_one_exchange(messages, cursor, compress_end)

    @staticmethod
    def _rolling_summary_from_marker(content: Any) -> str:
        """Recover the rolling-summary text from a summary marker (resume rehydration)."""
        cc = _cc()
        if not isinstance(content, str) or not content.strip():
            return ""
        # rfind: SUMMARY_PREFIX itself mentions the heading, so the first hit is in the preamble.
        idx = content.rfind(cc.HISTORICAL_TASK_HEADING)
        body = content[idx + len(cc.HISTORICAL_TASK_HEADING):] if idx != -1 else content
        end = body.find(cc._SUMMARY_END_MARKER)
        return (body[:end] if end != -1 else body).strip()

    def _cursor_after_splice(self, result: list[dict[str, Any]], fallback: int) -> int:
        """Cursor position just past the summary marker in *result*. Must derive from the SPLICED
        list: a splice collapses several rows into one marker (and may drop a superseded one), so
        pre-splice indices land inside a later exchange and silently skip it."""
        return next((idx + 1 for idx in range(len(result) - 1, -1, -1) if _is_summary_marker(result[idx])), fallback)

    def _emit_micro_compaction_telemetry(
        self, *, outcome: str, messages_before: int, messages_after: int, tokens_before: int | None,
        tokens_after: int | None, exchange_tokens: int | None = None, duration_ms: int | None = None,
        turn_session_id: str | None = None,
    ) -> None:
        """Emit one content-free JSON log line for a micro-compaction pass.
        ``tokens_delta`` < 0 means the pass shrank the transcript; ``*_total`` fields accumulate."""
        try:
            delta = tokens_after - tokens_before if tokens_before is not None and tokens_after is not None else None
            self._micro_compact_tokens_saved_total -= delta or 0
            self._micro_compact_passes += 1
            # Cached reads only: the lazy properties can fire a synchronous /models probe.
            # The ``threshold_tokens`` / ``context_length`` properties resolve lazily and can fire a
            # synchronous /models probe on first access (#32221) — telemetry must never be the thing that
            # blocks a turn. Unresolved simply reports null.
            threshold = self._threshold_tokens
            has_occupancy = threshold and tokens_after is not None and threshold > 0
            occupancy = round(tokens_after / threshold * 100, 1) if has_occupancy else None
            payload = {
                "event": "micro_compaction", "session_id": getattr(self, "_session_id", "") or "", "outcome": outcome,
                "messages_before": messages_before, "messages_after": messages_after,
                "tokens_before": _safe_int(tokens_before), "tokens_after": _safe_int(tokens_after),
                "tokens_delta": _safe_int(delta), "exchange_tokens": _safe_int(exchange_tokens),
                "rolling_summary_tokens": estimate_tokens_rough(self._micro_compact_rolling_summary),
                "cursor": _safe_int(self._micro_compact_cursor), "passes_total": self._micro_compact_passes,
                "tokens_saved_total": self._micro_compact_tokens_saved_total, "duration_ms": _safe_int(duration_ms),
                # Headroom: how full the window is being kept.
                "threshold_tokens": _safe_int(threshold), "context_limit": _safe_int(self._resolved_context_length),
                "occupancy_pct": occupancy, "main_model": self.model or "", "aux_model": self.summary_model or "",
            }
            logger.info("micro compaction telemetry: %s", json.dumps(payload, sort_keys=True, separators=(",", ":")))
            publish_micro(payload, turn_session_id=turn_session_id)
        except Exception as exc:
            logger.debug("failed to emit micro-compaction telemetry: %s", exc)

    def _micro_start_watermark(self, held: list[dict[str, Any]]) -> tuple[Optional[str], Optional[int]]:
        """``(skip_outcome, watermark)`` taken before a pass's slow step; *skip_outcome* is the telemetry
        label of a pass that must not run, or None.

        A store with no watermark API runs the pass with ``(None, None)``: the commit keeps today's
        archive-everything behaviour. ``watermark_unavailable`` when the read itself raised — that must
        NOT collapse into the same None, because None means "archive every active row", the very loss
        this watermark exists to prevent. ``stale_generation`` when *held* is no longer the session's live
        generation (another compaction already committed): this pass holds no compression lease, so
        publishing would leave two generations live. The commit re-checks, since a compaction can also
        land during the summary call.
        """
        session_db, session_id = getattr(self, "_session_db", None), getattr(self, "_session_id", "")
        store = self._store_interface()
        watermark_of = getattr(session_db, "get_active_message_watermark", None)
        if not session_id or (store is None and not callable(watermark_of)):
            return None, None
        try:
            if store is not None:
                watermark = int(store.messages.active_watermark(session_id).last_active or 0)
            else:
                assert callable(watermark_of)
                watermark = watermark_of(session_id)
            _cc()._archive_watermark_for(session_db, session_id, held, watermark, persistence=store)
        except _cc().StaleHeldHistory as exc:
            logger.info("micro-compaction: skipping this pass, %s", exc)
            return "stale_generation", None
        except Exception as exc:
            logger.info("micro-compaction: watermark read failed, skipping this pass: %s", exc)
            return "watermark_unavailable", None
        return None, watermark

    def _sync_micro_compact_to_db(
        self, compacted_messages: list[dict[str, Any]], *, held: Optional[list[dict[str, Any]]] = None,
        start_watermark: Optional[int] = None,
    ) -> Optional[bool]:
        """Persist the micro-compacted set to the session DB atomically and stamp rows persisted.
        Without this the old exchange rows stay ``active=1`` and a resume double-loads both the
        summary and the originals. True means committed (or no DB binding), False means stale
        generation, and None means write failure. Both non-success outcomes discard the pass;
        only write failure counts toward the existing retry guard."""
        session_db, session_id = getattr(self, "_session_db", None), getattr(self, "_session_id", "")
        if not session_db or not session_id:
            return True
        from persistence.core.errors import HeldRowRewritten
        try:
            # Micro-compaction is prefix + marker + suffix, not a contiguous tail. Identify the exact
            # byte-identical originals by their persistence marker; the state transaction resolves each
            # one by row id or durable identity+timestamp. In-place mutations deliberately pop
            # _DB_PERSISTED_MARKER, and the fresh summary marker never has one. A positional tail_count
            # can otherwise classify the summarized assistant/tool rows as rewind-only (#118481).
            carried_messages = [
                message for message in compacted_messages
                if isinstance(message, dict) and message.get(_cc()._DB_PERSISTED_MARKER)
            ]
            from agent.conversation_compression_archive import commit_compaction, coverage_for_commit
            store = self._store_interface()
            watermark = None
            covered_ids = unresolved_held = None
            if held is not None and start_watermark is not None:
                watermark = _cc()._archive_watermark_for(
                    session_db, session_id, held, start_watermark, persistence=store)
                covered_ids, unresolved_held = coverage_for_commit(session_db, session_id, held, persistence=store)
            commit_compaction(
                session_db, store, session_id, compacted_messages, carried_messages=carried_messages,
                watermark=watermark, covered_ids=covered_ids, unresolved_held=unresolved_held,
                held_for_cas=held)
            # Shared post-commit stamp site with batch commit and proactive prune.
            # See #98450.
            _cc().stamp_db_persisted_markers(compacted_messages)
            return True
        except _cc().StaleHeldHistory as exc:
            # Another compaction committed during the summary call. Nothing is written: the store already
            # holds the winning generation. The caller discards the pass (original list, pre-pass cursor
            # and summary); otherwise finalize_turn would append the unmarked summary row beside the winner.
            logger.info("Micro-compaction commit skipped, %s", exc)
            return False
        except HeldRowRewritten as exc:
            # The in-transaction CAS fence tripped: a held row changed between the precheck and the
            # commit. Same disposition as a stale generation — nothing written, the pass is discarded.
            logger.info("Micro-compaction commit skipped, %s", exc)
            return False
        except Exception:
            logger.info(
                "Micro-compaction DB sync failed — keeping the pre-splice "
                "transcript rather than publishing an unsynced list"
            )
            return None

    def _splice_micro_compact_result(
        self, messages: list[dict[str, Any]], splice_start: int, splice_end: int, supersede: bool = True,
    ) -> list[dict[str, Any]]:
        """Replace *messages[splice_start:splice_end]* with an assistant-role summary marker.
        Merges user turns left adjacent by a superseded marker so the result is alternation-valid."""
        summary_text = self._micro_compact_rolling_summary
        if not summary_text.strip():
            return messages

        summary_msg = {
            "role": "assistant", "content": self._render_micro_marker_content(summary_text),
            COMPRESSED_SUMMARY_METADATA_KEY: True,
            # Micro marker: eligible for supersede/defrag; batch markers never carry this key.
            MICRO_COMPACT_MARKER_KEY: True,
            # Micro markers absorb only assistant/tool content; user turns stay in the transcript.
            COMPRESSED_SUMMARY_HAS_USER_TURN_KEY: False,
        }
        # The marker carries the requirement of the rows it absorbs, earlier markers included.
        stamp_data_use(summary_msg, sorted(data_use_requirement(
            [*messages[splice_start:splice_end], *(m for m in messages if _is_micro_marker(m))])))
        result = messages[:splice_start] + [summary_msg] + messages[splice_end:]

        # Cumulative summary: keep only the newest marker. Drop an older one only if supersede AND
        # it has MICRO_COMPACT_MARKER_KEY (provably absorbed); a batch marker holds MORE history.
        stale = [i for i, m in enumerate(result) if _is_micro_marker(m)][:-1] if supersede else []
        if stale:
            result = self._merge_adjacent_user_turns([m for i, m in enumerate(result) if i not in stale])

        # Deliberately no _strip_persistence_markers: micro archives in place under the same session
        # id, so stamps stay accurate and a failed archive keeps the append-only flush idempotent.
        return result

    @staticmethod
    def _render_micro_marker_content(summary_text: str) -> str:
        """Assemble the marker content wrapper around *summary_text*."""
        cc = _cc()
        return f"{cc.SUMMARY_PREFIX}\n\n{cc.HISTORICAL_TASK_HEADING}\n{summary_text.strip()}\n\n{cc._SUMMARY_END_MARKER}"

    def _merge_adjacent_user_turns(self, result: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Merge consecutive plain-text real user turns left by a supersede. Same ``\\n\\n`` join as
        ``repair_message_sequence`` pass 2, done here so the marker and cursor are never collateral
        damage of the downstream repair. Lists untouched."""
        from session_rules.turns import drop_stale_api_content

        def _plain_user(m: Any) -> bool:
            return (
                isinstance(m, dict) and m.get("role") == "user" and not _is_summary_marker(m)
                and isinstance(m.get("content"), str)
            )

        merged: list[dict[str, Any]] = []
        for msg in result:
            prev = merged[-1] if merged else None
            if isinstance(prev, dict) and _plain_user(msg) and _plain_user(prev):
                # This is still an uncommitted candidate. Preserve the held row
                # for failure rollback and the DB's generation/coverage checks.
                prev = dict(prev)
                merged[-1] = prev
                prev["content"] = "\n\n".join(c for c in (prev["content"], msg["content"]) if c)
                drop_stale_api_content(prev)  # merged content invalidates the api_content sidecar
                # The originals stay in display history as compacted rows; showing the join too
                # would paint every merged input twice on resume.
                prev["display_metadata"] = {**(prev.get("display_metadata") or {}),
                                            MODEL_ONLY_DISPLAY_METADATA_KEY: True}
                # The merge rewrites a live dict that may carry _db_persisted: pop the stamp
                # and flag the finalizer to invalidate the bounded flush-scan cursor, or the
                # merged text is identity-skipped and never reaches state.db. Same contract
                # as the defrag rewrite site above.
                prev.pop(_cc()._DB_PERSISTED_MARKER, None)
                self._flush_scan_cursor_invalidated = True
                record_absorbed_message(prev, msg)  # merge witness: prev keeps its uid, records msg's
            else:
                merged.append(msg)
        return merged
