"""Display and heartbeat phase of the request-local streaming monitor.

Also holds the stale-kill follow-up (re-arm, abandon a wedged worker, stop claiming liveness
for a wedged inline call), the shared "no visible text was delivered" check
(``_forget_invisible_deltas``) used by the error and abandon paths, the non-streaming
unmask probe the error path reissues once the failed attempt's receipt is booked, and the
caller-owned usage receipts of attempts (and probe replies) the loop never receives.
"""

import contextlib
import logging
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

from agent import chat_completion_wait_notice as wn
from agent.message_sanitization import normalize_finish_reason
from agent.process_transport import is_local_server
from agent.proxy_bypass import is_loopback_host
from agent.sleep_clock import SleepWatch
from agent.stream_max_lifetime import StreamLifetime, StreamLifetimeExceeded, resolve_stream_max_lifetime
from agent.stream_single_writer import AttemptState, admit_attempt_headers, attempt_still_admitted, claim_replay_writer, claim_writer_for_attempt, stream_writer_is_current, supersede_stream_writer
from agent.usage_pricing import has_chat_usage_counts
from hermes_constants import PARTIAL_STREAM_STUB_ID
logger = logging.getLogger(__name__)

# Kills of one dispatched attempt whose worker never unwinds before the monitor gives up on it.
_STALE_ABANDON_KILLS = 3


@dataclass(frozen=True)
class ProbeReceiptKey:
    """Held-receipt key of the unmask probe's reply. Never equal to an int stream-attempt id;
    ``attempt`` is the failed attempt that triggered the probe, kept across a caller handoff."""
    attempt: int


ReceiptKey = int | ProbeReceiptKey


def _cch():
    """The helpers module, read at call time (it imports this one): its functions stay the patch targets."""
    from agent import chat_completion_helpers
    return chat_completion_helpers


class StreamingWaitMonitor:
    # Request state the host (``_StreamingCall``) owns and the monitor's kill/abort paths read.
    agent: Any
    api_kwargs: dict
    clients: Any
    worker: Any
    deltas_were_sent: dict
    stream_attempt_lock: Any
    stream_attempt_state: AttemptState
    _attempt_stream_response: Any
    _monitor_interrupted: dict
    _request_cancelled: dict
    _stale_counted_attempts: set
    result: dict
    _quiet: Any
    _request_route: tuple
    _receipt_task: str
    _receipt_lock: Any
    _ledger_closed: bool
    _booked_attempts: set
    last_chunk_time: dict
    _owned_receipts: dict
    _probe_receipt_key: ProbeReceiptKey | None = None  # set once the unmask probe is decided
    # Stale-kill bookkeeping: consecutive kills of the SAME dispatched attempt, and the error
    # that ends a call whose worker those kills could not unwind.
    _last_killed_attempt = 0
    _same_attempt_kills = 0
    _abandon_error = None
    # Inline call wedged past the limit: the stale-timer re-arm time after which activity touches
    # are withheld (None = claim liveness as usual). A real chunk after it lifts the hold.
    _liveness_withheld_at = None
    _lifetime = StreamLifetime(0.0)  # opt-in agent.stream_max_lifetime; real clock set when the monitor starts
    _lifetime_kill = None  # (attempt id, elapsed s) of the latest cap kill
    _released_attempt = 0  # attempt currently sleeping in interruptible retry backoff (_wait_stream_retry_backoff)

    # ── caller-owned receipts for metered attempts the loop never receives ──

    def _hold_receipt(self, key: ReceiptKey, trailer: Any) -> None:
        """Worker side: queue a completed metered attempt for the OWNER thread to book. Never
        touches the ledger itself; after ``run()`` closed the ledger a late worker's receipt is
        dropped rather than mutating a later turn."""
        if self._request_route[1] == "moa" or not has_chat_usage_counts(getattr(trailer, "usage", None)):
            return
        duration = time.time() - float((self.clients.diag or {}).get("started_at") or time.time())
        with self._receipt_lock:
            if self._ledger_closed:
                logger.info("Dropping usage receipt of attempt %s: request already finished.", key)
                return
            self._owned_receipts[key] = (trailer, duration)

    def _refresh_held_receipt(self, attempt_id: int, chunk: Any, *, active: bool, progress: bool) -> Any:
        """Hold and return a final receipt: metered trailer or finished choice, then later metered choices.
        Only a live attempt's non-progress chunk can carry one."""
        if not active or progress:
            return None
        choices, usage = getattr(chunk, "choices", None), getattr(chunk, "usage", None)
        if not has_chat_usage_counts(usage) or getattr(chunk, "error_type", None) or getattr(chunk, "error_message", None):
            return None  # counts-less or malformed usage, or an error frame: its finish reason is never read
        reason = normalize_finish_reason(getattr(choices[0], "finish_reason", None)) if isinstance(choices, list) and choices else None
        ended = reason.strip() not in ("", "null", "none") if isinstance(reason, str) else bool(reason)  # null-likes are interim
        if choices != [] and not (isinstance(choices, list) and choices and (attempt_id in self._owned_receipts or ended)):
            return None  # an interim snapshot, or a choices value that is not a list
        self._hold_receipt(attempt_id, chunk)
        return usage

    def _release_returned_receipts(self, response: Any) -> None:
        """Caller side, under ``_receipt_lock``: the outer loop books returned replies itself, so
        its held receipt is dropped here — EXCEPT a partial-delivery stub with an unbooked held
        receipt, which stays held for ``_book_owned_receipts()`` under the immutable dispatch
        route/task and is stamped with the private sentinel so outer accounting is a no-op
        while ``response.usage`` stays intact for truncation headroom checks."""
        current = self.stream_attempt_state["current"]
        if (
            getattr(response, "id", None) == PARTIAL_STREAM_STUB_ID
            and current in self._owned_receipts
            and current not in self._booked_attempts
        ):
            from agent.turn_usage import _USAGE_ALREADY_SETTLED_SENTINEL
            response._usage_already_settled = _USAGE_ALREADY_SETTLED_SENTINEL
            if getattr(response, "usage", None) is None:
                response.usage = self._owned_receipts[current][0].usage
        else:
            self._owned_receipts.pop(current, None)
        probe_key = self._probe_receipt_key
        held_probe = self._owned_receipts.get(probe_key)
        if held_probe is not None and held_probe[0] is response:
            del self._owned_receipts[probe_key]

    def _book_owned_receipts(self) -> None:
        """Owner side (caller thread): book every held receipt exactly once, priced and queued
        under the route/task captured at construction, not the live (possibly switched) agent."""
        while True:
            with self._receipt_lock:
                pending = [(i, *r) for i, r in self._owned_receipts.items() if i not in self._booked_attempts]
                self._owned_receipts.clear()
                self._booked_attempts.update(r[0] for r in pending)
            if not pending:
                return
            from agent.prompt_cache_clock import requested_cache_tier
            from agent.turn_usage import record_response_usage
            route = self._request_route
            write_tier = (
                requested_cache_tier(self.api_kwargs, provider=route[1], base_url=route[2],
                                     api_mode=route[3], model=route[0])
                if route is not None else None
            )
            for _key, trailer, duration in pending:
                try:
                    record_response_usage(self.agent, trailer, messages=[], api_call_count=0,
                        api_duration=duration, compression_attempts=0, max_compression_attempts=0,
                        accepted=False, receipt_route=route, receipt_task=self._receipt_task,
                        receipt_write_tier=write_tier)
                except Exception:
                    logger.debug("Booking a discarded stream usage receipt failed", exc_info=True)

    def _has_held_receipt(self) -> bool:
        with self._receipt_lock:
            return any(i not in self._booked_attempts for i in self._owned_receipts)

    def _claims_liveness(self) -> bool:
        since = self._liveness_withheld_at
        return since is None or self.last_chunk_time["t"] > since

    def _rearm_or_abandon_after_kill(self, elapsed: float, attempt: int | None = None) -> None:
        """After a stale kill: re-arm the stale timer and announce the reconnect, unless the
        kill bookkeeping gave up on a wedged attempt (see ``_note_attempt_kill``)."""
        with self.stream_attempt_lock:  # ty: ignore[missing-attribute]
            if attempt is None or int(self.stream_attempt_state["current"]) == attempt:  # ty: ignore[missing-attribute]
                self.last_chunk_time["t"] = self._lifetime.started = time.time()  # ty: ignore[missing-attribute]
        if self._note_attempt_kill(elapsed, "stale", attempt=attempt):
            return
        if self._claims_liveness():  # the reconnect notice touches activity too (_emit_wait_notice)
            self.agent._emit_diagnostic_wait(f"⚠ no output from provider for {int(elapsed)}s — reconnecting...")
            self.agent._touch_activity(f"stale stream detected after {int(elapsed)}s, reconnecting")

    def _note_attempt_kill(self, elapsed: float, kind: str, attempt: int | None = None) -> bool:
        """Count a stale or ``stream_max_lifetime`` kill of the current attempt. Once the same
        dispatched attempt has been killed ``_STALE_ABANDON_KILLS`` times without unwinding,
        the request is parked where a socket shutdown cannot reach it, and re-killing it every
        window would stall the turn forever: a worker thread is abandoned (returns True); an
        inline call (cron, delegated children) runs on the caller's thread and cannot be, so
        the monitor stops touching activity and the owner's inactivity watchdog ends it."""
        if attempt is None:
            with self.stream_attempt_lock:
                attempt = int(self.stream_attempt_state["current"])
        if attempt == self._released_attempt:  # retry backoff: only set during _wait_stream_retry_backoff
            return False
        rekill = bool(attempt) and attempt == self._last_killed_attempt
        self._last_killed_attempt = attempt
        self._same_attempt_kills = self._same_attempt_kills + 1 if rekill else 1
        if not rekill:
            self._liveness_withheld_at = None
        if not attempt or self._same_attempt_kills < _STALE_ABANDON_KILLS:
            return False
        if self.worker is not None:
            return self._abandon_wedged_worker(elapsed, attempt, kind)
        if self._liveness_withheld_at is None:
            logger.error(
                "Inline streaming call did not unwind after %d %s kills of attempt %s; no longer "
                "reporting it as active, so the inactivity watchdog can end it. model=%s",
                self._same_attempt_kills, kind, attempt, self.api_kwargs.get("model", "unknown"))
        self._liveness_withheld_at = self.last_chunk_time["t"]
        return False

    def _writer_owned(self) -> bool:
        tok = getattr(self, "_writer_token", None)
        return True if not isinstance(tok, int) else stream_writer_is_current(self.agent, tok)  # ty: ignore[missing-attribute]

    def _writer_owned_or_self_cancelled(self) -> bool:
        """True while this attempt still owns the writer OR was cancelled by our own watchdog with
        no replacement writer installed (synchronized with _cancel_warning_token publication)."""
        if self._writer_owned():
            return True
        with self.stream_attempt_lock:  # ty: ignore[missing-attribute]
            cancel_tok = getattr(self, "_cancel_warning_token", None)
        return isinstance(cancel_tok, int) and stream_writer_is_current(self.agent, cancel_tok)  # ty: ignore[missing-attribute]

    def _explicit_pinned_token(self) -> int | None:
        """Return an explicit writer token (positive or REFUSED_WRITER_TOKEN), else None for unfenced 0/None."""
        tok = getattr(self, "_writer_token", None)
        return tok if isinstance(tok, int) and tok != 0 else None

    def _deliver_suppressed_clean(self, cb: object, clean: str) -> None:
        """Deliver scrubbed tool-turn text, keeping attempt-local receipt independent of reentrant claims."""
        pinned = self._explicit_pinned_token()
        def _run() -> None:
            cb(clean)  # ty: ignore[call-non-callable]
            self.__dict__.setdefault("_delivered_text_parts", []).append(clean)
            self.deltas_were_sent["yes"] = True  # ty: ignore[missing-attribute]
            if pinned is not None:
                self.agent._record_streamed_assistant_text(clean, pinned_token=pinned)  # ty: ignore[missing-attribute]
            else:
                self.agent._record_streamed_assistant_text(clean)  # ty: ignore[missing-attribute]
        self._quiet(_run)  # ty: ignore[missing-attribute]

    def _capture_streamed_cursor(self) -> tuple[str, object, int]:
        """O(1) pre-emit cursor: pins this attempt's own parts list so a replacement writer's
        fresh list is never read, and avoids joining _current_streamed_assistant_text per token."""
        parts = getattr(self.agent, "_streamed_assistant_text_parts", None)  # ty: ignore[missing-attribute]
        if isinstance(parts, list):
            return ("parts", parts, len(parts))
        return ("str", None, len(getattr(self.agent, "_current_streamed_assistant_text", "") or ""))  # ty: ignore[missing-attribute]

    def _record_delivered_part(self, delivered: object, cursor: tuple[str, object, int]) -> None:
        """Record attempt-local visible text (handling both modern str and legacy None return contracts)."""
        if isinstance(delivered, str):
            if delivered:
                self.__dict__.setdefault("_delivered_text_parts", []).append(delivered)
            return
        if delivered is None:
            kind, container, start = cursor
            if kind == "parts" and isinstance(container, list):
                added = "".join(p for p in container[start:] if isinstance(p, str))
                if not added:
                    cur = getattr(self.agent, "_streamed_assistant_text_parts", None)  # ty: ignore[missing-attribute]
                    if isinstance(cur, list) and cur is not container and self._writer_owned_or_self_cancelled():
                        full = "".join(p for p in cur if isinstance(p, str))
                        pre = "".join(p for p in container[:start] if isinstance(p, str))
                        added = full.removeprefix(pre)
            else:
                after = getattr(self.agent, "_current_streamed_assistant_text", "") or ""  # ty: ignore[missing-attribute]
                added = (after[start:] if len(after) > start else "") if self._writer_owned_or_self_cancelled() else ""
            if added:
                self.__dict__.setdefault("_delivered_text_parts", []).append(added)

    def _delivered_visible_text(self) -> str:
        parts = getattr(self, "_delivered_text_parts", None)
        return "".join(parts).strip() if parts is not None else (getattr(self.agent, "_current_streamed_assistant_text", "") or "").strip()  # ty: ignore[missing-attribute]

    def _visible_text_delivered(self) -> bool:
        return bool(self._delivered_visible_text())

    def _reset_attempt_delivery_tracking(self, *, discard_pending: bool = False) -> None:
        """Reset shared stream delivery tracking only while THIS attempt still owns the writer."""
        pinned = self._explicit_pinned_token()
        if pinned is not None:
            self._quiet(lambda: self.agent._reset_stream_delivery_tracking(discard_pending=discard_pending, pinned_token=pinned))  # ty: ignore[missing-attribute]
        elif self._writer_owned():
            self._quiet(lambda: self.agent._reset_stream_delivery_tracking(discard_pending=discard_pending))  # ty: ignore[missing-attribute]

    def _drain_reconnect_marker(self, stream_attempt_id: int | None = None) -> None:
        marker = getattr(self, "_pending_reconnect_marker", None)
        if marker and attempt_still_admitted(self, stream_attempt_id) and self._writer_still_current("stream reconnect marker"):  # ty: ignore[missing-attribute]
            self._pending_reconnect_marker = None
            # Preserve attempt -> writer lock order (same order as _cancel_current_stream_attempt).
            with admit_attempt_headers(self, stream_attempt_id) as admitted:
                if not admitted:
                    return
                wlock = getattr(self.agent, "_stream_writer_lock", None)
                if wlock is not None:
                    with wlock:
                        if not self._writer_owned():
                            return
                        self.agent._stream_needs_break = True  # ty: ignore[missing-attribute]
                else:
                    if not self._writer_owned():
                        return
                    self.agent._stream_needs_break = True  # ty: ignore[missing-attribute]
            self._quiet(self.agent._fire_stream_delta, marker.lstrip("\n"))  # ty: ignore[missing-attribute]
            if attempt_still_admitted(self, stream_attempt_id) and self._writer_owned():
                self._reset_attempt_delivery_tracking()

    def _claim_attempt_writer(self, stream_attempt_id: int | None) -> None:
        self._writer_token = claim_writer_for_attempt(self, stream_attempt_id)
        self._drain_reconnect_marker(stream_attempt_id)

    def _reconcile_interrupted_receipt(self) -> None:
        """Reconcile attempt-local accepted text into the shared interrupt transcript ONLY when
        authorized by a genuine /stop interrupt and our cancellation token still owns the response
        slate (no replacement writer has claimed since). Watchdog abandonment never sets this."""
        if not getattr(self, "_interrupt_reconcile_authorized", False):
            return
        receipt = self._delivered_visible_text()
        if not receipt:
            return
        attempt_lock = getattr(self, "stream_attempt_lock", None) or contextlib.nullcontext()
        with attempt_lock:
            cancel_tok = getattr(self, "_cancel_warning_token", None)
        if not cancel_tok:
            return
        wlock = getattr(self.agent, "_stream_writer_lock", None) or contextlib.nullcontext()
        with wlock:
            if getattr(self.agent, "_stream_writer_token", 0) != cancel_tok:
                return
            current = (getattr(self.agent, "_current_streamed_assistant_text", "") or "").strip()
            if not current or (len(receipt) > len(current) and receipt.startswith(current)):
                self.agent._streamed_assistant_text_parts = [receipt]

    def _emit_stream_text_delta(self, text: str, *, set_deltas_on_emit: bool = False) -> None:
        """Emit visible stream text with immediate attempt-local receipt publication on first sink accept."""
        cursor = self._capture_streamed_cursor()
        recorded = [False]
        tls = getattr(self.agent, "_stream_writer_tls", None)
        prev = getattr(tls, "on_delivered", None) if tls is not None else None

        def _on_first_sink(part: str) -> None:
            if not recorded[0]:
                recorded[0] = True
                if part:
                    self.__dict__.setdefault("_delivered_text_parts", []).append(part)
                self.deltas_were_sent["yes"] = True

        if tls is not None:
            tls.on_delivered = _on_first_sink
        try:
            delivered = self.agent._fire_stream_delta(text)
        finally:
            if tls is not None:
                tls.on_delivered = prev
        if not recorded[0]:
            self._record_delivered_part(delivered, cursor)
            if set_deltas_on_emit or delivered or self._visible_text_delivered():
                self.deltas_were_sent["yes"] = True
        elif set_deltas_on_emit:
            self.deltas_were_sent["yes"] = True

    def _replay_final_response(self, final_response: Any, stream_attempt_id: int | None = None) -> Any:
        """Replay a completed chat-completions response's reasoning/content as deltas (when admitted)."""
        if stream_attempt_id is None:
            stream_attempt_id = getattr(self, "_replay_attempt_id", None)
        choices = final_response.choices
        message = getattr(choices[0] if isinstance(choices, (list, tuple)) and choices else None, "message", None)
        if message is not None and claim_replay_writer(self, stream_attempt_id):  # refused: receipt only, no display
            self._drain_reconnect_marker(stream_attempt_id)
            reasoning_text = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
            if reasoning_text is None and isinstance(getattr(message, "model_extra", None), dict):
                reasoning_text = message.model_extra.get("reasoning_content") or message.model_extra.get("reasoning")
            content = getattr(message, "content", None)
            for fire, text in (("_fire_reasoning_delta", reasoning_text), ("_fire_stream_delta", content)):
                if not isinstance(text, str) or not text or not attempt_still_admitted(self, stream_attempt_id):
                    continue
                self._fire_first_delta()  # ty: ignore[missing-attribute]
                if attempt_still_admitted(self, stream_attempt_id):
                    if fire == "_fire_stream_delta":
                        self._emit_stream_text_delta(text)
                    else:
                        getattr(self.agent, fire)(text)
        return final_response

    def _forget_invisible_deltas(self, exc: Exception) -> bool:
        """Deltas fired but nothing visible reached a consumer (whitespace/think-only deltas,
        or no display consumer at all) and no tool call is in flight: from the user's and the
        model's point of view NOTHING was delivered. The "partial delivery" stub would be
        EMPTY and the loop would ask the model to continue from nowhere, so it repeats the
        lost step (#112419). Reset delivery so the failure is handled as undelivered (retry
        the unchanged request) instead. Returns whether a partial tool call is in flight."""
        tool_in_flight = bool(self.result.get("partial_tool_names")) or self.provider_tool_in_flight["yes"]
        if self.deltas_were_sent["yes"] and not tool_in_flight and not self._visible_text_delivered():
            logging.getLogger("agent.chat_completion_helpers").warning(
                "Stream died after deltas but before any visible text was delivered (0 chars, "
                "no tool call in flight); treating as an undelivered stream failure: %s", exc)
            self._reset_attempt_delivery_tracking(discard_pending=True)
            self._delivered_text_parts = []
            self.deltas_were_sent["yes"] = False
            self.first_delta_fired["done"] = False
        return tool_in_flight

    def _issue_unmask_probe(self, e: Exception, stream_attempt_id: int | None = None) -> bool:
        """Send the non-streaming probe for a pre-delta stream 5xx (gates and booking: the
        host's ``_unmask_server_error_with_nonstreaming``). The stale check is suspended for
        the provider probe only (the probe has its own watchdog); on return, both stale and
        lifetime clocks are rebased atomically so replay has a fresh, finite watchdog budget.
        True = handled; False = propagate ``e``."""
        h = _cch()
        if self._request_cancelled["value"] or self.agent._interrupt_requested:
            raise InterruptedError("Agent interrupted before stream unmask probe")
        if self._route_switched_under_request():  # ty: ignore[missing-attribute]
            return False
        probe_kwargs = {k: v for k, v in self.api_kwargs.items() if k not in ("stream", "stream_options")}
        stale_timeout = self._stream_stale_timeout
        stamped = {"done": False}
        held = {"done": False}
        retired = {"done": False}

        def _stamp() -> None:
            if not stamped["done"]:
                self.agent._stream_5xx_probe_ts = time.monotonic()
                stamped["done"] = True

        def _before_dispatch(commit: bool) -> None:
            if retired["done"]:
                raise TimeoutError("Stream unmask probe retired before provider send")
            if self._request_cancelled["value"] or self.agent._interrupt_requested:
                raise InterruptedError("Agent interrupted before stream unmask probe")
            if self._route_switched_under_request():  # ty: ignore[missing-attribute]
                raise h._RouteSwitchedRetryAbort(e)
            if commit:
                _stamp()

        def _after_response(probe_resp) -> None:
            if self._probe_receipt_key is not None and not held["done"]:
                self._hold_receipt(self._probe_receipt_key, probe_resp)
                held["done"] = True

        guard_tok = h._NONSTREAM_DISPATCH_HOOKS.set((_before_dispatch, _after_response))
        attempt_lock = getattr(self, "stream_attempt_lock", None) or contextlib.nullcontext()
        with attempt_lock:
            self._probe_in_flight = True
            self._stream_stale_timeout = float("inf")  # no chunks arrive during the provider probe
        try:
            probe = h.interruptible_api_call(self.agent, probe_kwargs)
            _stamp()
        except h._RouteSwitchedRetryAbort:
            return False
        except (KeyboardInterrupt, InterruptedError):
            raise  # the outer handler routes user interrupts; never swallow them
        except Exception as probe_err:
            h.logger.debug("Non-streaming probe failed while diagnosing a streaming 5xx", exc_info=True)
            probe_status = h._extract_status_code(probe_err)
            if probe_status is not None and probe_status < 500:
                # The provider's REAL validation error beats the opaque 5xx.
                h.logger.info("Non-streaming unmask probe surfaced the underlying error: %s", probe_err)
                self.result["error"] = probe_err
                return True
            h.logger.info("Non-streaming unmask probe failed: %s", probe_err)
            return False
        finally:
            retired["done"] = True
            h._NONSTREAM_DISPATCH_HOOKS.reset(guard_tok)
            with attempt_lock:
                now = time.time()
                if isinstance(getattr(self, "last_chunk_time", None), dict):
                    self.last_chunk_time["t"] = now
                lt = getattr(self, "_lifetime", None)
                if lt is not None and getattr(lt, "started", None) is not None:
                    lt.started = now
                self._probe_in_flight = False
                self._stream_stale_timeout = stale_timeout
        # Hold the paid reply BEFORE the replay callbacks: an interrupt or failure there discards
        # it and the caller books it; ``run()`` drops the hold when it returns this reply.
        if self._probe_receipt_key is not None and not held["done"]:  # None on a partially built call
            self._hold_receipt(self._probe_receipt_key, probe)
            held["done"] = True
        if self._request_cancelled["value"] or self.agent._interrupt_requested:
            raise InterruptedError("Agent interrupted during stream unmask probe")
        h.logger.info("Streaming 5xx re-issued non-streaming successfully for %s/%s "
                      "(not latched: the 5xx may be transient).",
                      self.agent.provider or "unknown", self.agent.model or "unknown")
        self._quiet(self.agent._buffer_status,
                    "⚠  Streaming failed with a provider server error; the non-streaming retry succeeded.")
        try:
            # The failed attempt already emitted its terminal on_stream_end(finished=False),
            # so the recovered delivery opens and closes its OWN stream pair — consumers must
            # never see deltas after that error event.
            self._replay_attempt_id = stream_attempt_id
            h._with_stream_emitters(self.agent, lambda: self._replay_final_response(probe))  # ty: ignore[missing-attribute]
        except Exception as replay_err:
            # A response we cannot replay must not escape into _call()'s except block.
            h.logger.exception("Non-streaming unmask probe response could not be replayed: %s", replay_err)
            return False
        # The replay is display-only: the loop gets the probe object itself, the one its held
        # receipt names, so ``run()`` relinquishes that hold exactly when it returns this reply.
        self.result["response"] = probe
        return True

    def _abandon_wedged_worker(self, elapsed: float, attempt: int, kind: str) -> bool:
        """Like the /stop path, leave the (daemon) worker behind and end this call with a
        retryable timeout; ``run()`` discards anything the worker writes later."""
        with self.stream_attempt_lock:  # ty: ignore[missing-attribute]
            if int(self.stream_attempt_state["current"]) != attempt or attempt == self._released_attempt:  # ty: ignore[missing-attribute]
                return False
            self._request_cancelled["value"] = True  # ty: ignore[missing-attribute]
            self.stream_attempt_state["cancelled"].add(attempt)  # ty: ignore[missing-attribute]
            cancelled_token = self.stream_attempt_state.get("writer_tokens", {}).get(attempt)  # ty: ignore[missing-attribute]
            self._cancel_warning_token = supersede_stream_writer(self.agent, cancelled_token) or getattr(self, "_cancel_warning_token", None)  # ty: ignore[missing-attribute]
        logger.error(
            "Streaming worker did not unwind after %d %s kills of attempt %s (%.0fs); "
            "abandoning the request. model=%s", self._same_attempt_kills, kind, attempt, elapsed,
            self.api_kwargs.get("model", "unknown"))
        if kind == "stale":
            self._abandon_error = TimeoutError(
                f"Provider stream stalled: no chunks and the request worker did not unwind after "
                f"{self._same_attempt_kills} stale-stream kills; request abandoned.")
        else:  # the copy names the setting, like a cap kill that did unwind
            self._abandon_error = StreamLifetimeExceeded(elapsed, self._lifetime.cap)
        self._call_done.set()
        return True

    def _poll_local_load_notice(self, now: float) -> bool:
        """Managed local server: surface a cold model's weight-load progress
        instead of the 60s neutral "waiting on <model>" notice. Polled ~1s only while no
        REAL chunk arrived for 2s+ (never during healthy token flow); in-memory,
        no network. True while loading = heartbeat liveness, skip the rest of
        this iteration (the stale detector's local floor dwarfs any load)."""
        from agent.chat_completion_local import _managed_local_load_notice

        m = self._mon
        if self._show_prompt_progress(now):
            return True
        if now - self.last_chunk_time["t"] < 2.0 or now - m.last_load_poll < 1.0:
            return False
        m.last_load_poll = now
        _load_notice = _managed_local_load_notice(self.agent, self.api_kwargs)
        if _load_notice is not None:
            m.wait_notice_started_ts = None  # The local loader now owns the display.
            m.wait_notice.reset()
            self.agent._emit_wait_notice(_load_notice)
            self.agent._touch_activity("local model loading")
            m.load_notice_shown, m.load_notice_misses, m.last_heartbeat = True, 0, now  # loading IS liveness
            return True
        if m.load_notice_shown:
            # One missed sample is routine (probe timeout under load); clearing on it strobed the line.
            m.load_notice_misses += 1
            if m.load_notice_misses >= 3:
                m.load_notice_shown, m.load_notice_misses = False, 0
                self.agent._emit_wait_notice("")
        return False

    def _show_prompt_progress(self, now: float) -> bool:
        """Prompt progress straight from the stream's own progress chunks (llama-server with
        ``return_progress``), at most once a second until the first token. Clears the line
        when the first token arrives. True when it showed progress."""
        from agent.local_prompt_progress import prompt_progress_percent

        m = self._mon
        state = getattr(self, "prompt_progress", None)
        diag = getattr(getattr(self, "clients", None), "diag", None)
        first_token = isinstance(diag, dict) and bool(diag.get("first_chunk_at"))
        if not state or state["progress"] is None:
            return False
        if first_token:
            if m.load_notice_shown:
                m.load_notice_shown, m.load_notice_misses = False, 0
                self.agent._emit_wait_notice("")
            return False
        if now - state["t"] > 60.0 or now - m.last_load_poll < 1.0:
            return False
        m.last_load_poll = now
        percent = prompt_progress_percent(state["progress"])
        m.wait_notice_started_ts = None  # The prompt-progress line owns the display.
        m.wait_notice.reset()
        self.agent._emit_wait_notice(
            f"⚙ processing prompt — {percent}%" if percent is not None else "⚙ processing prompt")
        m.load_notice_shown, m.load_notice_misses, m.last_heartbeat = True, 0, now
        return True

    def _skip_sleep(self, slept: float) -> None:
        """The computer slept and froze this request with a server on the same machine: move the
        stall clock past the sleep, so the request gets its full patience again after wake. Never
        past now: a chunk can land between the sleep reading and this write."""
        if slept <= 0:
            return
        now = time.time()
        self.last_chunk_time["t"] = min(self.last_chunk_time["t"] + slept, now)
        self._mon.last_heartbeat = min(self._mon.last_heartbeat + slept, now)
        logger.info("Computer slept for %.0fs during a model request; the stall timer skips that time.", slept)
        self.agent._touch_activity(f"resumed after the computer slept for {int(slept)}s")

    def _heartbeat(self, waiting_secs: int) -> None:
        """Gateway inactivity heartbeat: the start-to-first-chunk gap (thinking,
        local prefill) can exceed the gateway timeout. Withheld for a wedged inline call."""
        if not self._claims_liveness():
            return
        if waiting_secs >= 60.0:
            # No chunks for 60s+: say WHAT the wait is and WHEN recovery kicks in —
            # once per silence, not every heartbeat (#92550).
            stale = self._stream_stale_timeout
            watchdog = ("stream stale", stale - waiting_secs) if stale is not None and stale != float("inf") else None
            diag = getattr(getattr(self, "clients", None), "diag", None)
            phase = "post_chunk" if isinstance(diag, dict) and diag.get("first_chunk_at") else "first_chunk"
            if not self._mon.wait_notice.should_emit(phase, watchdog):
                self.agent._touch_activity(f"waiting for stream response ({waiting_secs}s, {phase})")
                return
            self._mon.wait_notice_started_ts = self._mon.last_heartbeat
            self.agent._emit_wait_notice(wn.wait_notice_text(
                self.api_kwargs.get('model', 'the provider'), waiting_secs, phase, watchdog))
        else:
            # Chunks are flowing — keep the tracker fresh, leave the display alone.
            self.agent._touch_activity(f"waiting for stream response ({waiting_secs}s, no chunks yet)")

    def _check_stream_lifetime(self) -> None:
        """Opt-in ``agent.stream_max_lifetime``: a stream that keeps sending chunks but never
        finishes never trips the stale check. Kill it like a stale kill (cancel the attempt,
        abort the request-local client) so the retry loop or the partial-delivery continuation
        takes over. Never counted in the cross-turn stale breaker: the provider WAS responding,
        and a streak of cap kills would refuse the next healthy request with nothing sent."""
        if not self._lifetime.cap or self._call_done.is_set() or getattr(self, "_probe_in_flight", False):  # off, call over, or unmask probe active
            return
        killed = self._attempt_stream_response
        with self.stream_attempt_lock:
            if getattr(self, "_probe_in_flight", False):
                return
            attempt = int(self.stream_attempt_state["current"])
            # A released attempt (only set while sleeping in _wait_stream_retry_backoff) has no stream left to cut.
            elapsed = self._lifetime.exceeded(attempt) if attempt and attempt != self._released_attempt else None
            if elapsed is None:
                return
            if not self._commit_attempt_cancel_locked("stream_max_lifetime_kill", attempt, lifetime_elapsed=elapsed):
                return
        logger.debug("Marked stream attempt %s cancelled: %s", attempt, "stream_max_lifetime_kill")
        model = self.api_kwargs.get("model", "unknown")
        logger.warning("Stream still running after %.0fs (stream_max_lifetime %.0fs) — killing connection. "
                       "model=%s", elapsed, self._lifetime.cap, model)
        self.agent._buffer_diagnostic_status(
            f"⚠️ Response still streaming after {int(elapsed)}s (stream_max_lifetime "
            f"{int(self._lifetime.cap)}s, model: {model}). Aborting...")
        with contextlib.suppress(Exception):
            self.clients.close_once("stream_max_lifetime_kill", expected_attempt=attempt)
        self._shutdown_stale_attempt_socket(killed)
        # Accounted, never bumped: a stale re-kill or /stop while it unwinds must not strike it either.
        self._stale_counted_attempts.add(attempt)
        with self.stream_attempt_lock:  # ty: ignore[missing-attribute]
            if int(self.stream_attempt_state["current"]) == attempt:  # ty: ignore[missing-attribute]
                self.last_chunk_time["t"] = time.time()  # ty: ignore[missing-attribute]
        # A worker the abort cannot unwind would be re-cut every window forever (the stale
        # detector may be off): same give-up as a stale kill, without its reconnect notice.
        self._note_attempt_kill(elapsed, "stream_max_lifetime", attempt=attempt)

    def _as_lifetime_error(self, e: Exception) -> Exception:
        """The worker's transport error for an attempt the cap killed, replaced by one that names
        ``agent.stream_max_lifetime`` (the retry, exhausted and partial-delivery lines show it)."""
        if isinstance(e, StreamLifetimeExceeded):  # no cap kill: touch nothing else
            return e
        lock = getattr(self, "stream_attempt_lock", None)
        if lock is None:
            return e
        with lock:
            kill = self._lifetime_kill
            if kill is None or kill[0] != int(self.stream_attempt_state["current"]):  # ty: ignore[missing-attribute]
                return e
        err = StreamLifetimeExceeded(kill[1], self._lifetime.cap)
        err.__cause__ = e
        return err

    def _monitor_loop(self) -> None:
        try:
            self._poll_until_done()
        except Exception:
            # A dying watchdog otherwise ends stale/cap/interrupt monitoring with no trace.
            logger.error("stream watchdog monitor loop aborted abnormally", exc_info=True)
            raise

    def _poll_until_done(self) -> None:
        _HEARTBEAT_INTERVAL = 30.0  # seconds between gateway activity touches
        rearmed = "_mon" in self.__dict__  # re-entered after a caller-side handoff: same request
        if not rearmed:
            self._mon = SimpleNamespace(
                last_heartbeat=time.time(), last_load_poll=0.0,
                load_notice_shown=False, load_notice_misses=0, wait_notice_started_ts=None,
                wait_notice=wn.WaitNoticeState(),
            )
        _is_local_base = is_local_server(self.agent.base_url, self.agent.provider)
        # Only a server on this machine sleeps with it; a remote one kept working (or died).
        sleep_watch = (SleepWatch(interval=0.3) if self.agent.base_url
                       and is_loopback_host(urlsplit(self.agent.base_url).hostname) else None)
        if not rearmed:  # one lifetime clock per request, as when retries stayed on one worker
            self._lifetime = StreamLifetime(resolve_stream_max_lifetime(self._stream_stale_timeout))
        logger.debug("stream watchdog armed: stale=%.0fs cap=%.0fs model=%s", self._stream_stale_timeout,
                     self._lifetime.cap, self.api_kwargs.get("model", "unknown"))
        while not self._call_done.is_set():
            self._call_done.wait(timeout=0.3)
            if sleep_watch is not None:
                self._skip_sleep(sleep_watch.slept())
            _hb_now = time.time()
            if _is_local_base and self._poll_local_load_notice(_hb_now):
                continue
            # Reasoning callbacks do not clear the classic CLI spinner. The empty
            # protocol payload resets status without adding synthetic reasoning.
            if (self._mon.wait_notice_started_ts is not None
                    and self.last_chunk_time["t"] > self._mon.wait_notice_started_ts):
                self.agent._emit_wait_notice("")
                self._mon.wait_notice_started_ts = None
                self._mon.wait_notice.reset()
            if _hb_now - self._mon.last_heartbeat >= _HEARTBEAT_INTERVAL:
                self._mon.last_heartbeat = _hb_now
                self._heartbeat(int(_hb_now - self.last_chunk_time["t"]))
            _stale_attempt = int((getattr(self, "stream_attempt_state", None) or {}).get("current", 0))
            _stale_elapsed = time.time() - self.last_chunk_time["t"]
            if _stale_elapsed > self._stream_stale_timeout:
                self._mon.wait_notice_started_ts = None  # Reconnect status has its own owner.
                self._mon.wait_notice.reset()
                self._kill_stale_stream(_stale_elapsed, attempt=_stale_attempt)  # ty: ignore[missing-attribute]
            self._check_stream_lifetime()
            if self.agent._interrupt_requested:
                self._abort_for_interrupt(_stale_elapsed)
                return

    def _resolve_stale_timeout(self) -> None:
        """Set ``_stream_stale_timeout``. Local endpoints (unless a stale timeout is set) get
        long but FINITE patience — 900s / ``agent.local_stream_stale_timeout`` /
        HERMES_LOCAL_STREAM_STALE_TIMEOUT — an infinite one stalled sessions on a
        crashed endpoint forever. Cloud values scale with context size and are
        floored for known reasoning models (else BrokenPipeError from the gateway)."""
        # Presence, not value: an explicit 180 is the operator's deadline, not the unset default.
        if (not _cch()._stream_stale_timeout_is_explicit(self.agent)
                and _cch().waits_like_local(self.agent.base_url, self.agent.provider)):
            self._stream_stale_timeout = _cch()._local_stream_stale_timeout_default()
            logger.debug("Local provider detected (%s) — stale stream timeout set to %.0fs",
                self.agent.base_url, self._stream_stale_timeout)
            return
        self._stream_stale_timeout = _cch()._cloud_stale_timeout_for(self.agent, self.api_kwargs)

    def _commit_attempt_cancel_locked(
        self, reason: str, expected_attempt: int | None = None, *, lifetime_elapsed: float | None = None,
    ) -> int | None:
        """Commit cancellation + writer supersede while holding stream_attempt_lock. Returns cancelled attempt id or None."""
        current = int(self.stream_attempt_state["current"])
        if expected_attempt is not None and current != expected_attempt:
            return None
        cancelled_token = self.stream_attempt_state.get("writer_tokens", {}).get(current) if current else None
        if current:
            self.stream_attempt_state["cancelled"].add(current)
            if lifetime_elapsed is not None:
                self._lifetime_kill = (current, lifetime_elapsed)
        self._cancel_warning_token = (
            supersede_stream_writer(self.agent, cancelled_token)
            or getattr(self, "_cancel_warning_token", None)
        )
        return current

    def _cancel_current_stream_attempt(
        self, reason: str, expected_attempt: int | None = None, *, lifetime_elapsed: float | None = None,
        require_stale: bool = False, reject_if_probe: bool = False,
    ) -> bool:
        with self.stream_attempt_lock:
            if reject_if_probe and getattr(self, "_probe_in_flight", False):
                return False
            if require_stale and isinstance(getattr(self, "last_chunk_time", None), dict):
                if (time.time() - self.last_chunk_time["t"]) < self._stream_stale_timeout:
                    return False
            current = self._commit_attempt_cancel_locked(reason, expected_attempt, lifetime_elapsed=lifetime_elapsed)
            if current is None:
                return False
        if current:
            logger.debug("Marked stream attempt %s cancelled: %s", current, reason)
        return True

    def _shutdown_stale_attempt_socket(self, response: Any) -> None:
        """Best-effort ``shutdown()`` on the killed attempt's socket (monitor thread).

        The pool sweep in ``close_once`` can miss a connection that is checked
        out for the in-flight body read. ``shutdown(SHUT_RDWR)`` is FD-safe
        from any thread — it wakes the owner's ``recv`` without releasing the
        descriptor — so the worker unwinds and releases its own response on
        the owner thread (``_call``'s ``except``/``finally``). Never
        ``close()`` here: releasing a live TLS descriptor from a stranger
        thread lets the kernel recycle it under the owner's SSL BIO, which is
        exactly what the shutdown-only rule in ``_abort_request_slot_client``
        forbids (it covers request-local clients too, #30858).
        """
        if response is None or response is not self._attempt_stream_response:
            return
        try:
            from agent.agent_runtime_helpers import _shutdown_socket, _socket_from_response
            sock = _socket_from_response(response)
            if sock is not None:
                _shutdown_socket(sock)
                logger.info("Shut down the stale stream's socket to unblock the reader "
                            "(attempt superseded; model=%s).", self.api_kwargs.get("model", "unknown"))
                return
            logger.debug("Stale stream socket shutdown found no socket; pool sweep is the only abort")
        except Exception:
            logger.debug("Stale stream socket shutdown failed", exc_info=True)

    def _uncounted_stale_attempt(self) -> int:
        """The started attempt the circuit breaker (see ``_stale_streak()``) has not counted
        yet, else 0. Like the non-streaming and inline watchdogs, each attempt counts once:
        the stale timer re-fires every window while the worker has not dispatched yet or is
        still unwinding a kill, and none of those re-kills is another unresponsive attempt."""
        with self.stream_attempt_lock:
            attempt = int(self.stream_attempt_state["current"])
        return 0 if attempt in self._stale_counted_attempts else attempt

    def _count_stale_attempt(self, attempt: int | None = None) -> None:
        if attempt is None:
            attempt = self._uncounted_stale_attempt()
        elif attempt in self._stale_counted_attempts:
            return
        if attempt:
            self._stale_counted_attempts.add(attempt)
            _cch()._bump_stale_streak(self.agent)

    def _kill_stale_stream(self, elapsed: float, attempt: int | None = None) -> None:
        """SSE pings but no chunks: cancel the attempt and abort the request-local
        client so the retry loop opens a fresh one. The shared client is never
        closed from this (stranger) thread — earlier stale-killed workers may
        still be unwinding SSL BIOs (FD-recycle corruption); the OpenAI primary
        is replaced lazily."""
        attempt = int(self.stream_attempt_state["current"]) if attempt is None else attempt
        # Captured BEFORE the cancel/abort: the pool sweep can miss a checked-out
        # connection, so shut down the killed attempt's own socket too — still
        # shutdown-only, never close (see the helper).
        _killed_response = self._attempt_stream_response
        if not self._cancel_current_stream_attempt(
            "stale_stream_kill", expected_attempt=attempt, require_stale=True, reject_if_probe=True,
        ):
            return
        _est_ctx = _cch().estimate_request_context_tokens(self.api_kwargs)
        logger.warning(
            "Stream stale for %.0fs (threshold %.0fs) — no chunks received. model=%s context=~%s tokens. Killing connection.",
            elapsed, self._stream_stale_timeout, self.api_kwargs.get("model", "unknown"), f"{_est_ctx:,}",
        )
        self.agent._buffer_diagnostic_status(
            f"⚠️ No response from provider for {int(elapsed)}s (model: {self.api_kwargs.get('model', 'unknown')}, "
            f"context: ~{_est_ctx:,} tokens). Reconnecting...")
        with contextlib.suppress(Exception):
            self.clients.close_once("stale_stream_kill", expected_attempt=attempt)
        self._shutdown_stale_attempt_socket(_killed_response)
        self._count_stale_attempt(attempt)
        self._rearm_or_abandon_after_kill(elapsed, attempt=attempt)

    def _abort_for_interrupt(self, stale_elapsed: float) -> None:
        """/stop seen by the monitor: mark cancelled, abort the request-local
        socket, wait for the worker, flag the interrupt."""
        # Once per attempt: a stale kill that already counted this attempt wins.
        attempt = self._uncounted_stale_attempt()
        if attempt and self._stream_stale_timeout is not None and stale_elapsed <= self._stream_stale_timeout and _cch()._record_interrupted_provider_wait(
                self.agent, stale_elapsed, response_started=self.deltas_were_sent["yes"]):
            self._stale_counted_attempts.add(attempt)
        self._abort_stream_worker()
        self._interrupt_reconcile_authorized = True
        self._reconcile_interrupted_receipt()
        self._monitor_interrupted["yes"] = True

    def _cancel_request(self, reason: str) -> None:
        # Mark cancelled BEFORE force-closing so the worker treats the forced
        # transport error as a cancel, not a network error (#6600).
        with self.stream_attempt_lock:
            self._request_cancelled["value"] = True
        # Same as the stale kill: the pool sweep can miss the connection checked out for the
        # in-flight body read, so shut down the attempt's own socket too (#98974).
        _killed_response = self._attempt_stream_response
        with contextlib.suppress(Exception):
            self._cancel_current_stream_attempt(reason)
            # Kind-aware: only the request-local socket; the shared _anthropic_client is never closed here.
            self.clients.close_once(reason)
        self._shutdown_stale_attempt_socket(_killed_response)

    def _abort_stream_worker(self) -> None:
        logger.debug("Force-closing streaming httpx client due to interrupt (not a network error).")
        self._cancel_request("stream_interrupt_abort")
        # Let the worker unwind Relay-managed scopes first; raising first lets
        # turn teardown race a still-open scope and corrupt the LIFO stack.
        if self.worker is not None:
            _cch()._join_worker_for_relay_teardown(self.worker, label="Streaming")

    def _guarded_monitor(self) -> None:
        try:
            self._monitor_loop()
        except BaseException as error:
            # A failed monitor cannot leave an unobserved retry or a blocked reader.
            # Inline monitors also have to ferry the original failure to the owner.
            self._monitor_error = error
            logger.debug("stream monitor stopped by %s; aborting its worker", type(error).__name__, exc_info=True)
            # The reconnect backoff polls the cancel flag, so the worker exits without a fixed wait.
            self._abort_stream_worker()
