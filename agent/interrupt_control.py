"""Interrupt / steer / redirect control surface for ``AIAgent``.

Soft/hard interrupt requests, tool-thread interrupt propagation, pending steer/redirect queues.
Extracted from ``run_agent.py``; every method resolves through ``AIAgent``'s MRO unchanged.
"""
import contextlib
import logging
import threading
from typing import Any, NamedTuple, Optional

from agent.interrupt_compat import request_hard_interrupt
from tools.context import request_yield as _request_yield
from tools.context import set_interrupt as _set_interrupt

# Same logger name as the origin module so log records / caplog filters are unchanged.
logger = logging.getLogger("run_agent")

# ``interrupt()`` categories that mean a human stopped the turn. Any other ``_tool_interrupt_reason`` was
# supplied by a system producer via ``tool_reason`` (watchdogs, lease loss, lifecycle cancellation) and is
# attributed to it in the turn exit reason instead of being booked as a user stop (#112647).
_REASON_HARD_STOP = "explicit stop requested"
_REASON_NEW_MESSAGE = "user sent a new message"
_REASON_USER_INTERRUPT = "user interrupt"
USER_INTERRUPT_REASONS = frozenset({_REASON_HARD_STOP, _REASON_NEW_MESSAGE, _REASON_USER_INTERRUPT})
# ``tool_reason`` the gateway's restart/shutdown stop passes (gateway.run._INTERRUPT_TOOL_REASON_GATEWAY_SHUTDOWN).
_REASON_GATEWAY_SHUTDOWN = "gateway shutdown"


def _interrupt_reason(agent) -> Optional[str]:
    return getattr(agent, "_tool_interrupt_reason", None)


def interrupt_issuer(agent) -> Optional[str]:
    """Slug of the system producer behind the pending interrupt, or ``None`` for a human stop."""
    reason = _interrupt_reason(agent)
    if not reason or reason in USER_INTERRUPT_REASONS:
        return None
    return str(reason).strip().replace(" ", "_")


def is_user_stop(agent) -> bool:
    """True when the pending interrupt is the user's own Stop: a hard cancel with no system issuer.
    An incoming message (soft) and system producers (watchdogs, timeouts, shutdown, a lost lease)
    are not a Stop, so they never drop an acknowledged steer."""
    hard = getattr(agent, "_hard_interrupt_requested", None)
    is_set = getattr(hard, "is_set", None)
    return (
        callable(is_set) and bool(is_set())
        and _interrupt_reason(agent) == _REASON_HARD_STOP
    )


class TurnEndSettlement(NamedTuple):
    """What a turn's end settled in one step: the steer to hand back (``None`` after a Stop) and whether the
    pending interrupt was the user's Stop. The flags are cleared by then, so this is the turn's Stop decision,
    a Stop that landed after the loop (during finalizer cleanup) included."""

    leftover: Optional[str]
    user_stop: bool


def settle_turn_end_steer(agent) -> TurnEndSettlement:
    """Clear the interrupt at a turn's end; the leftover steer to hand back is dropped when the pending
    interrupt is the user's Stop. Agents with the mixin do it as one step; ``__init__``-less stand-ins keep
    the separate check, drain and clear."""
    settle = getattr(agent, "_settle_turn_end_steer", None)
    if callable(settle):
        return settle()
    user_stop = is_user_stop(agent)
    leftover = None if user_stop else (getattr(agent, "_drain_leftover_steer", None) or agent._drain_pending_steer)()
    if user_stop:
        agent.clear_interrupt(hard_cancel=True)
    else:
        agent.clear_interrupt()
    return TurnEndSettlement(leftover, user_stop)


def interrupt_skip_wording(agent) -> str:
    """Reason a tool call was skipped/cancelled, in words safe for tool output.

    Derived from the RECORDED reason rather than the call site, so a system-initiated
    abort reads as one instead of asserting a user message that never existed (#130207)."""
    reason = _interrupt_reason(agent)
    if not reason:
        return "Turn interrupted"
    if reason in USER_INTERRUPT_REASONS:
        return reason.capitalize()
    return f"Turn aborted — {str(reason).replace('_', ' ')}"


def cancellation_cause(agent, *, started: bool, issuer: Optional[str] = None) -> dict[str, str]:
    """``{issuer, phase}`` for a call cut short. ``issuer`` is the given cause (``timeout`` for a deadline), else the
    pending interrupt's system producer slug, else ``user``; ``phase`` is ``not_started`` (the call never reached
    its executor) or ``in_flight`` (it may have acted)."""
    return {"issuer": issuer or interrupt_issuer(agent) or "user", "phase": "in_flight" if started else "not_started"}


def cancellation_metadata(agent, *, started: bool) -> dict[str, Any]:
    """Who cut a tool call short and when, for its terminal ``post_tool_call``: ``{error_type, error_message,
    cancellation}`` (``cancellation_cause``). Only the plain user interrupt (Ctrl+C, a bare ``interrupt()``) keeps
    the legacy ``keyboard_interrupt`` code; another human stop is ``user_interrupt`` and a system producer is never
    booked as a user action (``tool_interrupted``)."""
    issuer = interrupt_issuer(agent)
    if issuer is not None:
        error_type = "tool_interrupted"
    elif _interrupt_reason(agent) == _REASON_USER_INTERRUPT:
        error_type = "keyboard_interrupt"
    else:
        error_type = "user_interrupt"
    what = "interrupted while running; its effects are unknown" if started else "cancelled"
    return {
        "error_type": error_type,
        "error_message": f"Tool execution {what}. {interrupt_skip_wording(agent)}",
        "cancellation": cancellation_cause(agent, started=started),
    }


def interrupted_during_api_call_reason(agent) -> str:
    """Turn exit reason for an API call cut short by an interrupt (``turn_explainers`` matches the prefix)."""
    issuer = interrupt_issuer(agent)
    return f"interrupted_during_api_call({issuer})" if issuer else "interrupted_during_api_call"


def _fence_cancel_before_commit(fence, *, when_in_flight: bool, failure_log: str) -> None:
    """Call ``type(fence).cancel_before_commit(fence)`` when ``commit_in_flight`` matches.

    Hard-cancel admission has two halves (#99758 P1). BEFORE the generation claim is
    consumed only a commit already in flight is waited out (the call blocks on the fence
    lock and returns False WITHOUT setting ``_cancelled``) — cancelling a still-pending
    fence there would be irreversible for an abort that may yet be declined. AFTER the
    claim survived, only a still-pending commit is cancelled; one that started meanwhile
    owns the fence and completes on its own."""
    if fence is None or bool(getattr(fence, "commit_in_flight", False)) is not when_in_flight:
        return
    cancel_before_commit = getattr(type(fence), "cancel_before_commit", None)
    if callable(cancel_before_commit):
        try:
            cancel_before_commit(fence)
        except Exception:
            logger.debug(failure_log, exc_info=True)


def _ic_lock(agent, attr: str):
    """``with`` the lock stored at ``attr`` when present; __init__-less test stubs run unlocked."""
    lock = getattr(agent, attr, None)
    return contextlib.nullcontext() if lock is None else lock


def _ic_slot(agent, lock_attr: str, slot: str):
    """Read the pending-text ``slot`` guarded by ``lock_attr``. An initialized agent always has both
    attributes, so under the lock the slot is read directly and a missing one fails loud (a real bug);
    only ``__init__``-less test stubs (no lock) get the ``getattr`` fallback."""
    if getattr(agent, lock_attr, None) is None:
        return getattr(agent, slot, None)
    return getattr(agent, slot)


class SteerPart(NamedTuple):
    """One buffered steer.

    ``ticket`` is the gateway withdrawal control identity.  WebUI/display
    identity is the explicit ``(session_id, steer_id)`` pair; keeping the two
    fields separate prevents browser steering from changing gateway drain and
    withdraw semantics.
    """
    ticket: Any
    text: str
    voice: Optional[str] = None
    steer_id: Any = None
    session_id: Any = None


def _coerce_steer_part(part) -> SteerPart:
    """Normalize legacy dict/object parts without losing identity metadata."""
    if isinstance(part, SteerPart):
        return part
    if not isinstance(part, (dict, str)) and all(
        hasattr(part, name) for name in ("text", "ticket", "voice", "steer_id", "session_id")
    ):
        # Preserve existing object identity when the full metadata API is present.
        return part
    if isinstance(part, dict):
        return SteerPart(
            ticket=part.get("ticket"), text=str(part.get("text") or ""),
            voice=part.get("voice"), steer_id=part.get("steer_id"),
            session_id=part.get("session_id") or part.get("_session_id"),
        )
    if isinstance(part, str):
        return SteerPart(None, part)
    return SteerPart(
        ticket=getattr(part, "ticket", None), text=str(getattr(part, "text", "") or ""),
        voice=getattr(part, "voice", None), steer_id=getattr(part, "steer_id", None),
        session_id=getattr(part, "session_id", None) or getattr(part, "_session_id", None),
    )


def _steer_parts(agent) -> list:
    """The buffered steers as ``SteerPart`` s; ``_pending_steer`` is their newline join. A buffer another
    writer set directly is one ticketless, typed part."""
    pending = _ic_slot(agent, "_pending_steer_lock", "_pending_steer")
    parts = [_coerce_steer_part(part) for part in vars(agent).get("_pending_steer_parts") or []]
    if "\n".join(part.text for part in parts) != (pending or ""):
        return [SteerPart(None, pending)] if pending else []
    return parts


def _set_steer_parts(agent, parts: list) -> None:
    parts = [_coerce_steer_part(part) for part in parts]
    agent._pending_steer_parts = parts
    agent._pending_steer = "\n".join(part.text for part in parts) or None


def last_drained_steer_parts(agent, steer_text: str) -> list:
    """``(text, voice)`` per part of the text the last ``_drain_pending_steer`` returned; one typed part
    when *steer_text* is not that drain's (a stand-in agent, a text another writer built)."""
    drained, parts = vars(agent).get("_steer_last_drain", (None, None))
    if drained != steer_text or not parts:
        return [(steer_text, None)]
    return [(_coerce_steer_part(part).text, _coerce_steer_part(part).voice) for part in parts]


def last_drained_steer_id(agent, session_id):
    """Return one drained part's WebUI ID only with its complete owner.

    A joined drain has no single display identity, so it cannot borrow the
    first part's ID. The gateway ``ticket`` remains separate.
    """
    if session_id is None or isinstance(session_id, bool) or not str(session_id).strip():
        return None
    expected_session = str(session_id).strip()
    drained, parts = vars(agent).get("_steer_last_drain", (None, []))
    if drained is None or len(parts or []) != 1:
        return None
    part = _coerce_steer_part(parts[0])
    if str(drained) != part.text:
        return None
    if part.session_id is None or str(part.session_id).strip() != expected_session:
        return None
    if part.steer_id is None or isinstance(part.steer_id, bool) or not str(part.steer_id).strip():
        return None
    return str(part.steer_id).strip()


def last_drained_steer_identity(agent, steer_text):
    """Return the exact ``(session_id, steer_id)`` pair for one drained part.

    A joined or unidentified drain has no safe single identity. The row's own
    session is authoritative; neither the Agent's current session nor text is
    used as a substitute.
    """
    drained, parts = vars(agent).get("_steer_last_drain", (None, []))
    if drained != steer_text or not parts or len(parts) != 1:
        return None
    part = _coerce_steer_part(parts[0])
    if str(drained) != part.text:
        return None
    session_id, steer_id = part.session_id, part.steer_id
    if (session_id is None or isinstance(session_id, bool)
            or not str(session_id).strip() or steer_id is None
            or isinstance(steer_id, bool) or not str(steer_id).strip()):
        return None
    return str(session_id).strip(), str(steer_id).strip()


def pending_steer_identity_fields(agent, steer_text):
    """Return result fields for a complete leftover identity, or an empty dict."""
    identity = last_drained_steer_identity(agent, steer_text)
    if identity is None:
        return {}
    session_id, steer_id = identity
    return {
        "pending_steer_session_id": session_id,
        "pending_steer_id": steer_id,
    }


def _redirect_text(parts: list[SteerPart]) -> Optional[str]:
    return "\n\n[Additional user correction]\n".join(part.text for part in parts) or None


def _steer_fates(agent) -> dict:
    """``{ticket: consumed}`` for steers outside the steer buffer. False while a redirect is pending
    or dropped unread, True once a drain took it. ``withdraw_steer`` reads each one once."""
    return vars(agent).setdefault("_steer_ticket_fates", {})


def requeue_drained_steer(agent, steer_text: str) -> None:
    """Put drained steer text back (nothing took it). When it is the last drain's text, its parts go back
    with their tickets, so a transfer in it reads unconsumed again."""
    with _ic_lock(agent, "_pending_steer_lock"):
        drained, parts = vars(agent).pop("_steer_last_drain", (None, None))
        if drained != steer_text or not parts:
            parts = [SteerPart(None, steer_text)]
        parts = [_coerce_steer_part(part) for part in parts]
        for part in parts:
            _steer_fates(agent).pop(part.ticket, None)
        _set_steer_parts(agent, parts + _steer_parts(agent))


def _ic_codex_method(agent, name: str):
    """Codex app-server owns its model/tool loop; return its ``name`` hook or None."""
    if getattr(agent, "api_mode", None) != "codex_app_server":
        return None
    method = getattr(getattr(agent, "_codex_session", None), name, None)
    return method if callable(method) else None


def _ic_abort_active_request(agent, reason: str, failure_log: str) -> None:
    """Shut the registered in-flight request's sockets (cron turns register their client here)."""
    abort = getattr(agent, "_active_request_abort", None)
    if callable(abort):
        try:
            abort(reason)
        except Exception:
            logger.debug(failure_log, exc_info=True)


def _ic_signal_tool_workers(agent, active: bool, **kw) -> None:
    """Fan the tool interrupt bit out to concurrent-tool worker tids.

    ``is_interrupted()`` inside a tool only sees its own tid, so without this a hung
    concurrent tool runs to its own timeout (and a stale bit could survive a turn
    boundary onto a recycled tid). getattr covers __init__-less stubs."""
    tracker = getattr(agent, "_tool_worker_threads", None)
    tracker_lock = getattr(agent, "_tool_worker_threads_lock", None)
    if tracker is None or tracker_lock is None:
        return
    with tracker_lock:
        worker_tids = list(tracker)
    for tid in worker_tids:
        try:
            _set_interrupt(active, tid, **kw)
        except Exception:
            pass


def _reset_interrupt_flags(agent, *, preserve_redirect: bool) -> None:
    """Clear the published interrupt state (caller holds ``_pending_redirect_lock``)."""
    agent._interrupt_requested = False
    agent._interrupt_message = agent._tool_interrupt_reason = None
    getattr(agent, "_hard_interrupt_requested", threading.Event()).clear()
    if not preserve_redirect:
        agent._pending_redirect = None
        vars(agent).pop("_pending_redirect_parts", None)


def _clear_interrupt_signals(agent) -> None:
    agent._interrupt_thread_signal_pending = False
    if agent._execution_thread_id is not None:
        _set_interrupt(False, agent._execution_thread_id)
    _ic_signal_tool_workers(agent, False)


def _drop_pending_steers(agent) -> None:
    """Drop every buffered steer unread; a ticketed one reads as unconsumed to its ``withdraw_steer``."""
    with _ic_lock(agent, "_pending_steer_lock"):
        for part in _steer_parts(agent):
            if part.ticket is not None:
                _steer_fates(agent)[part.ticket] = False
        _set_steer_parts(agent, [])


class InterruptControlMixin:
    """interrupt()/hard_interrupt()/clear_interrupt()/steer()/redirect() (see module docstring)."""

    _tool_interrupt_reason: Optional[str]  # cleared by _reset_interrupt_flags; declared for the type checker

    def interrupt(
        self, message: Optional[str] = None, *, hard_cancel: bool = False,
        tool_reason: Optional[str] = None, require_generation: Optional[int] = None,
    ) -> bool:
        """Request the agent to interrupt its current tool-calling loop (call from another thread).

        ``hard_cancel``: explicit stop; compression may honor it even while ordinary interrupts are masked.
        ``tool_reason``: trusted fixed category safe for tool output. ``require_generation``: activity-
        generation claim — published only if the turn's generation still matches at the final mutation edge;
        returns False if the turn resumed meanwhile.
        """
        if require_generation is not None:
            # RESERVE the claim under the SAME lock `_touch_activity` stamps with; real progress invalidates
            # it and it is CONSUMED at the final mutation edge, so a resumed turn abandons the abort.
            with self._liveness_activity_lock():
                if getattr(self, "_turn_liveness_activity_generation", 0) != require_generation:
                    return False
                self._turn_liveness_abort_claim = require_generation

        # Tool cancellation attribution stays separate from _interrupt_message, which may carry the user's
        # full next message. An explicit ``tool_reason`` wins on BOTH paths: a system producer that has to
        # stop the turn SOFTLY (batch guards, watchdogs) previously had no way to label itself — passing a
        # message made it look like "the user sent a new message", so the abort was attributed to the user
        # and rendered as a user-stop placeholder (#130207).
        tool_interrupt_reason = (
            (tool_reason or _REASON_HARD_STOP) if hard_cancel
            else (tool_reason or (_REASON_NEW_MESSAGE if message else _REASON_USER_INTERRUPT))
        )

        def _publish_interrupt_state() -> None:
            # A shutdown stop never relabels a user Stop already pending (the user's Stop wins): the turn
            # records the first cause, so it is not announced as interrupted by the restart. A pending
            # redirect (a mid-request correction) is not a Stop: the restart drops it and is the cause.
            if not (tool_reason == _REASON_GATEWAY_SHUTDOWN and getattr(self, "_interrupt_requested", False)
                    and getattr(self, "_tool_interrupt_reason", None) in USER_INTERRUPT_REASONS):
                self._interrupt_message = message
                self._tool_interrupt_reason = tool_interrupt_reason
            self._interrupt_requested = True
            self._turn_user_intervened = True
            # The turn record and the log must agree on WHO asked for the stop (#112647).
            logger.info("Interrupt requested (%s): %s", "hard" if hard_cancel else "soft", tool_interrupt_reason)
            _hard_event = getattr(self, "_hard_interrupt_requested", None) if hard_cancel else None
            if _hard_event is not None:
                _hard_event.set()

        def _fence():  # re-read each time: a finished commit may replace or clear the slot
            return vars(self).get("_active_compression_commit_fence") if hard_cancel else None

        # A hard stop and redirect share one lock so /stop cannot race with an accepted correction and
        # accidentally turn itself into a retry. The blocking in-flight-commit wait runs BEFORE the atomic
        # claim edge (redirect lock still held); the destructive pending-commit cancel runs AFTER the claim
        # survives (#99758 P1).
        with _ic_lock(self, "_pending_redirect_lock"):
            _fence_cancel_before_commit(
                _fence(), when_in_flight=True, failure_log="Compression hard-cancel fence wait failed"
            )
            if require_generation is None:
                # No claim to race: publish WITHOUT the liveness lock (bare AIAgent stand-ins in other
                # suites lack the liveness seam and would AttributeError).
                _publish_interrupt_state()
            else:
                # Final mutation edge: claim consumption and the FIRST observable publication are ONE
                # activity-lock critical section, so either the claim survives and commits before any later
                # activity stamp, or the stamp landed first and the abort declines without publishing.
                with self._liveness_activity_lock():
                    if getattr(self, "_turn_liveness_abort_claim", None) != require_generation:
                        return False
                    self._turn_liveness_abort_claim = None
                    _publish_interrupt_state()
            _fence_cancel_before_commit(
                _fence(), when_in_flight=False, failure_log="Compression hard-cancel fence admission failed"
            )
            self._pending_redirect = None
            vars(self).pop("_pending_redirect_parts", None)

        # Codex watches a private interrupt event rather than Hermes' per-thread flag.
        _request_interrupt = _ic_codex_method(self, "request_interrupt")
        if _request_interrupt is not None:
            try:
                _request_interrupt()
            except Exception:
                logger.debug("Failed to interrupt Codex app-server turn", exc_info=True)

        # Cron turns request on the conversation thread (no nested interrupt-worker deadlock); their client
        # is registered here so this cross-thread interrupt can still shut the sockets.
        _ic_abort_active_request(self, "interrupt_abort", "Failed to abort active inline request")
        # Scope the tool interrupt to this agent's execution thread so other in-process agents are unaffected.
        if self._execution_thread_id is not None:
            _set_interrupt(True, self._execution_thread_id, reason=tool_interrupt_reason)
            self._interrupt_thread_signal_pending = False
        else:
            # Interrupt arrived before run_conversation bound the execution thread: defer the tool-level
            # signal instead of targeting the caller thread.
            self._interrupt_thread_signal_pending = True
        _ic_signal_tool_workers(self, True, reason=tool_interrupt_reason)
        # Propagate interrupt to any running child agents (subagent delegation)
        with self._active_children_lock:
            children_copy = list(self._active_children)
        for child in children_copy:
            try:
                if hard_cancel:
                    request_hard_interrupt(child, message, tool_reason=tool_interrupt_reason)
                else:
                    child.interrupt(message)
            except Exception as e:
                logger.debug("Failed to propagate interrupt to child agent: %s", e)
        if not self.quiet_mode:
            print("\n⚡ Interrupt requested" + (f": '{message[:40]}...'" if message and len(message) > 40 else f": '{message}'" if message else ""))
        return True

    def hard_interrupt(self, message: Optional[str] = None, *, tool_reason: Optional[str] = None) -> None:
        """Explicit stop preserving the ``interrupt()`` ABI (frontends feature-detect this and fall back to
        legacy ``interrupt()`` for third-party agents). Bypasses dynamic dispatch: legacy subclasses may
        override interrupt(message=None) without hard_cancel."""
        InterruptControlMixin.interrupt(self, message, hard_cancel=True, tool_reason=tool_reason)

    def clear_interrupt(self, *, preserve_redirect: bool = False, hard_cancel: bool = False) -> bool:
        """Clear the interrupt request and per-thread tool signal. ``preserve_redirect`` is only for the
        conversation loop rebuilding the same logical turn after cancelling a model request.
        ``hard_cancel`` also drops an unconsumed pending steer: the aborted turn's next tool iteration
        will no longer happen, and re-injecting the note into the post-stop turn would surprise the
        user. Every other caller (redirect rebuild, error recovery, turn-boundary hygiene) continues
        this session, so the already-accepted steer must survive: it stays buffered for the existing
        drains — the pre-API inject, the post-batch append, or the finalizer's leftover handoff —
        instead of silently vanishing after the surface was told it was delivered."""
        with _ic_lock(self, "_pending_redirect_lock"):
            if preserve_redirect and not _ic_slot(self, "_pending_redirect_lock", "_pending_redirect"):
                return False
            _reset_interrupt_flags(self, preserve_redirect=preserve_redirect)
        _clear_interrupt_signals(self)
        if hard_cancel:
            # Hard stop only (see docstring). The comment that used to run unconditionally here
            # claimed a hard interrupt supersedes the steer — but nothing gated this wipe on
            # hard_cancel, so a soft clear dropped a live user message with no trace.
            _drop_pending_steers(self)
        return True

    def _settle_turn_end_steer(self) -> TurnEndSettlement:
        """Turn end: read the user's Stop, take the leftover steer and clear the interrupt as ONE step under
        the lock ``interrupt()`` publishes with. A Stop published first drops the steer (ticketed ones stay
        withdrawable); one arriving during the step waits and then stays set instead of being cleared with
        the steer already handed back. Any other interrupt hands back the ticketless steers and keeps
        ticketed transfers buffered for their owner's ``withdraw_steer``."""
        with _ic_lock(self, "_pending_redirect_lock"):
            user_stop = is_user_stop(self)
            leftover = None if user_stop else self._drain_leftover_steer()
            _reset_interrupt_flags(self, preserve_redirect=False)
            # Inside the lock: a later Stop re-signals the tool threads only after this clear.
            _clear_interrupt_signals(self)
            if user_stop:
                _drop_pending_steers(self)
        return TurnEndSettlement(leftover, user_stop)

    def steer(
        self, text: str, *, ticket=None, voice: Optional[str] = None,
        steer_id=None, session_id=None,
    ) -> bool:
        """Queue a steer, preserving gateway ticket and WebUI identity separately.

        A WebUI ``steer_id`` is valid only when ``session_id`` is also supplied;
        ordinary CLI steers may omit both identity fields.
        """
        if not text or not text.strip():
            return False
        if steer_id is not None:
            if session_id is None or isinstance(session_id, bool) or not str(session_id).strip():
                raise ValueError("session_id is required when steer_id is provided")
            if isinstance(steer_id, bool) or not str(steer_id).strip():
                raise ValueError("steer_id must be a non-empty value")
            session_id = str(session_id).strip()
            steer_id = str(steer_id).strip()
        elif session_id is not None:
            session_id = str(session_id).strip()
        cleaned = text.strip()
        with _ic_lock(self, "_pending_steer_lock"):
            _set_steer_parts(
                self,
                _steer_parts(self) + [SteerPart(ticket, cleaned, voice, steer_id, session_id)],
            )
        # The turn no longer ran on its own (first-task-done detection reads this off the result).
        self._turn_user_intervened = True
        return True

    def redirect(self, text: str, *, ticket=None, voice: Optional[str] = None,
                 steer_id=None, session_id=None) -> bool:
        """Redirect the active turn without converting it into a new task: during a model request only that
        request is cancelled (completed messages kept, partial reasoning becomes assistant context, the
        correction is appended as a real user message, the loop retries); during tool execution it degrades
        to ``steer()``; Codex app-server uses native ``turn/steer``. False when no live turn / empty text.
        WebUI identity, when supplied, must be a complete pair and is retained on the redirect part."""
        if not text or not text.strip():
            return False
        if steer_id is not None or session_id is not None:
            if (session_id is None or isinstance(session_id, bool)
                    or not str(session_id).strip() or steer_id is None
                    or isinstance(steer_id, bool) or not str(steer_id).strip()):
                raise ValueError("session_id and steer_id must be supplied together")
            session_id = str(session_id).strip()
            steer_id = str(steer_id).strip()
        cleaned = text.strip()

        _native_steer = _ic_codex_method(self, "request_steer")
        if _native_steer is not None and (steer_id is not None or session_id is not None):
            raise ValueError("native steer cannot carry WebUI composite identity")
        if _native_steer is not None:
            with _ic_lock(self, "_pending_redirect_lock"):
                if self._interrupt_requested:
                    return False
            try:
                accepted = bool(_native_steer(cleaned))
                if accepted:
                    self._turn_user_intervened = True
                return accepted
            except Exception:
                logger.debug("Codex app-server turn/steer failed", exc_info=True)
                return False

        # Never kill a tool to deliver guidance; the steer drain puts it on the final tool result.
        # A foreground terminal command would park that delivery until it exits (a 5-minute
        # `sleep` poller, a build), so ask the tool workers to YIELD: terminal hands the live
        # process to the background registry and returns; tools that don't yield are unaffected.
        if getattr(self, "_executing_tools", False):
            accepted = self.steer(
                cleaned, voice=voice, steer_id=steer_id, session_id=session_id,
                **({"ticket": ticket} if ticket is not None else {}),
            )
            if accepted:
                tracker = getattr(self, "_tool_worker_threads", None)
                tracker_lock = getattr(self, "_tool_worker_threads_lock", None)
                if tracker is not None and tracker_lock is not None:
                    with tracker_lock:
                        worker_tids = list(tracker)
                    for tid in worker_tids:
                        _request_yield(tid)
            return accepted

        _model_active = getattr(self, "_model_request_active", None)
        with _ic_lock(self, "_pending_redirect_lock"):
            if _model_active is None or not _model_active.is_set():
                return False  # response completed before we got the lock: surface queues a new turn
            existing = _ic_slot(self, "_pending_redirect_lock", "_pending_redirect")
            if self._interrupt_requested and not existing:
                return False
            # Until the next iteration takes this correction, Stop may still erase the draft.
            # Leave its admission withdrawable even if the redirect is cleared without a drain.
            earlier = vars(self).get("_pending_redirect_parts") or ([SteerPart(None, existing)] if existing else [])
            self._pending_redirect_parts = [
                *earlier, SteerPart(ticket, cleaned, voice, steer_id, session_id)
            ]
            self._pending_redirect = _redirect_text(self._pending_redirect_parts)
            if ticket is not None:
                with _ic_lock(self, "_pending_steer_lock"):
                    _steer_fates(self)[ticket] = False
            self._interrupt_requested = True
            self._interrupt_message = None
            self._turn_user_intervened = True

        # Interrupt only the model request — no fan-out to tool workers / child agents as interrupt() does.
        _execution_thread_id = getattr(self, "_execution_thread_id", None)
        if _execution_thread_id is not None:
            _set_interrupt(True, _execution_thread_id)
            self._interrupt_thread_signal_pending = False
        else:
            self._interrupt_thread_signal_pending = True
        _ic_abort_active_request(self, "redirect_abort", "Failed to abort request for redirect")
        return True

    def _has_pending_redirect(self) -> bool:
        """Return whether an active-turn redirect is waiting to be applied."""
        with _ic_lock(self, "_pending_redirect_lock"):
            return bool(_ic_slot(self, "_pending_redirect_lock", "_pending_redirect"))

    def _drain_pending_redirect(self, *, unapplied: bool = False) -> Optional[str]:
        """Take a correction for this iteration. At the restart cap only ticketless parts
        become follow-ups: unread transfers return to their original FIFO positions."""
        with _ic_lock(self, "_pending_redirect_lock"):
            text = _ic_slot(self, "_pending_redirect_lock", "_pending_redirect")
            self._pending_redirect = None
            parts = vars(self).pop("_pending_redirect_parts", []) if text else []
            if unapplied and parts:
                parts = [part for part in parts if part.ticket is None]
                text = _redirect_text(parts)
            elif parts:
                with _ic_lock(self, "_pending_steer_lock"):
                    for part in parts:
                        if part.ticket is not None:
                            _steer_fates(self)[part.ticket] = True
            self._redirect_last_drain_voices = [part.voice for part in parts]
        return text

    def _drain_pending_steer(self) -> Optional[str]:
        """Return one pending steer and leave later steers queued; None when nothing is pending.

        Each drain is a separate handling opportunity. Joining several submissions would merge
        unrelated topics into one prompt/response boundary before they have been classified.
        """
        with _ic_lock(self, "_pending_steer_lock"):
            parts = _steer_parts(self)
            if not parts:
                self._steer_last_drain = (None, [])
                return None
            part = parts[0]
            _set_steer_parts(self, parts[1:])
            if part.ticket is not None:
                _steer_fates(self)[part.ticket] = True
            text = part.text
            self._steer_last_drain = (text, [part])  # requeue_drained_steer restores its ticket
            return text

    def _drain_leftover_steer(self) -> Optional[str]:
        """Return one ticketless steer for handback and keep later steers buffered.

        Ticketed transfers remain owned by their ``withdraw_steer`` callers. Unhandled typed
        steers are returned one at a time, never as a joined blob that mixes topics.
        """
        with _ic_lock(self, "_pending_steer_lock"):
            parts = _steer_parts(self)
            for index, part in enumerate(parts):
                if part.ticket is None:
                    _set_steer_parts(self, parts[:index] + parts[index + 1:])
                    self._steer_last_drain = (part.text, [part])
                    self._steer_leftover_voices = [part.voice]
                    return part.text
            self._steer_leftover_voices = []
            return None

    def withdraw_steer(self, ticket) -> bool:
        """Settle one ``steer(text, ticket=...)`` by identity (the gateway's transfer of a queued prompt):
        True when no drain handed it to the turn, either still buffered (taken out now; every other steer
        stays, whatever its text) or dropped unread; False once a drain consumed it, or for an unknown one."""
        if ticket is None:
            return False
        # An abandoned claim may never have run its finalizer. Do not leave a withdrawn
        # correction on the cached agent, or remove an identical correction with another ticket.
        with _ic_lock(self, "_pending_redirect_lock"):
            redirects = vars(self).get("_pending_redirect_parts") or []
            if any(part.ticket == ticket for part in redirects):
                self._pending_redirect_parts = [part for part in redirects if part.ticket != ticket]
                self._pending_redirect = _redirect_text(self._pending_redirect_parts)
                # A real Stop clears the parts under this same lock, so only the abandoned
                # redirect's own interrupt can still be set here.
                if not self._pending_redirect and self._interrupt_requested:
                    _reset_interrupt_flags(self, preserve_redirect=False)
                    _clear_interrupt_signals(self)
        with _ic_lock(self, "_pending_steer_lock"):
            parts = _steer_parts(self)
            kept = [part for part in parts if part.ticket != ticket]
            consumed = _steer_fates(self).pop(ticket, True)
            if len(kept) == len(parts):
                return consumed is False
            _set_steer_parts(self, kept)
        return True
