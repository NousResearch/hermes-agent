"""The session owner's server→client requests to a local viewer, and who may settle them.

The owner sends a request frame (``tui_gateway/contracts/server_requests.py``: ``sudo``, ``secret``,
``clarify``, the Desktop UI requests) to the viewers attached to a session's event stream and blocks the
agent thread until one answers, the turn is interrupted, or it times out: the canonical side of main's
sidecar ``tui_gateway/server_requests.py``. A viewer answers with a JSON-RPC response frame
(:func:`resolve`) or, for a batch clarify, per question with ``clarify.lock`` (:func:`lock_answer`); both go
through :func:`may_settle`, and a batch's terminal result comes from ``approval.clarify_batch.settle_batch``,
the rule the sidecar uses too. Values are never published, journaled or logged: they travel only in the
viewer's response frame.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import time
import uuid
from typing import Literal

from approval.clarify_batch import settle_batch
from tui_gateway.server_requests import NOT_SHOWN_CODE

logger = logging.getLogger(__name__)

# Error codes a viewer answers when it is not the one to act: "no window here shows this session"
# (``NOT_SHOWN_CODE``) or JSON-RPC method-not-found (a client with no handler, the CLI's terminal for
# a window request). Declines, not answers: see :func:`resolve`.
_DECLINE_CODES = frozenset({NOT_SHOWN_CODE, -32601})

# How one request ended, decided once here (the asker never guesses it from elapsed time or its own
# interrupt flag): a viewer's result frame or the last ``clarify.lock`` (``answered``); a viewer's error
# response that is no decline (``declined``); the wait outlived its deadline (``timed_out``); the turn
# was interrupted or the request withdrawn (``cancelled``); no viewer received it, or every recipient
# declined or disconnected, so none could act (``undelivered``).
RequestOutcome = Literal["answered", "declined", "timed_out", "cancelled", "undelivered"]

REQUEST_TIMEOUT_S = 120  # main: ``_ask("sudo", ..., timeout=120)``
_POLL_S = 0.25


class _Pending:
    __slots__ = ("addressed", "answered_by", "declined", "error", "event", "events", "locked", "method", "outcome",
                 "params", "qids", "recipients", "renewed", "replay", "result", "session_id", "target", "value")

    def __init__(self, session_id, qids=None, events=None, method=None, params=None, replay=True, target=None):
        self.event = threading.Event()
        self.session_id = session_id
        self.method = method
        # The frame's params as sent, so a viewer that reconnects gets the request again; ``replay`` False
        # for an automatic window request (a preview click), which a second delivery would run twice.
        self.params = params or {}
        self.replay = replay
        # The live session's own event stream the request went out on: one per authority (profile) and
        # session mount, so a viewer of another profile's same-named session can never settle it.
        self.events = events
        self.value = ""
        self.result = None
        # A batch clarify: its question ids and the answers ``clarify.lock`` has locked so far.
        self.qids = tuple(qids) if qids else None
        self.locked = {}
        self.renewed = False  # someone is answering: the wait starts its timeout again (:func:`renew`)
        # A request sent to ONE connection (the user's device: ``gateway/user_device_bridge.py``): only
        # that transport receives it and only that transport may settle it.
        self.target = target
        self.error = None
        # The viewers the frame was written to, and those of them that declined (``_DECLINE_CODES``): it
        # settles unanswered once every recipient declined or disconnected. A viewer attaching later never
        # received it, so it is no recipient.
        self.recipients = frozenset()
        # The asker chose the recipients itself (the windows showing a group chat, none of them attached to
        # the member's session: ``gateway/room_windows.py``): they, and nobody else, may settle it.
        self.addressed = False
        self.answered_by = None  # the connection whose answer (not its decline) settled it
        self.declined = set()
        self.outcome = None  # set by whoever settles it before the wait ends: resolve, lock_answer, withdraw


class _ReplayMirror:
    """Duck-typed stand-in for a pending ask in the legacy gateway replay registry
    (``tui_gateway.server_requests._open``), so a viewer that attaches AFTER the frame was
    written still receives the question from ``session.resume`` / ``session.events.since``
    (issue #180421: a ``clarify_batch`` asked on a webapp turn never reached the mobile app
    that connected later — the canonical surface replays this module's registry, the legacy
    one only knew requests asked through its own ``send``).

    Replay-only: it settles nothing. An answer keeps routing to the waiting asker by request
    id — a legacy ``clarify.lock`` / response frame for a mirrored id delegates back to this
    module, and the read side prunes the mirror once the waiter's event is set."""

    def __init__(self, request_id: str, pending: _Pending):
        self.id = request_id
        self.sid = pending.session_id
        self.method = pending.method
        self.replayable = True
        self.created_at = time.time()
        # A withdraw sweep (session.interrupt, shutdown) may set this; the waiter's own event
        # is what a read prunes on.
        self.event = threading.Event()
        self.qids = None  # the replay registry itself must never settle a mirrored id
        self.on_result = None
        self.writing = False
        self._pending = pending

    def settled(self) -> bool:
        return self._pending.event.is_set()

    def snapshot(self) -> dict:
        params = dict(self._pending.params)
        if self._pending.locked:
            params["answers"] = dict(self._pending.locked)
        return {"id": self.id, "method": self.method, "params": params}

    def delegate_lock(self, question_id: str, answer):
        """A legacy viewer locked one question of the mirrored batch: the waiting asker owns the
        locks and the settlement on the last one. Authorization stays with the legacy surface,
        which already gated the connection on the session before dispatch."""
        return lock_answer(self.id, question_id, answer, session_ok=lambda sid, events: True)

    def delegate_response(self, frame: dict) -> bool:
        return resolve(frame)


def _mirror_into_gateway_replay(request_id: str, pending: _Pending) -> None:
    """Feed a replayable person-request asked on a gateway-served stream into the legacy replay
    registry. A plain CLI without the gateway API has no registry to feed, and a stream no
    served authority owns must not leak into one (session ids repeat across profiles)."""
    import sys

    from gateway import session_prompt_hooks

    if not pending.replay or pending.method not in session_prompt_hooks.PERSON_METHODS:
        return
    server_requests = sys.modules.get("tui_gateway.server_requests")
    if server_requests is None:
        return
    try:
        if session_prompt_hooks._frame_owner(pending.events, pending.session_id) is None:
            return
        with server_requests._lock:
            server_requests._open.setdefault(request_id, _ReplayMirror(request_id, pending))
    except Exception:
        logger.debug("replay mirror registration failed for %s", request_id, exc_info=True)


def _drop_gateway_replay_mirror(request_id: str) -> None:
    """Best-effort mirror withdrawal when the ask's own wait ends; a mirror that survives here
    (settled from another thread) is pruned by the registry's next read."""
    import sys

    server_requests = sys.modules.get("tui_gateway.server_requests")
    if server_requests is None:
        return
    with contextlib.suppress(Exception):
        with server_requests._lock:
            mirror = server_requests._open.get(request_id)
            if isinstance(mirror, _ReplayMirror):
                server_requests._open.pop(request_id, None)


_lock = threading.Lock()
_open: dict[str, _Pending] = {}


def owned_by(authority, session_id, events) -> bool:
    """True when *authority*'s live *session_id* is the very stream a request was sent on."""
    live = authority.sessions.get(session_id)
    return live is not None and events is not None and live.event_stream is events


def may_settle(authority, actor, session_id, events) -> bool:
    """The one rule for who may settle an owner request (a response frame or ``clarify.lock``): the
    request went out on *authority*'s own live stream for that session (session ids repeat across
    profiles and ``_open`` is process-wide), *actor* holds ``session:respond`` there, and *actor* is
    attached to that session, the same set of connections the request frame was written to."""
    from gateway.session_contract import SessionRef
    from persistence.core.errors import AuthorityRefusal
    if not owned_by(authority, session_id, events):
        return False
    try:
        authority.authorize(actor, SessionRef(authority.profile_id, session_id), "session:respond")
    except AuthorityRefusal:
        return False
    live = authority.sessions.get(session_id)
    return live is not None and actor in live.subscribers.values()


def _is_decline(frame) -> bool:
    error = frame.get("error")
    return isinstance(error, dict) and error.get("code") in _DECLINE_CODES


def _all_declined(pending) -> bool:
    """Every viewer the request was written to has declined it, or disconnected (call under
    ``_lock``). A disconnect counts only for a request no reconnecting viewer gets again: a replayable
    prompt (sudo, secret, clarify) survives a reload of its only window, whose replay answers it."""
    return all(t in pending.declined or (not pending.replay and getattr(t, "closed", False))
               for t in pending.recipients)


def is_response_frame(frame) -> bool:
    """A viewer's answer to one of the owner's requests: a string ``srq-`` id, a result/error, no method."""
    return (isinstance(frame, dict) and "method" not in frame and isinstance(frame.get("id"), str)
            and frame["id"].startswith("srq-") and ("result" in frame or "error" in frame))


def resolve(frame, *, session_ok=lambda session_id, events: True, answered=None, transport=None) -> bool:
    """Settle the open request *frame* answers; False when nothing (here) waits for that id.
    ``session_ok(session_id, events)`` lets the caller refuse an answer from a connection not entitled
    to that session: the caller's own authority must own ``events``, the stream the request was sent on
    (session ids are only unique per profile, and ``_open`` is process-wide). ``answered(session_id)``
    runs, before the waiter wakes, when the frame is a result (not an error, so no decline; a skip or
    cancel result counts) to a    request a reconnecting viewer is handed again (not an automatic window
    request: reads, a preview click, the tour, a theme apply). A failure in it is logged and changes
    nothing about the settlement. A targeted request settles only from its own *transport*, which must
    be entitled the same way.

    A decline (an error in ``_DECLINE_CODES`` from *transport*) settles nothing until every viewer the
    request was written to has declined or disconnected: a bystander window or a terminal must not beat
    the window that acts (#113348), and with none to act the agent hears so at once (#119333)."""
    with _lock:
        pending = _open.get(frame["id"])
        if pending is None:
            return False
        if pending.target is not None and transport is not pending.target:
            return False
        if pending.addressed:
            if transport not in pending.recipients:
                return False
        elif not session_ok(pending.session_id, pending.events):
            return False
        if pending.target is None and _is_decline(frame):
            if transport is None:
                return True  # a decline no connection can be counted for: the wait goes on
            pending.declined.add(transport)
            if not _all_declined(pending):
                return True
            pending.outcome = "undelivered"
        else:
            pending.answered_by = transport
            pending.outcome = "declined" if "error" in frame else "answered"
        # Leaving ``_open`` and storing the result are one step: a wait that ends in between sees the
        # request settled and must find its outcome and result both final, never ``(None, answered)``.
        _open.pop(frame["id"], None)
        result = frame.get("result") if "error" not in frame else None
        pending.error = frame.get("error") if isinstance(frame.get("error"), dict) else None
        if pending.qids is not None:
            # One rule with main's sidecar registry: the frame's answers over the locks, or a cancel-all.
            result = settle_batch(pending.locked, result)
        value = result.get("value") if isinstance(result, dict) else ""
        pending.value = value if isinstance(value, str) else ""
        pending.result = result if isinstance(result, dict) else None
    if answered is not None and pending.replay and "error" not in frame:
        try:
            answered(pending.session_id)
        except Exception:  # health: allow BLE001 -- observing an answer never changes its settlement
            logger.debug("answered() failed for %s", frame["id"], exc_info=True)
    pending.event.set()
    return True


def ask_viewer(events, session_id, method, params, *, cancelled=lambda: False, timeout=REQUEST_TIMEOUT_S,
               replay=True) -> str:
    """Send one one-string server→client request (``sudo``, ``secret``: ``ValueResult``) to the
    session's attached viewers and wait for its ``value``; "" on skip, interrupt, timeout or no viewer.
    ``replay=False``: a reconnecting viewer is not handed it again (``open_requests``)."""
    pending, _outcome = _ask(events, session_id, method, params, cancelled=cancelled, timeout=timeout,
                             replay=replay)
    return pending.value if pending is not None else ""


def ask_connections(events, session_id, method, params, recipients, *, cancelled=lambda: False,
                    timeout=REQUEST_TIMEOUT_S):
    """Ask *recipients* instead of the session's viewers: ``(value, connection)`` of the first answer,
    ``("", None)`` when every one declined, None when the wait ended undecided (one may still act on it)."""
    pending, _outcome = _ask(events, session_id, method, params, cancelled=cancelled, timeout=timeout,
                             replay=False, recipients=recipients)
    return (pending.value, pending.answered_by) if pending is not None else None


def ask_viewer_result(events, session_id, method, params, *, cancelled=lambda: False, timeout=REQUEST_TIMEOUT_S,
                      qids=None, replay=True) -> tuple[dict | None, RequestOutcome]:
    """The same round trip for a structured answer (``clarify``: ``ClarifyResult``): ``(result,
    outcome)``, the viewer's ``result`` dict (None on interrupt, timeout, an error response or no
    attached viewer) and how the request ended (:data:`RequestOutcome`).
    ``qids`` makes it a batch, which always ends with ``{answers: <locked so far>, outcome}`` once
    asked: ``lock_answer`` (the ``clarify.lock`` verb) answers it per question. ``replay`` as for
    :func:`ask_viewer`."""
    pending, outcome = _ask(events, session_id, method, params, cancelled=cancelled, timeout=timeout, qids=qids,
                            replay=replay)
    return (pending.result if pending is not None else None), outcome


def ask_transport(events, session_id, method, params, *, target, cancelled=lambda: False,
                  timeout=REQUEST_TIMEOUT_S):
    """One structured request to *target* alone (the connection that declared the user's device):
    ``(result, error)``, the answer's ``result`` dict or its JSON-RPC ``error`` dict; ``(None, None)``
    on interrupt, timeout or a closed target. Never replayed to a reconnecting viewer."""
    pending, _outcome = _ask(events, session_id, method, params, cancelled=cancelled, timeout=timeout,
                             replay=False, target=target)
    if pending is None:
        return None, None
    return pending.result, pending.error


def waiting(events, session_id, method) -> bool:
    """Whether a *method* request is open on this live session's stream (the card still waits)."""
    with _lock:
        return any(p.session_id == session_id and p.events is events and p.method == method for p in _open.values())


def open_requests(events, session_id) -> list[dict]:
    """The requests still waiting on this live session's stream, oldest first, as their frames
    carried them (plus a batch's answers locked so far): what ``session.resume`` and
    ``session.events.since`` hand a reconnecting viewer to re-render (``OpenRequestEntry``)."""
    with _lock:
        waiting_now = [(rid, p) for rid, p in _open.items()
                       if p.session_id == session_id and p.events is events and p.replay]
        return [{"id": rid, "method": p.method,
                 "params": {**p.params, "answers": dict(p.locked)} if p.locked else dict(p.params)}
                for rid, p in waiting_now]


def withdraw(events, session_id, method) -> int:
    """Settle every open *method* request on this live session's stream with no answer, the way a
    viewer that answered would: the asker reads None and every renderer gets ``request.cancel
    reason: resolved``."""
    with _lock:
        settled = [_open.pop(rid) for rid, p in list(_open.items())
                   if p.session_id == session_id and p.events is events and p.method == method]
        for pending in settled:
            pending.outcome = "cancelled"
    for pending in settled:
        pending.event.set()
    return len(settled)


def lock_answer(request_id, question_id, answer, *, session_ok=lambda session_id, events: False):
    """Lock one answer of an open batch request (``clarify.lock``; editable until the last lock;
    ``None`` = skipped). Returns the question ids still unanswered; the lock that empties it settles
    the request with ``{answers, outcome: submitted}``. ``None`` when no open batch has that id or the
    caller may not answer its session (expired, or another profile's / session's request: see
    :func:`resolve`); ``ValueError`` for an unknown question id."""
    with _lock:
        pending = _open.get(request_id)
        if pending is None or pending.qids is None or not session_ok(pending.session_id, pending.events):
            return None
        if question_id not in pending.qids:
            raise ValueError(question_id)
        pending.locked[question_id] = answer
        remaining = [qid for qid in pending.qids if qid not in pending.locked]
        if not remaining:
            _open.pop(request_id, None)
            pending.result = settle_batch(pending.locked, ended="submitted")
            pending.outcome = "answered"
    if not remaining:
        pending.event.set()
    return remaining


def renew(request_id, events) -> bool:
    """Someone is filling in the batch *request_id* asked on *events*: its wait gets its whole timeout
    again from now. False when no such batch is open there."""
    with _lock:
        pending = _open.get(request_id)
        if pending is None or pending.qids is None or pending.events is not events:
            return False
        pending.renewed = True
        return True


def _ask(events, session_id, method, params, *, cancelled, timeout, qids=None, replay=True, target=None,
         recipients=None) -> tuple[_Pending | None, RequestOutcome]:
    """Send the request and wait: ``(pending, outcome)``. *pending* is None when nothing settled it
    (a batch keeps its locks, so it is returned however it ended); *outcome* is how it ended."""
    if target is None and not (events.fanout.transports() if recipients is None else recipients):
        return None, "undelivered"
    if target is not None and getattr(target, "closed", False):
        return None, "undelivered"
    request_id = f"srq-{uuid.uuid4().hex[:12]}"
    pending = _Pending(session_id, qids, events, method, {"session_id": session_id, **params}, replay, target)
    if recipients is not None:
        pending.addressed, pending.recipients = True, frozenset(recipients)
    with _lock:
        _open[request_id] = pending
    frame = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": pending.params}
    if target is not None:
        if target.write(frame) is False:
            with _lock:
                _open.pop(request_id, None)
            return None, "undelivered"
    elif recipients is not None:
        for transport in recipients:
            transport.write(frame)
    else:
        with _lock:
            pending.recipients = frozenset(events.fanout.transports())
        events.fanout.write(frame)
    from gateway import session_prompt_hooks
    hooked = session_prompt_hooks.request_opened(events, session_id, request_id, method, pending.params, replay)
    _mirror_into_gateway_replay(request_id, pending)
    waited = 0.0
    # ``reason`` is the wire's ``RequestCancelReason``; ``outcome`` keeps what it folds together.
    reason, outcome = "timeout", "timed_out"
    while not pending.event.wait(_POLL_S):
        waited += _POLL_S
        if pending.renewed:
            pending.renewed, waited = False, 0.0
        if cancelled():
            reason, outcome = "interrupted", "cancelled"
            break
        if timeout is not None and waited >= timeout:
            break
        if target is not None and getattr(target, "closed", False):
            # its one answerer is gone: nothing can settle it now
            reason, outcome = "interrupted", "undelivered"
            break
        if target is None and pending.recipients:
            with _lock:
                gone = _all_declined(pending)
            if gone:
                # every recipient declined or disconnected: none is left to answer
                reason, outcome = "interrupted", "undelivered"
                break
    with _lock:
        still_open = _open.pop(request_id, None) is pending
        if still_open and pending.qids is not None:
            # A batch keeps every answer locked before the wait ended (main's sidecar: "locked
            # answers survive a timeout"); sudo/secret have no question ids and stay unanswered.
            pending.result = settle_batch(pending.locked,
                                          ended="cancelled" if reason == "interrupted" else "timed_out")
    if still_open:
        # The same teardown main's renderers key on (``request.cancel``): the card closes and a
        # timed-out password prompt says so.
        _drop_gateway_replay_mirror(request_id)
        with contextlib.suppress(Exception):
            events.publish(session_id, {"id": request_id, "method": method, "reason": reason},
                           event_type="request.cancel")
        session_prompt_hooks.request_settled(hooked, reason)
        return (pending if pending.qids is not None else None), outcome
    # Settled by a viewer (a response frame or the last ``clarify.lock``): every OTHER viewer still
    # shows the card, and a classic CLI is parked inside its modal callback. Withdraw it everywhere
    # with ``reason: resolved`` (``RequestCancelReason``) so each renderer closes the matching card and
    # the CLI's connection thread releases its modal (``hermes_cli.gateway_agent``). No answer rides it.
    # A targeted request (the user's device) was never shown to anyone else: nothing to withdraw, and a
    # frame per device.exec would crowd real events out of the replay ring.
    with contextlib.suppress(Exception):
        if target is None:
            events.publish(session_id, {"id": request_id, "method": method, "reason": "resolved"},
                           event_type="request.cancel")
    _drop_gateway_replay_mirror(request_id)
    session_prompt_hooks.request_settled(hooked, "resolved")
    return pending, pending.outcome or "answered"
