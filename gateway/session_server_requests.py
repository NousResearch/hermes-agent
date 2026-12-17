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
import uuid

from approval.clarify_batch import settle_batch
from tui_gateway.server_requests import NOT_SHOWN_CODE

logger = logging.getLogger(__name__)

# Error codes a viewer answers when it is not the one to act: "no window here shows this session"
# (``NOT_SHOWN_CODE``) or JSON-RPC method-not-found (a client with no handler, the CLI's terminal for
# a window request). Declines, not answers: see :func:`resolve`.
_DECLINE_CODES = frozenset({NOT_SHOWN_CODE, -32601})

REQUEST_TIMEOUT_S = 120  # main: ``_ask("sudo", ..., timeout=120)``
_POLL_S = 0.25


class _Pending:
    __slots__ = ("_detached_during_init", "answerable", "declined", "delivered", "error", "event", "events", "locked",
                 "method", "params", "qids", "recipients", "replay", "replayed_to", "result", "session_id", "target",
                 "value", "wait_for_viewer")

    def __init__(self, session_id, qids=None, events=None, method=None, params=None, replay=True, target=None,
                 wait_for_viewer=False):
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
        # A request sent to ONE connection (the user's device: ``gateway/user_device_bridge.py``): only
        # that transport receives it and only that transport may settle it.
        self.target = target
        self.error = None
        self.wait_for_viewer = bool(wait_for_viewer and replay)
        # The viewers the frame was written to, and those of them that declined (``_DECLINE_CODES``): it
        # settles unanswered once every recipient declined or disconnected. A viewer attaching later never
        # received it, so it is no recipient — except a ``wait_for_viewer`` prompt, which tracks only
        # currently attached entitled subscribers (``answerable`` / ``replayed_to``, pruned on detach)
        # and records prior non-declined delivery in ``delivered`` so reconnect loops never retain peers.
        self.recipients = frozenset()
        self.answerable = set()
        self.replayed_to = set()
        self.declined = set()
        self.delivered = False
        # Temporary barrier while ``_ask`` samples initial transports outside ``_lock``; cleared before write.
        self._detached_during_init = None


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


def _answerable_transports(authority, session_id, events) -> frozenset:
    """Open transports of subscribed actors currently entitled to settle a request on *events*."""
    live = getattr(authority, "sessions", {}).get(session_id) if authority is not None else None
    subscribers = getattr(live, "subscribers", None)
    transports = getattr(authority, "events", None)
    if not isinstance(subscribers, dict) or not isinstance(transports, dict):
        return frozenset(t for t in events.fanout.transports() if not getattr(t, "closed", False))
    out = set()
    for actor in list(subscribers.values()):
        if may_settle(authority, actor, session_id, events):
            transport = transports.get(actor.transport_id)
            if transport is not None and not getattr(transport, "closed", False):
                out.add(transport)
    return frozenset(out)


def _drop_tracked_viewer(pending: _Pending, transport) -> None:
    """Drop *transport* from a ``wait_for_viewer`` request (call under ``_lock``), remembering
    prior non-declined delivery."""
    if pending._detached_during_init is not None:
        pending._detached_during_init.add(transport)
    if (transport in pending.answerable or transport in pending.replayed_to) and transport not in pending.declined:
        pending.delivered = True
    pending.answerable.discard(transport)
    pending.replayed_to.discard(transport)
    pending.declined.discard(transport)


def _prune_closed(pending: _Pending) -> None:
    """Evict closed transports from a ``wait_for_viewer`` request (call under ``_lock``)."""
    for transport in pending.answerable | pending.replayed_to | pending.declined:
        if getattr(transport, "closed", False):
            _drop_tracked_viewer(pending, transport)


def forget_viewer(events, session_id, transport) -> None:
    """Release *transport* from open ``wait_for_viewer`` requests on *events* when it detaches."""
    if transport is None:
        return
    with _lock:
        for pending in _open.values():
            if pending.events is events and pending.session_id == session_id and pending.wait_for_viewer:
                _drop_tracked_viewer(pending, transport)


def _all_declined(pending) -> bool:
    """Every viewer the request was written to has declined it, or disconnected (call under
    ``_lock``). A disconnect counts only for a request no reconnecting viewer gets again: a replayable
    prompt (sudo, secret, clarify) survives a reload of its only window, whose replay answers it.
    A ``wait_for_viewer`` request opened with no answerable subscriber never settles early on a
    bystander's decline, and any answerable subscriber handed it via replay also keeps it alive."""
    if pending.wait_for_viewer:
        if pending.delivered or not pending.answerable:
            return False
        return all(t in pending.declined for t in (pending.answerable | pending.replayed_to))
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
        if not session_ok(pending.session_id, pending.events):
            return False
        if pending.target is None and _is_decline(frame):
            if transport is None:
                return True  # a decline no connection can be counted for: the wait goes on
            if pending.wait_for_viewer:
                _prune_closed(pending)
                if transport in pending.answerable or transport in pending.replayed_to:
                    pending.declined.add(transport)
            elif transport in pending.recipients:
                pending.declined.add(transport)
            if not _all_declined(pending):
                return True
        _open.pop(frame["id"], None)
        locked = dict(pending.locked) if pending.qids is not None else None
    result = frame.get("result") if "error" not in frame else None
    pending.error = frame.get("error") if isinstance(frame.get("error"), dict) else None
    if locked is not None:
        # One rule with main's sidecar registry: the frame's answers over the locks, or a cancel-all.
        result = settle_batch(locked, result)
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
    pending = _ask(events, session_id, method, params, cancelled=cancelled, timeout=timeout, replay=replay)
    return pending.value if pending is not None else ""


def ask_viewer_result(events, session_id, method, params, *, cancelled=lambda: False, timeout=REQUEST_TIMEOUT_S,
                      qids=None, replay=True, wait_for_viewer=False, authority=None):
    """The same round trip for a structured answer (``clarify``: ``ClarifyResult``): the viewer's
    ``result`` dict, or None on interrupt, timeout, an error response or no attached viewer.
    ``qids`` makes it a batch, which always ends with ``{answers: <locked so far>, outcome}`` once
    asked: ``lock_answer`` (the ``clarify.lock`` verb) answers it per question. ``replay`` as for
    :func:`ask_viewer`. ``wait_for_viewer=True`` registers the request and waits up to *timeout* even
    when no viewer transport is attached yet so a reconnecting client receives it via ``open_requests``."""
    pending = _ask(events, session_id, method, params, cancelled=cancelled, timeout=timeout, qids=qids,
                   replay=replay, wait_for_viewer=wait_for_viewer, authority=authority)
    return pending.result if pending is not None else None


def ask_transport(events, session_id, method, params, *, target, cancelled=lambda: False,
                  timeout=REQUEST_TIMEOUT_S):
    """One structured request to *target* alone (the connection that declared the user's device):
    ``(result, error)``, the answer's ``result`` dict or its JSON-RPC ``error`` dict; ``(None, None)``
    on interrupt, timeout or a closed target. Never replayed to a reconnecting viewer."""
    pending = _ask(events, session_id, method, params, cancelled=cancelled, timeout=timeout, replay=False,
                   target=target)
    if pending is None:
        return None, None
    return pending.result, pending.error


def waiting(events, session_id, method) -> bool:
    """Whether a *method* request is open on this live session's stream (the card still waits)."""
    with _lock:
        return any(p.session_id == session_id and p.events is events and p.method == method for p in _open.values())


def open_requests(events, session_id, *, recipient=None) -> list[dict]:
    """The requests still waiting on this live session's stream, oldest first, as their frames
    carried them (plus a batch's answers locked so far): what ``session.resume`` and
    ``session.events.since`` hand a reconnecting viewer to re-render (``OpenRequestEntry``).
    Pass *recipient* (the transport of a subscribed viewer passing :func:`may_settle`) so
    ``wait_for_viewer`` requests know an answerable viewer received them; read-only polls omit it."""
    with _lock:
        waiting_now = [(rid, p) for rid, p in _open.items()
                       if p.session_id == session_id and p.events is events and p.replay]
        if recipient is not None:
            for _, p in waiting_now:
                if p.wait_for_viewer:
                    _prune_closed(p)
                    if not getattr(recipient, "closed", False):
                        p.replayed_to.add(recipient)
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
    if not remaining:
        pending.event.set()
    return remaining


def _open_wait_for_viewer(request_id, pending, events, authority, session_id, frame) -> None:
    """Register and broadcast a ``wait_for_viewer`` request while keeping ``_lock`` a strict leaf
    lock: ``FanoutTransport.write`` invokes ``_retire_overflowed`` -> ``forget_viewer`` under
    ``fanout._lock``, so ``_lock`` must never enclose ``fanout.transports()`` or subscriber reads.
    Factored into a helper so sampled transport sets leave the waiter's stack frame before blocking."""
    pending._detached_during_init = set()
    with _lock:
        _open[request_id] = pending
    initial_answerable = _answerable_transports(authority, session_id, events)
    with _lock:
        dropped = pending._detached_during_init or ()
        pending._detached_during_init = None
        if request_id in _open:
            pending.answerable = {
                t for t in initial_answerable
                if t not in dropped and not getattr(t, "closed", False)
            }
    events.fanout.write(frame)


def _ask(events, session_id, method, params, *, cancelled, timeout, qids=None, replay=True, target=None,
         wait_for_viewer=False, authority=None):
    keep_waiting = bool(wait_for_viewer and replay)
    if target is not None and getattr(target, "closed", False):
        return None
    request_id = f"srq-{uuid.uuid4().hex[:12]}"
    pending = _Pending(session_id, qids, events, method, {"session_id": session_id, **params}, replay, target,
                       wait_for_viewer=keep_waiting)
    frame = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": pending.params}
    if target is not None:
        with _lock:
            _open[request_id] = pending
        if target.write(frame) is False:
            with _lock:
                _open.pop(request_id, None)
            return None
    elif keep_waiting:
        _open_wait_for_viewer(request_id, pending, events, authority, session_id, frame)
    else:
        recipients = frozenset(events.fanout.transports())
        if not recipients:
            return None
        pending.recipients = recipients
        with _lock:
            _open[request_id] = pending
        events.fanout.write(frame)
    from gateway import session_prompt_hooks
    hooked = session_prompt_hooks.request_opened(events, session_id, request_id, method, pending.params, replay)
    waited = 0.0
    reason = "timeout"
    while not pending.event.wait(_POLL_S):
        waited += _POLL_S
        if cancelled():
            reason = "interrupted"
            break
        if timeout is not None and waited >= timeout:
            break
        if target is not None and getattr(target, "closed", False):
            reason = "interrupted"  # its one answerer is gone: nothing can settle it now
            break
        if target is None and not pending.wait_for_viewer and pending.recipients:
            with _lock:
                gone = _all_declined(pending)
            if gone:
                reason = "interrupted"  # every recipient declined or disconnected: none is left to answer
                break
    with _lock:
        still_open = _open.pop(request_id, None) is pending
        if still_open and pending.qids is not None:
            ever_delivered = (
                pending.delivered
                or bool(pending.locked)
                or any(t not in pending.declined for t in (pending.answerable | pending.replayed_to))
            )
            if reason == "timeout" and keep_waiting and not ever_delivered:
                pending.result = {
                    "answers": {},
                    "outcome": "undelivered",
                    "notice": "[clarify prompt could not be delivered: no viewer was connected]",
                }
            else:
                # A batch keeps every answer locked before the wait ended (main's sidecar: "locked
                # answers survive a timeout"); sudo/secret have no question ids and stay unanswered.
                pending.result = settle_batch(pending.locked,
                                              ended="cancelled" if reason == "interrupted" else "timed_out")
    if still_open:
        # The same teardown main's renderers key on (``request.cancel``): the card closes and a
        # timed-out password prompt says so.
        with contextlib.suppress(Exception):
            events.publish(session_id, {"id": request_id, "method": method, "reason": reason},
                           event_type="request.cancel")
        session_prompt_hooks.request_settled(hooked, reason)
        return pending if pending.qids is not None else None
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
    session_prompt_hooks.request_settled(hooked, "resolved")
    return pending
