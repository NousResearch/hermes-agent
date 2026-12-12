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
    __slots__ = (
        "batch_owner",
        "declined",
        "error",
        "event",
        "events",
        "identity",
        "locked",
        "method",
        "params",
        "qids",
        "recipients",
        "replay",
        "representations",
        "result",
        "session_id",
        "target",
        "value",
    )

    def __init__(self, session_id, qids=None, events=None, method=None, params=None, replay=True, *,
                 target=None, batch_owner=None):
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
        self.batch_owner = batch_owner
        self.identity = None
        if batch_owner is not None:
            if events is None:
                raise ValueError('a projected clarification batch requires an event stream')
            self.identity = {
                'profile_id': batch_owner[0].profile_id, 'authority_epoch': batch_owner[0].epoch,
                'stream_id': events._key, 'execution_generation': batch_owner[1]}
        # A request sent to ONE connection (the user's device: ``gateway/user_device_bridge.py``): only
        # that transport receives it and only that transport may settle it.
        self.target = target
        self.error = None
        # Unprojected requests keep their original recipient accounting. An identified batch also
        # pins the representation for each transport, including a fresh transport given a snapshot.
        self.recipients = ()
        self.representations = {}
        self.declined = set()


_lock = threading.Lock()
_open: dict[str, _Pending] = {}


def canonical_peer(peer):
    return getattr(peer, 'canonical_clarify_projection', False) is True


def _current(pending):
    if pending.identity is None:
        return True
    authority, generation = pending.batch_owner
    # The authority stamps and clears its executing claim under this stream lock;
    # unlike _handle(), this fence never reads storage while either lock is held.
    return (authority.epoch == pending.identity['authority_epoch']
            and owned_by(authority, pending.session_id, pending.events)
            and authority.executing.get(pending.session_id) == generation)


@contextlib.contextmanager
def _locked_request(request_id):
    # Discover the stream without retaining the registry lock, then take the universal
    # stream -> registry order and recheck membership. Never wait for a stream under _lock.
    with _lock:
        captured = _open.get(request_id)
    stream_lock = captured.events.lock if captured is not None and captured.events is not None else contextlib.nullcontext()
    with stream_lock, _lock:
        yield captured if captured is not None and _open.get(request_id) is captured else None


def _projection(request_id, pending):
    from copy import deepcopy
    return {'request_id': request_id, 'identity': dict(pending.identity),
            'questions': deepcopy(pending.params['questions']), 'answers': dict(pending.locked), 'replayed': False}


def canonical_batches(events, session_id):
    with events.lock, _lock:
        return [_projection(rid, p) for rid, p in _open.items()
                if p.events is events and p.session_id == session_id and p.identity is not None and _current(p)]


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
        authority.authorize(actor, SessionRef(authority.profile_id, session_id), "session:respond", live_only=True)
    except AuthorityRefusal:
        return False
    live = authority.sessions.get(session_id)
    return live is not None and live.event_stream is events and actor in live.subscribers.copy().values()


def _is_decline(frame) -> bool:
    error = frame.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    return isinstance(code, int) and code in _DECLINE_CODES


def _all_declined(pending) -> bool:
    """Every viewer the request was written to has declined it, or disconnected (call under
    ``_lock``). A disconnect counts only for a request no reconnecting viewer gets again: a replayable
    prompt (sudo, secret, clarify) survives a reload of its only window, whose replay answers it."""
    recipients = (pending.recipients if pending.identity is None else
                  (peer for peer, _ in pending.representations.values()))
    return all(id(t) in pending.declined or (not pending.replay and getattr(t, "closed", False)) for t in recipients)


def _matching_recipient(pending, transport, identity) -> bool:
    if pending.identity != identity and identity is not None:
        return False
    if pending.identity is None:
        return True  # existing raw requests keep their historical behavior
    selected = pending.representations.get(id(transport))
    return selected is not None and selected[0] is transport and selected[1] is (identity is not None)


def is_response_frame(frame) -> bool:
    """A viewer's answer to one of the owner's requests: a string ``srq-`` id, a result/error, no method."""
    return (isinstance(frame, dict) and "method" not in frame and isinstance(frame.get("id"), str)
            and frame["id"].startswith("srq-") and ("result" in frame or "error" in frame))


def resolve(frame, *, session_ok=lambda session_id, events: True, answered=None, transport=None,
            identity=None) -> bool:
    """Settle the open request *frame* answers; False when nothing (here) waits for that id.
    ``session_ok(session_id, events)`` lets the caller refuse an answer from a connection not entitled
    to that session: the caller's own authority must own ``events``, the stream the request was sent on
    (session ids are only unique per profile, and ``_open`` is process-wide). ``answered(session_id)``
    runs, before the waiter wakes, when the frame is a result (not an error, so no decline; a skip or
    cancel result counts) to a request a reconnecting viewer is handed again (not an automatic window
    request: reads, a preview click, the tour, a theme apply). A failure in it is logged and changes
    nothing about the settlement. A targeted request settles only from its own *transport*, which must
    be entitled the same way.

    A decline (a raw decline error or an exact-identity batch decline) settles nothing while another
    recipient can answer. A window without a matching UI must not beat the window that acts (#113348)."""
    result = frame.get("result") if "error" not in frame else None
    projected_decline = (identity is not None and isinstance(result, dict) and result.get('outcome') == 'declined')
    if projected_decline and (transport is None or result.get('answers') != {}):
        return False
    decline = _is_decline(frame) or projected_decline
    with _locked_request(frame["id"]) as pending:
        if (pending is None or (pending.target is not None and transport is not pending.target)
                or not _current(pending) or not _matching_recipient(pending, transport, identity)
                or not session_ok(pending.session_id, pending.events)):
            return False
        if pending.target is None and decline:
            if pending.identity is None and not any(transport is peer for peer in pending.recipients):
                return True  # not an original recipient: the wait goes on
            pending.declined.add(id(transport))
            if not _all_declined(pending):
                return True
            result = None  # all recipients declined: preserve locks and settle as cancelled
        error = frame.get("error")
        pending.error = error if isinstance(error, dict) else None
        if pending.qids is not None:
            result = settle_batch(pending.locked, result)
        value = result.get("value") if isinstance(result, dict) else ""
        pending.value = value if isinstance(value, str) else ""
        pending.result = result if isinstance(result, dict) else None
        # The terminal value must be visible before a competing timeout sees removal.
        _open.pop(frame["id"], None)
    if answered is not None and pending.replay and "error" not in frame and not decline:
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
                      qids=None, replay=True, batch_owner=None):
    """The same round trip for a structured answer (``clarify``: ``ClarifyResult``): the viewer's
    ``result`` dict, or None on interrupt, timeout, an error response or no attached viewer.
    ``qids`` makes it a batch, which always ends with ``{answers: <locked so far>, outcome}`` once
    asked: ``lock_answer`` (the ``clarify.lock`` verb) answers it per question. ``replay`` as for
    :func:`ask_viewer`."""
    pending = _ask(events, session_id, method, params, cancelled=cancelled, timeout=timeout, qids=qids,
                   replay=replay, batch_owner=batch_owner)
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


def open_requests(events, session_id, *, canonical=False) -> list[dict]:
    """The requests still waiting on this live session's stream, oldest first, as their frames
    carried them (plus a batch's answers locked so far): what ``session.resume`` and
    ``session.events.since`` hand a reconnecting viewer to re-render (``OpenRequestEntry``)."""
    with events.lock, _lock:
        waiting_now = [(rid, p) for rid, p in _open.items()
                       if p.session_id == session_id and p.events is events and p.replay
                       and not (canonical and p.identity is not None) and _current(p)]
        return [_raw_replay(rid, p) for rid, p in waiting_now]


def _raw_replay(rid, pending):
    return {"id": rid, "method": pending.method,
            "params": {**pending.params, "answers": dict(pending.locked)} if pending.locked else dict(pending.params)}


def replay_batch_requests(events, session_id, transport, *, entitled):
    """Snapshot open requests and enroll this authorized transport in the representation it receives.

    A live peer never changes encoding mid-request. A reconnect uses a new transport, negotiates
    independently and can answer the still-open request without inheriting an old socket's decline.
    """
    raw, projected = [], []
    with events.lock, _lock:
        for rid, pending in _open.items():
            if pending.events is not events or pending.session_id != session_id or not pending.replay or not _current(pending):
                continue
            if pending.identity is None:
                raw.append(_raw_replay(rid, pending))
            elif entitled and id(transport) not in pending.declined:
                recipient = pending.representations.get(id(transport))
                if recipient is None:
                    recipient = pending.representations[id(transport)] = (transport, canonical_peer(transport))
                if recipient[1]:
                    projected.append({**_projection(rid, pending), 'replayed': True})
                else:
                    raw.append(_raw_replay(rid, pending))
    return raw, projected


def withdraw(events, session_id, method) -> int:
    """Settle every open *method* request on this live session's stream with no answer, the way a
    viewer that answered would: the asker reads None and every renderer gets ``request.cancel
    reason: resolved``."""
    with events.lock, _lock:
        settled = [_open.pop(rid) for rid, p in list(_open.items())
                   if p.session_id == session_id and p.events is events and p.method == method]
        for pending in settled:
            if pending.qids is not None:
                pending.result = settle_batch(pending.locked, ended='cancelled')
    for pending in settled:
        pending.event.set()
    return len(settled)


def lock_answer(request_id, question_id, answer, *, session_ok=lambda session_id, events: False, identity=None, transport=None):
    """Lock one answer of an open batch request (``clarify.lock``; editable until the last lock;
    ``None`` = skipped). Returns the question ids still unanswered; the lock that empties it settles
    the request with ``{answers, outcome: submitted}``. ``None`` when no open batch has that id or the
    caller may not answer its session (expired, or another profile's / session's request: see
    :func:`resolve`); ``ValueError`` for an unknown question id."""
    with _locked_request(request_id) as pending:
        if (pending is None or pending.qids is None or not _current(pending)
                or not _matching_recipient(pending, transport, identity)
                or not session_ok(pending.session_id, pending.events)):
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


def _request_recipients(pending):
    peers = pending.events.fanout.transports()
    if pending.identity is None or not peers:
        return peers
    authority, _ = pending.batch_owner
    live = authority.sessions.get(pending.session_id)
    if live is None or live.event_stream is not pending.events:
        return ()
    # Normal detach is loop-owned and does not take the stream lock. Snapshot the dict before
    # calling eligibility checks; recheck attachment there and let fanout drop detached peers.
    eligible = {id(peer) for actor in live.subscribers.copy().values()
                if (peer := authority.events.get(actor.transport_id)) is not None
                and may_settle(authority, actor, pending.session_id, pending.events)}
    # Only an attached actor with session:respond may receive an exact batch, even in raw form.
    return tuple(peer for peer in peers if id(peer) in eligible)


def _ask(events, session_id, method, params, *, cancelled, timeout, qids=None, replay=True,
         target=None, batch_owner=None):
    request_id = f"srq-{uuid.uuid4().hex[:12]}"
    pending = _Pending(session_id, qids, events, method, {"session_id": session_id, **params}, replay,
                       target=target, batch_owner=batch_owner)
    # Stream -> registry is the publication/snapshot lock order. Never call publication,
    # observers or overflow handlers with the registry lock held: they may snapshot or settle.
    with events.lock:
        if target is None:
            pending.recipients = _request_recipients(pending)
            if not pending.recipients:
                return None
            if pending.identity is not None:
                pending.representations = {id(peer): (peer, canonical_peer(peer)) for peer in pending.recipients}
        elif getattr(target, "closed", False):
            return None
        with _lock:
            if not _current(pending):
                return None
            _open[request_id] = pending
        raw = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": pending.params}
        if target is not None:
            if target.write(raw) is False:
                with _lock:
                    _open.pop(request_id, None)
                return None
        elif pending.identity is None:
            events.fanout.write(raw)
        else:
            # Publication and settlement use the same frozen selection, even if the peer
            # changes its declaration between enqueuing the projected and raw frames.
            modes = {key: selected for key, (_, selected) in pending.representations.items()}
            events.publish(session_id, _projection(request_id, pending), event_type='clarify.batch.request',
                           execution={'execution_generation': pending.identity['execution_generation']},
                           select=lambda peer: modes.get(id(peer)) is True)
            events.fanout.write(raw, select=lambda peer: modes.get(id(peer)) is False)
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
        if target is None and pending.recipients:
            with _lock:
                gone = _all_declined(pending)
            if gone:
                reason = "interrupted"  # every recipient declined or disconnected: none is left to answer
                break
    with events.lock, _lock:
        still_open = _open.pop(request_id, None) is pending
        if still_open and pending.qids is not None:
            # A batch keeps every answer locked before the wait ended (main's sidecar: "locked
            # answers survive a timeout"); sudo/secret have no question ids and stay unanswered.
            pending.result = settle_batch(pending.locked,
                                          ended="cancelled" if reason == "interrupted" else "timed_out")
    if still_open:
        # The same teardown main's renderers key on (``request.cancel``): the card closes and a
        # timed-out password prompt says so.
        _publish_cancel(events, session_id, request_id, pending, reason)
        session_prompt_hooks.request_settled(hooked, reason)
        return pending if pending.qids is not None else None
    # Settled by a viewer (a response frame or the last ``clarify.lock``): every OTHER viewer still
    # shows the card, and a classic CLI is parked inside its modal callback. Withdraw it everywhere
    # with ``reason: resolved`` (``RequestCancelReason``) so each renderer closes the matching card and
    # the CLI's connection thread releases its modal (``hermes_cli.gateway_agent``). No answer rides it.
    # A targeted request (the user's device) was never shown to anyone else: nothing to withdraw, and a
    # frame per device.exec would crowd real events out of the replay ring.
    _publish_cancel(events, session_id, request_id, pending, "resolved")
    session_prompt_hooks.request_settled(hooked, "resolved")
    return pending


def _publish_cancel(events, session_id, request_id, pending, reason):
    if pending.target is not None:
        return
    payload = {"id": request_id, "method": pending.method, "reason": reason}
    if pending.identity is not None:
        payload["identity"] = dict(pending.identity)
    with contextlib.suppress(Exception):
        events.publish(session_id, payload, event_type="request.cancel")
