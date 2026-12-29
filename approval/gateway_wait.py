"""Blocking gateway approval wait for :mod:`approval.gate`.

Mirrors the CLI's synchronous ``input()`` flow: the agent thread enqueues a
pending approval, the gateway notifies the user, and the thread blocks until
``/approve`` / ``/deny`` resolves it or the approval timeout elapses. Multiple
threads (parallel subagents, execute_code RPC handlers) can block concurrently
— each gets its own ``threading.Event``; ``/approve`` resolves
the one waiting (several: the ones it names, ``typed_answer_targets``), ``/approve all``
every pending entry. Queue state (``_gateway_queues``,
``_lock``) is owned by ``approval.gate`` and reached through that module at
call time.
"""

import hashlib
import logging
import threading
import time
import uuid
from collections.abc import Callable

from tools.context import get_interrupt_reason, is_interrupted
from approval import context as _ctx
from approval.human_wait import activity_heartbeat, human_wait_window

logger = logging.getLogger("approval.gate")


class _ApprovalEntry:
    """One pending dangerous-command approval inside a gateway session."""
    __slots__ = ("authority", "cancelled", "card_deny_only", "data", "ended", "event", "expired", "identity", "include",
                 "name_required", "observers", "on_screen", "owner", "reason", "result", "settle", "text_deny_only",
                 "typed_number")

    def __init__(self, data: dict):
        self.owner = None
        # False while a plugin or a model writes the prompt's explanation line: identical calls join the request, but
        # an answer that names no request must not reach a command nobody has seen yet (:func:`live_entries`).
        self.on_screen = True
        # A stop withdrew a required approval beside this suggestion: an unnamed approve must not answer it.
        self.name_required = False
        # What ``/approve <number>`` calls this entry, once a reply listed it
        # (``approval.schedule_card.number_required_approvals``).
        self.typed_number: int | None = None
        # Coalescing key: a digest of what will EXECUTE (set by the waiter), not just the possibly
        # redacted text in ``data``. Kept off ``data`` like ``authority``.
        self.identity = _identity_digest(data.get("command", ""))
        self.event = threading.Event()
        # True once whoever asked stopped waiting: the entry takes no answer from then on (``live_entries``).
        self.ended: Callable[[], bool] | None = None
        self.data = dict(data)
        self.data.setdefault("request_id", uuid.uuid4().hex)
        # Born Deny-only: a card tap may only deny until a renderer proves its card shows the whole
        # command (#62359), so no tap can approve an entry in the window before its card is drawn.
        self.card_deny_only = True
        # A normal text prompt never lifts the card mark. Only an explicit Deny-only
        # text prompt limits typed answers; host clients have their own full view.
        self.text_deny_only = False
        # Who may answer (gateway.approval_actor): the turn's actor, approvers and admins. Kept off
        # ``data`` so the prompt and replay payloads sent to clients stay exactly what was raised.
        self.authority = _ctx.exec_prompt_authority()
        # Surface hook run once when the wait ends by ANY path (answer, timeout, interrupt, /approve from
        # another client): the tui_gateway withdraws its open server→client request through it.
        self.settle = None
        self.observers = []
        self.result: str | None = None  # "once"|"session"|"always"|"deny"
        # Free-text reason from ``/deny <reason>`` so the agent can adapt, not just hear "denied".
        self.reason: str | None = None
        # The jobs a batched schedule card's answer kept (1-based); None = all of them.
        self.include: list | None = None
        # Why the prompt was withdrawn with nobody answering (interrupt cause, session teardown);
        # followers and teardown read it so a withdrawn prompt never renders as a user deny.
        self.cancelled: str | None = None
        # The prompt timed out unanswered; followers woken by its event adopt that timeout.
        self.expired = False


def live_entries(queue: list) -> list:
    """The entries of *queue* an answer can still reach, oldest first: on screen, and still waited for. One whose
    asker stopped waiting stays queued until its waiter next polls (about a second), only so that its card is
    marked expired: an answer in that window belongs to a live request. Caller holds ``approval.gate._lock``."""
    return [e for e in queue if e.on_screen and (e.ended is None or not e.ended())]


def _identity_digest(text) -> str:
    return hashlib.sha256(str(text).encode("utf-8", "surrogatepass")).hexdigest()


def _same_answerers(leader: dict, follower: dict) -> bool:
    """A follower adopts its leader's answer only when the same people may give it: the default
    (``approvers: ["*"]``, anyone admitted) or the same requester. Otherwise another requester's
    deny (or grant) would answer this wait without its own requester's say."""
    if leader.get("approvers_only") != follower.get("approvers_only"):
        return False
    if "*" in (follower.get("approvers") or []) and "*" in (leader.get("approvers") or []):
        return True
    return leader.get("requester_id") == follower.get("requester_id") and leader.get("approvers") == follower.get("approvers")


def _poll_event(event: threading.Event, session_key: str, *, interrupt_log: str,
                timeout_s: int | None = None, ended: Callable[[], bool] | None = None) -> str:
    """Wait on *event* until it fires, the turn is interrupted, or approvals.timeout
    elapses (or *ended* says nobody waits for the answer any more, which expires it early);
    returns ``"set"`` | ``"interrupted"`` | ``"timeout"``. Polls in ~1s
    slices so activity heartbeats reach the agent's inactivity tracker every ~10s —
    otherwise the gateway watchdog kills the agent while the user is still
    responding (mirrors ``_wait_for_process()`` cadence). The loop is recorded as
    human-wait time so the concurrent batch deadline excludes it.

    Any interrupt (/stop, inactivity timeout, delegation teardown) ends the wait
    fail-closed: the command does not run. Who caused it is read from the
    per-thread interrupt-cause channel (``get_interrupt_reason()``, a trusted fixed
    category), never inferred from message text, so the caller can report a
    withdrawn prompt without inventing a user refusal."""
    deadline = time.monotonic() + max(_ctx._get_approval_timeout() if timeout_s is None else timeout_s, 0)
    heartbeat = activity_heartbeat("waiting for user approval")
    with human_wait_window(session_key):
        while True:
            # The poll loop below is verifiably blocked on a human answer (the user tapping approve/deny on
            # the gateway surface), bounded by the approval timeout. Record it as human-wait time so the
            # concurrent batch deadline excludes it (#79719).
            if is_interrupted():
                logger.info(interrupt_log, session_key)
                return "interrupted"
            remaining = deadline - time.monotonic()
            if remaining <= 0 or (ended is not None and ended()):
                return "timeout"
            if event.wait(timeout=min(1.0, remaining)):
                return "set"
            heartbeat()


def _cancel_cause(state: str, entry) -> str | None:
    """Why the wait ended with nobody answering: the turn was interrupted (cause from the
    per-thread channel — a user /stop or a parent's delegation teardown), the entry was
    withdrawn with a stamped cause (leader interrupted, session torn down), or the turn ended
    under the prompt (notifier unregistered, result never set). ``None`` for a real answer
    or a plain timeout."""
    if state == "interrupted":
        return get_interrupt_reason() or "turn interrupted"
    if state == "set" and entry.result is None:
        return entry.cancelled or "the turn ended before the prompt was answered"
    return None


def _finish(payload: dict, resolved: bool, choice: str | None, reason, **extra) -> dict:
    """Fire the post hook and build the decision dict. Unresolved (timeout) and
    a None choice both mean the user never answered; ``cancelled`` carries the
    cause when the prompt was withdrawn rather than answered."""
    _ctx._fire_approval_hook("post_approval_response", **payload, choice=_hook_choice(resolved, choice, extra), **extra)
    return {"resolved": resolved, "choice": choice, "reason": reason, **extra}


def _hook_choice(resolved: bool, choice: str | None, extra: dict) -> str:
    """Observer-facing outcome of a wait: the choice, else ``cancelled`` / ``timeout``."""
    if extra.get("cancelled"):
        return "cancelled"
    return (choice or "timeout") if resolved else "timeout"


def _await_coalesced_leader(session_key: str, leader, payload: dict):
    """Wait on an already-pending identical approval instead of re-prompting.
    Adopts the leader's decision: ``session``/``always`` → approval (same dict
    shape as a direct resolution; persistence stays the caller's and is
    idempotent across leader and followers); ``deny`` → denial carrying the
    leader's reason; leader timeout / our own deadline → unresolved. ``once``
    returns ``None``: single-use consent covers only the leader's execution,
    so the caller must issue a fresh prompt. Hooks fire with ``coalesced=True``
    so observers see the follower's lifecycle without a duplicate prompt."""
    _ctx._fire_approval_hook("pre_approval_request", **payload, coalesced=True)
    # The leader's captured timeout (when stamped), so a config edit mid-wait can't end the follower first; plus the
    # ceiling of approvals.explain_timeout, as the leader's own clock starts once its line is written.
    timeout_s = leader.data.get("timeout_s")
    state = _poll_event(leader.event, session_key,
                        timeout_s=timeout_s if timeout_s is None or leader.on_screen else timeout_s + 30,
                        interrupt_log="Coalesced approval wait interrupted — "
                                      "returning deny for session %s")
    if state == "set" and leader.result is None and leader.expired:
        state = "timeout"
    cancelled = _cancel_cause(state, leader)
    if state == "interrupted":
        # Deny only OUR follower; the leader thread handles its own signal.
        choice, resolved = "deny", True
    elif state == "timeout":
        choice, resolved = None, False
    else:
        choice = leader.result
        resolved = choice is not None
    if choice == "once":
        # The post hook fires for the fresh prompt's own lifecycle, not here.
        return None
    extra = {"cancelled": cancelled} if cancelled else {}
    return _finish(payload, resolved, choice, getattr(leader, "reason", None), coalesced=True, **extra)


def _await_gateway_decision(session_key: str, notify_cb, approval_data: dict, *, surface: str = "gateway",
                            identity: str | None = None, coalesce: bool = True,
                            ended: Callable[[], bool] | None = None, explain=None) -> dict:
    """Enqueue *approval_data*, notify the user, and block until resolved or timed
    out. Shared by the terminal command guard, the execute_code guard, the plugin
    escalation gate, and MCP elicitation. Returns ``{"resolved", "choice",
    "reason"}`` or ``{"resolved": False, "choice": None, "notify_failed": True}``
    when the notify callback raised. Persisting the choice and building the
    tool-facing result stay with the caller.

    Identical concurrent approvals (same *identity* — the executed command, defaulting to the
    displayed ``command`` — and pattern-key set) are coalesced: parallel tool calls would
    otherwise fire N identical prompts the user must /approve N times while the agent sits wedged. Followers adopt
    the leader's ``session``/``always``/``deny``/timeout; a ``once`` covers only
    the leader, so the followers fall through to ONE fresh prompt they coalesce on.

    ``coalesce=False`` keeps this request its own prompt: a once-only action (a connector send the
    card could not fully name) is consent for this one call, so neither a parallel call nor any
    answer to another prompt may decide it.

    *ended* turns true when whoever asked stopped waiting: the prompt then takes no answer and expires, so
    a later bare ``/approve`` answers a live request; already true, nothing is asked. Pass it only with ``coalesce=False``: a follower's own
    request may outlive the leader's.

    *explain* (``approval.explain.explainer``) writes the prompt's ``explanation`` line. A follower shows nothing, so
    it is not asked for one. While a plugin or a model writes it, the answer time has not started, a typed answer
    passes the request by, and a turn that ends withdraws it before anyone is asked."""
    from approval import gate as _approval
    from agent.terminal_approval_batch import approval_published, preparing_terminal_approval, register_prepared_approval

    if ended is not None and ended():
        return {"resolved": False, "choice": None, "reason": None}
    primary_key = approval_data.get("pattern_key", "")
    if surface == "gateway":
        surface = _ctx.gateway_approval_surface()
    payload = {
        "command": approval_data.get("command", ""),
        "description": approval_data.get("description", ""),
        "pattern_key": primary_key,
        "pattern_keys": list(approval_data.get("pattern_keys", [primary_key])),
        "session_key": session_key, "surface": surface,
    }
    from approval.notify_lease import current
    owner = current(session_key)
    keys = list(approval_data.get("pattern_keys") or [])
    entry = _ApprovalEntry(approval_data)
    if identity is not None:
        # Two commands that render alike after redaction must not share one session/always answer.
        entry.identity = _identity_digest(identity)
    if not coalesce:
        # Unique per request: no follower can join it, and it joins no leader.
        entry.identity = _identity_digest(f"uncoalesced:{entry.data['request_id']}")
    entry.owner, entry.ended = owner, ended
    # Captured before the entry is published: a coalesced follower can find it while the pre-request
    # hooks still run, and must wait this same timeout rather than re-read a since-edited config.
    timeout_s = entry.data["timeout_s"] = _ctx._get_approval_timeout()

    if explain is not None and not explain.asks_someone():
        if line := explain():  # a built-in sentence takes no time: the request is on screen once it is queued
            entry.data["explanation"] = line
        explain = None

    def _enqueue() -> None:
        register_prepared_approval(session_key, entry)
        _approval._gateway_queues.setdefault(session_key, []).append(entry)

    # The leader lookup and our enqueue are ONE critical section: split, two identical requests both
    # miss each other, both enqueue and the user gets duplicate prompts. A ``once`` releases the
    # followers to prompt for themselves; they re-coalesce behind whichever re-prompts first, so the
    # user still sees one prompt at a time (the answered leader is already off the queue).
    while True:
        with _approval._lock:
            leader = None
            if not preparing_terminal_approval():
                leader = next((e for e in _approval._gateway_queues.get(session_key, [])
                               if e.owner is owner and e.identity == entry.identity
                               and list(e.data.get("pattern_keys") or []) == keys
                               and _same_answerers(e.authority, entry.authority)), None)
            if leader is None:
                entry.on_screen = explain is None
                _enqueue()
                break
        adopted = _await_coalesced_leader(session_key, leader, payload)
        if adopted is not None:
            return adopted

    def _drop_entry(state: str) -> str | None:
        """Leave the queue and return the choice committed so far. Reading ``entry.result`` and
        removing the entry are one critical section under the approval lock: ``resolve_gateway_approval``
        commits under the same lock, so a choice that landed after the deadline check but before this
        removal is still ours to honour, and one arriving later finds no entry (the client is told
        nothing was pending instead of being acked "ok" while the agent denies)."""
        with _approval._lock:
            choice = entry.result
            queue = _approval._gateway_queues.get(session_key, [])
            if entry in queue:
                queue.remove(entry)
            if not queue:
                _approval._gateway_queues.pop(session_key, None)
            settle, entry.settle = entry.settle, None
            observers, entry.observers = entry.observers, []
            if choice is None and state in ("timeout", "notify_failed"):
                # Coalesced followers block on this event: wake them with the leader's outcome rather than
                # leaving them waiting their own full timeout on a prompt that no longer exists.
                entry.expired = state == "timeout"
                if entry.expired:
                    from approval.expired_rules import record_expired
                    record_expired(session_key, entry.data, authority=entry.authority)
                if state == "notify_failed":
                    entry.cancelled = "the approval prompt could not be delivered"
                entry.event.set()
        if settle is not None or observers:
            # ``request.cancel`` carries a RequestCancelReason: a choice committed from another surface is
            # ``resolved``; a withdrawn entry (woken with no choice — session torn down, turn ended, client
            # cannot answer) is ``session_closed``; never the raw poll-state token "set".
            if state == "timeout" and choice is not None:
                reason = "resolved"
            elif state == "set":
                reason = "resolved" if choice is not None else "session_closed"
            else:
                reason = state
            for callback in ([settle] if settle is not None else []) + observers:
                try:
                    callback(reason)
                except Exception:
                    logger.debug("approval settle hook failed", exc_info=True)
        return choice

    if explain is not None:
        line = explain()
        if (stopped := is_interrupted()) or entry.event.is_set():  # nobody is asked: the turn, session or batch ended
            entry.cancelled = _cancel_cause("interrupted" if stopped else "set", entry)
            entry.event.set()  # followers wake with the cause too
            _drop_entry("interrupted" if stopped else "set")
            return {"resolved": True, "choice": "deny", "reason": None, "cancelled": entry.cancelled}
        with _approval._lock:
            if line:  # on the entry, so a client that re-reads the pending prompt shows it too
                entry.data["explanation"] = line
            entry.on_screen = True

    from approval.human_input_hooks import human_input_request
    with human_input_request("approval", prompt=payload["command"], session_key=session_key) as human:
        # Plugins hear about the request before the gateway does (real-time observers).
        _ctx._fire_approval_hook("pre_approval_request", **payload)
        # Bridges sync agent thread → async gateway.
        try:
            notify_cb(dict(entry.data))
            approval_published()
            # Bounded delivery trace (#138133): the notifier completed without raising, which is
            # the last record the wait side has of the prompt until it settles. Correlation only —
            # never the command text or chat identifiers.
            logger.info(
                "Approval prompt handed to gateway notifier (request_id=%s, session=%s, surface=%s)",
                entry.data.get("request_id"), session_key, surface)
        except Exception as exc:
            logger.warning("Gateway approval notify failed: %s", exc)
            _drop_entry("notify_failed")
            _ctx._fire_approval_hook("post_approval_response", **payload, choice="notify_failed")
            human.outcome = "notify_failed"
            return {"resolved": False, "choice": None, "notify_failed": True}

        state = _poll_event(entry.event, session_key, timeout_s=timeout_s, ended=ended,
                            interrupt_log="Approval wait interrupted — returning deny for session %s")
        cancelled = _cancel_cause(state, entry)
        if state == "interrupted":
            # Coalesced followers wake with the cause instead of a deny nobody issued.
            entry.cancelled = cancelled
            entry.event.set()
        choice = _drop_entry(state)
        if state == "interrupted":
            # Our own decision stays a fail-closed deny.
            choice = "deny"
        # A choice that landed in the gap between the deadline check and leaving the queue is an answer,
        # not a timeout (#112548) — the same first-settlement rule as server_requests.send().
        resolved = state != "timeout" or choice is not None
        extra = {"cancelled": cancelled} if cancelled else {}
        human.outcome = _hook_choice(resolved, choice, extra)
        # Bounded settle trace (#138133): without this, a timeout that nobody answered leaves no
        # gateway-side record of how the wait ended — only the BLOCKED text the agent sees.
        logger.info(
            "Approval wait ended (state=%s, resolved=%s, choice=%s, request_id=%s, session=%s)",
            state, resolved, choice, entry.data.get("request_id"), session_key)
        decision = _finish(payload, resolved, choice, entry.reason, **extra)
        return {**decision, "include": entry.include} if entry.include is not None else decision
