"""Gateway-owned live sessions and canonical durable FIFO scheduling.

Only the runtime bootstrap holding profile ownership may initialize this service.
Transport attachment never constructs an agent or takes a turn lease.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
from contextvars import ContextVar, copy_context
from dataclasses import asdict, dataclass, field
from functools import partial
from itertools import count
import sqlite3
import threading
import time
from types import SimpleNamespace
import uuid

from gateway.session_contract import (
    CANONICAL_GATEWAY_PROTOCOL, SUBSCRIPTION_REQUIRED, AdmissionReceipt, PendingAdmission, SessionActor, SessionHandle,
    SessionRef, Submission, SubscriptionSnapshot)
from gateway.run_inbound_reaped import evict_reaped_agent_off_loop
from gateway.session_backfills.legacy_rows import backfill_compression_created_sources, backfill_legacy_session_owners
from gateway.session_events import READ_THEN_LOCK_READS, Overtaken, SessionEvents
from gateway import session_input_cancel, session_queue_hold, session_queued_controls
from gateway.session_live_listing import execution_state, masked_pending, running_turn_started_at, shown_before_read
from gateway.session_pending_controls import PendingControls
from gateway.reply_delivery import reconcile_local_replies
from gateway.session_persistence import authority_persistence
from gateway.session_busy_controls import accept_person_input
from gateway.session_runtime_workers import cancel_turn_warmup, track_mutation, tracked_write
from gateway.session_producer_lifecycle import drop_producer_turn, mark_producer_admission
from gateway.session_worker_return import clear_worker_returned, spare_finished_agent, worker_returned
from gateway.user_device_bridge import note_connection as note_device_connection, release_if_not_local
from agent.stream_diag import TurnTrace, park_turn_trace
from hermes_cli.observability.shared_metrics_busy import busy_row_settled
from persistence.authority.admissions import AdmissionHold, GateRefusal
from persistence.authority.vocabulary import STEERING
from persistence.core.answering import answers_client
from persistence.core.errors import STORE_FAILURES, AuthorityRefusal, CorruptStoreError, StoreReplaced
from storage_errors import is_disk_full_error

# Capped backoff for a claim refused by transient storage (writer lock, full disk).
_CLAIM_RETRY_MIN_S, _CLAIM_RETRY_MAX_S = 0.25, 5.0
# Longest a settled turn's adapter may hold its adopted crash marker before the follower is claimed.
_MARKER_RELEASE_WAIT_S = 60.0
# True in the admitting task once ``admit_native``'s shielded ledger write began: a caller cancelled
# after that may still see the row commit, so it must not release the media the write commits.
native_write_started = ContextVar('native_write_started', default=False)
# Set by the messaging ingress around ``admit_native``: True, or the busy caller's acceptance future.
# Such an input is fenced by a later /stop or /new of its route (``fence_route``), and the future is
# released once the input queues behind an earlier one of its chat, so a serial reader moves on
# while acceptance itself still waits for the commit.
messaging_admission: ContextVar[bool | asyncio.Future | None] = ContextVar('messaging_admission', default=None)


# The reader doesn't yet know which profile (and hence route epoch) owns a relay frame.
# Order arrivals and stops on one clock, then compare only against the resolved route.
route_order = count(1)


def native_principal_id(source):
    """The admission principal of a native messaging input from *source* (``_admit_native``)."""
    import json
    return 'messaging:' + json.dumps([source.profile, source.platform.value, source.chat_id,
                                      source.thread_id, source.user_id], separators=(',', ':'))


def native_request_id(message_id, edit_revision=None):
    """The admission request id of a native input with provider id *message_id* (None without one)."""
    if not message_id:
        return None
    request_id = str(message_id)
    if edit_revision:
        request_id += ':edit:' + edit_revision  # an edit is its own input, not a changed replay of the send
    return request_id


def admission_row(record):
    """The admission row dict of *record* (None stays None) that the drain, the settlement and the
    producers read; a claim's row keeps its ``transcript_mark``."""
    if record is None:
        return None
    row = asdict(record)
    row.pop('queued_owner_epoch', None)
    row.pop('batch', None)
    return row


@dataclass
class LiveSession:
    source: object
    route: str
    task: asyncio.Task | None = None
    subscribers: dict = field(default_factory=dict)
    event_stream: SessionEvents = field(default_factory=SessionEvents)
    cancelled_requests: collections.OrderedDict = field(default_factory=collections.OrderedDict)
    controls: PendingControls = field(init=False)
    # The messaging ingress tells the platform user about a pause (unknown head, preflight
    # refusal) once, then at most every few minutes (session_ingress.pause_notice), not per
    # message; the drain clears it when the FIFO moves again. None: not told this episode.
    pause_notified_at: float | None = None
    pause_notified = property(lambda self: self.pause_notified_at is not None, lambda self, told: setattr(
        self, 'pause_notified_at', time.monotonic() if told else None))
    # Failed-delegation wakes run in a row with no viewer (session_completion_notes.UNATTENDED_WAKE_LIMIT).
    unattended_wakes: int = 0
    mutation_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Held by the FIFO claim and by compress across its summarization (LOCAL compress runs outside
    # ``mutation_lock`` so admissions are not parked behind an LLM call; messaging /compress holds
    # ``mutation_lock`` because its transcript write cannot be rolled back): no turn is claimed
    # under a compression that is still preparing its replacement transcript.
    claim_gate: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Set by ``_schedule`` while a drain is alive. The claim commits off-loop, so input admitted
    # after its transaction read the FIFO would otherwise be stranded by a drain that exits idle.
    rescan: bool = False
    # admission id -> its started claim, from the moment the settlement worker starts the terminal
    # write until the completion frame is published. The write runs outside ``event_stream.lock``
    # (a contended SQLite writer must not stall loop-side lock takers); readers holding that lock
    # still see the claim as started, so no snapshot shows a terminal row without its completion.
    settling: dict = field(default_factory=dict)
    # admission_id -> (terminal-looking row, stored result) of a reply a full disk ended unsaved: its
    # claim is still started, but receipt and pending readers see the turn its viewers saw end
    # (``session_settlement_recovery._settle_when_space_returns``) until the settlement commits.
    shown: dict = field(default_factory=dict)
    # The old owner cannot deliver controls after handing this claim to its successor.
    handed_off_generation: int | None = None
    # The last claim, and its generation once a stop sent it back to the queue (gateway/session_claim_return.py).
    claim: object = None
    returned_generation: int | None = None
    return_task: object = None  # that return's write
    # ``(revision key, payload)`` of the last ``session.context_breakdown``: Desktop re-polls it on
    # every idle mount and reconnect, and a rebuild walks the whole stored transcript (#140667).
    context_breakdown: tuple | None = None
    # The compacted size an off-turn compaction published (``session_usage.publish_compacted_context``):
    # what ``session.stats`` / a resume snapshot answers until an agent measures the session again.
    compacted_context: dict | None = None
    # A viewer attached while a guarded deferred pick awaits consent: the next boundary asks again.
    reask_pick: bool = False
    # (principal, effort) of a ``/reasoning`` command that arrived while a turn ran: applied in memory at
    # once, committed to the policy at the next boundary (gateway/session_setting_commands.py).
    pending_reasoning: tuple | None = None
    # Folder a ``desktop_project`` tool call moved this chat to mid-turn: committed as its ``workspace``
    # mutation at the next boundary (gateway/local_desktop_ui.py, session_mutation_policy.py).
    pending_workspace: str | None = None
    # The background-review guard of a cold ``/refine`` (gateway/session_refine.py): its side agent is
    # per call, so the run token lives here; a second /refine joins it and the next turn cancels it.
    review: SimpleNamespace = field(default_factory=SimpleNamespace)
    # Revision of the last ``session.control.update`` (gateway/session_control_actions.publish): a tool
    # completion republishes only when a tool actually moved the goal/loop/heartbeat state.
    control_revision: str = ""
    # Tickets ordering control publishes whose snapshot is read off the loop: the last one scheduled
    # wins, so a slow read cannot land over a newer state (gateway/session_control_actions.publish).
    control_seq: int = 0
    control_published_seq: int = 0
    # The same for ``session.info`` pending publishes (``SessionAuthority._publish_pending``).
    pending_ticket: int = 0
    pending_published: int = 0
    pending_retry_scheduled: bool = False
    pending_retry_dirty: bool = False
    pending_retry_pending: bool = False
    pending_retry_local_info: bool = False
    pending_retry_timer: object = None
    pending_retry_task: object = None
    # ``(execution stamp,)`` the last viewer close completed at: a drain alive then retires the closed
    # conversation at its idle exit unless a turn claimed since (gateway/session_retirement.py).
    closed_stamp: tuple | None = None
    # A conversation retirement let go that an RPC brought back: its re-retirement check
    # (``session_retirement.touch_restored``), pushed back by each authorize.
    retire_timer: object = None
    # Last-viewer detaches between losing their subscriber and recording the close (``detach``).
    detaching: int = 0
    parked: set = field(default_factory=set)  # subscriptions an archive parked (session_viewer_close.park_viewers)
    viewer_revision: int = 0  # an attach invalidates startup's prepared close, even after a live handoff
    # Set while a plugin's turn waits for the session's background work (run_plugin_injection
    # ``admission_turn_scope``): a person's input queued behind it sets it and ends that wait.
    background_wait: threading.Event | None = None
    # This owner's view of the request ids a person's Stop held (``session_queue_hold``, stored with the
    # admissions): no head among them is claimed until a Resume or new input; ``hold_version`` counts lifts and reads,
    # ``hold_stops`` the Stops (a release begun before one never lifts it), ``hold_successors`` in-flight admissions.
    held_requests: set = field(default_factory=set)
    hold_version: int = 0
    hold_stops: int = 0
    hold_successors: dict = field(default_factory=dict)

    def __post_init__(self):
        self.controls = PendingControls(self.event_stream)

    @property
    def detached(self):
        """A messaging conversation its chat moved past (``name_lane``): its turns and Stop act on
        it alone, on its own key, and reach its app viewers only (gateway/session_detached.py)."""
        from gateway.session_detached import detached_route_of
        return detached_route_of(self.source) is not None


def _log_drain_failure(task):
    """A dead pump is the one failure this module must never swallow."""
    if task.cancelled() or task.exception() is None:
        return
    import logging
    logging.getLogger(__name__).error('Session drain task died: %r', task.exception())



@contextlib.asynccontextmanager
async def keyed_turn(table, key, *, queued=None):
    """One FIFO turn per *key*: ``table[key]`` is ``[asyncio.Lock(), holder + waiters]``, created on
    first use and deleted when the last one leaves. asyncio's Lock is FIFO and a cancelled waiter gives
    up only its own place. *queued* runs (before waiting) when an earlier turn holds or awaits the key."""
    entry = table.setdefault(key, [asyncio.Lock(), 0])
    entry[1] += 1
    if queued is not None and entry[1] > 1:
        queued()
    try:
        async with entry[0]:
            yield
    finally:
        entry[1] -= 1
        if not entry[1]:
            del table[key]


class SessionAuthority:
    def __init__(self, runner, *, profile_id, instance_id, epoch, persistence):
        self.runner = runner
        self.profile_id = profile_id
        self.instance_id = instance_id
        self.persistence = persistence
        self.epoch = epoch
        self.sessions = {}
        # Detached workers: survivors awaiting drain, holds awaiting verification, re-checks per hold,
        # and in-flight handshakes (True on handoff: a successor inherits the worker rather than stopping it).
        self.detached_resume_slots = {}
        self.detached_hold_slots = {}
        self._detached_hold_checks = {}
        self._managed_reattaching = {}
        self.waiters = {}
        self.events = {}
        self.native_waiters = set()
        # Queued native admission id -> its admitting event's raw_message (an adapter with
        # ``claim_admission_turn`` only), in memory until the row ends: its turn and no-waiter reply bind it.
        self.admission_raw = {}
        # Same lifetime as queued raw data. Never restamp a row on redelivery.
        self._queued_relay_arrivals = {}
        # Ids taken (``take_admission_raw``) while some admission write may still publish its entry:
        # that late publication is dropped. Emptied whenever no publication is in flight.
        self._raw_lock, self._raw_publishing, self._raw_taken = threading.Lock(), 0, set()
        self.pending_results, self._worker_returned = {}, {}  # latter: session_worker_return's marks
        # Replies of recovered no-waiter turns, sent only once their terminal outcome commits.
        self.pending_deliveries = {}
        # Stops accepted for a running generation whose agent does not exist yet
        # (first-turn construction); consumed by adopt_agent, keyed session -> generation.
        self.pending_stops = {}
        # session -> (generation, reason): a gateway restart/shutdown Stop latched before that generation's agent
        # or managed worker existed; it labels the adopted agent's interrupt, or a pre-bootstrap result (GW-22).
        self.pending_stop_causes = {}
        # session -> (generation, [(text, voice, client)]) accepted before that generation adopted an agent;
        # adopt_agent hands it to that agent (never a later generation's), the drain drops the rest.
        self.pending_steers = {}
        # session -> (generation, {admission_id: delivered}): queued admissions prompt.steer_queued handed
        # to that running claim (gateway/session_queued_controls.py); its settlement decides each one.
        self.steer_transfers = {}
        self.launch_sources = {}  # session -> its frozen launch source (session_queued_controls)
        # Closed local conversations ``session_retirement`` let go (a restored one may linger here until
        # it is deleted or retired again): their source and frozen policy stay on the local adapter.
        self.retired_local = set()
        self._pending_branch_policies = {}  # branch commits not yet visible to launch-secret cleanup
        # Every conversation ``session_retirement`` let go and not yet deleted -> its route: a delete or
        # prune of one not in memory still evicts that route's cached agent.
        self.retired_routes = {}
        # session -> generation of the last Stop delivered to a live agent. A repeated
        # Stop can land on the session's reusable cached agent after that turn's finalizer
        # cleared it; the next generation's adopt_agent drops it instead of starting interrupted.
        self.delivered_stops = {}
        # session -> (generation, agent) its turn adopted. Until then the resident agent is the
        # previous turn's cached one, which pre-turn compression or a changed agent config
        # replaces, so a Stop that only reached it would let the rebuilt agent run the turn. After
        # it, a Stop goes to this agent, never through a cache that may have evicted it.
        self.adopted = {}
        # Queued admissions whose cancellation may have committed before its observers settled.
        self.cancel_obligations = set()
        # Set by profile retirement (unserve): the drain claims no successor after its running turn.
        self.retiring = False
        self.retired = False
        self._classic_evict_at = {}  # route -> last leaked/reaped-slot eviction check (monotonic)
        self.executing = {}  # session id -> generation whose execution is in progress (publish fence)
        self._loop = None
        self._stopping = False
        self._stop_hands_off = False  # the stop has a successor owner (``stop_authority_turns``)
        self._pending_retry_tasks = set()
        # session id -> end_reason of a last-viewer close still waiting for an idle FIFO
        # (gateway/session_viewer_close); a viewer attaching again cancels it.
        self.pending_closes = {}
        self.orphan_closes = {}  # session id -> grace timer of a session left with no viewer, never closed
        self.queued_closes = collections.deque()
        self.close_worker = None
        # Logical owner rotated away by the exhaustion auto-reset -> its session key: an admission
        # that reserved it before the rotation commits on that key's current route instead.
        self.rotated_owners = {}
        # Route key -> [lock, holder + waiters] of the native admissions in flight (``_route_turn``, ``keyed_turn``).
        self._route_turns = {}
        # Per route: (number of stops/resets, last fence's order relative to relay arrivals). Kept
        # for the owner's life: an input or command turn holding an older
        # value never commits, and a reset entry could read as an old epoch again.
        self._route_epochs = {}
        # route -> the compression-exhaustion auto-reset its LOCAL turn deferred: the store refuses a
        # reset while that turn's admission is started, so the drain runs it once the turn settles.
        self.deferred_resets = {}
        # Bounded LRU + single-flight for ``session_inventory`` (banner/toolset projection): a
        # reconnect or retry must not re-run full toolset/check_fn assembly (#165070).
        self._inventory_cache = collections.OrderedDict()
        self._inventory_inflight = {}

    def authorize(self, actor, ref, capability):
        """Every handler calls this first, so a later ``self.sessions[ref.session_id]`` is
        safe: a deleted/evicted live entry surfaces here as ``not_found``, not as a KeyError
        deeper in the handler."""
        from gateway.session_authorities import require_serving
        require_serving(self)
        if actor.profile_id != self.profile_id or ref.profile_id != self.profile_id:
            raise AuthorityRefusal('profile_mismatch')
        if capability not in actor.capabilities:
            raise AuthorityRefusal('permission_denied')
        if ref.session_id not in self.sessions:
            store = authority_persistence(self)
            row = store.sessions.get(ref.session_id)
            if row is None:
                raise AuthorityRefusal('not_found')
            marks = store.bindings.binding_marks(ref.session_id)
            if marks.policy or marks.legacy or str(row.chat_id or '').startswith('local-'):
                from gateway.session_local_recovery import restore_local_session
                restore_local_session(self, ref.session_id)
            else:
                from gateway.session_route_recovery import restore_routed_session
                from gateway.session_history_mount import mount_history
                if (restore_routed_session(self, ref.session_id) is None
                        and not mount_history(self, actor, ref.session_id)):
                    from gateway.session_api import restore_api_session
                    restore_api_session(self, ref.session_id)
        from gateway.session_history_mount import is_history_mount, require_history_access
        if is_history_mount(self.sessions[ref.session_id]):
            require_history_access(self, actor, ref.session_id, capability)
        from gateway.config import Platform
        source = self.sessions[ref.session_id].source
        from gateway.owner_identity import same_owner
        if (source is not None and source.platform == Platform.LOCAL
                and not same_owner(source.user_id, actor.subject) and 'session:operator' not in actor.capabilities):
            raise AuthorityRefusal('permission_denied')
        from gateway.session_retirement import touch_restored
        touch_restored(self, ref.session_id)  # a rename or a read brought a retired one back

    def _require_admission_open(self, *, queue_only=False):
        """``queue_only``: the caller only COMMITS a queued row (never claims or runs it). A restart's
        after-turn wait accepts those (#139041): the row is durable FIFO input the next owner runs
        exactly once, while this owner's claim path stays refused."""
        if self.retiring:
            raise AuthorityRefusal('runtime_draining')
        if self.runner._draining:
            from gateway.drain_control import restart_wait_open
            if not (queue_only and restart_wait_open(self.runner)):
                raise AuthorityRefusal('runtime_draining')

    def gate_refusal(self, check=None, *, queue_only=False):
        """The admission gate as the ``gate`` an admission or claim verb takes, decided when this is called
        (callers call it in the write's own thread right before the verb): the refusal
        ``_require_admission_open`` (then *check*, a route fence) raises now, else None. A drain that
        begins after this returns does not refuse the write."""
        try:
            self._require_admission_open(queue_only=queue_only)
            if check is not None:
                check()
        except AuthorityRefusal as exc:
            return GateRefusal(exc.reason, field=exc.field, detail=exc.detail)
        return None

    def logical_owner(self, session_id):
        """The FIFO/admission identity of a route: the root of its compression lineage.
        Compression advances the physical transcript, never the admission identity. A session this
        store does not hold (another served profile's, under multiplex) keeps its own id."""
        if not session_id:
            return session_id
        lineage = authority_persistence(self).lineage.lineage(session_id)
        return lineage[0] if lineage else session_id

    def physical_target(self, ref):
        return authority_persistence(self).lineage.tip(ref.session_id) or ref.session_id

    def register(self, source):
        return self._publish_route(source, *self._reserve_route(source))

    def _reserve_route(self, source):
        """The durable half of ``register`` (routing entry + reserved row): thread-safe, so async
        callers run it off the owner loop and publish the live entry on the loop."""
        self._require_admission_open()
        entry = self.runner.session_store.get_or_create_session(source)
        sid = self.logical_owner(entry.session_id)
        # SessionStore reserves routing metadata before the first AIAgent exists.
        store = authority_persistence(self)
        if store.sessions.get(sid) is None:
            from persistence.conversation.sessions import NewSession
            store.sessions.create(NewSession(session_id=sid, source=source.platform.value))
        return sid, entry.session_key

    def _publish_route(self, source, sid, route):
        self._require_admission_open()
        if sid not in self.sessions:
            self.sessions[sid] = LiveSession(source, route)
        self.name_lane(route, sid, source)
        return SessionRef(self.profile_id, sid)

    def name_lane(self, route, sid, source):
        """The messaging chat on *route* (*source*) now names conversation *sid* (its next inbound,
        ``/new``, ``/resume``, ``/branch``, ``/handoff``). Every other live session on the route (a
        view kept open, a cold mount, a local chat handed off earlier) detaches onto its own key: its
        app viewers keep using it, and nothing of it reaches the chat (gateway/session_detached.py).
        *sid*'s own mount moves onto the route: a detached one comes back, a local one ``/handoff``
        took over or one another chat held (a cross-chat ``/resume``) follows it, so its open viewers'
        turns and Stops reach the chat that holds it now (#143286)."""
        from gateway.session_detached import detach, forget_detached
        for other_sid, other in self.sessions.items():
            if other.route == route and other_sid != sid:
                detach(self, other, other_sid)
        if (live := self.sessions.get(sid)) is not None and live.route != route:
            left = live.route if live.detached else None
            live.source, live.route = source, route
            release_if_not_local(self, sid, source)
            if left is not None:
                forget_detached(self, left)

    def agent(self, ref):
        from gateway.session_detached import running_key
        live = self.sessions[ref.session_id]
        lookup = getattr(self.runner, '_resident_agent_for', None) or self.runner._cached_agent_for
        return lookup(running_key(self.runner, live.route, ref.session_id))

    def _pending_rows(self, ref):
        """Pending admissions as the event stream presents them: a settlement committed but not yet
        published (``LiveSession.settling``) still reads as its started claim, and a shown one is gone.
        Callers that pair the result with stream state hold ``event_stream.lock``, under which ``settling``
        changes. ``shown`` is taken before the rows too: its settlement commits, then clears it, so a row
        read as started before that commit is still masked (``shown_before_read``)."""
        live = self.sessions.get(ref.session_id)
        shown = shown_before_read(live)
        rows = [admission_row(row) for row in authority_persistence(self).admissions.list(session_id=ref.session_id)]
        return rows if live is None else masked_pending(live, rows, shown)

    def _handle(self, ref):
        return self._handle_and_rows(ref, lambda: self._pending_rows(ref))[0]

    def _handle_and_rows(self, ref, read):
        """*ref*'s handle and the pending rows ``read()`` it was made from. A claim commits before the stream
        watermark moves, so what is shown together (``running``, the turn's start) comes from one read."""
        row = authority_persistence(self).sessions.get(ref.session_id)
        if row is None:  # deleted after ``authorize``: the commit lands before the retirement runs
            raise AuthorityRefusal('not_found')
        pending = read()
        return SessionHandle(ref, self.instance_id, self.epoch, row.runtime_revision, row.runtime_generation,
                             execution_state(pending)), pending

    async def resolve(self, actor, ref):
        self.authorize(actor, ref, 'session:read')
        return self._handle(ref)

    def unless_deleted(self, ref, read):
        """``read()``; a refusal because *ref* was deleted after ``authorize`` passed is ``not_found``.
        A delete commits off the loop, so its rows can be gone while the live entry still waits for its
        retirement, and readers meet the missing receipt instead."""
        try:
            return read()
        except AuthorityRefusal:
            if authority_persistence(self).sessions.get(ref.session_id) is None:
                raise AuthorityRefusal('not_found') from None
            raise

    @answers_client
    async def attach(self, actor, ref, *, history=True, replay_from=None):
        """Join *ref*'s event stream and snapshot it. ``history=False``: the snapshot carries no transcript
        (``history == ()``), only the physical ``transcript_target``, so the display-row lineage read is
        skipped; for a viewer that pages the transcript itself (Desktop over REST).
        *replay_from*: ``(epoch, sequence)`` this connection's reconnect replay answered (SessionEvents.catch_up)."""
        self.authorize(actor, ref, 'session:read')
        from gateway.session_local_recovery import prepare_history, transcript_target
        from gateway.session_onboarding import keep_from_discard
        # The lineage read stays off the loop; resolving the target restores a local route (on the loop).
        prepared = await prepare_history(self, ref) if history else None
        if not history:
            self.unless_deleted(ref, lambda: transcript_target(self, ref))
        # Storage is read in a worker with no lock; the loop joins under the stream lock (no storage I/O
        # under it: ``persistence.core.io_guard``) if no snapshot-changing frame landed during the read.
        for _ in range(READ_THEN_LOCK_READS):
            # A delete or eviction can land during the awaits: it answers not_found, never a KeyError.
            self.authorize(actor, ref, 'session:read')
            live = self.sessions[ref.session_id]
            watermark = live.event_stream.durable_watermark if history else live.event_stream.state_watermark
            fence = watermark()
            facts = await authority_persistence(self).aio.call(self._read_attach, ref, live, history, prepared)
            # The last await before the join: the take-back of a chat a fresh launch was about to delete
            # never yields, so the viewer joins in the same loop step. A wait for a delete in flight
            # leaves the read stale: read again.
            if await keep_from_discard(self, ref.session_id) or self.sessions.get(ref.session_id) is not live:
                continue
            self.authorize(actor, ref, 'session:read')  # re-check serving/permissions after awaits (in-memory)
            with live.event_stream.lock:
                if watermark() == fence:
                    snapshot = self._join_viewer(actor, ref, live, replay_from, *facts)
                    break
        else:
            raise AuthorityRefusal('storage_unavailable') from Overtaken()
        from gateway.session_viewer_close import cancel_persisted_close
        await authority_persistence(self).aio.call(cancel_persisted_close, self, ref.session_id)  # the viewer cancels it
        from gateway.session_deferred_pick import reask_on_attach
        await reask_on_attach(self, ref, live)
        return snapshot

    def _read_attach(self, ref, live, history, prepared):
        """Worker: ``(handle, pending, history, transcript_target, restored_prompts, turn_started_at)`` of *ref* for ``attach``:
        storage reads only, with no lock (``attach`` checks the durable fence before it uses them)."""
        from gateway.session_local_recovery import local_history, stored_transcript_target
        from gateway.session_queued_controls import pending_rows
        # A delete committed since ``authorize`` is not_found.
        handle, shown = self._handle_and_rows(ref, lambda: pending_rows(self, ref))
        pending, turn_started_at = tuple(map(self._pending_receipt, shown)), running_turn_started_at(shown)
        target = self.unless_deleted(ref, lambda: stored_transcript_target(self, ref, live))
        from gateway.session_prompt_restore import restored_prompts
        lost = {receipt.execution_generation for receipt in pending if receipt.status == 'unknown'}
        restored = restored_prompts(self, ref.session_id, lost) if lost else ()
        if not history:
            return handle, pending, (), target, restored, turn_started_at
        rows = self.unless_deleted(ref, lambda: tuple(local_history(self, ref, prepared, target=target)))
        return handle, pending, rows, None, restored, turn_started_at

    def _join_viewer(self, actor, ref, live, replay_from, handle, pending, history, target, restored=(),
                     turn_started_at=None):
        """``attach``'s join, on the loop under the stream lock: in-memory state only."""
        from gateway.session_viewer_close import cancel_orphan_close, unpark_viewers
        unpark_viewers(self, ref.session_id, actor)
        subscription = next((key for key, member in live.subscribers.items()
                             if member == actor), None) or uuid.uuid4().hex
        live.subscribers[subscription] = actor
        live.viewer_revision += 1
        self.pending_closes.pop(ref.session_id, None)
        cancel_orphan_close(self, ref.session_id)
        from agent.subagents.background import allow_for_session
        allow_for_session((self.profile_id, ref.session_id))  # a closed session's work may start again
        transport = self.events.get(actor.transport_id)
        if transport is not None:
            if replay_from is not None and not live.event_stream.fanout.contains(transport):
                live.event_stream.catch_up(transport, *replay_from)
            live.event_stream.fanout.attach(transport)
            live.event_stream.on_overflow = partial(self._retire_overflowed, ref.session_id)
            note_device_connection(self, ref.session_id, transport)  # a declared user computer becomes the chat's
        active_generation = handle.execution_generation if handle.execution_state == "running" else None
        prompts = (*live.controls.snapshot(ref.session_id, active_generation), *restored)
        live.controls.restored.update((p['prompt_id'], p['execution_generation']) for p in restored)
        epoch, sequence = live.event_stream.watermark()
        return SubscriptionSnapshot(subscription, handle, epoch, sequence, history, pending, prompts,
                                    transcript_target=target, turn_started_at=turn_started_at)

    def _retire_overflowed(self, session_id, transport):
        """The fanout dropped this peer's backlog: its subscription is over even though the
        socket still answers RPCs. A later resume re-attaches it with a fresh snapshot."""
        live = self.sessions[session_id]
        for subscription, member in list(live.subscribers.items()):
            if self.events.get(member.transport_id) is transport:
                del live.subscribers[subscription]
        from gateway.session_presence import detached
        detached(self, transport, session_id)

    async def detach(self, actor, subscription_id, *, end_reason=None, orphaned=False, reset_to=None):
        for session_id, live in self.sessions.items():
            if subscription_id in live.subscribers:
                if live.subscribers[subscription_id] != actor:
                    raise AuthorityRefusal('permission_denied')
                del live.subscribers[subscription_id]
                transport = self.events.get(actor.transport_id)
                if transport is not None:
                    live.event_stream.fanout.detach(transport)
                    from gateway.session_presence import detached
                    detached(self, transport, session_id)
                if not live.subscribers:
                    from gateway.session_local_mcp import release_editor_mcp
                    live.detaching += 1  # unwatched off the loop, its close not yet pending: not retirable
                    try:
                        await asyncio.to_thread(release_editor_mcp, self, [session_id])
                    finally:
                        live.detaching -= 1
                    if end_reason:
                        from gateway.session_viewer_close import close_viewer_session
                        await close_viewer_session(self, session_id, end_reason, reset_to=reset_to)
                        return
                    from gateway.session_acp_lifecycle import end_idle_acp_session, reopen_if_reattached
                    # A viewer that attached while the close was off the loop reopens it.
                    await tracked_write(self, partial(end_idle_acp_session, self, session_id),
                                        then=partial(reopen_if_reattached, self, session_id))
                    if orphaned:  # a plain session.detach is a live client handing the session back
                        from gateway.session_viewer_close import arm_detached_orphan_close
                        await arm_detached_orphan_close(self, session_id)
                return
        raise AuthorityRefusal('not_found')

    def _receipt(self, row):
        status, outcome = row['status'], row['outcome']
        if outcome == STEERING:  # handed to the running claim: it reads as that execution until settled
            status, outcome = 'started', None
        return AdmissionReceipt(row['admission_id'], SessionRef(self.profile_id, row['target_session_id']),
                                row['seq'], status, outcome, row['owner_epoch'] or self.epoch, row['generation'])

    def _pending_receipt(self, row):
        # Only public input text crosses the viewer boundary, never the
        # private native envelope's routing or authorization provenance.
        payload = row['payload']
        text = payload.get('text')
        if text is None:
            text = payload.get('native_text_v1', {}).get('event', {}).get('text', '')
        from gateway.session_queued_controls import queued_controls
        # The automation descriptor ``session_automation.admission_display`` reads its card from.
        automation = bool(payload.get('local_automation_v1') or (payload.get('native_text_v1') or {}).get('automation'))
        return PendingAdmission(**vars(self._receipt(row)), input_id=row['request_id'], text=text,
                                controls=queued_controls(self, row), steering=row['outcome'] == STEERING,
                                client=(payload.get('surface_v1') or {}).get('client'), automation=automation,
                                display_kind=(payload.get('display_v1') or {}).get('kind'),
                                detached_hold=row.get('detached_hold'))

    def _publish_pending(self, ref):
        from gateway.session_retirement import restore_retired
        restore_retired(self, ref.session_id)  # input committed after its conversation retired
        live = self.sessions[ref.session_id]
        events = live.event_stream
        from gateway.session_queued_controls import pending_rows
        # The rows are read with no lock (``persistence.core.io_guard``), then published under it. A
        # ticket orders the publishes: one whose read started before another's never paints over it.
        with events.lock:
            live.pending_ticket += 1
            ticket = live.pending_ticket
        for _ in range(READ_THEN_LOCK_READS):
            fence = events.state_watermark()
            handle, rows = self._handle_and_rows(ref, lambda: pending_rows(self, ref))
            pending = [asdict(self._pending_receipt(row)) for row in rows]
            with events.lock:
                if live.pending_published > ticket:
                    break  # a read that started later already published newer state
                if events.state_watermark() != fence:
                    continue  # a state frame landed during the read: never publish a stale snapshot
                live.pending_published = ticket
                # Turns bump runtime_revision without any session.updated event, so
                # this is the only place a viewer learns the CAS revision a later prepared mutation must present.
                events.publish(ref.session_id, {
                    'stored_session_id': ref.session_id, 'pending': pending, 'authority_epoch': self.epoch,
                    'queue_held': session_queue_hold.queue_held(live, pending),
                    'desktop_protocol': CANONICAL_GATEWAY_PROTOCOL,
                    'running': handle.execution_state == 'running',
                    'turn_started_at': running_turn_started_at(rows),
                    'execution_generation': handle.execution_generation,
                    'revision': handle.revision,
                }, event_type='session.info')
                break
        else:
            self._schedule_pending_retry(live, ref)
        from gateway.session_bot_mailbox import wake_bot_receipts
        wake_bot_receipts(self, ref.session_id)

    def _schedule_pending_retry(self, live, ref, *, include_local_info=False):
        """All reads of ``_publish_pending`` or ``publish_local_session_info`` were overtaken by durable
        frames (e.g. rapid tool events): never paint a known-stale snapshot, and schedule one coalesced
        single-flight fresh retry on the owner loop."""
        import logging
        logging.getLogger(__name__).warning(
            'Snapshot publish for %s overtaken %d times; scheduling fresh publish',
            ref.session_id, READ_THEN_LOCK_READS)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = getattr(self, '_loop', None)
        if loop is None or loop.is_closed() or getattr(self, '_stopping', False):
            return
        with live.event_stream.lock:
            if getattr(self, '_stopping', False):
                return
            if include_local_info:
                live.pending_retry_local_info = True
            else:
                live.pending_retry_pending = True
            if live.pending_retry_scheduled or live.pending_retry_task is not None:
                live.pending_retry_dirty = True
                return
            live.pending_retry_scheduled = True

        def retry():
            with live.event_stream.lock:
                live.pending_retry_timer = None
                live.pending_retry_scheduled = False
                live.pending_retry_dirty = False
                if getattr(self, '_stopping', False) or self.sessions.get(ref.session_id) is not live:
                    live.pending_retry_pending = False
                    live.pending_retry_local_info = False
                    return
                run_pending = live.pending_retry_pending
                run_local = live.pending_retry_local_info
                live.pending_retry_pending = False
                live.pending_retry_local_info = False

                async def _run_tracked():
                    from gateway.session_runtime_workers import track_owner_thread, untrack_owner_thread
                    done = loop.create_future()

                    def _worker():
                        try:
                            if run_pending:
                                self._publish_pending(ref)
                            if run_local:
                                from gateway.session_local import publish_local_session_info
                                publish_local_session_info(self, ref, live=live)
                        except BaseException as exc:  # health: allow BLE001 -- forwards worker exception to asyncio Future
                            if not loop.is_closed():
                                loop.call_soon_threadsafe(lambda e=exc: not done.done() and done.set_exception(e))
                        else:
                            if not loop.is_closed():
                                loop.call_soon_threadsafe(lambda: not done.done() and done.set_result(None))

                    worker = threading.Thread(  # health: allow HX012 -- track_owner_thread requires thread before start; context copied explicitly
                        target=copy_context().run, args=(_worker,), name=f'pending-retry-{ref.session_id[:12]}', daemon=True)
                    track_owner_thread(self, worker)
                    try:
                        worker.start()
                    except BaseException:
                        untrack_owner_thread(self, worker)
                        raise
                    await done

                task = asyncio.create_task(_run_tracked())
                live.pending_retry_task = task
                self._pending_retry_tasks.add(task)

            def _done(done_task):
                self._pending_retry_tasks.discard(done_task)
                rerun_local = False
                rerun_pending = False
                with live.event_stream.lock:
                    if live.pending_retry_task is done_task:
                        live.pending_retry_task = None
                    if (not getattr(self, '_stopping', False)
                            and live.pending_retry_dirty
                            and self.sessions.get(ref.session_id) is live):
                        live.pending_retry_dirty = False
                        rerun_local = live.pending_retry_local_info
                        rerun_pending = live.pending_retry_pending
                if not done_task.cancelled() and done_task.exception() is not None:
                    logging.getLogger(__name__).warning(
                        'Pending snapshot retry failed for %s: %r', ref.session_id, done_task.exception())
                if rerun_pending:
                    self._schedule_pending_retry(live, ref)
                elif rerun_local:
                    self._schedule_pending_retry(live, ref, include_local_info=True)

            task.add_done_callback(_done)

        def _arm_timer():
            with live.event_stream.lock:
                if getattr(self, '_stopping', False) or self.sessions.get(ref.session_id) is not live:
                    live.pending_retry_scheduled = False
                    live.pending_retry_dirty = False
                    live.pending_retry_pending = False
                    live.pending_retry_local_info = False
                    return
                live.pending_retry_timer = loop.call_later(0.05, retry)

        try:
            loop.call_soon_threadsafe(_arm_timer)
        except RuntimeError:
            with live.event_stream.lock:
                live.pending_retry_scheduled = False
                live.pending_retry_dirty = False
                live.pending_retry_pending = False
                live.pending_retry_local_info = False

    def _schedule(self, ref):
        cancel_turn_warmup(self.runner)
        from gateway.session_retirement import restore_retired
        restore_retired(self, ref.session_id)
        live = self.sessions[ref.session_id]
        live.rescan = True
        if ref.session_id in self.detached_resume_slots:
            from gateway.run_runtime import _start_detached_resumes
            _start_detached_resumes(self.runner, self)
            return  # the spared claim owns the next drain for this session
        if getattr(live, "background_wait", None) is not None:
            from gateway.run_plugin_injection import wake_background_wait
            wake_background_wait(self, ref)
        if live.task is None or live.task.done():
            live.task = asyncio.create_task(self._drain(ref))
            live.task.add_done_callback(_log_drain_failure)
            from gateway.session_runtime_workers import persist_work_count
            live.task.add_done_callback(lambda task: persist_work_count(self, task))

    def wake_after_worker(self, session_id):
        """A worker execution on ``session_id`` (a logical owner or its compression continuation)
        ended: a drain that parked behind it re-runs. A no-op while a drain is running."""
        for sid in dict.fromkeys((session_id, self.logical_owner(session_id))):
            if sid in self.sessions:
                self._schedule(SessionRef(self.profile_id, sid))

    def _pause(self, ref, reason):
        """The FIFO stopped without claiming its head. Committed rows stay queued for a later
        drain; process-local delivery/HTTP/producer waiters on this session are released,
        with the reason instead of a reply, so an adapter loop is never parked on a turn that
        will not run. The ingress turns that refusal into one user-facing notice per episode.
        ``session_busy`` is transient (a registered worker finishes and wakes the FIFO), so only
        the messaging delivery waiters are released for it; an API/webhook/Bot observer keeps
        waiting for the answer instead of reporting accepted work as a conflict."""
        for row in authority_persistence(self).admissions.list(session_id=ref.session_id):
            admission_id = row.admission_id
            if reason == 'session_busy' and admission_id not in self.native_waiters:
                continue
            self.native_waiters.discard(admission_id)
            waiter = self.waiters.pop(admission_id, None)
            if waiter is not None and not waiter.done():
                waiter.set_exception(AuthorityRefusal(reason))

    async def admit_automation(self, adapter, event, identity, replaces=None, fold=None, *, replay=None, coalesce=None):
        cancel_turn_warmup(self.runner)
        from gateway.session_automation import admit_automation
        return await admit_automation(self, adapter, event, identity, replaces, fold, replay=replay, coalesce=coalesce)

    async def admit_native(self, event, *, after_prepare=None):
        """Await current connector policy, then commit before ACK or scheduling execution."""
        from gateway.session_ingress_media import abandon_capture, capture_lease
        cancel_turn_warmup(self.runner)
        async with self._route_turn(event) as fence:
            with capture_lease(self) as scope:  # captured bytes are held until commit or refusal
                try:
                    return await self._admit_native(event, fence, after_prepare)
                except BaseException:
                    # Before the shielded write starts, no row can own these bytes. A cancelled copy
                    # arranges its own completion cleanup in prepare_native; other failures clean here.
                    if not scope.write_started:
                        await abandon_capture(scope)
                    raise

    @contextlib.asynccontextmanager
    async def _route_turn(self, event):
        """Per-route FIFO: text cannot overtake off-loop photo capture; cancellation drops only its
        own slot. Unroutable events bypass the lock. Yield the messaging fence check or None."""
        ingress = messaging_admission.get()
        messaging_admission.set(None)  # not inherited by the drain this admission schedules
        try:
            key = self.runner.session_store._generate_session_key(event.source)
        except AttributeError:  # no source, or a duck-typed one without routing fields
            key = None
        if key is None:
            yield None
            return
        arrived = self.route_epoch(key)
        relay_arrival = getattr(event, '_relay_arrival', None)

        def fence(_conn=None):
            if relay_arrival is not None:
                self.check_relay_arrival(key, relay_arrival)
            elif self.route_epoch(key) != arrived:
                raise AuthorityRefusal('stale_generation', field='route',
                                       detail='a /stop or /new of this chat came after this message')

        def queued():  # its FIFO position is fixed behind the earlier input
            if isinstance(ingress, asyncio.Future) and not ingress.done():
                ingress.set_result(None)
        async with keyed_turn(self._route_turns, key, queued=queued):
            if ingress is not None:
                fence()
            yield fence if ingress is not None else None

    def route_epoch(self, route):
        """How many messaging /stop and /new fenced *route* (``fence_route``)."""
        return self._route_epochs.get(route, (0, 0))[0]

    def check_relay_arrival(self, route, arrival):
        if self._route_epochs.get(route, (0, 0))[1] > arrival:
            raise AuthorityRefusal('stale_generation', field='route',
                                   detail='a /stop or /new of this chat came after this message')

    def fence_route(self, route, arrival=None):
        """/stop and /new: the route's messaging input still capturing or waiting, and a slash command's
        turn read before it (``_stop_epoch``), never commit."""
        # A relay command may be accepted after the reader has seen later input.
        # An older command finishing late must not move the cutoff backwards.
        epoch, cutoff = self._route_epochs.get(route, (0, 0))
        stop = next(route_order) if arrival is None else arrival
        self._route_epochs[route] = (epoch + 1, max(cutoff, stop))

    async def _admit_native(self, event, fence=None, after_prepare=None):
        from gateway.session_envelope import prepare_native, restore_native_source
        self._require_admission_open()
        payload = await prepare_native(self.runner, event)
        if after_prepare is not None:
            after_prepare(self.runner, event)
        if fingerprint := getattr(event, '_ingress_sha256', None):
            payload['native_text_v1']['ingress_sha256'] = fingerprint  # the delivery before a rewrite
        from gateway.session_moa_turn import stamp_moa_turn
        stamp_moa_turn(event, payload['native_text_v1'])
        self._require_admission_open()
        source = restore_native_source(payload)  # no re-hash of the just-captured media on the loop
        ref = self._publish_route(source, *await tracked_write(self, partial(self._reserve_route, source)))
        native = payload['native_text_v1']['event']
        request_id = native_request_id(native['message_id'], native.get('edit_revision')) or uuid.uuid4().hex
        committed = [ref]  # the row's target: the write may retarget a rotated-away reservation
        # A /retry re-send carries its transcript rewrite: it commits in this admission's own write.
        from gateway import session_retry_admission
        rewrite = session_retry_admission.take(event, authority_persistence(self))

        def admitted(row):
            committed[0] = SessionRef(self.profile_id, row.get('target_session_id') or ref.session_id)
            if rewrite is not None and rewrite.applied:
                rewrite.on_commit()
            return self._admitted(committed[0], event, row)
        from gateway.session_ingress_media import _lease_scope
        if (scope := _lease_scope.get()) is not None:
            scope.write_started = True
        native_write_started.set(True)  # shielded from here: a cancelled caller may still commit

        async def refused(exc):
            if getattr(exc, 'reason', None) == 'queue_full':
                sid = (await authority_persistence(self).aio.call(self._current_owner, ref.session_id)
                       if ref.session_id in self.rotated_owners else ref.session_id)
                self._wake_full_fifo(SessionRef(self.profile_id, sid))
        raw = getattr(event, 'raw_message', None)
        opted = callable(getattr(type(self.runner._adapter_for_source(source)), 'claim_admission_turn', None))
        return await tracked_write(self, partial(
            self._admit_native_write, principal_id=native_principal_id(source), session_id=ref.session_id,
            request_id=request_id, payload=payload, fence=fence, rewrite=rewrite,
            raw=raw, owner_raw=raw if opted else None, relay_arrival=getattr(event, '_relay_arrival', None)),
            then=admitted, ordered=True, after=lambda _receipt: self._schedule_admitted(committed[0]),
            refused=refused)

    def holds_native_admission(self, event):
        """Whether *event*'s message id already has an admission row in its route's session: a read
        only (no route is reserved), keyed as ``_admit_native`` keys the row it would write. False when
        the route has no session yet or the event carries no provider id."""
        request_id = native_request_id(event.message_id, getattr(event, 'edit_revision', None))
        if request_id is None:
            return False
        source = event.source
        store = self.runner.session_store
        entry = store.lookup_by_session_key(store._generate_session_key(source))
        if entry is None:
            return False
        session_id = self._current_owner(self.logical_owner(entry.session_id))
        return authority_persistence(self).admissions.find(
            principal_id=native_principal_id(source), session_id=session_id, request_id=request_id) is not None

    def _admit_native_write(self, *, principal_id, session_id, request_id, payload, fence=None, rewrite=None,
                            raw=None, owner_raw=None, relay_arrival=None):
        # Off the loop and in admission order: the redelivery reconcile reads the ledger it decides
        # against, so a concurrent first delivery of the same message cannot slip between them.
        from gateway.session_ingress_media import drop_capture_lease, reconcile_native_retry, release_unheld_media
        fresh = payload.get('native_text_v1', {}).get('media', [])
        session_id = self._current_owner(session_id)
        store = authority_persistence(self)
        publishing = owner_raw is not None or relay_arrival is not None
        if publishing:
            with self._raw_lock:
                self._raw_publishing += 1
        try:
            payload = reconcile_native_retry(store, principal_id=principal_id, session_id=session_id,
                                             request_id=request_id, payload=payload, raw=raw)
            # A /retry re-send's rewrite runs inside the admission's own write; an exact replay runs no rewrite.
            row, created = store.admissions.admit(epoch=self.epoch, principal_id=principal_id, session_id=session_id,
                                                  request_id=request_id, payload=payload, gate=self.gate_refusal(fence),
                                                  rewrite=rewrite.rewrite if rewrite is not None else None)
            if rewrite is not None:
                rewrite.applied = created
            if created and publishing:
                # In this write, not the loop-side callback: a running drain claims the row once committed,
                # and may already have run or cancelled it (then the entry is dropped, never orphaned).
                with self._raw_lock:
                    if row.admission_id not in self._raw_taken:
                        if owner_raw is not None:
                            self.admission_raw[row.admission_id] = owner_raw
                        if relay_arrival is not None:
                            self._queued_relay_arrivals[row.admission_id] = relay_arrival
            return admission_row(row)
        except Exception:
            # A refused admission owns nothing it captured (unless another admission holds the same bytes).
            drop_capture_lease()
            release_unheld_media(store, fresh, retain_history=False)
            raise
        finally:
            if publishing:
                with self._raw_lock:
                    self._raw_publishing -= 1
                    if not self._raw_publishing:
                        self._raw_taken.clear()

    def queued_after_relay_command(self, admission_id, arrival):
        with self._raw_lock:
            return self._queued_relay_arrivals.get(admission_id, 0) > arrival

    def take_admission_raw(self, admission_id):
        """Pop the row's ``admission_raw`` entry as the row ends here (run, failed claim, cancellation)."""
        with self._raw_lock:
            self._queued_relay_arrivals.pop(admission_id, None)
            raw = self.admission_raw.pop(admission_id, None)
            if raw is None and self._raw_publishing:
                self._raw_taken.add(admission_id)  # its committing write may not have published it yet
            return raw

    def _current_owner(self, session_id):
        """``session_id`` unless the exhaustion auto-reset rotated it away after this admission
        reserved it: then the live fresh session its route now names (the moved rows' home)."""
        route = self.rotated_owners.get(session_id)
        if route is None:
            return session_id
        entry = self.runner.session_store.lookup_by_session_key(route)
        current = self.logical_owner(entry.session_id) if entry is not None else session_id
        return current if current in self.sessions else session_id

    def _admitted(self, ref, event, row):
        if event is not None:
            event._gateway_accepted = True
            if row['status'] == 'queued' and (committed := getattr(event, '_on_commit', None)) is not None:
                committed()  # a queued slash command's ack follows its commit (``_queue_command_turn``)
            mark_producer_admission(self, event, row)
        self._publish_pending(ref)
        return self._receipt(row)

    def _schedule_admitted(self, ref, _receipt=None):
        self._schedule(ref)  # tracked_write's after hook runs in the admitting caller's step.

    def _wake_full_fifo(self, ref, exc=None):
        """Schedule a drain when a full FIFO refused new input (#166476); also ``tracked_write``'s
        ``refused`` hook (``exc``). A held head stays queued: the drain's ``holds_head`` decides."""
        if exc is not None and getattr(exc, 'reason', None) != 'queue_full':
            return
        if self.retiring or getattr(self.runner, '_draining', False) or ref.session_id not in self.sessions:
            return
        self._schedule(ref)

    async def recover_native_sessions(self, bindings):
        """Bind only server-observed native routes; unknown work that does not settle itself stays paused."""
        from collections import Counter
        from gateway.session_envelope import check_native_route
        bindings = list(bindings)
        counts = Counter(sid for sid, _, _ in bindings)
        results = {}
        for sid, available_source, adapter in bindings:
            try:
                if counts[sid] != 1:
                    raise AuthorityRefusal('admission_conflict')
                rows = [admission_row(row) for row in authority_persistence(self).admissions.list(
                    session_id=sid, pending_only=False)]
                native = [row for row in rows if 'native_text_v1' in row['payload']]
                if not native:
                    raise AuthorityRefusal('not_found')
                target = self.physical_target(SessionRef(self.profile_id, sid))
                source, route = await check_native_route(self.runner, native[-1]['payload'], target,
                                                    available_source, adapter)
                for row in rows:
                    if row['status'] != 'queued':
                        continue
                    if 'native_text_v1' in row['payload']:
                        await check_native_route(self.runner, row['payload'], target, available_source, adapter)
                    elif 'local_automation_v1' in row['payload']:
                        from gateway.session_automation import check_local_automation
                        check_local_automation(
                            self, SessionRef(self.profile_id, sid), row, route=route)
                    else:
                        from gateway.session_operator import check_local_input
                        check_local_input(
                            self, SessionRef(self.profile_id, sid), row, source=source)
                self._require_admission_open()
                self.sessions.setdefault(sid, LiveSession(source, route))
                if any(row['status'] == 'unknown' for row in rows):
                    # A chat message lost across the restart settles now and its chat is told, so the queued
                    # messages run (#164405); a concurrent pass that already settled it leaves nothing unknown.
                    from gateway.session_unattended_unknown import settle_unattended_unknown, unknown_admission_current
                    ref = SessionRef(self.profile_id, sid)
                    if not await settle_unattended_unknown(self, ref) and await unknown_admission_current(self, ref):
                        raise AuthorityRefusal('unknown_execution')
                self._schedule(SessionRef(self.profile_id, sid))
                results[sid] = 'ready'
            except AuthorityRefusal as exc:
                results[sid] = exc.reason
        return results

    async def submit(self, actor: SessionActor, request: Submission, *, queue_while_restarting=False,
                     _kanban_card=None, replaces=None, supersedes=None, api_target=None, hosted=None,
                     resumes_hold=False, stops=None):
        """``queue_while_restarting``: the caller is an interactive client attached to a restart's
        after-turn wait, which commits the input queued for the next owner. Machine callers (a2a,
        kanban, hosted rooms) keep the plain ``runtime_draining`` refusal and retry against the next
        owner with their own stable request id; none of them reads a released waiter as queued.

        ``_kanban_card`` is the Kanban dispatcher's trusted producer marker (``session_kanban.run_task``
        only): committed as ``kanban_card_v1``, it lets a card attempt lost across an owner restart
        settle interrupted (#134889 KB-8). Never a payload field: a client cannot supply it.

        See ``AdmissionRepository.admit`` for the typed write checks. ``resumes_hold`` marks a person's new input: only
        a fresh commit resumes the queue or interrupts its target. ``stops``: ``hold_stops`` when a caller got it."""
        cancel_turn_warmup(self.runner)
        received = TurnTrace(session_id=request.ref.session_id)  # per-turn hop trace (agent.stream_diag)
        self.authorize(actor, request.ref, 'session:submit')
        if request.interrupt_admission_id:
            self.authorize(actor, request.ref, 'session:control')
        if (transport := self.events.get(actor.transport_id)) is not None:
            note_device_connection(self, request.ref.session_id, transport)
        live = self.sessions[request.ref.session_id]
        stops = live.hold_stops if stops is None else stops  # a Stop since it arrived outranks this input
        with session_queue_hold.in_flight(live, request.request_id, actor.subject):
            async with live.mutation_lock:
                # Deletion can retire this session while the caller waits on its writer.
                self.authorize(actor, request.ref, 'session:submit')
                return session_input_cancel.cancelled_input_receipt(self, actor, request) or await self._submit(
                    actor, request, stops=stops, queue_only=queue_while_restarting is True, _kanban_card=_kanban_card,
                    replaces=replaces, supersedes=supersedes, api_target=api_target, hosted=hosted,
                    resumes_hold=resumes_hold, _trace=received)

    async def _submit(self, actor, request, *, stops, queue_only=False, _kanban_card=None, replaces=None, supersedes=None,
                      api_target=None, hosted=None, resumes_hold=False, _trace=None):
        self._require_admission_open(queue_only=queue_only)
        if (request.intent != 'queue' or not {'text'} <= set(request.payload) <= {
                'text', 'attachments', 'finite', 'unattended', 'hermes_launched', 'surface', 'voice_context', 'interrupted',
                'voice_turn', 'voice_aside', 'hud_origin', 'display_kind', 'title_preview', 'reply_to', 'turn_author', 'api_text', 'goal_resume', 'model_override',
                'clarify_batch', 'observe_computer', 'client'}
                or not isinstance(request.payload['text'], str)):
            raise AuthorityRefusal('invalid_params')
        from gateway.session_ingress_media import admit_attachments, capture_lease, release_refused_capture
        from gateway.session_finite import admit_finite
        from gateway.session_surface import admit_surface
        from gateway.session_display import admit_display
        from gateway.session_cli_turn import admit_cli_turn
        finite = admit_finite(request.payload)
        store = authority_persistence(self)
        def replayed():
            # The exact durable identity (authenticated principal + target + request id); the
            # attachment fields it yields still pass the full payload-digest comparison below.
            return admission_row(store.admissions.find(principal_id=actor.subject, session_id=request.ref.session_id,
                                                       request_id=request.request_id))
        payload = {'text': request.payload['text'], **finite, **admit_surface(request.payload),
                   **admit_display(request.payload), **admit_cli_turn(request.payload)}
        live = self.sessions[request.ref.session_id]
        source, attachments = live.source, request.payload.get('attachments')
        if _kanban_card is not None:
            payload['kanban_card_v1'] = _kanban_card
        from gateway.owner_identity import same_owner
        if source is not None and not same_owner(source.user_id, actor.subject):
            # Durable server authorization, not a client payload field. The original
            # principal remains the admission/retry identity across owner restarts.
            # Operator provenance is about who was authorized at this boundary, not
            # whether the bound session happens to use the LOCAL transport.
            payload['local_operator_v1'] = {
                'profile_id': self.profile_id, 'session_id': request.ref.session_id,
                'principal_id': actor.subject}
        lifts = bool(resumes_hold) and live.hold_stops == stops  # a Stop before this enqueue stores its hold first
        session_queue_hold.start_write(live, request.request_id, stops)
        def admit():
            session_queued_controls.read_launch_source(self, request.ref.session_id)
            decision = AdmissionHold()  # the store's release decision, from this write: a second read could fail
            # Captured in its ordered write: later input over any path stays behind it, a cancelled caller drops no lease.
            with capture_lease():
                payload.update(admit_attachments(attachments, admitted=replayed))
                try:
                    row, created = store.admissions.admit(
                        epoch=self.epoch, principal_id=actor.subject, session_id=request.ref.session_id,
                        request_id=request.request_id, payload=payload,
                        intent='redirect' if request.interrupt_admission_id else request.intent,
                        gate=self.gate_refusal(queue_only=queue_only), replaces=replaces, supersedes=supersedes,
                        api_target=api_target, hosted=hosted, resumes_hold=lifts, hold_result=decision)
                except Exception:
                    release_refused_capture(self, request, payload)
                    raise
            if created:
                session_queue_hold.store_overtaken(self, live, request.ref, request.request_id)
            return admission_row(row), created, decision.kept

        async def admitted(result):
            row, created, kept = result
            session_queue_hold.retire(self, request.ref, request.request_id, committed=created, stops=stops)
            if created and _trace is not None and row is not None:
                park_turn_trace(row['admission_id'], _trace.mark('admitted'))
            if created:  # a person's new input lifts a held queue and dismisses a job suggestion
                await accept_person_input(self, actor, request, row, stops=stops, kept=kept, resumed=bool(resumes_hold))
            return self._admitted(request.ref, None, row)

        def refused(exc):  # in the write's tracked task, as ``admitted``: a cancelled caller still retires it
            session_queue_hold.retire(self, request.ref, request.request_id, stops=stops)
            return self._wake_full_fifo(request.ref, exc)
        # A media capture copies and fsyncs files, a refused one collects them: keep both off the store pool.
        hop = None if attachments is not None else store.aio.call
        return await tracked_write(self, admit, then=admitted, ordered=True, runner=hop,
                                   after=partial(self._schedule_admitted, request.ref), refused=refused)

    async def receipt(self, actor, ref, admission_id):
        self.authorize(actor, ref, 'session:submit')
        # Off the owner loop like the cancel and claim paths: Kanban workers poll this route, and
        # the synchronous read was caught in watchdog stacks stalling every session (#145022).
        store = authority_persistence(self)
        # Before the row read: a full-disk reply's settlement commits, then clears ``shown``, so a row
        # read as started before that commit still reads as the end its viewers were shown.
        live = self.sessions.get(ref.session_id)
        shown = None
        if live is not None:
            with live.event_stream.lock:
                shown = live.shown.get(admission_id)
        row = admission_row(await store.aio.admissions.get(admission_id=admission_id))
        if row is None or row['target_session_id'] != ref.session_id:
            raise AuthorityRefusal('not_found')
        from gateway.owner_identity import same_owner
        if not same_owner(row['principal_id'], actor.subject) and 'session:control' not in actor.capabilities:
            raise AuthorityRefusal('permission_denied')
        from gateway.session_retirement import restore_retired
        restore_retired(self, ref.session_id)  # its drain's idle exit may have retired it during the read
        live = self.sessions.get(ref.session_id)
        if live is None:
            raise AuthorityRefusal('not_found')
        with live.event_stream.lock:
            shown = shown or live.shown.get(admission_id)
            if shown is None:
                # Read after the row: a terminal row whose completion is not yet published reads as
                # its claim, so a receipt poller never replays events that lack the completion frame.
                row = live.settling.get(admission_id, row)
            elif row['status'] != 'terminal':  # a committed row wins: its frame was the shown one
                row = shown[0]
        return self._receipt(row)

    async def cancel_queued(self, actor, ref, admission_id):
        before = await self.receipt(actor, ref, admission_id)
        # Write off the shared loop; commit and observer settlement are one tracked task the
        # caller cannot cancel between (an exact retry still pays a left-over obligation).
        row = await asyncio.shield(track_mutation(self, self._commit_cancel(ref, admission_id, before)))
        # Media collection is its own write txn after the committed, settled cancellation: its
        # failure surfaces to the caller, and an exact retry collects again without re-settling.
        from gateway.session_ingress_media import release_admission_media
        await asyncio.to_thread(release_admission_media, authority_persistence(self), admission_id)
        return self._receipt(row)

    async def cancel_or_claimed(self, actor, ref, admission_id):
        """Cancel a row the caller read ``queued``: None once cancelled, else the started row the drain claimed
        meanwhile, which the caller must stop instead of refusing a live execution. A claim that a gateway stop put
        back in the queue (``session_claim_return``) is cancelled there: refused, it would run after the restart."""
        try:
            await self.cancel_queued(actor, ref, admission_id)
            return None
        except AuthorityRefusal as exc:
            if exc.reason != 'stale_generation':
                raise
        row = admission_row(await authority_persistence(self).aio.admissions.get(admission_id=admission_id))
        if row is None or row['status'] not in ('queued', 'started'):
            raise AuthorityRefusal('stale_generation')
        return row if row['status'] == 'started' else await self.cancel_or_claimed(actor, ref, admission_id)

    async def _commit_cancel(self, ref, admission_id, before):
        if before.status == 'queued':
            # Owed from before the write: a commit that reports failure, or anything raising
            # between the commit and observer settlement, leaves it for an exact retry to pay.
            self.cancel_obligations.add(admission_id)
        try:
            row = admission_row(await authority_persistence(self).aio.admissions.cancel(epoch=self.epoch,
                                                                                        admission_id=admission_id))
        except AuthorityRefusal:
            self.cancel_obligations.discard(admission_id)  # a definite refusal: nothing committed
            raise
        if (row['status'], row['outcome']) == ('terminal', 'cancelled') and admission_id in self.cancel_obligations:
            self._settle_cancelled(ref, admission_id)
        else:
            if row['status'] != 'queued':
                self.cancel_obligations.discard(admission_id)
            self._publish_pending(ref)
        return row

    def _settle_cancelled(self, ref, admission_id, outcome='cancelled'):
        # The only place a queued row becomes terminal: every observer kind that waits on
        # the admission (native delivery, API/webhook/hosted waiters, ACP and viewer streams)
        # settles here, or a cancelled row that never reaches _drain blocks them forever.
        from gateway.session_retirement import restore_retired
        restore_retired(self, ref.session_id)  # the committed cancel unpinned it before the loop got here
        live = self.sessions[ref.session_id]
        self._publish_pending(ref)  # reads storage: before the lock (``persistence.core.io_guard``)
        with live.event_stream.lock:
            running = live.event_stream.execution
            # A queued row owns no execution generation; stamp its own identity so the
            # completion is not attributed to the turn currently running ahead of it.
            live.event_stream.execution = {'authority_epoch': self.epoch, 'admission_id': admission_id}
            try:
                live.event_stream.publish(ref.session_id, {
                    'text': '', 'content': '', 'admission_id': admission_id, 'outcome': outcome})
            finally:
                live.event_stream.execution = running
        # Published once: a later exact retry re-collects media but never repeats the completion.
        self.cancel_obligations.discard(admission_id)
        self.native_waiters.discard(admission_id)
        self.take_admission_raw(admission_id)
        drop_producer_turn(self, admission_id)
        waiter = self.waiters.pop(admission_id, None)
        if waiter is not None and not waiter.done():
            waiter.set_result(None)
        # A paused drain (preclaim refusal on this head) ended its task; the successors
        # need a fresh drain that revalidates them on their own merits.
        self._schedule(ref)
        # Last: telemetry must never stand between a cancelled row and its waiter/successor drain.
        busy_row_settled(admission_id, outcome)

    async def resolve_unknown(self, actor, ref, admission_id, generation):
        """Operator acknowledgement that an ``unknown`` turn will not finish; the paused FIFO behind
        it resumes. Never requeues the input. A turn that finished in THIS owner but whose
        settlement write failed (its exact result is still in ``pending_results``) commits that
        result instead of discarding it: the answer was produced, only its receipt was lost."""
        self.authorize(actor, ref, 'session:control')
        await self.receipt(actor, ref, admission_id)
        return await self.resolve_unknown_as_owner(ref, admission_id, generation)

    async def resolve_unknown_as_owner(self, ref, admission_id, generation, *, notice=None, owner_settle=False,
                                       on_commit=None):
        """``resolve_unknown`` past authorization: also the owner's own call when the last viewer
        closed a session whose turn recovered ``unknown`` (gateway/session_viewer_close), or when an
        unattended automation turn settles itself (``notice``: its transcript copy, GW-10)."""
        from gateway.session_queue_batch import unknown_group
        store = authority_persistence(self)
        group = await unknown_group(store, ref, admission_id, generation)
        requested = admission_id
        if group:
            admission_id = group[0].admission_id
        captured = self.pending_results.get(admission_id)
        prepared = None
        if captured is not None and group:
            from gateway.session_results import prepare_result
            row = admission_row(group[0])
            prepared = prepare_result(row, captured['result'].get('final_response') or '', 'completed', captured)
        # The transcript boundary commits WITH the terminal transition: a follower can never be
        # claimed with the discarded text left open to be merged into its request. With a captured
        # result the answer is normally already the transcript tail, so the closer is a no-op.
        from persistence.authority.admissions import CapturedResult
        return await tracked_write(self, partial(
            store.admissions.resolve_unknown, epoch=self.epoch, admission_id=admission_id, generation=generation,
            captured=None if prepared is None else CapturedResult(*prepared),
            # ``notice`` says the turn was interrupted: only when that is the outcome, never beside a
            # captured result this resolution commits as the turn's own answer.
            notice=notice, owner_settle=owner_settle),
            then=partial(self._resolved_unknown, ref, requested, group, prepared, captured, on_commit=on_commit))

    async def _resolved_unknown(self, ref, requested, group, prepared, captured, record, *, on_commit=None):
        if on_commit is not None:
            on_commit(record)  # first, inside the shielded commit follow-up: nothing before it can be cancelled
        admission_id = record.admission_id
        row = admission_row(record)
        if len(group) > 1:
            from gateway.session_queue_batch import compile_claim
            row = compile_claim(row, [admission_row(r) for r in group])
        await asyncio.to_thread(reconcile_local_replies, authority_persistence(self), self.physical_target(ref))
        self.pending_results.pop(admission_id, None)
        # A resolution racing recovery leaves publication, delivery and collection to the drain. A
        # conversation idle retirement let go between the commit and this follow-up has no drain:
        # bring it back first, so the captured answer reaches its viewers.
        live = self.sessions.get(ref.session_id)
        if live is None:
            from gateway.session_retirement import restore_retired
            restore_retired(self, ref.session_id)
            live = self.sessions.get(ref.session_id)
        drain_owns = live is not None and live.event_stream.execution.get('admission_id') == admission_id
        if live is not None:  # the questions the lost turn asked are decided with it
            live.controls.settle_restored(ref.session_id, record.generation)
        if not drain_owns:
            from gateway.session_ingress import deliver_resolved
            from gateway.session_settlement_recovery import _publish_completion, release_media_after_delivery
            try:
                # ``shown``: a full disk already ended the turn for its viewers with this answer.
                if prepared is not None and row['owner_epoch'] == self.epoch and not captured.get('shown'):
                    live = self.sessions[ref.session_id]
                    with live.event_stream.lock:
                        _publish_completion(self, live, ref, row, row,
                                            captured['result'].get('final_response') or '', captured)
                await deliver_resolved(self, admission_id, owed=prepared is not None and row['owner_epoch'] == self.epoch)
            finally:
                release_media_after_delivery(self, row)
        else:
            from gateway.session_settlement_recovery import hand_collection_to_drain
            hand_collection_to_drain(self, admission_id)
        self._publish_pending(ref)
        self._schedule(ref)
        if requested != admission_id:
            row = admission_row(await authority_persistence(self).aio.admissions.get(admission_id=requested))
        return self._receipt(row)

    async def interrupt(self, actor, ref, generation, *, on_stopped=None):
        self.authorize(actor, ref, 'session:control')
        if generation is not None and self.sessions[ref.session_id].returned_generation == generation:
            from gateway.session_claim_return import stop_returned
            return await stop_returned(self, actor, ref, self.sessions[ref.session_id], on_stopped)
        handle = self._handle(ref)
        if handle.execution_generation != generation:
            raise AuthorityRefusal('stale_generation')
        live, agent, parent, stopped = self.sessions[ref.session_id], None, None, False
        if handle.execution_state == 'running' and live.handed_off_generation == generation:
            raise AuthorityRefusal('runtime_draining')
        if handle.execution_state == 'running':
            # Latches are written under event_stream.lock BEFORE calling the agent so adoption consumes them.
            with live.event_stream.lock:
                adopted_generation, agent = self.adopted.get(ref.session_id, (None, None))
                returned = self._execution_returned(ref, generation)
                # Of a returned turn, only the children it registered (reviews, plugin forks) are stopped.
                parent = agent if returned and adopted_generation == generation else None
                if returned or adopted_generation != generation:
                    agent = None if returned else self.agent(ref)
                    if not returned and not self._runs_own_agent(ref):
                        # Accepted before its turn adopted an agent: the one it adopts must obey this Stop.
                        self.pending_stops[ref.session_id] = generation
                if agent is not None:
                    self.delivered_stops[ref.session_id] = generation
                    parent, agent = spare_finished_agent(self, ref.session_id, generation, agent)
                # Read here: once the lock is released the turn's adoption may consume both latches.
                stopped = generation in (self.delivered_stops.get(ref.session_id), self.pending_stops.get(ref.session_id))
        from agent.interrupt_compat import request_children_hard_interrupt, request_hard_interrupt
        from gateway.run_plugin_injection import wake_background_wait
        wake_background_wait(self, ref, person_input=True)  # a Stop never sits out a plugin turn's grace
        if agent is not None:  # aborts compression too; before any await, so a hold error never skips it
            request_hard_interrupt(agent)
        if parent is not None:
            request_children_hard_interrupt(parent)
        if stopped:  # a turn still in setup (slow ``@url:`` references) has no agent to obey the latch
            from gateway.run_turn_setup_guard import cancel_preagent_setup
            cancel_preagent_setup(self.runner, live.route)
        if on_stopped is not None:
            on_stopped(stopped)  # delivered/latched for *generation*; strictly before wait_for_hold_stop awaits
        if handle.execution_state == 'running':
            from gateway.session_managed_worker import wait_for_hold_stop
            await wait_for_hold_stop(self, ref.session_id, generation)  # outside the lock: the hold must carry it
        return self._handle(ref)

    async def _classic_turn_holds(self, route):
        """The route's running slot is held by a turn this FIFO did not claim (the drain is serial:
        its own previous turn released the slot before this claim). Leaked and reaped slots are
        evicted first, so they never block the FIFO; the reaped check reads state.db at most 1/s,
        in a worker thread."""
        runner = self.runner
        running = getattr(runner, '_is_session_running', None)
        if running is None or not running(route):
            return False
        import time
        now = time.monotonic()
        if now - self._classic_evict_at.get(route, 0.0) >= 1.0:
            self._classic_evict_at[route] = now
            runner._hm_evict_idle_stale_agent(route)
            if running(route):
                await evict_reaped_agent_off_loop(runner, route)
        return running(route)

    def _runs_own_agent(self, ref):
        """The route's running slot holds a real agent (not the claim's pending sentinel), so the
        Stop above reached the turn's own agent, not a cached one it may still replace."""
        from gateway.run import _AGENT_PENDING_SENTINEL
        from gateway.session_detached import running_key
        live = self.sessions[ref.session_id]
        running = getattr(self.runner, '_running_agents', None) or {}
        agent = running.get(running_key(self.runner, live.route, ref.session_id))
        return agent is not None and agent is not _AGENT_PENDING_SENTINEL

    def _execution_returned(self, ref, generation):
        """This generation's claim has stored its result (``pending_results``, kept until settlement commits),
        adopted or not: a Stop or steer has no live turn to reach, and the route's agent may already be the
        NEXT turn's (own-agent runs install it before their claim). A turn cancelled or failed mid-worker
        stores none, so its live worker still takes the Stop. Callers hold event_stream.lock."""
        execution = (live := self.sessions[ref.session_id]).event_stream.execution
        stored = execution.get('execution_generation') == generation and execution.get('admission_id') in self.pending_results
        return live.returned_generation == generation or stored

    def steer_agent(self, ref, generation, text, voice=None, *, client=None):
        """The agent a steer for this running generation reaches; the caller holds the session's
        event_stream.lock after check_approval_generation. Before the turn adopts its agent the
        resident one is the previous turn's cached agent, which this turn may replace, so *text* is
        latched for the agent this generation adopts (adopt_agent, under the same lock):
        ``(None, True)``. A claim with no steer seam (cron, managed worker) latches nothing, nor does
        a returned one: its agent is done and the route's may be the next turn's (``(None, False)``).
        So is one whose loop ended and is only settling its job card (``cronjob_turn_proposals.finish``)."""
        if self._execution_returned(ref, generation) or worker_returned(self, ref.session_id, generation):
            return None, False
        from gateway.run_plugin_injection import wake_background_wait
        wake_background_wait(self, ref, person_input=True)  # a steer/redirect ends a plugin turn's grace
        adopted_generation, agent = self.adopted.get(ref.session_id, (None, None))
        if adopted_generation != generation:
            agent = self.agent(ref) if self._runs_own_agent(ref) else None
        if getattr(agent, '_job_card_settling', False) is True:
            return None, False
        from gateway.session_busy_controls import adopts_owner_agent
        if agent is not None or text is None or not adopts_owner_agent(self, ref):
            return agent, False
        latched, texts = self.pending_steers.get(ref.session_id, (None, []))
        steer = (text, voice, dict(client) if isinstance(client, dict) else client)  # ``voice``: voice_turn_route
        self.pending_steers[ref.session_id] = (generation, [*texts, steer] if latched == generation else [steer])
        return None, True

    def adopt_agent(self, session_id, generation, agent):
        """The turn installs its agent for the running claim; a Stop latched while there
        was no agent to deliver it to fires now, never against a later generation. A Stop
        delivered to the cached agent for an earlier generation may have landed after that
        turn's finalizer cleared it, so it is dropped rather than cancelling this turn. A managed
        worker is a fresh process per turn and carries no earlier flag to drop."""
        live = self.sessions.get(session_id)
        # The turn's executor thread runs this; the stream lock orders it against session.steer's latch.
        with live.event_stream.lock if live is not None else contextlib.nullcontext():
            self.adopted[session_id] = (generation, agent)
            clear_worker_returned(self, session_id, generation)  # a follow-up's agent: work again under this claim
            if getattr(agent, '_job_card_settling', False) is True:
                agent._job_card_settling = False  # the cached agent's previous turn
            clear = getattr(agent, 'clear_interrupt', None)
            if self.delivered_stops.pop(session_id, generation) != generation and clear is not None:
                clear()
            if self.pending_stops.get(session_id) == generation:
                del self.pending_stops[session_id]
                from gateway.run_runtime import fire_latched_stop
                fire_latched_stop(self, session_id, generation, agent)
            latched, steers = self.pending_steers.pop(session_id, (None, ()))
            if latched == generation and steers:
                from gateway.session_busy_controls import deliver_latched_steers
                deliver_latched_steers(self, session_id, agent, steers)

    def check_approval_generation(self, session_id, generation):
        handle = self._handle(SessionRef(self.profile_id, session_id))
        if handle.execution_generation != generation or handle.execution_state != "running":
            raise AuthorityRefusal("stale_generation")

    def with_running_generation(self, session_id, generation, apply):
        """Run *apply()* under ``live.event_stream.lock`` while *generation* is running, with no storage
        I/O under that lock. When ``self.executing`` names *generation* (the normal claimed-turn path),
        no storage read runs at all; otherwise falls back to checking storage before the lock."""
        live = self.sessions[session_id]
        with live.event_stream.lock:
            if self.executing.get(session_id) == generation:
                return apply()
        try:
            return live.event_stream.read_then_lock(
                lambda: self.check_approval_generation(session_id, generation),
                lambda _: apply(),
            )
        except Overtaken:
            raise AuthorityRefusal('storage_unavailable') from None

    async def with_running_generation_async(self, session_id, generation, apply):
        """Owner-loop variant of ``with_running_generation``: any fallback storage read runs in a worker."""
        live = self.sessions[session_id]
        with live.event_stream.lock:
            if self.executing.get(session_id) == generation:
                return apply()
        try:
            return await live.event_stream.read_then_lock_async(
                lambda: self.check_approval_generation(session_id, generation),
                lambda _: apply(),
            )
        except Overtaken:
            raise AuthorityRefusal('storage_unavailable') from None

    def publish_execution(self, session_id, generation, event_type, payload):
        """Worker callbacks never outlive their exact running claim."""
        live = self.sessions.get(session_id)
        if live is None:
            # The owner was retired/evicted: a sink that outlived it (a background delegate child's
            # progress print) has no viewer left, and raising here kills that child's whole run (#148644).
            return False
        with live.event_stream.lock:
            # The executing generation (set with the claim's stamp, cleared the moment its execution
            # returns, before settlement): no per-token SQLite read under this lock, and a late
            # callback (an agent thread outliving a timed-out turn) never follows the completion.
            if self.executing.get(session_id) != generation:
                return False
            # The turn's wire identity (tui_gateway/stream_segments.py), from the cursor ``_stamp_claim``
            # minted with ``message.start``: advanced under the lock that publishes the frame, so every
            # publisher of this execution (TurnRunner, a managed worker) shares the one cursor.
            segments = live.event_stream.turn_segments
            if segments is not None and segments[0] == generation:
                from tui_gateway.stream_segments import stamp_reply_frame
                payload = stamp_reply_frame(segments[1], event_type, payload)
            live.event_stream.note_progress(generation, event_type, payload)
            delivered = live.event_stream.publish(session_id, payload, event_type=event_type)
            from gateway.session_api_turn import publish_api_event
            observed = publish_api_event(self, session_id, event_type, payload)
            return bool(delivered or observed)

    def executing_wire_turn_id(self, session_id, generation):
        """The wire ``turn_id`` of *session_id*'s claim *generation* minted (see ``SessionEvents``)."""
        live = self.sessions.get(session_id)
        return live.event_stream.turn_wire_id(generation) if live is not None else None

    def register_approval(self, session_id, generation, route, data, *, timeout_s=None):
        from gateway.session_prompt_restore import open_approval
        open_approval(self, session_id, generation, route, data, timeout_s=timeout_s)

    def register_clarify(self, session_id, generation, entry, *, timeout_s=None):
        from gateway.session_prompt_restore import open_clarify
        open_clarify(self, session_id, generation, entry, timeout_s=timeout_s)

    async def respond(self, actor, ref, generation, prompt_id, response, *, kind="approval"):
        capability = {"approval": "session:approve", "clarify": "session:respond"}.get(kind)
        if capability is None:
            raise AuthorityRefusal("invalid_params")
        self.authorize(actor, ref, capability)
        live = self.sessions[ref.session_id]
        with live.event_stream.lock:
            if actor not in live.subscribers.values():
                raise AuthorityRefusal("permission_denied", **SUBSCRIPTION_REQUIRED)
            if type(generation) is not int:
                raise AuthorityRefusal("stale_generation")

        def answer():
            if actor not in live.subscribers.values():
                raise AuthorityRefusal("permission_denied", **SUBSCRIPTION_REQUIRED)
            if not isinstance(prompt_id, str) or not prompt_id:
                raise AuthorityRefusal("invalid_params")
            return live.controls.respond(ref.session_id, generation, prompt_id, response, kind=kind)

        from gateway.session_prompt_restore import gate_answer  # an answer is taken once, across restarts too
        return await gate_answer(self, actor, ref, generation, prompt_id, response, kind,
                                 lambda: self.with_running_generation_async(ref.session_id, generation, answer))

    async def _claim_next(self, ref, live):
        # False asks the pump to re-read after a queued head changed during preflight.
        async with live.claim_gate, live.mutation_lock:
            store = authority_persistence(self)
            # Read in a worker (once per turn, on every drain): the claim below only takes the head this
            # read validated (``head=``), so input or a cancel committed meanwhile is re-read, not lost.
            records = await store.aio.admissions.list(session_id=ref.session_id)
            pending = [admission_row(row) for row in records]
            if any(row['status'] == 'unknown' for row in pending):
                raise AuthorityRefusal('unknown_execution')
            first = session_queue_hold.next_queued(pending)
            if await session_queue_hold.drain_holds_head(self, ref, live, first):
                return 'held', first
            from gateway.session_automation import withdraw_read_completions
            if await withdraw_read_completions(self, records):
                return False, first
            from gateway.config import Platform
            if live.source.platform == Platform.LOCAL:
                # A reasoning command or a model pick made while the previous turn ran lands here, at the
                # turn boundary.
                from gateway.session_deferred_pick import apply_deferred_pick
                from gateway.session_setting_commands import apply_pending_reasoning
                await apply_pending_reasoning(self, ref, live)
                from gateway.session_mutation_policy import apply_pending_workspace
                await apply_pending_workspace(self, ref, live)
                await apply_deferred_pick(self, ref, live, first)
            if first is not None and live.source.platform == Platform.LOCAL:
                from gateway.session_local_recovery import restore_local_session
                restore_local_session(self, ref.session_id)
            from gateway.session_queue_batch import claim_ready, compile_claim, ready_batch
            batch = await ready_batch(self, ref, live, pending)
            prepared = compile_claim(first, batch)
            if first is not None and live.source.platform == Platform.LOCAL:
                if first['request_id'].startswith('hosted:'):
                    from gateway.session_hosted_transport import check_remote_hosted_admission
                    if not await asyncio.to_thread(check_remote_hosted_admission, self, ref, first):
                        service = getattr(self, 'hosted_room_service', None)
                        if service is None:
                            raise AuthorityRefusal('permission_denied')
                        await asyncio.to_thread(service.check_admission, ref, first)
                    # Cancellation may advance the FIFO while the source owner is awaited;
                    # the successor must earn its own reauthorization, not inherit this one.
                    current = await store.aio.admissions.get(admission_id=first['admission_id'])
                    if current is None or current.status != 'queued':
                        return False, first
                if 'local_automation_v1' in first['payload']:
                    from gateway.session_automation import check_local_automation
                    check_local_automation(self, ref, first)
                else:
                    from gateway.session_operator import check_local_input
                    check_local_input(self, ref, first)
                # Editor MCP schema drift re-freezes here, at this admission's start (a turn boundary),
                # once the head is authorized: a refused head spawns no server and commits no change.
                from gateway.session_local_mcp import refreeze_editor_mcp
                await refreeze_editor_mcp(self, ref, live)
                # The first real turn reopens a finalized row (#85303): mounts are reads, and
                # SessionStore would route a stamped row as stale onto a FRESH session. A write: off-loop,
                # tracked so retirement and the shutdown close gate count it.
                from gateway.session_local_recovery import reopen_local_session
                from gateway.session_completion_notes import reopens_at_claim
                from gateway.session_cron import refuses_input
                # A note leaves a closed row closed; so does input a scheduled job's session is about to
                # refuse: a finished run would look unfinished, its Inbox item no longer continuable.
                if not refuses_input(self, ref, prepared) and reopens_at_claim(self, ref, prepared):
                    await tracked_write(self, partial(reopen_local_session, self, ref), runner=store.aio.call)
            if first is not None and 'native_text_v1' in first['payload']:
                from gateway.session_envelope import check_native_route
                await check_native_route(self.runner, first['payload'], self.physical_target(ref), live.source,
                                   self.runner._adapter_for_source(live.source))
                # Cancellation may advance FIFO while the connector is awaited.
                # Never let the successor inherit this row's fresh verdict.
                current = await store.aio.admissions.get(admission_id=first['admission_id'])
                if current is None or current.status != 'queued':
                    return False, first
            if first is not None and live.source.platform == Platform.API_SERVER:
                from gateway.session_api import reopen_api_session
                from gateway.session_api_turn import check_api_turn
                check_api_turn(self, ref, first['payload'])
                await tracked_write(self, partial(reopen_api_session, self, ref), runner=store.aio.call)
            elif first is not None and live.detached:
                # The chat's /new ended its row; the app's turn makes it live again, as an API row's
                # does. A note leaves it closed, as a local one's does (session_completion_notes).
                from gateway.session_completion_notes import reopen_for_turn, reopens_at_claim
                if reopens_at_claim(self, ref, first):
                    await reopen_for_turn(self, ref)
            if first is not None and await self._classic_turn_holds(live.route):
                # A classic turn (fallback wake, CLI handoff, legacy resume) holds the route's slot:
                # a claim now would hand this row to its busy path and settle it unrun. The head
                # waits queued, as main's pending slot did; /stop and /new still cancel it.
                return 'classic_busy', first
            self._require_admission_open()
            row = await claim_ready(self, store, ref, live, prepared, batch)
            # Input scheduled while this claim's transaction ran may postdate its read: re-read
            # instead of letting the drain exit idle over a committed admission.
            return (False if row is None and live.rescan else row), first

    async def _return_claim(self, store, claimed):
        """Undo a committed claim whose turn never started, retried every second for as long as the
        handover's join waits for this task."""
        returned = partial(store.admissions.return_claim, epoch=self.epoch, admission_id=claimed.admission_id,
                           generation=claimed.generation, queued_owner_epoch=claimed.queued_owner_epoch,
                           **({'batch': {r.admission_id: r.queued_owner_epoch for r in claimed.batch}}
                              if claimed.batch else {}))
        while True:
            try:
                await store.aio.call(returned)
                return
            except STORE_FAILURES:
                await asyncio.sleep(1.0)

    def _stamp_claim(self, ref, live, row):
        """The claim's execution stamp, in the same tracked task as its commit: no observer (or
        retirement's join) ever sees a committed claim that no execution stamp names."""
        if row:  # None or False (the head changed under the write) claimed nothing
            with live.event_stream.lock:
                live.event_stream.execution = {
                    'authority_epoch': self.epoch, 'execution_generation': row['generation'],
                    'admission_id': row['admission_id']}
                self.executing[ref.session_id] = row['generation']
                from gateway.session_display import claim_start_fields
                from tui_gateway.stream_segments import TurnSegments, stamp_reply_frame
                segments = TurnSegments()
                live.event_stream.turn_segments, live.event_stream.settled_turn = (row['generation'], segments), None
                start_payload = stamp_reply_frame(segments, 'message.start', claim_start_fields(row))
                live.event_stream.publish(ref.session_id, start_payload, event_type='message.start')
            self._publish_pending(ref)  # reads storage: after the lock (persistence.core.io_guard)
        return row

    def _drain_stopping(self, ref, live):
        """A drain about to wait (storage retry, classic slot) exits instead when the runtime drains,
        the profile retires or the live entry was replaced; committed rows stay queued."""
        if self.runner._draining or self.retiring or self.sessions.get(ref.session_id) is not live:
            self._pause(ref, 'runtime_draining')
            return True
        return False

    async def _refuse_head(self, ref, admission_id, reason):
        """Settle the queued head a preclaim check refused as cancelled: its waiters get *reason* (the
        ingress notice, the API's refusal) and its successors revalidate on their own merits."""
        store = authority_persistence(self)
        before = store.admissions.get(admission_id=admission_id)
        if before is not None and before.status == 'queued':
            # Owed from before the write, as in _commit_cancel: storage failing after the commit leaves
            # it for the drain's retry of this exact refusal (or an explicit cancel) to pay.
            self.cancel_obligations.add(admission_id)
        try:
            row = await tracked_write(self, partial(store.admissions.cancel, epoch=self.epoch, admission_id=admission_id), runner=store.aio.call)
        except AuthorityRefusal:
            self.cancel_obligations.discard(admission_id)
            return False
        if (row.status, row.outcome) != ('terminal', 'cancelled'):
            self.cancel_obligations.discard(admission_id)
            return False
        if admission_id in self.cancel_obligations:
            waiter = self.waiters.pop(admission_id, None)
            if waiter is not None and not waiter.done():
                waiter.set_exception(AuthorityRefusal(reason))
            self._settle_cancelled(ref, admission_id)
        from gateway.session_ingress_media import release_admission_media
        await asyncio.to_thread(release_admission_media, store, admission_id)
        return True

    async def _claim_with_retry(self, ref, live):
        """The drain's next ``(row, first)``, waiting out transient storage and a classic turn on the
        route; None when the drain must exit (paused, held by a Stop, or stopping with committed rows
        left queued)."""
        backoff, conflicted, refusing, rechecked = 0.0, None, None, False
        disk_backoff, disk_full_warned = 0.0, False
        while True:
            # The refusal handling's own reads and writes share the claim's storage retry, which finishes
            # that exact refusal first: once its cancellation commits, the claim no longer sees the row.
            try:
                if refusing is not None:
                    await self._refuse_head(ref, *refusing)
                    refusing = None
                try:
                    row, first = await self._claim_next(ref, live)
                except AuthorityRefusal as exc:
                    if exc.reason == 'queue_held':  # the store holds a row this view does not name: read it
                        await session_queue_hold.restore(self, ref, live)
                        continue
                    if exc.reason == 'unknown_execution':
                        # An automation turn nobody is waiting on settles interrupted (GW-10); only a
                        # person's lost turn keeps the FIFO paused for them to resolve.
                        from gateway.session_unattended_unknown import unknown_refusal_cleared
                        cleared, rechecked = await unknown_refusal_cleared(self, ref, rechecked)
                        if cleared:
                            continue
                    if exc.reason in ('admission_conflict', 'stale_hosted_task'):
                        # Refuse only after the same head conflicts twice: never a successor a
                        # cancellation advanced to, or an older row behind a redirect. A stale hosted
                        # head names an attempt nothing can run (#150885): pausing behind it strands it.
                        first = session_queue_hold.next_queued(self._pending_rows(ref))
                        head = first['admission_id'] if first else None
                        if head is not None and head != conflicted:
                            conflicted = head
                            continue
                        if head is not None:
                            refusing = head, exc.reason
                            refused = await self._refuse_head(ref, *refusing)
                            refusing = None
                            if refused:
                                continue
                    import logging
                    from gateway.session_local_recovery import _refused_check
                    logging.getLogger(__name__).warning('Session %s paused: %s', ref.session_id, _refused_check(exc))
                    self._pause(ref, exc.reason)
                    return None
            except (CorruptStoreError, StoreReplaced):
                raise
            except (OSError, sqlite3.OperationalError, *STORE_FAILURES) as exc:
                # A writer held past its patience or a full disk is transient, and every _schedule
                # caller is event-driven: a dead drain would strand the committed head and hang its
                # waiters until the next submit. Retry in place (like recover_failed_settlement),
                # keeping waiters: releasing them fails requests that would run a moment later.
                if self._drain_stopping(ref, live):
                    return None
                if is_disk_full_error(exc):
                    # A full disk does not clear on its own: wait 2 s, then double to 30 s, and
                    # warn once per outage (subsequent attempts log at DEBUG).
                    from gateway.session_settlement_recovery import _FULL_DISK_RETRY_MAX_S, _next_disk_full_wait
                    disk_backoff = _next_disk_full_wait(disk_backoff)
                    import logging
                    if disk_full_warned:
                        logging.getLogger(__name__).debug(
                            'Session %s still waiting on a full disk; retrying in %.1fs',
                            ref.session_id, disk_backoff)
                    else:
                        disk_full_warned = True
                        logging.getLogger(__name__).warning(
                            'Session %s cannot start a turn: the state volume is full; retrying in %.1fs '
                            '(backing off to %.0fs)', ref.session_id, disk_backoff, _FULL_DISK_RETRY_MAX_S)
                    await asyncio.sleep(disk_backoff)
                    continue
                backoff = min(max(backoff * 2, _CLAIM_RETRY_MIN_S), _CLAIM_RETRY_MAX_S)
                import logging
                logging.getLogger(__name__).warning(
                    'Session %s claim deferred by storage (%r); retrying in %.1fs', ref.session_id, exc, backoff)
                await asyncio.sleep(backoff)
                continue
            backoff, disk_backoff, disk_full_warned = 0.0, 0.0, False
            if row == 'held':
                # Decided in the step the drain exits in: a Resume that landed while a held claim was
                # being returned found this drain still running (``_schedule`` only set ``rescan``).
                if session_queue_hold.holds_head(live, first):
                    return None
                continue
            if row != 'classic_busy':
                return row, first
            if self._drain_stopping(ref, live):
                return None
            await asyncio.sleep(_CLAIM_RETRY_MIN_S)

    async def _execute_claimed(self, ref, live, row, *, resume=None):
        """Run the claimed admission: ``(response, outcome)``. The executing stamp clears the moment
        execution returns; a lost managed worker settles an automation turn (``settled_unknown``) or pauses
        the FIFO and re-raises ManagedExecutionUnknown."""
        from gateway.session_claim_return import ClaimReturned
        from gateway.session_finite import execute_finite_admission
        from gateway.session_managed_worker import ManagedExecutionUnknown
        review = getattr(live.review, '_background_review_run', None)
        from gateway.session_open import settled
        try:
            try:
                if resume is not None:
                    from gateway.session_managed_worker import resume_managed
                    return await resume_managed(self, ref, row, resume), 'completed'
                if review is not None and not review.request_done.is_set():
                    # A cold /refine's review shares the session id, as the resident agent's does:
                    # cancel it before the turn (its bounded wait runs off-loop). Inside the try: a
                    # drain cancelled here must still clear the executing stamp.
                    from agent.background_review import cancel_background_review_for_live_turn
                    await asyncio.to_thread(cancel_background_review_for_live_turn, live.review)
                await settled(ref)  # plugins see a session's open before its first turn
                return await execute_finite_admission(self, ref, row), 'completed'
            finally:
                with live.event_stream.lock:
                    self.executing.pop(ref.session_id, None)
        except ManagedExecutionUnknown:
            with live.event_stream.lock:
                live.event_stream.execution = {}
                live.event_stream.turn_segments = None
            self.pending_stops.pop(ref.session_id, None)
            self.pending_stop_causes.pop(ref.session_id, None)
            self.pending_steers.pop(ref.session_id, None)
            self.adopted.pop(ref.session_id, None)
            # An automation turn nobody waits on settles here, at the exit that fenced it (GW-10),
            # so the followers already queued run in this drain; a person's turn still pauses.
            # A /discard can resolve the row first; its wake only marks this still-running drain.
            from gateway.session_unattended_unknown import unknown_refusal_cleared
            cleared, _ = await unknown_refusal_cleared(self, ref, False)
            if cleared:
                return None, 'settled_unknown'
            self._pause(ref, 'unknown_execution')
            raise
        except ClaimReturned:
            raise
        except Exception:
            import logging
            logging.getLogger(__name__).exception('Admitted turn %s failed', row['admission_id'])
            return 'The admitted turn failed.', 'failed'

    async def _drain(self, ref):
        live = self.sessions[ref.session_id]
        while True:
            claimed = await self._claim_with_retry(ref, live)
            if claimed is None:
                return
            row, first = claimed
            if row is False:
                continue
            if row is None and first is not None:
                # A live worker (or a claim this drain does not own) blocks the head: the same
                # pause episode, so its notice is not repeated for every message queued behind it.
                self._pause(ref, 'session_busy')
                return
            # The FIFO is moving again (or empty): the next pause is a new episode.
            live.pause_notified_at = None
            if row is None:
                from gateway.session_acp_lifecycle import end_idle_acp_session
                # A write (idle check + stamp in one txn): off-loop. Input scheduled meanwhile set
                # ``rescan`` on this still-live drain, which must claim it rather than exit.
                await tracked_write(self, partial(end_idle_acp_session, self, ref.session_id))
                if live.rescan:
                    continue
                from gateway.session_viewer_close import settle_viewer_close
                await settle_viewer_close(self, ref.session_id)  # a close that arrived mid-turn
                if live.rescan:
                    continue
                from gateway.session_prompt_suggestion import retire_or_offer_at_idle
                retire_or_offer_at_idle(self, ref, live)
                return
            if not await self._run_claimed(ref, live, row):
                return

    async def _run_claimed(self, ref, live, row, *, resume=None):
        """Execute and settle one claimed admission; False when the drain must stop after it."""
        from gateway.session_settlement_recovery import run_claimed_admission
        return await run_claimed_admission(self, ref, live, row, resume=resume)

    @staticmethod
    async def _run_deferred_reset(route, reset):
        """The auto-reset the settled turn deferred (``_hmwa_defer_exhaustion_reset``), before its
        waiter wakes: a delivery retry or the next DM then reads the fresh target."""
        if reset is not None:
            try:
                await reset()
            except Exception:
                import logging
                logging.getLogger(__name__).exception('Deferred auto-reset of %s failed', route)

    async def _resolve_settled_waiter(self, admission_id, response):
        """Hand the settled reply to its waiter. The adapter sending it adopted the turn's crash marker
        and releases it once the reply is ledgered (seconds with auto-TTS); a follower claimed before
        that replaces the one-slot marker, so a kill in between would lose the persisted reply: the
        drain waits for that release (bounded; never while draining or retiring)."""
        adopter = getattr(self, 'marker_adopters', {}).get(admission_id)
        released = None
        if adopter is not None and getattr(adopter, '_gateway_active_turn_token', None):
            released = adopter._gateway_marker_released = asyncio.Event()
        waiter = self.waiters.pop(admission_id, None)
        if waiter is None or waiter.done():
            return
        waiter.set_result(response)
        if released is not None and not (self.runner._draining or self.retiring):
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(released.wait(), _MARKER_RELEASE_WAIT_S)


async def initialize_session_authority(runner, *, profile_id, instance_id, persistence=None, register=True):
    """Call after exclusive profile ownership, before connecting adapters/API.

    ``register=False`` builds a served secondary's authority without making it the runner's
    launch authority (``runner.session_authority``); the per-home registry owns the lookup.
    ``persistence`` is the profile's storage interface handle; without one the authority takes the handle
    the runner's session store resolves for the active scope, and refuses to start without one.
    """
    if persistence is None:
        persistence = runner.session_store._scoped_persistence()
    if persistence is None:
        from persistence import StoreUnavailable
        raise StoreUnavailable('the session store has no storage interface handle')
    store_key = persistence.scope.hermes_home_key
    epoch = await persistence.aio.runtime.begin_epoch(instance_id=instance_id)
    from gateway.session_prompt_restore import reconcile_owner_prompts
    await asyncio.to_thread(reconcile_owner_prompts, persistence, epoch)  # no earlier owner's consent survives
    # Hot-serve builds a profile while the loop serves the others: both writes stay off it.
    await persistence.aio.admissions.recover(epoch=epoch)
    # A lost automation turn has nobody to resolve it: it settles interrupted before any FIFO runs.
    # Calls release_admission_media (file stat/delete), so keep it off the shared store pool.
    from gateway.session_unattended_unknown import settle_recovered_unattended
    await asyncio.to_thread(settle_recovered_unattended, persistence, epoch)
    await persistence.aio.call(backfill_legacy_session_owners, persistence)
    await persistence.aio.call(backfill_compression_created_sources, persistence)
    from gateway.session_local_recovery import release_handed_off_receipts
    await release_handed_off_receipts(persistence, epoch=epoch)  # lanes off the store pool, the write on it
    from gateway.session_bot import release_superseded_bot_chat_at_boot
    await asyncio.to_thread(release_superseded_bot_chat_at_boot, persistence, runner.session_store)
    authority = SessionAuthority(runner, profile_id=profile_id, instance_id=instance_id, epoch=epoch,
                                 persistence=persistence)
    authority._loop = asyncio.get_running_loop()
    # Prepare while private; publish and register in one loop step, with no intervening await.
    from gateway.session_local_startup import recover_local_sessions_async
    await recover_local_sessions_async(authority, initial=True)
    if register:
        runner.session_authority = authority
    from gateway.session_cron import bind_owner
    bind_owner(authority)
    store = runner.session_store
    if register:
        store._local_authority_epoch = epoch
    # Local resets write the owning profile's store; the epoch fence must be that store's.
    epochs = getattr(store, '_local_authority_epochs', None)
    if epochs is None:
        epochs = store._local_authority_epochs = {}
    epochs[store_key] = epoch
    from gateway.session_detached import watch_routes
    watch_routes(runner, store)
    return authority
