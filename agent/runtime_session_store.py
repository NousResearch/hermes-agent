"""Explicit worker persistence facade; never opens the canonical SQLite store.

This first operation family is deliberately NOT a complete SessionDB substitute.
No existing cron/child/compute consumer is switched until its inventory is covered.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import queue
import sys
import threading
import time
from hermes_dir_acl import make_user_dir
from persistence.core.errors import StoreContention
from persistence.workers.vocabulary import RECEIPT_PAYLOAD_MAX_BYTES

# The owner listener's WebSocket frame cap (hermes_cli/web_server_boundary.py).
_OWNER_REPLY_MAX_BYTES = 384 * 1024 * 1024

logger = logging.getLogger(__name__)

# How long, from its first attempt, a journal entry may keep being resent while the owner stays
# silent. Same value as ``OWNER_WAIT_S`` in ``hermes_cli.kanban_worker_client`` (the submitter's
# silence threshold), repeated because that module is a bootstrap entry point the agent
# package must not import; the two clocks start at different moments.
RECEIPT_RECOVERY_S = 180.0
_RECOVERY_REDIAL_PAUSE_S = 1.0

_worker_process = False


def is_worker_process():
    """A successful self-registration makes this interpreter compute-only.

    Process-scoped (not ContextVar): import-time recovery and fresh helper threads
    must not regain owner-ledger access. This is cooperative runtime ownership,
    not OS confinement or an authorization credential.
    """
    return _worker_process



# The worker's reply deadline for an owner RPC must outlast the owner's own transcript-
# write patience: the owner answers worker.persist only after committing that write, and a
# worker that gives up first poisons its own store while the save still lands, and the
# admission books 'execution unknown' despite success, burning the card's retry budget
# (#145022 field data: worker waited 20 s against the owner's own 60 s). The margin covers
# dispatch, serialization and the reply hop; the wait stays finite and a genuinely dead
# owner still fails fast through the socket close path. The base value comes through the
# sanctioned persistence door so retuning the store's patience retunes this deadline with
# it; tests/agent/test_worker_rpc_patience.py guards the outlast-and-bounded relation.
_RPC_REPLY_MARGIN_S = 15.0
# A write still being applied when the RPC wait ran out is waited for while the owner reports it in
# flight, up to a deadline sized to the payload at this (conservative) commit rate (#150588).
_IN_FLIGHT_COMMIT_BYTES_PER_S = 32 * 1024
_IN_FLIGHT_POLL_S = 5.0


def _worker_rpc_patience_s() -> float:
    from persistence_assembly import transcript_write_patience_s
    return transcript_write_patience_s() + _RPC_REPLY_MARGIN_S


def apply_row_annotations(messages, annotations):
    """Mirror the owner's in-place row stamps onto the worker's dicts (None = the owner popped it)."""
    for message, annotation in zip(messages, annotations, strict=True):
        for key, value in annotation.items():
            if value is None:
                message.pop(key, None)
            else:
                message[key] = value

class WorkerPersistenceError(RuntimeError):
    pass


class WorkerRPCRefused(WorkerPersistenceError):
    """Refused before the request left this process, so nothing reached the owner.

    The owner's receipt state is untouched and the entry is either unadmitted or pending,
    so the store may re-probe such a failure on a later call instead of carrying it. Every other failure (receipt timeout, journal write)
    has an outcome the store cannot re-derive and stays sticky until retry or adoption.
    """


class WorkerOwnerUnavailable(WorkerPersistenceError):
    """Gateway discovery failed before a worker RPC request was sent."""


class WorkerStoreContention(StoreContention, WorkerPersistenceError):
    """The owner answered, but its store was locked behind another writer; wait and re-probe.

    Multiple-inherited exactly like ``StoreReplaced``: a ``WorkerPersistenceError`` for every
    worker-side catch, and a :class:`persistence.core.errors.StoreContention` so the shared
    classifiers defer instead of killing the turn — ``storage_errors.is_lock_contention`` matches
    it by type (the turn-lease refresher's "hit a SQLite lock; will retry" branch), and
    ``acquire_turn_lease_waiting`` waits out an admission behind it. The outcome is known (the
    owner refused before committing) and the journal's pending entry is still exactly what must
    land, so the store re-probes this failure like ``WorkerRPCRefused`` instead of latching it
    (run 1031: the flattened ``storage_unavailable`` latched sticky here and hard-interrupted
    live turns during a transient compression commit).
    """

    #: An earlier attempt of the same entry went unanswered, so that attempt may still commit.
    after_timeout = False


class WorkerEntryReleased(WorkerPersistenceError):
    """The owner refused one loss-tolerant entry; it left the journal and gave its sequence back.

    Settles that *operation*, not the store: the entry's own caller gets this as its error, while a
    later call that only replayed the entry on its way to a new write goes on with that write.
    """

    def __init__(self, message, entry):
        super().__init__(message)
        self.operation, self.sequence = entry['operation'], entry['sequence']


class WorkerReceiptTimeout(TimeoutError):
    """The owner did not answer a sent request within its receipt wait: its outcome is unknown.

    Typically the owner's event loop stalled (memory pressure). Journal entries are idempotent per
    (execution, sequence, digest), so ``RuntimeSessionStore`` resends the same entry on a new connection.
    """


class WorkerOwnerChanged(WorkerPersistenceError):
    """The confirmed owner changed before this attempt sent a request."""


class WorkerOwnerStarting(WorkerOwnerUnavailable):
    """Discovery found an owner starting before a request was sent."""


class WorkerOwnerUnreachable(WorkerOwnerUnavailable):
    """A detached worker's dial to a ready owner failed before any request was sent."""


# Operations whose refusal may leave the store usable. A capacity refusal on
# these operations is safe to release because the operation's own caller keeps
# the original transcript when the write is refused (agent.compaction.stubs:
# "keeping the original transcript"), so no durable row is lost.
#
# A refused ``transcript.append`` must stay sticky: the refused row never
# received a sequence (the sequence counter advances only over entries the
# journal admitted), so a later append would take that same sequence and the
# owner would accept it — the refused row would be missing from the durable
# transcript with no error anywhere. The owner cannot detect that gap, so the
# store must refuse to continue instead.
_CAPACITY_RELEASABLE = frozenset({'compression.archive'})

# Released when this process refuses the entry before journaling or sending it, or the owner answers its one
# send with a busy-writer refusal: nothing was committed, and the compaction's caller has already rolled back
# to the live transcript, so a kept entry would later commit a rewrite (or a rotation) nobody holds. Any
# unknown outcome stays sticky.
_UNSENT_RELEASABLE = _CAPACITY_RELEASABLE | {'compression.publish'}

#: An ``invalid_params`` the OWNER answered for a loss-tolerant operation releases the entry too
#: (run 2014, t_aff21ae2): a guard refusal is a definite answer, not a lost ACK — the transaction
#: rolled back, nothing committed, the sequence unconsumed, so resending or dropping it can never
#: double-apply. A refused sidecar patch loses one bookkeeping field the next write re-records; a
#: refused archive or publish keeps the original transcript (the compaction caller rolls its
#: attempt back, cooldown armed). Latching those killed every later save of the worker, which is
#: how a summary-model probe deadline ended a 28-call turn. ``transcript.append`` is NOT here:
#: a lost append is lost transcript and stays sticky.
_GUARD_REFUSAL_RELEASABLE = _CAPACITY_RELEASABLE | {'session.sidecars', 'compression.publish'}


def _caller_summary(limit=8):
    """module:function:line of the frames above this store (its own frames skipped), never
    locals or argument values: best-effort callers swallow the guard's raise (#139029)."""
    frame, frames = sys._getframe(2), []
    while frame is not None and len(frames) < limit:
        module = frame.f_globals.get('__name__', '?')
        if not module.startswith('agent.runtime_session_'):
            frames.append(f'{module}:{frame.f_code.co_name}:{frame.f_lineno}')
        frame = frame.f_back
    return ' <- '.join(frames)


def call_off_event_loop(fn, *args, **kwargs):
    """Call ``fn`` here, or on a worker thread when this thread is running an event loop.

    For synchronous best-effort writers that can run inside a callback Relay drives on its private
    loop (provider/tool callbacks): there ``WorkerRPC`` refuses the call (``synchronous_rpc_on_event_loop``;
    #139029). The callback already blocks that loop, so waiting for the
    thread costs it nothing; the context is copied so session-scoped state survives the hop, and errors
    re-raise here. Async code awaits ``asyncio.to_thread`` instead.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return fn(*args, **kwargs)
    context = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='worker-persist-off-loop') as pool:
        return pool.submit(context.run, fn, *args, **kwargs).result()


class _OwnerLink:
    """One owner WebSocket and the only thread that reads it. Events the owner broadcasts to every
    transport are discarded as they arrive, idle or not: left queued, websockets' bounded receive
    buffer pauses socket reads, which also stalls pongs and the close handshake. The reply to the
    one outstanding request id goes to its caller; a closed connection goes to it as the exception."""
    def __init__(self, ws, attachment):
        self.ws, self.attachment = ws, attachment
        self.awaiting = None
        self.replies = queue.SimpleQueue()
        self.reader = threading.Thread(target=self._read, name='worker-rpc-reader', daemon=True)
        self.reader.start()

    def _read(self):
        try:
            while True:
                try:
                    frame = json.loads(self.ws.recv())
                except ValueError:
                    continue
                if isinstance(frame, dict) and self.awaiting is not None and frame.get('id') == self.awaiting:
                    self.replies.put(frame)
        except Exception as exc:  # health: allow BLE001 -- handed to the caller, which raises it (ConnectionClosed included)
            self.replies.put(exc)

    def send(self, request_id, message):
        self.awaiting = request_id
        self.ws.send(message)

    def receive(self, timeout):
        try:
            reply = self.replies.get(timeout=timeout)
        except queue.Empty:
            raise WorkerReceiptTimeout('worker_receipt_timeout') from None
        if isinstance(reply, BaseException):
            raise reply
        return reply


class WorkerRPC:
    """Bounded authenticated calls to an existing owner; never starts a daemon.

    No owner-loop synchronous self-RPC or SQLite fallback is permitted.
    One connection serves every call (serialized by ``lock``, correlated by id); it is
    discovered, identified and ticketed on connect exactly as each call once was.
    """
    asks_receipt_status = True  # the owner answers receipt.status (an older one refuses it: handled)

    def __init__(self, home):
        self.home = Path(home).resolve()
        self.lock = threading.Lock()
        self.endpoint = None
        self.link = None
        self.request_id = 0
        self.owner_attachment = None  # optional control-channel snapshot, bound before the first call

    def _connection(self):
        # Under the RPC lock: compare and stamp the link before sending. Snapshot before dialing,
        # so an attachment arriving during the dial cannot relabel an old socket as the new one.
        attachment = self.owner_attachment() if self.owner_attachment is not None else None
        if self.link is not None:
            if self.link.reader.is_alive() and self.link.attachment == attachment:
                return self.link
            # The link closed while idle or control confirmed a new attachment. Use a fresh ticket.
            self._drop()
        from hermes_cli.gateway_client import GatewayControlInterrupted, _session_ticket, gateway_ws_target
        from hermes_cli.gateway_runtime_discovery import DiscoveryError, query_identify
        from websockets.sync.client import connect
        # A served secondary has no socket; its multiplexer's descriptor names it.
        from hermes_cli.gateway_runtime import discover_gateway_endpoint
        discovery = discover_gateway_endpoint(self.home, timeout=5)
        if discovery.state == 'ready' and discovery.endpoint is not None:
            self.endpoint = discovery.endpoint
        elif discovery.state == 'starting':
            raise WorkerOwnerStarting('owner_unavailable')
        elif discovery.state != 'draining' or self.endpoint is None:
            raise WorkerOwnerUnavailable('owner_unavailable')
        from hermes_cli.gateway_runtime import control_home_for
        endpoint = self.endpoint
        try:
            descriptor = query_identify(control_home_for(self.home, endpoint), timeout=5)
            if descriptor.get('pid') == os.getpid():
                raise WorkerPersistenceError('synchronous_self_rpc')
            ticket = _session_ticket(self.home, endpoint, purpose='worker-adoption')
        except (ConnectionError, FileNotFoundError, TimeoutError, GatewayControlInterrupted, DiscoveryError) as exc:
            # A reply cut off mid-read (the owner exited after reading identify or the ticket
            # request) is a vanished owner; a malformed reply is not.
            if attachment is None or (isinstance(exc, DiscoveryError) and exc.reason != 'incomplete_control_response'):
                raise
            # The owner's control socket went away before any worker RPC could be sent.
            raise WorkerOwnerUnreachable('owner_unavailable') from exc
        url, protocols = gateway_ws_target(endpoint, ticket)
        # The owner is loopback, like connect_gateway's peer: an inherited HTTPS_PROXY must not carry it.
        # No library keepalive: its pong deadline would run independently of (and could fail) a call
        # inside its receipt budget; that budget and the observed close are the liveness checks.
        try:
            ws = connect(url, subprotocols=protocols, open_timeout=5, close_timeout=1,
                         # A reply carries one annotation per row of a batch the owner accepted (no
                         # row cap since #150588): allow the owner listener's own frame cap.
                         max_size=_OWNER_REPLY_MAX_BYTES, proxy=None, ping_interval=None)
        except (TimeoutError, OSError) as exc:
            if attachment is None:
                raise
            # Nothing was written: a just-restarted owner can still be importing its socket
            # handler when a re-adopted worker dials. The detached caller may retry this.
            raise WorkerOwnerUnreachable('owner_unavailable') from exc
        self.link = _OwnerLink(ws, attachment)
        return self.link

    def _drop(self):
        link, self.link = self.link, None
        if link is not None:
            with contextlib.suppress(OSError):  # a broken socket is already gone
                link.ws.close()

    def close(self):
        with self.lock:
            self._drop()

    def __call__(self, method, *, _attachment=None, **params):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            logger.warning('synchronous_rpc_on_event_loop: %s on thread %s; caller: %s',
                           method, threading.current_thread().name, _caller_summary())
            raise WorkerRPCRefused('synchronous_rpc_on_event_loop')
        from websockets.exceptions import ConnectionClosed
        with self.lock:
            self.request_id += 1
            request_id = self.request_id
            message = json.dumps({'jsonrpc': '2.0', 'id': request_id, 'method': method, 'params': params})
            def send(link):
                if _attachment is not None and (link.attachment != _attachment
                        or self.owner_attachment is None or self.owner_attachment() != _attachment):
                    raise WorkerOwnerChanged('owner_changed_before_send')
                link.send(request_id, message)

            try:
                link = self._connection()
                try:
                    send(link)
                except ConnectionClosed:
                    # websockets raises this from send only before a complete frame is written (closed
                    # on entry, or the socket write failed): the owner closed the link after the idle
                    # check and never saw this request, so redial and send it once more.
                    self._drop()
                    link = self._connection()
                    send(link)
                response = link.receive(_worker_rpc_patience_s())
            except (WorkerOwnerChanged, WorkerOwnerUnreachable):
                raise  # No request was sent; a link stamped with a stale attachment is replaced by the next dial.
            except BaseException:
                # Outcome unknown once sent: surface the error and never resend here; the next call
                # redials. Only the store resends, and only a journal entry (an exact-retry receipt).
                self._drop()
                raise
            if 'error' in response:
                error = response['error']
                message = error.get('message', 'persistence_failed')
                data = error.get('data') or {}
                # The storage catch-all answers every storage failure with 5001
                # 'storage_unavailable'; a busy writer's refusal carries the distinct
                # data.reason 'storage_contention' so this store re-probes it (the owner is
                # alive and nothing was committed) instead of latching a dead-store failure.
                if data.get('reason') == 'storage_contention':
                    raise WorkerStoreContention(message)
                exc = WorkerPersistenceError(message)
                # Carry the owner's refusal naming across the transport: run 2014 died over a bare
                # 'invalid_params' because the frame's field/detail stopped here. The store's release
                # decision and every later log line read these attributes.
                exc.reason = data.get('reason') or message
                for key in ('field', 'detail'):
                    if isinstance(data.get(key), str) and data[key]:
                        setattr(exc, key, data[key])
                raise exc
            if method in ('worker.register', 'worker.adopt') and params.get('pid') == os.getpid():
                global _worker_process
                _worker_process = True
            return response['result']


from agent.compaction.turn.runtime_bridge import RuntimeSessionCompressionMixin


from agent.runtime_session_lifecycle import RuntimeSessionLifecycleMixin


def _advertises_dispatch_receipts(adopted):
    """Whether the owner's ``worker.adopt`` answer advertises that it records an occupied-ID dispatch refusal as a
    replayable receipt; without it a split dispatch is refused locally (``unsupported_producer``) before it is
    journaled, and a journaled entry that needs the new format is not resent."""
    return isinstance(adopted, dict) and adopted.get('dispatch_receipts') is True


def _advertises_compaction_prompt(adopted):
    """Whether the owner's ``worker.adopt`` answer says ``compression.archive`` accepts ``system_prompt``. A
    gateway still running older code refuses that field, and the refused entry would block every later write."""
    return isinstance(adopted, dict) and adopted.get('compaction_prompt') is True


def _advertises_turn_clock(adopted):
    """Whether the owner's ``worker.adopt`` answer says ``session.activity`` accepts ``turn_started_at``. As for
    ``system_prompt``, an older owner's refusal of the field would block every later write."""
    return isinstance(adopted, dict) and adopted.get('turn_clock') is True


def _advertises_compression_count(adopted):
    """Whether the owner's ``worker.adopt`` answer says it takes ``compression.count``. An older owner refuses the
    verb itself, and the refused entry would block every later write, ``execution.finish`` included."""
    return isinstance(adopted, dict) and adopted.get('compression_count') is True


# What a ``compression.count`` entry an older owner refused is resent as (see ``_send_pending``): a read every owner
# takes, whose receipt consumes the entry's sequence when the refusing owner's predecessor had not.
_SEQUENCE_PROBE = ('session.tail_role', {})


class RuntimeSessionStore(RuntimeSessionCompressionMixin, RuntimeSessionLifecycleMixin):
    """Synchronous durable results with a private byte-bounded retry journal.

    A failed write remains pending, and failure is sticky until explicit retry or
    adoption. Local queue acceptance is never returned as canonical commit.
    Pending journals live outside age-pruned cache trees.

    One class is not sticky: a refusal raised before the request left the process
    (``WorkerRPCRefused``) never reached the owner, so the next call from a thread that can
    run the RPC re-probes the pending entry instead of the refusal killing the worker for the
    rest of the turn (#139029). Neither is a busy-writer refusal (``WorkerStoreContention``):
    the owner is alive, committed nothing, and the same entry can be re-probed once the writer
    moves on — latching it killed live turns behind a transient compression commit (run 1031).
    A compaction refused that way is dropped instead: its caller has rolled back.
    And a journal entry the owner answers with a guard refusal (``invalid_params``) is dropped,
    not carried, when its operation is loss-tolerant (:data:`_GUARD_REFUSAL_RELEASABLE`): a stale
    owner refusing one new sidecar key must not end the worker (run 2014).
    """
    # The process's async-delegation ledger belongs to the adopted execution, never a reserved child.
    binds_delegation_ledger = True
    # Set from ``owner_requests_tool_dispatch`` (agent/tool_dispatch_evidence.py).
    records_tool_dispatch = False

    def __init__(self, rpc, scope, outbox_dir, adopted=None, *, max_bytes=None):
        self.rpc = rpc
        self.dispatch_receipts, self.publish_excluded_tail_ids = _advertises_dispatch_receipts(adopted), isinstance(adopted, dict) and adopted.get('publish_excluded_tail_ids') is True
        self.compaction_prompt, self.turn_clock = _advertises_compaction_prompt(adopted), _advertises_turn_clock(adopted)
        self.compression_count = _advertises_compression_count(adopted)
        self.scope = dict(scope)
        # Room for a receipt the owner accepts at its largest (#150588). The journal escapes non-ASCII
        # (an emoji is 4 bytes to the owner, 12 here), so it allows 3x that plus its own framing.
        self.max_bytes = max_bytes = 3 * RECEIPT_PAYLOAD_MAX_BYTES + (1 << 20) if max_bytes is None else max_bytes
        self.lock = threading.RLock()
        self.failure = None
        self._failure_retryable = False
        self.path = Path(outbox_dir) / 'pending.json'
        make_user_dir(self.path.parent, mode=0o700, parents=True, exist_ok=True)
        if self.path.parent.is_symlink() or self.path.is_symlink():
            raise WorkerPersistenceError('unsafe_outbox')
        os.chmod(self.path.parent, 0o700)
        from gateway.status import _try_acquire_file_lock
        lock_path = self.path.parent / 'owner.lock'
        if lock_path.is_symlink():
            raise WorkerPersistenceError('unsafe_outbox')
        self._outbox_owner = lock_path.open('a+', encoding='utf-8')
        os.chmod(lock_path, 0o600)
        if not _try_acquire_file_lock(self._outbox_owner):
            self._outbox_owner.close()
            raise WorkerPersistenceError('outbox_in_use')
        try:
            if self.path.exists():
                if self.path.stat().st_size > max_bytes:
                    raise WorkerPersistenceError('outbox_full')
                self.journal = json.loads(self.path.read_text(encoding="utf-8-sig"))
                reconciled = self.journal['scope'] != self.scope
                if reconciled:
                    self._reconcile_adopted(adopted)
            else:
                reconciled = False
                self.journal = {'scope': self.scope, 'next_sequence': 1, 'pending': []}
                self._save(self.journal)
            if self.journal['pending']:
                self._replay_earlier_entry()
            if reconciled and self.scope != dict(scope):
                # Replay must land the journal exactly on the adopted assignment (a pending
                # publication moves it to the child); anything else is not this successor's outbox.
                raise WorkerPersistenceError('outbox_scope_mismatch')
            if is_worker_process() and self.binds_delegation_ledger:
                from agent.subagents.worker_ledger import bind_worker_delegation_store
                bind_worker_delegation_store(self)
        except Exception:
            self._outbox_owner.close()
            raise

    def _reconcile_adopted(self, adopted):
        """Carry a retained outbox across verified owner replacement.

        ``adopted`` is the separately authenticated ``worker.adopt`` result for the requested
        scope; never self-adopt. Only the owner epoch (forward) and the physical target may
        differ from the journal (a same-epoch restart can still find the target rotated).
        Pending entries replay under the journal's own target with the adopted epoch, so an
        exact lost-ACK retry resolves its original receipt instead of creating a second one;
        the constructor then requires the replayed scope to equal the adopted one.
        """
        old, new = self.journal['scope'], self.scope
        fixed = set(new) - {'epoch', 'session_id'}
        if (not isinstance(adopted, dict) or set(old) != set(new)
                or any(old[key] != new[key] for key in fixed)
                or adopted.get('execution_id') != new.get('execution_id')
                or adopted.get('generation') != new.get('generation')
                or adopted.get('session_id') != new.get('session_id')
                or adopted.get('owner_epoch') != new.get('epoch') or adopted.get('status') != 'running'
                or type(old.get('epoch')) is not int or type(new.get('epoch')) is not int
                or old['epoch'] > new['epoch']
                # Only a pending publication can still move the target; replay must prove it.
                or (old['session_id'] != new['session_id'] and not any(
                    entry['operation'] == 'compression.publish' for entry in self.journal['pending']))):
            raise WorkerPersistenceError('outbox_scope_mismatch')
        candidate = dict(self.journal, scope=dict(old, epoch=new['epoch']))
        self._save(candidate)
        self.scope = candidate['scope']
        self.journal = candidate

    def _save(self, journal, *, admitting=False):
        if self._outbox_owner.closed:
            raise WorkerPersistenceError('outbox_closed')
        encoded = json.dumps(journal, ensure_ascii=True, allow_nan=False, separators=(',', ':')).encode()
        if len(encoded) > self.max_bytes:
            if admitting:
                raise WorkerRPCRefused('outbox_full')
            self._record_failure('outbox_full')
            raise WorkerPersistenceError(self.failure)
        from utils import atomic_write_bytes
        # Owner-only journal (the dir is 0700 too); the rename and its directory entry are durable.
        atomic_write_bytes(self.path, encoded, tmp_prefix='.pending-', mode=0o600, fsync_dir=True)

    def _session(self, session_id):
        if session_id != self.scope['session_id']:
            raise WorkerPersistenceError('permission_denied')

    def _record_failure(self, exc):
        """Remember why writes stopped and whether a later call may re-probe (exc or its message).

        Retryable: a refusal that never left this process (``WorkerRPCRefused``, #139029) and a
        busy-writer refusal the owner answered (``WorkerStoreContention``, run 1031). Both leave the
        journal's pending entry exactly as the next thing that must land, with a known
        not-committed outcome, so a later call re-probes it instead of carrying the failure.
        By type, never by text: a local journal error whose pathname merely says ``busy`` must stay
        sticky, or the next append commits past the row it lost. A compaction still pending here has
        an unknown outcome (``retry_pending`` releases the known ones), so it stays sticky too.
        """
        self.failure = str(exc)
        self._failure_retryable = isinstance(exc, WorkerRPCRefused) or (
            isinstance(exc, WorkerStoreContention) and bool(self.journal['pending'])
            and self.journal['pending'][0]['operation'] not in _UNSENT_RELEASABLE)
        if getattr(exc, 'field', None) or getattr(exc, 'detail', None):
            # Name the check that fired at the moment it fired: a bare code in the sticky failure
            # string is what made run 2014's death unattributable for two days.
            logger.warning('worker store write refused: %s field=%s detail=%s (%s)', self.failure,
                           getattr(exc, 'field', None), getattr(exc, 'detail', None),
                           'later writes re-probe' if self._failure_retryable else 'latched until retry or adopt')

    def _raise_if_failed(self):
        """Stop every later write on a failure, except one the store can re-derive (see class doc).

        A receipt timeout that outlasted ``_send_entry``'s resends, or a failed journal write, has
        an unknown outcome, so the pending entry must not
        be overtaken: that failure stays sticky until ``retry_pending``, ``adopt`` or a successor
        replays the journal. A guard refusal is the calling thread's loop rather than the store's
        fault, and the pending entry is still exactly the next thing that must land, so a later
        call re-probes it here instead of poisoning the worker (#139029).
        """
        if not self.failure:
            return
        if not self._failure_retryable:
            raise WorkerPersistenceError(self.failure)
        self._replay_earlier_entry()

    def _replay_earlier_entry(self):
        """Settle an entry an earlier call left pending, on behalf of a caller that did not write it.

        A released entry is settled: its own caller already saw a failure, so its refusal must not
        cost this caller a lease renewal or an append it never got to send.
        """
        try:
            self.retry_pending()
        except WorkerEntryReleased as released:
            logger.info('worker store retired earlier %s seq %s; continuing', released.operation, released.sequence)

    def _unsupported_dispatch(self, operation, payload):
        return ((operation == 'delegation.dispatch' and not self.dispatch_receipts and ('refusal_receipt' in payload or 'siblings' in payload))
                or (operation == 'compression.publish' and not self.publish_excluded_tail_ids and ('excluded_tail_ids' in payload or 'excluded_tail_uids' in payload)))

    def _apply(self, operation, payload):
        with self.lock:
            self._raise_if_failed()
            if self.journal['pending']:
                raise WorkerPersistenceError('pending_receipt')
            if operation == 'delegation.dispatch' and self.dispatch_receipts:
                payload = dict(payload, refusal_receipt=True)
            if self._unsupported_dispatch(operation, payload):
                raise WorkerRPCRefused('unsupported_producer')
            entry = {'sequence': self.journal['next_sequence'], 'operation': operation, 'payload': payload}
            # The owner's own receipt measure, checked before journaling: an entry it would refuse
            # (invalid_params) must never become a pending receipt that every later write retries.
            # Refused here, it takes the journal-full path, so a refused prune is released.
            from persistence.core.canonical import canonical_json
            owner_full = len(canonical_json(payload).encode('utf-8', errors='surrogatepass')) > RECEIPT_PAYLOAD_MAX_BYTES
            candidate = json.loads(json.dumps(self.journal))
            candidate['pending'].append(json.loads(json.dumps(entry, allow_nan=False)))
            candidate['next_sequence'] += 1
            try:
                if owner_full:
                    if operation == 'delegation.dispatch':
                        raise WorkerRPCRefused('outbox_full')
                    self._record_failure('outbox_full')
                    raise WorkerPersistenceError(self.failure)
                self._save(candidate, admitting=operation == 'delegation.dispatch')
            except WorkerRPCRefused:
                raise
            except WorkerPersistenceError as exc:
                if str(exc) == 'outbox_full' and operation in _UNSENT_RELEASABLE:
                    # _save refused the candidate before writing it, so self.journal,
                    # next_sequence and pending are all untouched, the owner never saw
                    # this sequence, and the gate above proved failure was None. Restore
                    # exactly that state so the refusal does not latch the whole store.
                    self.failure = None
                    self._failure_retryable = False
                else:
                    self._record_failure(exc)
                raise
            except Exception as exc:
                self._record_failure(exc)
                raise
            self.journal = candidate
            result = self.retry_pending(first_send=True)[0]
            if isinstance(result, dict) and 'annotation_pages' in result:
                result = self._read_annotation_pages(entry['sequence'], result)
            return result

    def _read_annotation_pages(self, sequence, result):
        """A long receipt's per-row annotations came back as a page count (its reply stays small
        however many rows it wrote): read them one page per ``receipt.annotations`` receipt."""
        annotations = []
        for page in range(result['annotation_pages']):
            annotations.extend(self._apply('receipt.annotations', {'sequence': sequence, 'page': page})['annotations'])
        if len(annotations) != result.get('annotation_count'):
            self._record_failure('annotation_pages_incomplete')
            raise WorkerPersistenceError(self.failure)
        rest = {key: value for key, value in result.items() if key not in ('annotation_pages', 'annotation_count')}
        return {**rest, 'annotations': annotations}

    def _release_first(self, message):
        """Drop the refused first entry and hand its sequence back; the error its own caller gets."""
        refused = self.journal['pending'][0]
        candidate = dict(self.journal, pending=self.journal['pending'][1:], next_sequence=refused['sequence'])
        try:
            self._save(candidate)
        except Exception as exc:
            self._record_failure(exc)
            raise
        self.journal = candidate
        self.failure = None
        self._failure_retryable = False
        return WorkerEntryReleased(message, refused)

    def retry_pending(self, *, first_send=False):
        """Send what the journal holds, in order. *first_send*: the one entry was journaled by this very
        call, so no earlier attempt of it can have an outcome this process never learned."""
        with self.lock:
            results = []
            try:
                while self.journal['pending']:
                    entry = self.journal['pending'][0]
                    if self._unsupported_dispatch(entry['operation'], entry['payload']):
                        raise WorkerPersistenceError('unsupported_producer')
                    result = self._send_pending(entry)
                    candidate = dict(self.journal, pending=self.journal['pending'][1:])
                    candidate = self._compression_receipt_journal(candidate, result)
                    self._save(candidate)
                    self.scope = candidate['scope']
                    self.journal = candidate
                    results.append(result)
            except Exception as exc:
                if str(exc) == 'receipt_result_too_large' and len(self.journal['pending']) == 1:
                    # The owner refused before committing (its sequence is not consumed): the entry
                    # can never be answered, so it leaves the journal instead of being resent forever.
                    # A refused prune is released (the original transcript stays); any other write
                    # stays a loud, sticky failure, as a refused append always is (#150588).
                    released = self._release_first('receipt_result_too_large')
                    if released.operation in _CAPACITY_RELEASABLE:
                        raise released from exc
                if (first_send and isinstance(exc, WorkerStoreContention) and not exc.after_timeout
                        and self.journal['pending'][0]['operation'] in _UNSENT_RELEASABLE):
                    # The compaction's caller rolls back on this error, so the entry must not commit later.
                    self._release_first(str(exc))
                    raise
                if (getattr(exc, 'reason', None) == 'invalid_params' and len(self.journal['pending']) == 1
                        and self.journal['pending'][0]['operation'] in _GUARD_REFUSAL_RELEASABLE):
                    # An owner guard refusal (field/detail may name the check) of an operation whose
                    # loss the caller already survives: the sequence is unconsumed, so the entry
                    # leaves the journal and the store keeps taking writes (run 2014). The message
                    # names the field, because it is what the compaction attempt logs verbatim.
                    operation = self.journal['pending'][0]['operation']
                    named = ' '.join(f'{key}={value}' for key, value in
                                     (('field', getattr(exc, 'field', None)),
                                      ('detail', getattr(exc, 'detail', None))) if value)
                    released = self._release_first(f'invalid_params ({operation} refused{": " + named if named else ""})')
                    logger.warning('worker store refused %s with invalid_params %s; the entry is dropped '
                                   'and later writes continue', operation, named or '(un-named guard)')
                    released.reason = 'invalid_params'
                    for key in ('field', 'detail'):
                        if getattr(exc, key, None):
                            setattr(released, key, getattr(exc, key))
                    raise released from exc
                self._record_failure(exc)
                raise
            self.failure = None
            self._failure_retryable = False
            return results

    def _send_pending(self, entry):
        """Send the journal's first entry as journaled: a receipt the previous owner committed answers only that
        exact digest. The owner can change after a heartbeat was built, and one without ``turn_clock`` refuses its
        ``turn_started_at``. That refusal committed nothing, so the heartbeat goes once more without the field,
        journaled first; kept as it was, it would block every later write.

        An owner without ``compression_count`` refuses that verb before it looks up receipts, so its refusal cannot
        say whether the previous owner committed the count (a lost reply) or never saw it (a lost request). The
        owner takes only ``last_sequence + 1``: neither dropping the entry (reusing a consumed sequence is an
        ``admission_conflict``) nor skipping its sequence (a gap is ``invalid_params``) is safe for both. So the
        sequence is resent, journaled first, as ``_SEQUENCE_PROBE``: answered, it consumed the free sequence;
        ``admission_conflict``, the count already holds it. Either way the next write takes the next sequence. The
        count is a best-effort mirror the next commit rewrites, so the one value an older owner cannot store is
        dropped rather than blocking the journal."""
        if entry.get('probe'):
            return self._send_probe(entry)
        try:
            return self._send_entry(entry)
        except Exception as exc:  # health: allow BLE001 -- re-raised unless it is that refusal
            if str(exc) != 'invalid_params':
                raise
            if entry['operation'] == 'compression.count' and not self.owner_takes_compression_count():
                operation, payload = _SEQUENCE_PROBE
                return self._send_probe(self._rewrite_pending(dict(entry, operation=operation, payload=payload, probe=True)))
            if (entry['operation'] != 'session.activity' or 'turn_started_at' not in entry['payload']
                    or self.owner_takes_turn_clock()):
                raise
        payload = {key: value for key, value in entry['payload'].items() if key != 'turn_started_at'}
        return self._send_entry(self._rewrite_pending(dict(entry, payload=payload)))

    def _rewrite_pending(self, entry):
        """Journal ``entry`` in place of the first pending entry before it is sent (a restart resends it)."""
        candidate = dict(self.journal, pending=[entry, *self.journal['pending'][1:]])
        self._save(candidate)
        self.journal = candidate
        return entry

    def _send_probe(self, entry):
        try:
            return self._send_entry(entry)
        except Exception as exc:  # health: allow BLE001 -- re-raised unless the count holds the sequence
            if str(exc) != 'admission_conflict':
                raise
            logger.info('worker.persist seq %s: the previous owner stored the compression count', entry['sequence'])
            return {'value': None}

    def _send_entry(self, entry):
        """``worker.persist`` for one journal entry, resent while the owner stays silent.

        A receipt timeout leaves the outcome unknown (the owner may have committed it), which is
        exactly what the owner's exact-retry receipt resolves: the same scope, sequence and payload
        return the stored result instead of writing twice. So a stalled owner is redialled and sent the
        same entry while ``RECEIPT_RECOVERY_S`` (counted from the first attempt) still has room for
        another attempt as long as the slowest unanswered one; otherwise the failure stands (and
        sticks). That is a forecast, not a deadline: an attempt in flight is never cut short, so one
        slower than every earlier one can finish past the window, holding the store lock the
        turn-lease renewal needs until it does. After a receipt timeout, a redial that fails with a
        refused, reset or missing socket, a timeout, a closed connection or a discovery that finds no
        ready owner (discovery reports its own permission and trust failures that way too) is treated
        as the same stall and retried after a short pause while the window allows. An owner refusal,
        a PermissionError or TLS error raised by the redial itself, and any other error are final.
        """
        started, slowest = time.monotonic(), None  # slowest: the longest attempt the owner left unanswered
        replay_end = None  # this entry's one absolute deadline, fixed once (never renewed per replay)
        while True:
            attempt = time.monotonic()
            try:
                return self.rpc('worker.persist', **self.scope, sequence=entry['sequence'],
                                operation=entry['operation'], payload=entry['payload'])
            except Exception as exc:  # health: allow BLE001 -- re-raised unless it is the owner's silence
                if isinstance(exc, WorkerReceiptTimeout):
                    slowest = max(slowest or 0.0, time.monotonic() - attempt)
                    if replay_end is None:
                        flight_end = started + self._flight_budget_s(entry)
                        if self._wait_while_in_flight(entry, flight_end):
                            # The owner finished applying it: the resend below is the exact replay that
                            # answers with the stored receipt. ONE fresh replay window, fixed now as an
                            # absolute deadline for this entry and never renewed by a later replay.
                            replay_end = min(time.monotonic(), flight_end) + RECEIPT_RECOVERY_S
                            if time.monotonic() >= replay_end:
                                raise  # resumed past the deadline (a late status reply): no replay starts
                            slowest = None
                            continue
                        replay_end = started + RECEIPT_RECOVERY_S  # no flight wait: the usual window
                elif slowest is None or not self._owner_unreachable(exc):
                    if isinstance(exc, WorkerStoreContention):
                        exc.after_timeout = replay_end is not None
                    raise
                if replay_end is None:
                    replay_end = started + RECEIPT_RECOVERY_S
                remaining = replay_end - time.monotonic()
                if slowest is not None and remaining >= slowest and not isinstance(exc, WorkerReceiptTimeout):
                    time.sleep(min(_RECOVERY_REDIAL_PAUSE_S, remaining))
                    remaining = replay_end - time.monotonic()
                if remaining <= 0 or remaining < (slowest or 0.0):
                    raise
                logger.warning('worker.persist seq %s: %s; resending on a new connection (%.0fs left)',
                               entry['sequence'], exc, remaining)

    @staticmethod
    def _flight_budget_s(entry):
        """The initial flight's budget for *entry*: the resend window plus its payload at
        ``_IN_FLIGHT_COMMIT_BYTES_PER_S``, counted from the entry's first attempt."""
        from persistence.core.canonical import canonical_json
        size = len(canonical_json(entry['payload']).encode('utf-8', errors='surrogatepass'))
        return RECEIPT_RECOVERY_S + size / _IN_FLIGHT_COMMIT_BYTES_PER_S

    def _wait_while_in_flight(self, entry, deadline):
        """After a receipt timeout: wait while the owner reports *entry* still being applied (a long
        write still committing outlasts the RPC wait), re-checking each ``_IN_FLIGHT_POLL_S``, up to
        the entry's absolute flight *deadline*. True once the owner reports it no longer in
        flight after at least one in-flight answer; False when it was never reported in flight, the
        owner cannot say (an older owner refuses ``receipt.status``, or is unreachable), or the
        deadline passed, so the usual resend window decides. ``receipt.status`` is read-only and
        never a receipt."""
        if not getattr(self.rpc, 'asks_receipt_status', False):
            return False  # a transport that cannot ask (an in-process or test RPC): the resend window decides
        seen = False
        while True:
            try:
                state = self.rpc('worker.persist', **self.scope, sequence=entry['sequence'],
                                 operation='receipt.status', payload={'sequence': entry['sequence']})
            except Exception:  # health: allow BLE001 -- the owner cannot say: the resend window decides
                return False
            if not (isinstance(state, dict) and state.get('in_flight') is True):
                return seen
            seen = True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning('worker.persist seq %s: still in flight at its deadline', entry['sequence'])
                return False
            logger.info('worker.persist seq %s: the owner is still applying it; waiting', entry['sequence'])
            time.sleep(min(_IN_FLIGHT_POLL_S, remaining))

    @staticmethod
    def _owner_unreachable(exc):
        from websockets.exceptions import ConnectionClosed
        # Not every OSError: a PermissionError or ssl.SSLError on redial is no stall. FileNotFoundError
        # covers a control path a restart removed between discovery and the identify or ticket query.
        return isinstance(exc, (TimeoutError, ConnectionError, FileNotFoundError, ConnectionClosed,
                                WorkerOwnerUnavailable))

    def adopt(self, adopted):
        """Install only a separately verified worker.adopt result (its epoch and what the owner supports);
        never self-adopt."""
        with self.lock:
            candidate = dict(self.journal, scope=dict(self.scope, epoch=adopted['owner_epoch']))
            self._save(candidate)
            self.scope = candidate['scope']
            self.journal = candidate
            self.dispatch_receipts, self.publish_excluded_tail_ids = _advertises_dispatch_receipts(adopted), isinstance(adopted, dict) and adopted.get('publish_excluded_tail_ids') is True
            self.compaction_prompt, self.turn_clock = _advertises_compaction_prompt(adopted), _advertises_turn_clock(adopted)
            self.compression_count = _advertises_compression_count(adopted)
            self.failure = None
            self._failure_retryable = False

    def append_messages_batch(self, session_id, messages, compression_lock_holder=None,
                              turn_lease_holder=None, chunk_rows=None, turn_lease_ttl_seconds=300.0):
        self._session(session_id)
        if chunk_rows is not None:
            raise WorkerPersistenceError('unsupported_operation')
        if compression_lock_holder is not None or turn_lease_ttl_seconds != 300.0:
            return self._append_compression_messages(session_id, messages, compression_lock_holder,
                turn_lease_holder, turn_lease_ttl_seconds)
        result = self._apply('transcript.append', {'messages': messages, 'turn_lease_holder': turn_lease_holder})
        apply_row_annotations(messages, result['annotations'])
        return result['count']

    def try_acquire_session_turn_lease(self, session_id, holder, *, ttl_seconds=300.0, patience_s=None):
        self._session(session_id)
        return self._apply('turn.acquire', {'holder': holder, 'ttl_seconds': ttl_seconds})['value']

    def acquire_session_turn_lease(self, session_id, holder, *, ttl_seconds=300.0,
            wait_seconds=1800.0, poll_interval_seconds=1.0, on_wait=None,
            wait_notice_interval_seconds=15.0, should_abort=None, acquire_patience_s=0.5,
            on_contended=None):
        # Reuse only the shared polling orchestrator over this store's RPC try. Same signature
        # as the owner's (``on_contended``: a busy-database notice; the RPC try never raises it).
        from types import SimpleNamespace
        from persistence.authority.coordination import acquire_turn_lease_waiting
        attempts = SimpleNamespace(try_acquire_turn_lease=lambda *, session_id, holder, ttl_seconds, patience_s:
                                   self.try_acquire_session_turn_lease(session_id, holder, ttl_seconds=ttl_seconds,
                                                                       patience_s=patience_s))
        return acquire_turn_lease_waiting(attempts, session_id=session_id, holder=holder,
            ttl_seconds=ttl_seconds, wait_seconds=wait_seconds,
            poll_interval_seconds=poll_interval_seconds, on_wait=on_wait,
            wait_notice_interval_seconds=wait_notice_interval_seconds,
            should_abort=should_abort, acquire_patience_s=acquire_patience_s,
            on_contended=on_contended)

    def refresh_session_turn_lease(self, session_id, holder, *, ttl_seconds=300.0, patience_s=None):
        self._session(session_id)
        return self._apply('turn.renew', {'holder': holder, 'ttl_seconds': ttl_seconds})['value']

    def release_session_turn_lease(self, session_id, holder):
        # DurableTurnLease retains its admission target across physical rotation.
        self._apply('turn.cleanup', {'target': session_id, 'holder': holder})

    def queue_token_counts(self, session_id, **usage):
        self._session(session_id)
        self._apply('usage.main', usage)

    def record_auxiliary_usage(self, session_id, task, **usage):
        self._session(session_id)
        self._apply('usage.auxiliary', dict(usage, task=task))

    def flush_token_counts(self, timeout=5.0):
        with self.lock:
            self._raise_if_failed()
            if self.journal['pending']:
                raise WorkerPersistenceError('pending_receipt')
            return True

    def get_session_title(self, session_id):
        return self.get_session(session_id).get('title')

    # Transcript-tail reads the agent core makes on its session_db (failed-turn boundary, in-place
    # compaction coverage); a missing one raised AttributeError inside a best-effort guard.
    def latest_conversation_role(self, session_id):
        self._session(session_id)
        return self._apply('session.tail_role', {})['value']

    def get_message_role(self, session_id, row_id):
        self._session(session_id)
        return self._apply('session.row_role', {'row_id': int(row_id)})['value']

    def get_compression_failure_cooldown_row(self, session_id):
        row = self.get_session(session_id)
        return {'session_exists': True, 'cooldown_until': row.get('compression_failure_cooldown_until'),
                'error': row.get('compression_failure_error')}

    def get_compression_failure_cooldown(self, session_id):
        now = time.time()
        row = self.get_compression_failure_cooldown_row(session_id)
        deadline = row['cooldown_until']
        if deadline is None or float(deadline) <= now:
            return None
        return {'cooldown_until': float(deadline), 'remaining_seconds': float(deadline) - now,
                'error': row['error']}

    def _session_number(self, session_id, column, cast, zero):
        row = self.get_session(session_id)
        try:
            return max(zero, cast(row.get(column) or zero))
        except (TypeError, ValueError):
            return zero

    def get_compression_fallback_streak(self, session_id):
        return self._session_number(session_id, 'compression_fallback_streak', int, 0)

    def get_compression_ineffective_count(self, session_id):
        return self._session_number(session_id, 'compression_ineffective_count', int, 0)

    def get_compression_count(self, session_id):
        return self._session_number(session_id, 'compression_count', int, 0)

    def get_compression_recovery_deadline(self, session_id):
        return self._session_number(session_id, 'compression_recovery_deadline', float, 0.0)

    def get_session_model_config_value(self, session_id, key, default=None):
        from persistence.conversation.sessions import parse_model_config
        return parse_model_config(self.get_session(session_id).get('model_config')).get(key, default)

    def update_conversation_model_config_value(self, session_id, key, update):
        # A worker owns exactly its session row, so the read-modify-write is that row's; the owner applies
        # the patch in its own transaction (``None`` removes the key, as on SessionDB).
        self._session(session_id)
        self.patch_session_model_config(session_id, {key: update(self.get_session_model_config_value(session_id, key))})
        return session_id

    def patch_model_config_at_tip(self, session_id, patch):
        # The row a worker owns IS the live tip of its conversation; a rotation hands it a fresh owner,
        # so there is no ended parent to resolve here.
        self._session(session_id)
        self.patch_session_model_config(session_id, dict(patch))
        return session_id

    def recent_model_config_key_ids(self, key, limit):
        # The scan a worker can answer: its own session (it may read no other row).
        sid = self.scope['session_id']
        return [sid] if limit > 0 and self.get_session_model_config_value(sid, key) is not None else []

    def session_ids_with_model_config_key(self, key):
        # The scan a worker can answer: its own session (it may read no other row).
        sid = self.scope['session_id']
        return [sid] if self.get_session_model_config_value(sid, key) is not None else []

    def update_system_prompt(self, session_id, system_prompt):
        self._session(session_id)
        self._apply('session.prompt', {'system_prompt': system_prompt})

    def patch_session_model_config(self, session_id, patch):
        self._session(session_id)
        self._apply('session.sidecars', {'patch': patch})

    def update_session_tool_names(self, session_id, pin):
        # The tools[] freeze pin ({"version", "tools"[, "delegation_backend"]}; None clears): without it every
        # fresh worker re-probes check_fns and a config flip between turns silently forks the cached prefix.
        self._session(session_id)
        self._apply('session.tools', {'tool_names': pin})

    def record_tool_dispatch(self, session_id, tool_call_id, tool_name):
        """Commit, through the owner, that this call's handler is about to run; raises unless committed."""
        self._session(session_id)
        return self._apply('tool.dispatch', {'tool_call_id': tool_call_id, 'tool_name': tool_name})['tool_dispatch']

    def finish(self):
        return self._apply('execution.finish', {})

    def close(self):
        with self.lock:
            try:
                self.flush_token_counts()
            finally:
                self._outbox_owner.close()
