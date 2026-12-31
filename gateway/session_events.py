"""Authority-local subscription ordering over the existing bounded transports/replay."""
import asyncio
from copy import deepcopy
import logging
import threading
import time
import uuid
from typing import Any
import weakref

from persistence.core.io_guard import MemoryLock
from tui_gateway import event_replay
from tui_gateway.transport import FanoutTransport
from session_rules.hosted_rooms import room_tool_name

# Finished tool calls kept per execution for a hosted room's record; the room bounds it again on publication.
_MAX_TOOL_RECORDS = 32
# Reads ``read_then_lock`` makes before ``Overtaken``: each retry needs a snapshot-changing frame to land
# during the read before it (an admission, a completion, a prompt), never a streamed token or progress tick.
READ_THEN_LOCK_READS = 8
RETRY = object()

# Ephemeral display/progress frames that never alter stored session state, pending admissions,
# transcripts, or open approval/clarify prompts. They still receive replay sequence numbers and
# stream to live viewers, but never invalidate an in-flight ``read_then_lock`` storage read.
_EPHEMERAL_EVENT_TYPES = event_replay.STREAMING_EVENT_TYPES | frozenset({
    'tool.generating',
    'tool.progress',
    'agent.step',
    'agent.print',
    'reaction',
    'reasoning.available',
    'reasoning.started',
    'turn.finishing',
    'moa.reference',
    'moa.progress',
    'moa.phase',
    'moa.aggregating',
    'prompt.suggestion',
    'notification.show',
    'notification.clear',
    'preview.restart.progress',
})

# Mid-turn transcript/compaction frames that can follow a stored transcript write (invalidating
# ``attach(history=True)``) without changing session handle, pending admissions, lineage tip, or
# open approval/clarify prompts (so ``attach(history=False)`` and ``_publish_pending`` stay valid).
_TRANSCRIPT_ONLY_EVENT_TYPES = frozenset({
    'tool.start',
    'tool.complete',
    'todo.updated',
    'message.interim',
    'status.update',
})

# Frames after which the turn's last wait line (``thinking.delta``) no longer holds; Desktop drops the line on
# the same ones (``gateway-event/index.ts::endsProviderWait``). A wait's own status precedes its wait frame.
_WAIT_ENDING_EVENT_TYPES = frozenset({
    'message.start', 'message.delta', 'message.interim', 'message.complete', 'reasoning.delta', 'reasoning.available',
    'reasoning.started', 'tool.generating', 'tool.start', 'tool.complete', 'turn.finishing', 'error',
})


def _is_ephemeral_event(event_type: object) -> bool:
    return isinstance(event_type, str) and (
        event_type in _EPHEMERAL_EVENT_TYPES or event_type.startswith('subagent.')
    )

class Overtaken(Exception):
    """Durable frames kept landing during every ``read_then_lock`` read."""

#: Missed bytes past which ``since`` asks the reader to reload the transcript instead.
#: Whole tool results are far larger in the ring than in the transcript, whose previews are cut.
REPLAY_MAX_BYTES = 256 * 1024


class SessionEvents:
    def __init__(self):
        self.lock = MemoryLock('session_events', threading.RLock())  # in-memory only: the loop takes it
        self.fanout = FanoutTransport()
        # A private lifetime key prevents two profiles (or legacy TUI owners)
        # with the same persisted ID from reading each other's replay.
        self._key = uuid.uuid4().hex
        # Nothing but this object can name the key, so its ring and counters go when it does (a
        # retired or replaced LiveSession), instead of waiting for the shared cache's FIFO cap.
        weakref.finalize(self, event_replay.release_key, self._key, blocking=False).atexit = False
        self.epoch = uuid.uuid4().hex
        self.sequence = 0
        # The seq of the newest frame that can change a transcript snapshot (``durable_watermark``),
        # and the newest frame that can change handle/pending/prompt state (``state_watermark``).
        self.durable_sequence = 0
        self.state_sequence = 0
        self._public_id = None
        self.execution = {}
        # Active turn's ``(generation, TurnSegments)`` minted at ``message.start``; deltas and interim
        # seals share its ``turn_id`` (tui_gateway/stream_segments.py). Read and advanced only under
        # ``lock``, by ``SessionAuthority._stamp_claim`` and ``SessionAuthority.publish_execution``.
        self.turn_segments = None
        # The last SETTLED turn's ``turn_segments`` (set by its settlement, voided by the next claim):
        # what an idle session's next-prompt suggestion is anchored on (gateway/session_prompt_suggestion.py).
        self.settled_turn = None
        # Same feature: the last turn's agent when it ran on a one-turn route and left the cache (kept until
        # the idle prediction takes it or the next claim), and the back-off count the session's agents share.
        self.one_turn_agent = None
        self.suggestion_backoff = None
        # Synchronous same-thread recipients (API run projections): unlike fanout peers they
        # cannot lose a frame to a detach that races the writer thread.
        self.observers = set()
        # Set by the authority that attaches transports: retires the subscription of a
        # peer whose bounded backlog overflowed, so it cannot linger looking subscribed.
        self.on_overflow = None
        # The running execution's open tool calls and its last frame time; a hosted room's info
        # poll reports them so the room shows which tool a member is in (``progress_for``).
        self._progress: dict[str, Any] | None = None

    def begin_turn(self, generation, segments):
        """Under ``lock``: a claimed turn replaces everything the last settled one left for a suggestion."""
        self.turn_segments, self.settled_turn, self.one_turn_agent = (generation, segments), None, None

    def note_progress(self, generation, event_type, payload):
        """Record one execution frame (the caller holds ``lock`` and passed the generation fence)."""
        progress: dict[str, Any] | None = self._progress
        if progress is None or progress['generation'] != generation:
            progress = self._progress = {'generation': generation, 'tools': {}, 'started': {}, 'done': []}
        payload = payload if isinstance(payload, dict) else {}
        tool_id = str(payload.get('tool_id') or '')
        now = time.time()
        if event_type == 'thinking.delta':
            progress['wait'] = str(payload.get('text') or '')
        elif event_type in _WAIT_ENDING_EVENT_TYPES or (event_type == 'status.update' and payload.get('kind') == 'lifecycle'):
            progress['wait'] = ''
        if event_type == 'tool.start':
            progress['tools'][tool_id] = str(payload.get('name') or '') or 'tool'
            progress['started'][tool_id] = now
        elif event_type == 'tool.complete':
            progress['tools'].pop(tool_id, None)
            started = progress['started'].pop(tool_id, None)
            if len(progress['done']) < _MAX_TOOL_RECORDS:
                # Which tool ran, its verdict and how long it took: a room's log reaches every member's
                # gateway, so nothing derived from the call's arguments or result is kept.
                record: dict[str, Any] = {
                    'name': room_tool_name(str(payload.get('name') or '') or 'tool'), 'status': 'error' if payload.get('is_error') else 'ok'}
                if started is not None:
                    record['duration_s'] = round(max(0.0, now - started), 3)
                progress['done'].append(record)
            else:
                progress['omitted'] = progress.get('omitted', 0) + 1
        progress['at'] = now

    def turn_wire_id(self, generation):
        """The wire id of ``generation``'s turn (``None`` when it is not the minted one).

        ``SessionAuthority._stamp_claim`` publishes ``message.start`` with it, so a reader inside
        the claim (``TurnContext.wire_turn_id``) shares the identity the start frame announced."""
        with self.lock:
            segments = self.turn_segments
            return segments[1].turn_id if segments is not None and segments[0] == generation else None

    def progress_for(self, generation):
        """``{"tool", "progress_at"}`` for *generation*'s execution: the newest open tool call
        (absent between tools) and its last frame time; ``{}`` before its first frame."""
        with self.lock:
            progress = self._progress
            if progress is None or progress['generation'] != generation:
                return {}
            tools = list(progress['tools'].values())
            return {'progress_at': progress['at'], **({'tool': tools[-1]} if tools else {})}

    def wait_for(self, generation):
        """The status line *generation*'s turn shows now (its newest ``thinking.delta`` while nothing has ended
        it), or None. A viewer that attaches mid-wait gets no earlier frame, and a network wait sends one line
        for hours."""
        with self.lock:
            progress = self._progress
            return (progress.get('wait') or None) if progress and progress['generation'] == generation else None

    def tool_records_for(self, generation):
        """The finished tool calls of *generation*'s execution, oldest first, and how many past the cap were
        left out (``([], 0)`` for another one): what a hosted room keeps under the member's reply once the
        turn ends. One read, so the count always belongs to the records."""
        with self.lock:
            progress = self._progress
            if progress is None or progress['generation'] != generation:
                return [], 0
            return [dict(record) for record in progress['done']], progress.get('omitted', 0)

    def release(self):
        """The session ended with no viewer left (it may stay resumable): free its replay frames
        now. A later publish or attach finds them gone and starts a new epoch, as after eviction."""
        with self.lock:
            event_replay.release_key(self._key)

    def watermark(self):
        with self.lock:
            if self.sequence and not event_replay.latest_seq(self._key):
                # The shared bounded cache evicted this session. Never reuse a
                # sequence in the old epoch, even if publication resumes later.
                self.epoch = uuid.uuid4().hex
                self.sequence = self.durable_sequence = self.state_sequence = 0
            return self.epoch, self.sequence

    def durable_watermark(self):
        """``(epoch, seq)`` of the newest non-ephemeral frame: unchanged across a storage read, no
        frame that changes what a transcript snapshot shows landed meanwhile."""
        with self.lock:
            return self.epoch, self.durable_sequence

    def state_watermark(self):
        """``(epoch, seq)`` of the newest frame that can change session handle, pending admissions,
        lineage target, or open prompts: mid-turn tool/interim rows do not advance it."""
        with self.lock:
            return self.epoch, self.state_sequence
    def _apply_if_fresh(self, fence, facts, apply):
        with self.lock:
            if self.durable_watermark() == fence:
                return apply(facts)
        return RETRY

    def read_then_lock(self, read, apply, *, reads=READ_THEN_LOCK_READS):
        """``apply(read())`` with *read*'s storage I/O outside ``lock`` and *apply* under it (no storage I/O
        under this lock: ``persistence.core.io_guard``). A durable frame landing during the read made it
        stale, so it is read again; ``Overtaken`` after *reads* such reads. ``apply`` returning ``RETRY`` asks
        for another read too (e.g. the read raced a state the frames do not cover). Call from a worker thread.

        For writers following the settlement mask protocol (``LiveSession.settling``), a write whose result
        the snapshot should show either landed before the read (the snapshot has it) or publishes its frame
        after ``apply`` (the subscriber gets it); a write between them masks itself first and unmasks with
        its frame under this lock."""
        for _ in range(reads):
            fence = self.durable_watermark()
            result = self._apply_if_fresh(fence, read(), apply)
            if result is not RETRY:
                return result
        raise Overtaken(f'{reads} reads overtaken by durable frames')

    async def read_then_lock_async(self, read, apply, *, reads=READ_THEN_LOCK_READS):
        """``read_then_lock`` from the owner loop: *read* runs in a worker, *apply* on the loop. Taking
        ``lock`` there is cheap and bounded because no holder does storage I/O under it."""
        for _ in range(reads):
            fence = self.durable_watermark()
            facts = await asyncio.to_thread(read)
            result = self._apply_if_fresh(fence, facts, apply)
            if result is not RETRY:
                return result
        raise Overtaken(f'{reads} reads overtaken by durable frames')

    def publish(self, session_id, payload, *, event_type="message.complete", execution=None):
        # ``execution`` stamps this frame alone; the shared stamp is read without the lock elsewhere.
        with self.lock:
            self.watermark()
            frame_params: dict[str, Any] = {
                **(self.execution if execution is None else execution), 'type': event_type, 'session_id': session_id,
                'payload': deepcopy(payload) if self.observers else payload, 'replay_epoch': self.epoch}
            frame: dict[str, Any] = {'jsonrpc': '2.0', 'method': 'event', 'params': frame_params}
            line = event_replay._stamp_event(frame, replay_key=self._key)
            if frame['params']['seq'] <= self.sequence:
                # Another publisher may evict us after watermark's lookup.
                self.epoch = uuid.uuid4().hex
                frame['params']['replay_epoch'] = self.epoch
                line = None  # the envelope changed after stamping
            self._public_id = session_id
            self.sequence = frame['params']['seq']
            if not _is_ephemeral_event(event_type):
                self.durable_sequence = self.sequence
                # Rotating compaction moves the session to a child transcript (``transcript_target``).
                compacted = event_type == 'status.update' and isinstance(payload, dict) and payload.get('kind') == 'compacted'
                if compacted or event_type not in _TRANSCRIPT_ONLY_EVENT_TYPES:
                    self.state_sequence = self.sequence
            def overflow(transport):
                # The peer's socket is healthy; only its event subscription ended. Same
                # shape as the client's own synthetic gap so one consumer handles both.
                if self.on_overflow is not None:
                    self.on_overflow(transport)
                return {'jsonrpc': '2.0', 'method': 'event', 'params': {
                    'type': 'session.replay_gap', 'session_id': session_id,
                    'payload': {'replay_epoch': self.epoch, 'latest_seq': self.sequence}}}
            delivered = self.fanout.write(frame, overflow=overflow, encoded=line)
            for observer in tuple(self.observers):
                try:
                    observer(frame)
                    delivered = True
                except Exception:
                    # A request-owned projection cannot undo committed publication or starve peers.
                    logging.getLogger(__name__).warning('Session event observer failed for %s', session_id,
                                                        exc_info=True)
            # True when a live viewer or observer took the frame; the replay ring alone is not
            # delivery (a detached finite viewer reads nothing until it reattaches).
            return delivered

    def catch_up(self, transport, epoch, sequence):
        """Caller holds ``lock``, before *transport* joins ``fanout``: write it the frames after the
        cursor its connection's replay answered. A reconnect asks ``session.events.since`` and then
        ``session.resume``; whatever the session published in between went to no live peer of this
        socket, and the replay was already over, so a reply's tail and ``message.complete`` were lost
        and the view stayed on its first chunk. Under the lock nothing can publish ahead of them."""
        replay = self.since(epoch, sequence, reload_over=None)
        if replay['snapshot_required']:
            return
        for frame in replay['events']:
            transport.write({'jsonrpc': '2.0', 'method': 'event', 'params': frame})

    def since(self, epoch, sequence, *, max_bytes=None, reload_over=REPLAY_MAX_BYTES):
        """The frames after the cursor. *max_bytes*: at most about that much, with ``more`` telling the
        reader to ask again from the last seq it got (a big window must not travel as one frame).
        When the caller opts into paging (``max_bytes`` is set) and the unseen window exceeds
        *reload_over* (default ``REPLAY_MAX_BYTES``) without open text deltas or terminal output, the
        reader is told to reload instead. Callers omitting ``max_bytes`` keep full replay up to the
        ring's normal retention caps."""
        with self.lock:
            current_epoch, latest = self.watermark()
            over_reload_cap = False
            effective_reload = reload_over if max_bytes is not None else None
            if epoch == current_epoch and sequence <= latest and effective_reload is not None:
                pending_bytes, has_unrestorable = event_replay.reload_state(self._key, sequence)
                over_reload_cap = pending_bytes > effective_reload and not has_unrestorable
            missing = epoch != current_epoch or sequence > latest or over_reload_cap
            frames, more = [], False
            if not missing:
                # Read first, judge after: the shared ring can evict this session in between.
                frames, more = event_replay.read_since(self._key, sequence, max_bytes)
                missing = (event_replay.is_truncated(self._key, sequence)
                           or event_replay.latest_seq(self._key) != latest)
            events = [] if missing else [
                {**frame, 'session_id': self._public_id} if frame.get('session_id') != self._public_id else frame
                for frame in frames]
            return {'events': events, 'latest_seq': latest, 'last_sequence': latest,
                    'epoch': current_epoch, 'replay_epoch': current_epoch,
                    'truncated': missing, 'snapshot_required': missing, 'count': len(events),
                    **({} if max_bytes is None else {'more': more and not missing})}
