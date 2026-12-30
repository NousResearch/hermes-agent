"""Bounded background observation of children belonging to an open room's exact member attempts."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
import threading
import time

from gateway.room_delegations import checked_children
from persistence.core.errors import AuthorityRefusal, PersistenceError
from tui_gateway.hosted_room_peer_http import PeerRunsHTTPError

_FINAL = {"completed", "failed", "cancelled"}
_MAX_CHILDREN = 128
_MAX_ROOMS = 16
_INTEREST_SECONDS = 90
_POLL_SECONDS = 5
# The store translates its own failures. Peer reads can also fail at the transport or validation boundary.
_READ_FAILURES = (PersistenceError, OSError, RuntimeError, ValueError, TypeError, LookupError)


@dataclass
class _Room:
    scope: tuple
    context: object
    seen: float
    next_poll: float = 0
    scanning: bool = False
    revision: int = 0
    attempts: dict = field(default_factory=dict)
    rows: dict = field(default_factory=dict)
    busy: set = field(default_factory=set)
    due: dict = field(default_factory=dict)


class RoomChildActivity:
    def __init__(self, candidates, observe, *, clock=time.monotonic):
        self.candidates, self.observe, self.clock = candidates, observe, clock
        self.rooms, self.lock = OrderedDict(), threading.Lock()
        self.pool = None
        self.slots = threading.BoundedSemaphore(32)

    def clear(self):
        with self.lock:
            self.rooms.clear()
            pool, self.pool = self.pool, None
        if pool:
            pool.shutdown(wait=False, cancel_futures=True)

    def read(self, room_id, scope):
        """Return only cached rows. A cold read starts observation without waiting for a peer."""
        with self.lock:
            now = self.clock()
            room = self.rooms.get(room_id)
            if room is None or room.scope != scope:
                room = self.rooms[room_id] = _Room(scope, copy_context(), now)
            room.seen = now
            self.rooms.move_to_end(room_id)
            if len(self.rooms) > _MAX_ROOMS:
                self.rooms.popitem(last=False)
            if self.pool is None:
                self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="room-child-status")
            self._schedule(room_id, room, now)
            visible, budget, truncated = [], _MAX_CHILDREN, False
            for key in room.attempts:
                children = room.rows.get(key, ())
                count = min(len(children), budget)
                if count:
                    member, task, generation, thread = key
                    visible.append({"member_id": member, "task_id": task, "execution_generation": generation,
                                    "thread_id": thread, "children": [dict(c) for c in children[:count]]})
                    budget -= count
                truncated |= count < len(children)
            return {"delegation_activity": visible, **({"delegation_activity_truncated": True} if truncated else {})}

    def maintain(self):
        with self.lock:
            now = self.clock()
            for room_id, room in list(self.rooms.items()):
                if now - room.seen > _INTEREST_SECONDS:
                    self.rooms.pop(room_id)
                else:
                    self._schedule(room_id, room, now)

    def signatures(self):
        with self.lock:
            return {key: room.revision for key, room in self.rooms.items() if room.revision}

    def _submit(self, room, method, *args):
        pool = self.pool
        if pool is None or not self.slots.acquire(blocking=False):
            return False
        future = pool.submit(room.context.copy().run, method, *args)
        future.add_done_callback(lambda _: self.slots.release())
        return True

    def _schedule(self, room_id, room, now):
        if not room.scanning and now >= room.next_poll:
            room.scanning = self._submit(room, self._refresh, room_id, room)
            if room.scanning:
                room.next_poll = now + _POLL_SECONDS

    def _refresh(self, room_id, room):
        with self.lock:
            if self.rooms.get(room_id) is not room:
                return
        attempts = None
        try:
            attempts = self.candidates(room_id, room.scope)
        except _READ_FAILURES:
            return
        finally:
            # Even an unexpected callback error must release the scan and invalidate stale live rows.
            self._finish_refresh(room_id, room, attempts)

    def _finish_refresh(self, room_id, room, attempts):
        with self.lock:
            if self.rooms.get(room_id) is not room:
                return
            room.scanning = False
            if attempts is None:
                for key in room.rows:
                    self._record(room, key, None)
                return
            for key in room.attempts.keys() - attempts.keys():
                if room.rows.pop(key, None):
                    room.revision += 1
                room.due.pop(key, None)
            room.attempts = attempts
            for key, attempt in attempts.items():
                if key not in room.busy and self.clock() >= room.due.get(key, 0):
                    if self._submit(room, self._sample, room_id, room, key, attempt):
                        room.busy.add(key)

    def _sample(self, room_id, room, key, attempt):
        with self.lock:
            if self.rooms.get(room_id) is not room or key not in room.attempts:
                room.busy.discard(key)
                return
        rows = None
        try:
            rows = checked_children(self.observe(room_id, room.scope, attempt))
        except AuthorityRefusal as exc:
            rows = [] if exc.reason in {"permission_denied", "not_found", "stale_epoch", "stale_generation"} else None
        except PeerRunsHTTPError as exc:
            rows = [] if exc.needs_reauthorization or exc.error_code == "run_not_found" else None
        except _READ_FAILURES:
            return
        finally:
            with self.lock:
                room.busy.discard(key)
                if self.rooms.get(room_id) is room and key in room.attempts:
                    self._record(room, key, rows)
                    final = rows is not None and all(r["status"] in _FINAL for r in rows) and attempt["status"] != "running"
                    room.due[key] = self.clock() + (60 if final else _POLL_SECONDS)

    @staticmethod
    def _record(room, key, rows):
        prior = room.rows.get(key, [])
        if rows is None:
            rows = [r if r["status"] in _FINAL else {**r, "status": "unknown"} for r in prior]
        if prior != rows:
            room.rows[key] = rows
            room.revision += 1
