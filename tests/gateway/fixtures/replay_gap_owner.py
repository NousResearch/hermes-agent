"""A real owner (SessionAuthority, AuthorityConnection, FanoutTransport overflow, the drain's publish sequence)
for one session ``s`` and one viewer whose socket stops reading while paused (Ctrl-Z). #140292 raised the frame
cap to 16384 and kept the overflow path; ``frame_cap`` pins the old 256, as its own overflow probe does."""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

DELTAS = [f"{i:07d}|" for i in range(600)]
FINAL = "".join(DELTAS)


@pytest.fixture(autouse=True)
def frame_cap(monkeypatch):
    from tui_gateway.transport import FanoutTransport
    monkeypatch.setattr(FanoutTransport, "_MAX_PENDING_FRAMES", 256)


class Owner:
    """``pause``: the next turn pauses the viewer throughout (``"ended"``) or until delta 400 (``"live"``)."""

    def __init__(self, db_path, pause="ended"):
        from gateway.session_authority import LiveSession, SessionAuthority
        from gateway.session_contract import SessionRef
        from gateway.session_controls import AuthorityConnection
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_seed import seed_session
        self.loop, self.events, self.running = asyncio.get_running_loop(), asyncio.Queue(), threading.Event()
        self.pause, self.gaps, self.turns, self.ref = pause, [], [], SessionRef("owned", "s")
        self.write_blocked = threading.Event()
        self.failures: list[BaseException] = []  # from the writer and turn threads, raised by finish()
        self.running.set()
        self.store = open_persistence(profile_scope(home=db_path.parent))
        seed_session(self.store, "s", "test")
        self.epoch = self.store.runtime.begin_epoch(instance_id="owner")
        self.authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id="owned",
                                          instance_id="owner", epoch=self.epoch, persistence=self.store)
        self.live = self.authority.sessions["s"] = LiveSession(None, "route")
        retire = self.authority._retire_overflowed
        self.authority._retire_overflowed = lambda sid, peer: (self.gaps.append(sid), retire(sid, peer))
        self.conn = AuthorityConnection(self.authority, self, {"user_id": "viewer"})

    def write(self, frame):  # the viewer's socket
        if not self.running.is_set():
            self.write_blocked.set()
            if not self.running.wait(30):
                self.failures.append(AssertionError("the viewer stayed paused 30 s: the turn never resumed it"))
        self.loop.call_soon_threadsafe(self.events.put_nowait, frame)
        return True

    def close(self):
        return None

    async def rpc(self, method, _timeout=None, **params):
        from gateway.session_authority import admission_row
        if method == "prompt.submit":
            self.store.admissions.admit(epoch=self.epoch, principal_id=self.conn.actor.subject, session_id="s",
                                        request_id=params.get("input_id") or params.get("submission_id"),
                                        payload={"text": params["text"]})
            row = admission_row(self.store.admissions.claim(epoch=self.epoch, session_id="s"))
            self.turns.append(threading.Thread(target=self._turn, args=(row, self.pause), daemon=True))
            self.pause = None
            self.turns[-1].start()
            return {"admission_id": row["admission_id"], "status": "queued"}
        verb = {"session.resume": "resume", "prompt.receipt": "receipt", "session.detach": "detach"}.get(method)
        return await getattr(self.conn, verb)(self.ref, {} if verb == "resume" else params) if verb else {}

    def _turn(self, row, pause):
        # Runs on its own thread: a failure is recorded for finish() to raise in the test's thread.
        try:
            self._run_turn(row, pause)
        except BaseException as exc:
            self.failures.append(exc)
        finally:
            self.running.set()

    def _run_turn(self, row, pause):
        from gateway.session_settlement_recovery import commit_and_publish
        if pause:
            self.running.clear()  # Ctrl-Z before message.start
        self.authority._stamp_claim(self.ref, self.live, row)
        # The writer takes a whole batch off the queue. Pin that batch before flooding it.
        if pause and not self.write_blocked.wait(10):
            raise AssertionError("the paused viewer's writer never blocked: the flood cannot overflow its batch")
        for index, delta in enumerate(DELTAS):
            if pause == "live" and index == 400:
                self.running.set()  # fg mid-turn
                deadline = time.monotonic() + 5
                while not self.live.subscribers and time.monotonic() < deadline:
                    time.sleep(0.01)  # health: allow HX013 -- the owner thread waits for the re-attach
            self.authority.publish_execution("s", row["generation"], "message.delta", {"text": delta})
        with self.live.event_stream.lock:
            self.authority.executing.pop("s", None)
        commit_and_publish(self.authority, self.live, self.ref, row, FINAL, "completed", None, {})

    def finish(self):
        self.running.set()
        for turn in self.turns:
            turn.join(10)
        self.store.close()
        if self.failures:
            raise self.failures[0]
