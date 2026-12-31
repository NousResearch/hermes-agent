"""A ``clarify_batch`` asked on a served session's stream is replayed to a viewer that attaches
after the frame was written (issue #180421: a webapp-submitted batch reached the attached webapp,
and the mobile app that connected later saw nothing — the ask was registered only in
``gateway.session_server_requests``, which the legacy ``session.resume`` / ``session.events.since``
replay never read). The mirror is replay-only: the asking waiter keeps owning the locks."""
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.fixtures.storage_seed import seed_session


class _Peer:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)
        return True

    def close(self):
        pass


@pytest.fixture()
def owner(tmp_path):
    persistence = storage_handle(tmp_path)
    seed_session(persistence, "s", "test")
    epoch = persistence.runtime.begin_epoch(instance_id="current")
    authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id="bot",
                                 instance_id="current", epoch=epoch, persistence=persistence)
    authority.sessions["s"] = LiveSession(None, "route")
    yield authority
    authority.sessions.pop("s", None)


@pytest.fixture()
def served(owner, monkeypatch):
    """The ask's stream belongs to a gateway-served session: the frame-owner gate passes."""
    stub = SimpleNamespace(_ACTIVE_RUNNER=object())
    monkeypatch.setitem(sys.modules, "gateway.run_api", stub)
    monkeypatch.setattr("gateway.session_authorities.all_authorities", lambda runner: [owner])
    yield


def _questions():
    return [{"qid": "q0", "question": "Deploy now?", "choices": ["yes", "no"]},
            {"qid": "q1", "question": "Which region?", "choices": ["eu", "us"]}]


def _ask_in_thread(events, wire, qids, timeout=10):
    from gateway.session_server_requests import ask_viewer_result
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("result", ask_viewer_result(
        events, "s", "clarify", {"questions": wire}, qids=qids, timeout=timeout)))
    worker.start()
    return worker, out


def test_batch_clarify_ask_replays_to_a_later_attached_viewer(owner, served):
    events, peer = owner.sessions['s'].event_stream, _Peer()
    events.fanout.attach(peer)
    wire, qids = _questions(), [entry["qid"] for entry in _questions()]
    worker, out = _ask_in_thread(events, wire, qids)
    try:
        deadline = time.monotonic() + 5
        while not any(frame.get("method") == "clarify" for frame in peer.frames):
            assert time.monotonic() < deadline, "the batch frame never reached the attached viewer"
            time.sleep(0.01)
        request_id = next(frame["id"] for frame in peer.frames if frame.get("method") == "clarify")

        # The ask is waiting; a viewer attaching NOW must still get the batch from the replay.
        from tui_gateway import server_requests
        replayed = server_requests.open_requests("s")
        assert [entry["id"] for entry in replayed] == [request_id]
        assert replayed[0]["method"] == "clarify"
        assert replayed[0]["params"]["questions"] == wire

        # The late viewer answers through the legacy surface: the asking waiter owns the locks.
        assert server_requests.lock_answer(request_id, "q0", "yes") == ["q1"]
        # A later replay carries the locked answer, like a native batch would.
        assert server_requests.open_requests("s")[0]["params"]["answers"] == {"q0": "yes"}
        assert server_requests.lock_answer(request_id, "q1", "eu") == []
        worker.join(5)
        assert not worker.is_alive()
    finally:
        worker.join(5)
    assert out["result"] == ({"answers": {"q0": "yes", "q1": "eu"}, "outcome": "submitted"}, "answered")
    # Settled: the mirror is gone from the reconnect replay.
    from tui_gateway import server_requests
    assert server_requests.open_requests("s") == []


def test_mirror_is_pruned_once_the_wait_ends(owner, served):
    events, peer = owner.sessions['s'].event_stream, _Peer()
    events.fanout.attach(peer)
    wire, qids = _questions(), [entry["qid"] for entry in _questions()]
    worker, out = _ask_in_thread(events, wire, qids, timeout=2)
    try:
        deadline = time.monotonic() + 5
        while not any(frame.get("method") == "clarify" for frame in peer.frames):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        from tui_gateway import server_requests
        assert server_requests.open_requests("s")
    finally:
        worker.join(15)  # the ask times out on its own
    assert out["result"][1] == "timed_out"
    from tui_gateway import server_requests
    assert server_requests.open_requests("s") == []


def test_unserved_stream_is_not_mirrored(owner):
    """A plain-CLI ask (no gateway API serving the stream) registers no replay mirror."""
    events, peer = owner.sessions['s'].event_stream, _Peer()
    events.fanout.attach(peer)
    wire, qids = _questions(), [entry["qid"] for entry in _questions()]
    worker, _out = _ask_in_thread(events, wire, qids, timeout=2)
    try:
        deadline = time.monotonic() + 5
        while not any(frame.get("method") == "clarify" for frame in peer.frames):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        from tui_gateway import server_requests
        assert server_requests.open_requests("s") == []
    finally:
        worker.join(15)
    from tui_gateway import server_requests
    assert server_requests.open_requests("s") == []
