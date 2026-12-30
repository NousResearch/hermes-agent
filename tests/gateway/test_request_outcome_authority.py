"""One request outcome, decided where the session authority's wait ends.

``gateway/session_server_requests._ask`` knows how each server→client request ended (an answer, a
refusal, the deadline, an interrupt or withdrawal, no viewer able to act) and hands it to
``session_prompt_hooks.request_settled``. Callers used to get only ``None`` and re-guess it: the
``theme.pick`` card from wall-clock elapsed time, the clarify batch from the agent's interrupt flag.
These pin that the authority returns the closed outcome and that those callers read it.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from gateway import local_desktop_ui, session_server_requests
from gateway.session_clarify_batch import ask_clarify_batch
from gateway.session_events import SessionEvents
from gateway.session_server_requests import ask_viewer_result, resolve, withdraw
from tests.waiting import wait_until
from tui_gateway.server_requests import NOT_SHOWN_CODE


class _Peer:
    def __init__(self):
        self.frames = []
        self.closed = False

    def write(self, frame, **_kw):
        self.frames.append(frame)
        return True

    def close(self):
        self.closed = True


def _stream(*peers):
    events = SessionEvents()
    for peer in peers:
        events.fanout.attach(peer)
    return events


def _asked(peer, method):
    return wait_until(lambda: next((f for f in list(peer.frames) if f.get("method") == method), None),
                      what=f"the {method} frame")


def _ask_on_thread(events, method, **kwargs):
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault(
        "got", ask_viewer_result(events, "s1", method, {}, **kwargs)))
    worker.start()
    return worker, out


def _settle(worker, out):
    worker.join(5)
    assert not worker.is_alive()
    return out["got"]


def test_an_answer_is_answered():
    peer = _Peer()
    worker, out = _ask_on_thread(_stream(peer), "setup_beat", timeout=10)
    assert resolve({"id": _asked(peer, "setup_beat")["id"], "result": {"choice": "next"}})
    assert _settle(worker, out) == ({"choice": "next"}, "answered")


def test_an_error_response_that_is_no_decline_is_declined():
    peer = _Peer()
    worker, out = _ask_on_thread(_stream(peer), "setup_beat", timeout=10)
    assert resolve({"id": _asked(peer, "setup_beat")["id"], "error": {"code": -32000, "message": "refused"}})
    assert _settle(worker, out) == (None, "declined")


def test_the_deadline_is_timed_out():
    worker, out = _ask_on_thread(_stream(_Peer()), "setup_beat", timeout=0.25)
    assert _settle(worker, out) == (None, "timed_out")


def test_an_interrupt_is_cancelled_even_past_the_deadline():
    """The interrupt is seen on the very poll that reaches the deadline: still the user's Stop."""
    worker, out = _ask_on_thread(_stream(_Peer()), "setup_beat", timeout=0.25, cancelled=lambda: True)
    assert _settle(worker, out) == (None, "cancelled")


def test_a_withdrawn_request_is_cancelled():
    peer = _Peer()
    events = _stream(peer)
    worker, out = _ask_on_thread(events, "setup_beat", timeout=10)
    _asked(peer, "setup_beat")
    assert withdraw(events, "s1", "setup_beat") == 1
    assert _settle(worker, out) == (None, "cancelled")


def test_no_viewer_is_undelivered():
    assert ask_viewer_result(_stream(), "s1", "setup_beat", {}, timeout=10) == (None, "undelivered")


def test_an_answer_landing_as_the_wait_ends_keeps_its_result(monkeypatch):
    """Red before: ``resolve`` closed the request and set ``answered`` under the lock but stored the
    result after releasing it, so a wait ending in that gap returned ``(None, "answered")`` and the
    user's reply was dropped. The settle is held open until the stopped wait has had its chance."""
    peer = _Peer()
    stop = threading.Event()
    real_settle = session_server_requests.settle_batch
    state = {}

    def settle_while_the_wait_ends(locked, frame_result=None, **kw):
        stop.set()  # the turn is stopped right as the answer lands
        state["worker"].join(1.0)  # unfixed: the wait returns in here; fixed: it waits on the lock
        return real_settle(locked, frame_result, **kw)

    monkeypatch.setattr(session_server_requests, "settle_batch", settle_while_the_wait_ends)
    worker, out = _ask_on_thread(_stream(peer), "clarify", timeout=10, qids=["q0"], cancelled=stop.is_set)
    state["worker"] = worker
    assert resolve({"id": _asked(peer, "clarify")["id"], "result": {"answers": {"q0": "blue"}}})
    assert _settle(worker, out) == ({"answers": {"q0": "blue"}, "outcome": "submitted"}, "answered")


def test_every_recipient_declining_is_undelivered():
    peer = _Peer()
    worker, out = _ask_on_thread(_stream(peer), "preview.read", timeout=10, replay=False)
    assert resolve({"id": _asked(peer, "preview.read")["id"], "error": {"code": NOT_SHOWN_CODE, "message": "no"}},
                   transport=peer)
    assert _settle(worker, out) == (None, "undelivered")


# -- callers read the outcome instead of re-deriving it ------------------------------------------------

@pytest.fixture
def silent_window(monkeypatch):
    """A local viewer turn whose one window receives every request and answers none."""
    monkeypatch.setattr(local_desktop_ui, "_turns", {})
    monkeypatch.setattr(local_desktop_ui, "_workspace_routes", {})
    monkeypatch.setattr(local_desktop_ui, "_process_routes", {})
    monkeypatch.setattr(local_desktop_ui, "_emitter_installed", True)
    monkeypatch.setattr(local_desktop_ui, "_process_sinks_installed", True)
    monkeypatch.setattr(local_desktop_ui, "_install_connection_hook", lambda: None)
    monkeypatch.setattr(local_desktop_ui, "_install_workspace_hook", lambda: None)
    events = _stream(_Peer())
    authority = SimpleNamespace(sessions={"canon": SimpleNamespace(event_stream=events)}, profile_id="p")
    turn = SimpleNamespace(_ctx=SimpleNamespace(session_id="phys", session_key=""),
                           _approval_owner=(authority, "canon", 1),
                           _publish_execution=lambda kind, payload: True)
    agent = SimpleNamespace(_interrupt_requested=False)
    local_desktop_ui.wire(turn, agent)
    return agent


def test_theme_pick_stopped_on_its_deadline_poll_is_cancelled_not_timed_out(silent_window, monkeypatch):
    """Red before: the card guessed ``timed_out`` from wall-clock elapsed time, so a Stop seen on the
    poll that reached the deadline told the agent the user let it time out."""
    monkeypatch.setattr(local_desktop_ui, "_THEME_PICK_TIMEOUT_S", session_server_requests._POLL_S)
    silent_window._interrupt_requested = True
    assert silent_window.theme_callback({"picker": "accent"}) == {"cancelled": True}


def test_theme_pick_that_nobody_answers_still_times_out(silent_window, monkeypatch):
    monkeypatch.setattr(local_desktop_ui, "_THEME_PICK_TIMEOUT_S", session_server_requests._POLL_S)
    assert silent_window.theme_callback({"picker": "accent"}) == {"timed_out": True}


def test_a_withdrawn_clarify_batch_is_cancelled_not_timed_out():
    """Red before: with the interrupt flag clear, a withdrawn batch (another surface settled it) read
    as ``timed_out``."""
    peer = _Peer()
    events = _stream(peer)
    authority = SimpleNamespace(sessions={"s1": SimpleNamespace(event_stream=events)})
    turn = SimpleNamespace(_approval_owner=(authority, "s1", 1),
                           _ctx=SimpleNamespace(agent_holder=[SimpleNamespace(_interrupt_requested=False)]))
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("got", ask_clarify_batch(
        turn, [{"qid": "q0", "question": "Which?"}])))
    worker.start()
    _asked(peer, "clarify")
    assert withdraw(events, "s1", "clarify") == 1
    assert _settle(worker, out) == {"answers": {}, "outcome": "cancelled"}
