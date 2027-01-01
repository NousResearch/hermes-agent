"""``prompt.suggestion`` frames from a real session authority (``gateway/session_prompt_suggestion.py``).

The authority, its FIFO drain, ``SessionEvents`` publication and a viewer's fanout are real; the
turn handler is a stub that leaves a capture on a stand-in resident agent, and ``predict`` is a stub
(the prediction request itself is covered by ``tests/agent/test_prompt_suggestion.py``). The rule
under test: a suggestion reaches viewers only after its turn's ``message.complete`` and before any
newer ``message.start``, anchored on that turn's ``turn_id``.
"""
import asyncio
import contextvars
import gc
import threading
import weakref
from types import SimpleNamespace

import pytest

from gateway import session_prompt_suggestion
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.execution_frames_capture import Peer


class _Agent:
    def __init__(self):
        self._current_turn_id = None
        self._prompt_suggestion_capture = None


def _capture_for(agent, text):
    agent._current_turn_id = f"turn-{text}"
    agent._prompt_suggestion_capture = SimpleNamespace(
        turn_id=agent._current_turn_id, context=contextvars.copy_context(), messages=[], text=text,
        parent_ref=weakref.ref(agent))


async def _authority(tmp_path, agent, handle):
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource, SessionStore
    from gateway.session_authority import LiveSession, initialize_session_authority
    from gateway.session_contract import SessionRef
    from gateway.session_controls import AuthorityConnection

    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    seed_session(store.persistence, "shared", "telegram")
    runner = SimpleNamespace(_session_db=store.persistence, session_store=store, _draining=False,
                             _handle_message=handle, _adapter_for_source=lambda s: None,
                             _resident_agent_for=lambda key: agent)
    authority = await initialize_session_authority(runner, profile_id="p", instance_id="owner")
    authority.sessions["shared"] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id="c"), "shared")
    peer = Peer()
    ref = SessionRef("p", "shared")
    conn = AuthorityConnection(authority, peer, {"user_id": "viewer"})
    await conn.resume(ref, {})
    return store, authority, conn, peer, ref


def _join_predictions():
    """Wait for every prediction thread to finish (they are daemon threads off the drain)."""
    for thread in [t for t in threading.enumerate() if t.name.startswith("prompt-suggestion-")]:
        thread.join(10)
        assert not thread.is_alive()


def _queued_kinds(peer):
    kinds = []
    while not peer.frames.empty():
        kinds.append(peer.frames.get_nowait()["params"]["type"])
    return kinds


def _frames_until(peer, kind):
    return [(f["params"]["type"], f["params"]["payload"]) for f in peer.drain(kind)]


@pytest.mark.asyncio
async def test_the_suggestion_follows_its_turns_completion_with_its_turn_id(tmp_path, monkeypatch):
    from gateway.session_contract import Submission

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _Agent()
    monkeypatch.setattr(session_prompt_suggestion, "predict", lambda capture: capture.text)

    async def handle(event):
        _capture_for(agent, "run the tests")
        return "done: " + event.text

    store, authority, conn, peer, ref = await _authority(tmp_path, agent, handle)
    try:
        await authority.submit(conn.actor, Submission("one", ref, {"text": "one"}, "queue"))
        await authority.sessions["shared"].task
        frames = _frames_until(peer, "prompt.suggestion")
        kinds = [kind for kind, _ in frames]
        start = next(payload for kind, payload in frames if kind == "message.start")
        assert kinds.index("message.start") < kinds.index("message.complete") < kinds.index("prompt.suggestion")
        assert frames[-1][1] == {"text": "run the tests", "turn_id": start["turn_id"]}
        _join_predictions()
        assert vars(agent)["_prompt_suggestion_backoff"].offered == "run the tests", "scored on the next turn"
    finally:
        await conn.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_turn_that_left_no_capture_publishes_nothing(tmp_path, monkeypatch):
    from gateway.session_contract import Submission

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _Agent()
    called = []
    monkeypatch.setattr(session_prompt_suggestion, "predict", lambda capture: called.append(capture) or "x")

    async def handle(event):
        return "done"

    store, authority, conn, peer, ref = await _authority(tmp_path, agent, handle)
    try:
        await authority.submit(conn.actor, Submission("one", ref, {"text": "one"}, "queue"))
        await authority.sessions["shared"].task
        peer.drain("message.complete")
        _join_predictions()
        assert called == [] and "prompt.suggestion" not in _queued_kinds(peer)
    finally:
        await conn.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_prediction_overtaken_by_a_newer_turn_is_never_published(tmp_path, monkeypatch):
    """The model's race: the prediction for turn 1 finishes only after turn 2 was claimed. The
    publish check runs under the lock that stamps turn 2's ``message.start``, so turn 1's text
    never reaches the wire; turn 2's own suggestion still does."""
    from gateway.session_contract import Submission

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _Agent()
    release_first = threading.Event()
    first_started = threading.Event()

    def predict(capture):
        if capture.text == "first":
            first_started.set()
            release_first.wait(10)
        return capture.text

    monkeypatch.setattr(session_prompt_suggestion, "predict", predict)
    texts = iter(["first", "second"])

    async def handle(event):
        _capture_for(agent, next(texts))
        return "done"

    store, authority, conn, peer, ref = await _authority(tmp_path, agent, handle)
    try:
        await authority.submit(conn.actor, Submission("one", ref, {"text": "one"}, "queue"))
        await authority.sessions["shared"].task
        assert await asyncio.to_thread(first_started.wait, 5)
        first = _frames_until(peer, "message.complete")
        await authority.submit(conn.actor, Submission("two", ref, {"text": "two"}, "queue"))
        await authority.sessions["shared"].task
        release_first.set()
        second = _frames_until(peer, "prompt.suggestion")
        turn2 = next(payload for kind, payload in second if kind == "message.start")["turn_id"]
        suggestions = [payload for kind, payload in first + second if kind == "prompt.suggestion"]
        assert suggestions == [{"text": "second", "turn_id": turn2}]
        # The overtaken thread has finished and published nothing after turn 2's suggestion.
        _join_predictions()
        assert "prompt.suggestion" not in _queued_kinds(peer)
    finally:
        release_first.set()
        await conn.close()
        store.close_all_db_handles()


def test_publish_refuses_a_session_that_moved_on_or_retired():
    from gateway.session_events import SessionEvents
    from tui_gateway.stream_segments import TurnSegments

    events = SessionEvents()
    live = SimpleNamespace(event_stream=events)
    anchor = (1, TurnSegments())
    authority = SimpleNamespace(sessions={"s": live})

    events.settled_turn = None  # the next claim voided it
    assert not session_prompt_suggestion.publish_suggestion(authority, "s", live, anchor, "x")
    events.settled_turn = (2, TurnSegments())  # ... and that turn settled too
    assert not session_prompt_suggestion.publish_suggestion(authority, "s", live, anchor, "x")
    events.settled_turn = anchor
    authority.sessions["s"] = SimpleNamespace(event_stream=events)
    assert not session_prompt_suggestion.publish_suggestion(authority, "s", live, anchor, "x")
    assert events.sequence == 0, "nothing was published"


def test_the_idle_exit_offers_after_an_outlived_close_but_not_after_a_retirement(monkeypatch):
    """A close that a later turn outlived (its stamp no longer matches the execution) does not retire
    the session, so it still gets suggestions."""
    from gateway import session_retirement
    from gateway.config import Platform

    offered = []
    monkeypatch.setattr(session_prompt_suggestion, "offer_after_idle", lambda authority, ref, live: offered.append(live))
    live = SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL), closed_stamp=({},),
                           event_stream=SimpleNamespace(execution={}))
    ref = SimpleNamespace(session_id="s")
    session_prompt_suggestion.retire_or_offer_at_idle(SimpleNamespace(), ref, live)
    assert offered == [live]

    monkeypatch.setattr(session_retirement, "retire_at_idle", lambda authority, ref, live: True)
    session_prompt_suggestion.retire_or_offer_at_idle(SimpleNamespace(), ref, live)
    assert offered == [live], "a retired session is offered nothing"


@pytest.mark.asyncio
async def test_a_prediction_finishing_between_a_newer_turns_execution_and_settlement_is_dropped(tmp_path, monkeypatch):
    """The window the ``executing`` check alone misses: turn 2's execution has returned (the stamp
    is gone) but its settlement has not published yet. The claim of turn 2 voided turn 1's anchor."""
    from gateway import session_settlement_recovery
    from gateway.session_contract import Submission

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _Agent()
    release_first, first_started = threading.Event(), threading.Event()

    def predict(capture):
        if capture.text == "first":
            first_started.set()
            release_first.wait(10)
        return capture.text

    monkeypatch.setattr(session_prompt_suggestion, "predict", predict)
    texts = iter(["first", "second"])

    async def handle(event):
        _capture_for(agent, next(texts))
        return "done"

    real_settle = session_settlement_recovery.settle_with_retry
    in_window = asyncio.Event()
    settled_calls = []

    async def settle(authority, live, ref, row, *args):
        settled_calls.append(row["admission_id"])
        if len(settled_calls) == 2:
            assert ref.session_id not in authority.executing, "the window: execution returned, not settled"
            release_first.set()
            await asyncio.to_thread(_join_first_prediction)
            in_window.set()
        return await real_settle(authority, live, ref, row, *args)

    def _join_first_prediction():
        for thread in [t for t in threading.enumerate() if t.name.startswith("prompt-suggestion-")]:
            thread.join(10)

    monkeypatch.setattr(session_settlement_recovery, "settle_with_retry", settle)
    store, authority, conn, peer, ref = await _authority(tmp_path, agent, handle)
    try:
        await authority.submit(conn.actor, Submission("one", ref, {"text": "one"}, "queue"))
        await authority.sessions["shared"].task
        assert await asyncio.to_thread(first_started.wait, 5)
        await authority.submit(conn.actor, Submission("two", ref, {"text": "two"}, "queue"))
        await authority.sessions["shared"].task
        assert in_window.is_set()
        frames = _frames_until(peer, "prompt.suggestion")
        assert [payload["text"] for kind, payload in frames if kind == "prompt.suggestion"] == ["second"]
        _join_predictions()
        assert "prompt.suggestion" not in _queued_kinds(peer)
    finally:
        release_first.set()
        await conn.close()
        store.close_all_db_handles()


def _one_turn_session(monkeypatch):
    """A local session whose turns run on a ``model_override`` and whose runner really drops the agent."""
    from gateway import session_local, session_policy
    from gateway.session_authority import LiveSession

    policy = SimpleNamespace(effective=lambda _authority, secrets=True: ({"model": {"provider": "p"}}, "m"))
    monkeypatch.setattr(session_local, "local_session_info", lambda *_a, **_k: {})
    monkeypatch.setattr(session_policy, "policy_for_source", lambda *_a, **_k: policy)
    cache = {}
    authority = SimpleNamespace(profile_id="p", sessions={}, agent=lambda ref: cache.get("route"))
    live = authority.sessions["s"] = LiveSession(SimpleNamespace(), "route")
    turn = SimpleNamespace(
        _ctx=SimpleNamespace(inbound_message_id="adm", session_key="route"), _approval_owner=(authority, "s", 1),
        _runner=SimpleNamespace(_evict_cached_agent=lambda key, **_k: cache.pop(key, None)),
        _publish_execution=lambda *_a: None)
    return authority, live, turn, cache


def _finish_override_turn(turn, cache, text):
    from gateway.session_cli_turn import cli_turn_scope
    from gateway.session_local_inventory import publish_settled_info

    agent = cache["route"] = _Agent()
    session_prompt_suggestion.share_backoff(turn, agent)
    _capture_for(agent, text)
    with cli_turn_scope("adm", {"model_override": {"model": "m", "provider": "p"}}):
        publish_settled_info(turn, agent)
    assert "route" not in cache, "a one-turn agent never stays the session's route"
    return weakref.ref(agent)


def test_a_model_override_turn_gets_its_suggestion_and_its_agent_is_then_freed(monkeypatch):
    from tui_gateway.stream_segments import TurnSegments

    authority, live, turn, cache = _one_turn_session(monkeypatch)
    seen = []
    monkeypatch.setattr(session_prompt_suggestion, "predict", lambda capture: (
        seen.append(capture.parent_ref() is not None), capture.text)[1])
    published = []
    monkeypatch.setattr(live.event_stream, "publish", lambda sid, payload, *, event_type: published.append(payload) or 1)
    live.event_stream.fanout.has_transports = lambda: True
    held = _finish_override_turn(turn, cache, "run the tests")
    gc.collect()
    live.event_stream.settled_turn = anchor = (1, TurnSegments())

    session_prompt_suggestion.offer_after_idle(authority, SimpleNamespace(session_id="s"), live)
    _join_predictions()
    assert seen == [True], "the agent outlived its eviction until the request was done"
    assert published == [{"text": "run the tests", "turn_id": anchor[1].turn_id}]
    assert live.event_stream.suggestion_backoff.offered == "run the tests"
    gc.collect()
    assert live.event_stream.one_turn_agent is None and held() is None


def test_the_backoff_count_follows_a_session_whose_agent_changes_every_turn(monkeypatch):
    from agent import prompt_suggestion

    _, live, turn, _ = _one_turn_session(monkeypatch)
    monkeypatch.setattr(prompt_suggestion, "_ineligible_turn", lambda agent: False)
    for expected in range(3):
        agent = _Agent()
        session_prompt_suggestion.share_backoff(turn, agent)
        prompt_suggestion.score_previous_offer(agent, [{"role": "user", "content": "something else"}])
        assert live.event_stream.suggestion_backoff.misses == expected
        prompt_suggestion.note_published(SimpleNamespace(parent_ref=weakref.ref(agent)), "run the tests")


@pytest.mark.asyncio
async def test_the_next_claim_drops_a_held_one_turn_agent(tmp_path, monkeypatch):
    from gateway.session_contract import Submission

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    during = []

    async def handle(event):
        during.append(authority.sessions["shared"].event_stream.one_turn_agent)
        return "done"

    store, authority, conn, _peer, ref = await _authority(tmp_path, _Agent(), handle)
    try:
        authority.sessions["shared"].event_stream.one_turn_agent = _Agent()
        await authority.submit(conn.actor, Submission("one", ref, {"text": "one"}, "queue"))
        await authority.sessions["shared"].task
        assert during == [None]
    finally:
        await conn.close()
        store.close_all_db_handles()
