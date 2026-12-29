"""An abandoned turn's pending approval and clarify prompts are withdrawn before its session slot is
released, so a reply sent right after abandonment cannot be taken by the old turn's blocked worker
(which polls its interrupt only about once a second). A newer generation's prompts are left alone."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

SK = "agent:main:telegram:dm:1"


@pytest.fixture(autouse=True)
def _clean():
    from approval import clarify_gateway, gate
    gate._gateway_queues.clear()
    clarify_gateway._entries.clear()
    clarify_gateway._session_index.clear()
    yield
    gate._gateway_queues.clear()
    clarify_gateway._entries.clear()
    clarify_gateway._session_index.clear()


def _pending_approval():
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry
    entry = _ApprovalEntry({"command": "rm -rf build"})
    with gate._lock:
        gate._gateway_queues.setdefault(SK, []).append(entry)
    return entry


class _Runner:
    def __init__(self, current_generation):
        self.current_generation = current_generation
        self.released = []

    def _is_session_run_current(self, session_key, generation):
        return generation == self.current_generation

    def _release_running_agent_state(self, session_key, *, run_generation=None):
        if run_generation != self.current_generation:
            return False
        self.released.append(session_key)
        return True

    def _evict_cached_agent(self, session_key):
        pass


def _turn_ctx(generation):
    return SimpleNamespace(session_key=SK, run_generation=generation, agent_holder=[None],
                           streaming_tts_consumer_holder=[None], abandoned=threading.Event())


async def _abandon(runner, generation):
    from gateway.run_turn_followup_ack import _cancel_abandoned_tasks
    owner = SimpleNamespace(get_loop=asyncio.get_running_loop)
    _cancel_abandoned_tasks(owner, [], _turn_ctx(generation), runner)
    await asyncio.sleep(0)  # cancel() runs via call_soon_threadsafe
    await asyncio.sleep(0)


def test_reply_right_after_abandonment_is_not_taken_by_the_old_turn():
    from approval import clarify_gateway, gate

    clarify = clarify_gateway.register("c1", SK, "Which?", None, authority={})
    approval = _pending_approval()
    got = {}
    worker = threading.Thread(target=lambda: got.update(clarify=clarify_gateway.wait_for_response("c1", 5)))
    worker.start()

    runner = _Runner(current_generation=7)
    asyncio.run(_abandon(runner, 7))
    assert runner.released == [SK]

    # A subsequent turn's /approve, bare "yes" and clarify answer find nothing of the old turn's.
    assert gate.resolve_gateway_approval(SK, "once") == 0
    assert gate.has_blocking_approval(SK) is False
    assert clarify_gateway.has_pending(SK) is False
    assert clarify_gateway.resolve_gateway_clarify("c1", "answer") is False

    worker.join(2)
    assert not worker.is_alive()
    assert got["clarify"] == clarify_gateway.CANCELLED  # woke withdrawn at once, not answered
    assert approval.event.is_set() and approval.result is None
    assert approval.cancelled  # a withdrawal cause, never a user choice
    del clarify


@pytest.mark.parametrize("timing", ["late_start", "late_exit", "plugin_choice"])
def test_abandoned_worker_cannot_replace_or_retire_next_turns_prompts(timing):
    from approval import clarify_gateway, gate
    from gateway.config import Platform
    from gateway.turn_context import TurnAbandoned
    from tests.gateway.test_background_child_approval_after_turn import _Adapter, _turn

    loop = asyncio.new_event_loop()
    old = _turn(Platform.TELEGRAM, _Adapter("old"), loop)
    old._ctx.session_key = SK
    entries = []

    def newer(data):
        pass

    def replace_owner():
        old._ctx.abandoned.set()
        if timing == "plugin_choice":
            # Plugin choices use the clarify registry without installing an agent notifier.
            from gateway.run_turn_followup_ack import _withdraw_abandoned_prompts
            _withdraw_abandoned_prompts(SK, "turn ended")
        else:
            gate.register_gateway_notify(SK, newer)
            entries.append(_pending_approval())
        clarify_gateway.register("new", SK, "Which?", None, authority={})

    def run(message, **kwargs):
        replace_owner()  # the next turn registered while this worker was winding down
        return {"final_response": "late"}

    agent = SimpleNamespace(run_conversation=run)
    try:
        if timing == "late_start":
            replace_owner()
            with pytest.raises(TurnAbandoned):
                old._run_conversation_with_approval(agent, [], None, None, None)
        else:
            old._run_conversation_with_approval(agent, [], None, None, None)
        assert clarify_gateway.has_pending(SK)
        if timing == "plugin_choice":
            assert gate._gateway_notify_cb(SK) is None
            assert clarify_gateway.resolve_gateway_clarify("new", "answer")
        else:
            assert gate._gateway_notify_cb(SK) is newer
            assert not entries[0].event.is_set() and gate.has_blocking_approval(SK)
    finally:
        gate.unregister_gateway_notify(SK)
        loop.close()


def test_session_grants_survive_the_withdrawal():
    from approval import gate

    gate.approve_session(SK, "recursive delete")
    _pending_approval()
    asyncio.run(_abandon(_Runner(current_generation=1), 1))
    assert gate.is_approved(SK, "recursive delete")
    gate.clear_session(SK)


def test_a_newer_generations_prompts_are_left_alone():
    from approval import clarify_gateway, gate

    clarify_gateway.register("c2", SK, "Which?", None, authority={})
    newer = _pending_approval()
    runner = _Runner(current_generation=8)  # /new or /stop already bumped past the abandoned turn
    asyncio.run(_abandon(runner, 7))

    assert runner.released == []
    assert clarify_gateway.has_pending(SK) is True
    assert not newer.event.is_set()
    assert gate.resolve_gateway_approval(SK, "once") == 1
    assert newer.result is not None


def test_an_untracked_turn_still_releases_and_withdraws():
    """No run generation (untracked direct/queued turn): the ownership check must not raise
    (``int(None)``) and skip the release; the slot is released and its prompts withdrawn."""
    from approval import clarify_gateway, gate

    clarify_gateway.register("c3", SK, "Which?", None, authority={})
    _pending_approval()

    class _Strict(_Runner):
        def _is_session_run_current(self, session_key, generation):
            return 1 == int(generation)

    runner = _Strict(current_generation=None)
    asyncio.run(_abandon(runner, None))
    assert runner.released == [SK]
    assert clarify_gateway.has_pending(SK) is False
    assert gate.has_blocking_approval(SK) is False
