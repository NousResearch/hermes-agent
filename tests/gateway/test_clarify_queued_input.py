"""A message waiting behind a question moves into the turn that asks (#177636): only the asker's own, and what
moved is never left behind the question when a later one cannot follow."""
import asyncio
from types import SimpleNamespace

import pytest

from gateway import clarify_queued_input, session_envelope
from gateway.clarify_queued_input import _plain_followup, take_waiting_messages
from persistence.core.errors import StoreContention
from tests.gateway.test_prompt_queued_controls import Turn, _ledger
from tests.gateway.test_session_authority_cancel_settlement import _authority, _submit

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")


def _row(event_user, source_user):
    native = {"source": {"user_id": source_user}, "event": {"user_id": event_user}}
    return {"payload": {"text": "hello", "native_text_v1": native}, "principal_id": "shared", "intent": "queue"}


@pytest.mark.parametrize(("asker", "waiting", "joins"), [
    (("111", None), ("222", None), False),  # Telegram observe mode: the shared source names nobody
    (("111", None), ("111", None), True),
    ((None, "111"), (None, "111"), True),  # Discord, Slack, Signal: the source alone names the sender
    ((None, None), (None, None), False),
])
def test_only_the_askers_own_message_joins_their_turn(asker, waiting, joins):
    assert _plain_followup(None, _row(*asker), _row(*waiting)) is joins


@pytest.mark.asyncio
@pytest.mark.parametrize("second", ["never_checked", "write_fails"])
async def test_a_moved_message_reaches_the_model_when_the_next_one_cannot_follow(tmp_path, monkeypatch, second):
    db, authority = _authority(tmp_path, monkeypatch)
    running, release = Turn(monkeypatch), asyncio.Event()

    async def route(runner, payload, *_):
        if second == "never_checked" and payload["text"] == "two":
            await release.wait()

    monkeypatch.setattr(session_envelope, "check_native_route", route)
    monkeypatch.setattr(session_envelope, "restore_native", lambda *_: None)
    monkeypatch.setattr(clarify_queued_input, "_plain_followup", lambda *_: True)
    monkeypatch.setattr(clarify_queued_input, "_TAKE_TIMEOUT_S", 3)
    vars(authority.runner).update(
        _effective_busy_input_mode=lambda _: "interrupt", _effective_busy_text_mode=lambda _: "interrupt",
        _steer_text_with_origin=lambda text, _: text)
    with db:
        await _submit(authority, "running")
        await asyncio.wait_for(running.claimed.wait(), 30)
        await _submit(authority, "one")
        two = await _submit(authority, "two")
        admissions = authority.persistence.admissions
        steer = admissions.steer

        def write(*, admission_id, **kwargs):
            if second == "write_fails" and admission_id == two.admission_id:
                raise StoreContention("busy")
            return steer(admission_id=admission_id, **kwargs)

        monkeypatch.setattr(admissions, "steer", write)
        loop, moving = asyncio.get_running_loop(), []

        def schedule(coro, _message):
            moving.append(asyncio.run_coroutine_threadsafe(coro, loop))
            return moving[-1]

        generation = authority.executing["s"]
        turn = SimpleNamespace(_approval_owner=(authority, "s", generation), _schedule=schedule, _runner=authority.runner,
                               _ctx=SimpleNamespace(source=authority.sessions["s"].source))
        assert await asyncio.to_thread(take_waiting_messages, turn), "the question would hide the moved message"
        assert moving[0].done(), "nothing may move once the caller has decided"
        release.set()
        assert running.agent.steers == ["one"]
        assert [row[:2] for row in _ledger(authority.persistence)][1:] == [("one", "terminal"), ("two", "queued")]
        running.release.set()
        await asyncio.wait_for(authority.sessions["s"].task, 30)
    assert running.ran == ["running", "two"]
