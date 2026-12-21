"""A typed ``/approve`` / ``/deny`` on a job card answers about the job, not a command: ``/approve`` keeps
every job of a batched card (it has no ticks) and names them, since a Desktop viewer may have unticked
rows; ``/deny`` says nothing was saved (GottZ r2 2.7)."""

import asyncio

import pytest

from tests.gateway.test_approval_answer_slash_gate import ADMIN, _clean_state, _event, _runner  # _clean_state: autouse fixture


def _job_card(monkeypatch):
    from gateway.session_context import clear_session_vars, set_session_vars
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry

    runner = _runner({})
    key = runner._session_key_for_source(_event(ADMIN, "").source)
    tokens = set_session_vars(platform="telegram", chat_type="dm", user_id=ADMIN, user_name="Req", session_key=key)
    try:
        entry = _ApprovalEntry({"command": "<cronjob_manage>", "description": "Schedule these 2 jobs", "kind": "schedule",
                                "request_id": "r1", "jobs": [{"index": 1, "name": "Online check-in", "summary": "a"},
                                                             {"index": 2, "name": "Pack", "summary": "b"}]})
    finally:
        clear_session_vars(tokens)
    entry.card_deny_only = False
    gate._gateway_queues.setdefault(key, []).append(entry)
    monkeypatch.setattr(runner, "_deliver_approval_confirmation", lambda _e, text, _k: asyncio.sleep(0, text))
    return runner, entry


def test_typed_approve_names_every_job_it_keeps(monkeypatch):
    runner, entry = _job_card(monkeypatch)
    reply = asyncio.run(runner._handle_approve_command(_event(ADMIN, "/approve")))
    assert entry.result == "once" and getattr(entry, "include", None) is None, entry.result
    assert 'Kept all 2 jobs: "Online check-in", "Pack".' in reply and "Command" not in reply, reply


@pytest.mark.parametrize("typed", ["/deny", "/deny not this week"])
def test_typed_deny_of_a_job_card_says_nothing_was_saved(monkeypatch, typed):
    runner, entry = _job_card(monkeypatch)
    reply = asyncio.run(runner._handle_deny_command(_event(ADMIN, typed)))
    assert entry.result == "deny" and "nothing was saved" in reply and "Command" not in reply, reply
    assert ("not this week" in reply) is (typed != "/deny")


@pytest.mark.parametrize("jobs", [None, []])
def test_typed_approve_of_a_command_card_adds_no_job_line(monkeypatch, jobs):
    from tests.gateway.test_approval_answer_slash_gate import _raise_approval
    runner = _runner({})
    key = runner._session_key_for_source(_event(ADMIN, "").source)
    entry = _raise_approval(key, "telegram")
    if jobs is not None:
        entry.data["jobs"] = jobs
    monkeypatch.setattr(runner, "_deliver_approval_confirmation", lambda _e, text, _k: asyncio.sleep(0, text))
    reply = asyncio.run(runner._handle_approve_command(_event(ADMIN, "/approve")))
    assert entry.result == "once" and "Kept all" not in reply


@pytest.mark.parametrize("typed, include, shown", [
    ("/approve 2", [2], 'Kept 1 of 2 jobs: "Pack".'),
    ("/approve 1,2", [1, 2], 'Kept all 2 jobs: "Online check-in", "Pack".'),
])
def test_typed_approve_with_numbers_keeps_only_those_jobs(monkeypatch, typed, include, shown):
    """A messaging chat has no checkboxes: ``/approve 2`` keeps job 2 of the card and says so."""
    runner, entry = _job_card(monkeypatch)
    reply = asyncio.run(runner._handle_approve_command(_event(ADMIN, typed)))
    assert entry.result == "once" and entry.include == include, (entry.result, getattr(entry, "include", None))
    assert shown in reply, reply


def test_typed_approve_naming_a_job_the_card_lacks_answers_nothing(monkeypatch):
    runner, entry = _job_card(monkeypatch)
    reply = asyncio.run(runner._handle_approve_command(_event(ADMIN, "/approve 3")))
    assert entry.result is None and "3" in reply, reply
