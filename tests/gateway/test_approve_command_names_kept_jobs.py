"""A typed ``/approve`` / ``/deny`` on a job card answers about the job, not a command: ``/approve`` keeps
every job of a batched card (it has no ticks) and names them, since a Desktop viewer may have unticked
rows; ``/deny`` says nothing was saved (GottZ r2 2.7)."""

import asyncio

import pytest

from tests.gateway.test_approval_answer_slash_gate import ADMIN, _clean_state, _event, _runner  # _clean_state: autouse fixture


def _job_card(monkeypatch, request_id="r1", jobs=None):
    from gateway.session_context import clear_session_vars, set_session_vars
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry

    runner = _runner({})
    key = runner._session_key_for_source(_event(ADMIN, "").source)
    tokens = set_session_vars(platform="telegram", chat_type="dm", user_id=ADMIN, user_name="Req", session_key=key)
    try:
        entry = _ApprovalEntry({"command": "<cronjob_manage>", "description": "Schedule these 2 jobs", "kind": "schedule",
                                "request_id": request_id,
                                "jobs": jobs or [{"index": 1, "name": "Online check-in", "summary": "a"},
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


def test_typed_approve_with_numbers_refuses_while_two_job_cards_wait(monkeypatch):
    """BearHuddleston P2: ``/approve all 3`` applied job 3 to every card, settling a 2-job card with none."""
    runner, first = _job_card(monkeypatch)
    _r, second = _job_card(monkeypatch, "r2", [{"index": i, "name": f"B{i}", "summary": "x"} for i in range(1, 5)])
    for typed in ("/approve 3", "/approve all 3"):  # the oldest card lacks job 3; numbers never answer "all"
        reply = asyncio.run(runner._handle_approve_command(_event(ADMIN, typed)))
        assert first.result is None and second.result is None and "nothing was answered" in reply, (typed, reply)


@pytest.mark.parametrize("answer", [{"include": ["1", "3"]}, {"include": "1,3"}, {"include": [True]}])
def test_a_malformed_job_selection_from_an_app_is_refused_not_guessed(answer):
    """BearHuddleston P2: ``["1", "3"]`` read as "keep none" and ``"1,3"`` as "keep every job"."""
    from tui_gateway.contracts.approval_answer import approval_answer
    with pytest.raises(ValueError):
        approval_answer(answer)
    assert approval_answer({}) == {} and approval_answer({"include": []}) == {"include": []}


def test_an_app_answer_naming_a_job_the_card_lacks_settles_nothing(monkeypatch):
    from approval import gate
    from tui_gateway.contracts.approval_answer import resolve_checked
    runner, entry = _job_card(monkeypatch)
    key = runner._session_key_for_source(_event(ADMIN, "").source)
    with pytest.raises(ValueError):
        resolve_checked(gate, key, "once", request_id="r1", include=[1, 3])
    assert entry.result is None
    assert resolve_checked(gate, key, "once", request_id="r1", include=[2]) == 1 and entry.include == [2]


@pytest.mark.parametrize("typed", ["/approve 1-2", "/approve -1", "/approve 1,x", "/approve all 2", "/approve 2,,",
                                   "/approve 2,"])
def test_a_malformed_or_all_wide_job_selection_answers_nothing(monkeypatch, typed):
    """Review of 8c316c53: ``1-2`` read as no numbers and so approved every job; ``1,x`` kept job 1."""
    runner, entry = _job_card(monkeypatch)
    reply = asyncio.run(runner._handle_approve_command(_event(ADMIN, typed)))
    if typed == "/approve 2,":  # a trailing comma is still job 2
        assert entry.result == "once" and entry.include == [2], reply
    else:
        assert entry.result is None and "nothing was answered" in reply, reply


def test_an_app_selection_is_checked_and_settled_on_the_same_card(monkeypatch):
    """Review of 8c316c53: the oldest card was checked, then "the oldest" was resolved again; and a
    selection with ``all`` answered every card with one card's numbers."""
    from approval import gate
    from tui_gateway.contracts.approval_answer import resolve_checked
    runner, first = _job_card(monkeypatch)
    _r, second = _job_card(monkeypatch, "r2", [{"index": i, "name": f"B{i}", "summary": "x"} for i in range(1, 5)])
    key = runner._session_key_for_source(_event(ADMIN, "").source)
    with pytest.raises(ValueError):
        resolve_checked(gate, key, "once", resolve_all=True, include=[1])
    assert first.result is None and second.result is None
    real = gate.resolve_gateway_approval
    seen = []
    monkeypatch.setattr(gate, "resolve_gateway_approval", lambda *a, **k: seen.append(k.get("request_id")) or real(*a, **k))
    assert resolve_checked(gate, key, "once", include=[2]) == 1  # no request id: the oldest, pinned by its id
    assert seen == ["r1"] and first.include == [2] and second.result is None


@pytest.mark.parametrize("typed", ["/approve none", "/approve one", "/approve first", "/approve 1 and 2"])
def test_a_word_that_is_no_choice_selects_no_job_on_a_batched_card(monkeypatch, typed):
    """Review of e1e6ee1f: ``/approve none`` and ``/approve one`` kept every job. On a batched job card the
    grammar is closed: a word that is neither a choice, ``all`` nor job numbers answers nothing."""
    runner, entry = _job_card(monkeypatch)
    reply = asyncio.run(runner._handle_approve_command(_event(ADMIN, typed)))
    assert entry.result is None and "nothing was answered" in reply, reply


@pytest.mark.parametrize("typed, include", [("/approve", None), ("/approve session", None), ("/approve 2", [2])])
def test_bare_and_valid_approvals_of_a_batched_card_still_answer(monkeypatch, typed, include):
    runner, entry = _job_card(monkeypatch)
    asyncio.run(runner._handle_approve_command(_event(ADMIN, typed)))
    assert entry.result in {"once", "session"} and entry.include == include


def test_a_command_approval_keeps_its_open_grammar(monkeypatch):
    """Unrelated approval types are unchanged: ``/approve please`` on a command card still approves it."""
    runner, entry = _job_card(monkeypatch)
    entry.data.pop("jobs")
    entry.data["kind"] = "command"
    asyncio.run(runner._handle_approve_command(_event(ADMIN, "/approve please")))
    assert entry.result == "once"
