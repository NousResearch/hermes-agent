"""One schedule card per TURN for the jobs the model proposed (tools/cronjob_turn_proposals.py).

A model that proposes its jobs one per tool round (Sonnet did, on a trip plus a deadline) used to get
a card per round. Driven through the real ``AIAgent.run_conversation`` against an in-process provider:
the proposed creates are collected, ONE card lists them all when the turn ends, the ticked ones are
saved, and the model hears the answer at its next turn boundary, on the user-message channel.
"""

from __future__ import annotations

import json
import threading
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

from approval import schedule_card
from tests.agent.test_api_content_sidecar import _MockHandler, _tc_resp, _text_resp


class _Provider(_MockHandler):  # the sidecar suite's provider: JSON or SSE, one queued reply per POST
    requests: list = []
    replies: list = []

    def do_POST(self):
        type(self).captured_requests, type(self).response_queue = type(self).requests, type(self).replies
        super().do_POST()


def _create(call_id: str, name: str, schedule: str) -> dict:
    args = {"action": "create", "name": name, "schedule": schedule, "prompt": f"Remind the user: {name}."}
    reply = _tc_resp("cronjob_manage", json.dumps(args))
    reply["choices"][0]["message"]["tool_calls"][0]["id"] = call_id
    return reply


class _Kept(str):
    def __new__(cls, value, include):
        obj = super().__new__(cls, value)
        obj.include = include
        return obj


@pytest.fixture()
def chat(tmp_path, monkeypatch):
    from approval import smart
    from cron import jobs
    from tools import terminal_tool
    for name in ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_CRON_SESSION", "HERMES_SESSION_PLATFORM",
                 "HERMES_SINGLE_QUERY_SESSION", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(smart, "smart_job_review", lambda request, job: "escalate")  # proposed, not asked-for
    monkeypatch.setattr("cron.routine_offer.routine_offer_enabled", lambda: True)  # this machine drew "on"
    monkeypatch.setattr("cron.routine_offer._states", {})
    _Provider.requests, _Provider.replies = [], []
    srv = HTTPServer(("127.0.0.1", 0), _Provider)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cards = []

    def callback(command, description, *, kind="command", jobs=None, **_):
        cards.append([job["name"] for job in jobs or []] or [description.split('"')[1]])
        return _Kept("once", [1])  # keep the first job only
    terminal_tool.set_approval_callback(callback)
    from run_agent import AIAgent
    agent = AIAgent(api_key="k", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1", provider="openai-compat",
                    model="test-model", max_iterations=10, enabled_toolsets=["cronjob"], quiet_mode=True,
                    skip_context_files=True, skip_memory=True, save_trajectories=False, platform="cli",
                    session_id="sess-proposals")
    agent.valid_tool_names = {"cronjob_manage"}
    try:
        with jobs.use_cron_store(tmp_path), patch("hermes_cli.plugins.invoke_hook", return_value=[]):
            yield agent, cards, jobs
    finally:
        terminal_tool.set_approval_callback(None)
        srv.shutdown()


def test_jobs_proposed_across_rounds_share_one_card_at_turn_end_and_the_answer_reaches_the_next_turn(chat):
    agent, cards, jobs = chat
    _Provider.replies += [_create("c1", "Online check-in", "in 20h"), _create("c2", "Tax return due", "in 50h"),
                          _text_resp("I suggested two reminders.")]
    result = agent.run_conversation("I fly to Lisbon Thursday and my tax return is due Friday.",
                                    conversation_history=[], task_id="t")
    assert cards == [["Online check-in", "Tax return due"]]  # one card, at turn end, listing both
    tool_results = [json.loads(m["content"]) for m in result["messages"] if m.get("role") == "tool"]
    assert [r.get("proposed") for r in tool_results] == [True, True]  # neither was scheduled mid-turn
    assert [job["name"] for job in jobs.load_jobs()] == ["Online check-in"]  # only the ticked one saved

    _Provider.replies += [_text_resp("noted")]
    agent.run_conversation("thanks", conversation_history=result["messages"], task_id="t")
    sent = [m for m in _Provider.requests[-1]["messages"] if m["role"] == "user"][-1]["content"]
    assert 'saved "Online check-in"' in sent and 'left out "Tax return due"' in sent
    assert all("[Schedule]" not in str(m.get("content")) for m in result["messages"])


def test_an_interrupted_turn_shows_no_card_drops_its_proposals_and_says_so(chat):
    from tools import cronjob_turn_proposals as turn
    from cron.session_notes import pop_session_notes
    agent, cards, jobs = chat
    with turn.turn_job_proposals(agent) as proposals:
        assert turn.defer({"action": "create"}, {"name": "Pack for Lisbon"})
        proposals.result = {"interrupted": True, "completed": False}
    assert cards == [] and jobs.load_jobs() == []
    note = pop_session_notes("sess-proposals")
    assert "interrupted" in note and '"Pack for Lisbon"' in note and "nothing was saved" in note


def test_undo_tells_the_chat_that_saved_the_job_at_its_next_turn(tmp_path, monkeypatch):
    """Desktop's Undo removes through the dashboard API with the chat's session id; that chat's next
    turn learns the job is gone instead of claiming it is still scheduled."""
    from cron import jobs
    from cron.session_notes import pop_session_notes
    from hermes_cli.web_routers import cron as router
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job(prompt="Call the bank.", schedule="in 3h", name="Call the bank")
    monkeypatch.setattr(router, "_job_profile", lambda job_id, profile, exact=False: "default")
    monkeypatch.setattr(router, "_cron_profile_home", lambda profile: ("default", tmp_path))
    monkeypatch.setattr(router, "_call_cron_for_profile",
                        lambda profile, name, *a: getattr(jobs, name)(*a) if name == "get_job" else None)

    def remove(profile, name, job_id):
        with jobs.use_cron_store(tmp_path):
            return jobs.remove_job(job_id)
    monkeypatch.setattr(router, "_mutate_cron_for_profile", remove)
    monkeypatch.setattr("hermes_cli.web_server_cron._cron_store_scope", lambda home: jobs.use_cron_store(Path(home)))
    with jobs.use_cron_store(tmp_path):
        assert router._delete_cron_job_sync(job["id"], None, "sess-desktop") == {"ok": True}
        assert pop_session_notes("sess-desktop") == (
            '[Schedule] The user removed "Call the bank" with Undo; it is no longer scheduled.')
        assert jobs.load_jobs() == []


def test_a_kept_job_its_scheduler_refused_still_counts_as_saved(chat, monkeypatch):
    """Greptile: an external scheduler can refuse a job create already stored (``job_saved``); the note
    must not call it unsaved, or the model re-creates a duplicate."""
    from tools import cronjob_tools, cronjob_turn_proposals as turn
    from cron.session_notes import pop_session_notes
    agent, _cards, _jobs = chat
    monkeypatch.setattr(cronjob_tools, "_cronjob_handler", lambda args: json.dumps(
        {"success": False, "job_saved": True, "job_id": "abc123abc123", "error": "provider refused"}))
    with turn.turn_job_proposals(agent) as proposals:
        turn.defer({"action": "create"}, {"name": "Check-in", "next_run_at": None})
        proposals.result = {"completed": True}
    note = pop_session_notes("sess-proposals")
    assert 'saved "Check-in"' in note and "not saved" not in note


_SAVED = {"success": True, "job_id": "abc123abc123"}
_UNREGISTERED = {"success": False, "job_saved": True, "job_id": "abc123abc123", "error": "provider refused"}


@pytest.mark.parametrize("kept, results, line", [
    ([1], [_SAVED], 'Saved: "A" · Left out: "B", "C"'),
    ([1, 2, 3], [_SAVED, _UNREGISTERED, {"success": False, "error": "refused"}],
     'Saved: "A" · Saved, but the scheduler has not accepted it yet (pause and resume it to retry): "B" · '
     'Could not be saved (its first run passed, or it was refused): "C"'),
    (None, [], 'Nothing was saved: "A", "B", "C"'),
])
def test_the_chat_is_told_at_once_what_each_save_returned(chat, monkeypatch, kept, results, line):
    """The tool rows only say "Proposed": the turn's own chat hears what was really saved, without a model
    call, and a job whose save was refused or left unregistered is never called plainly saved."""
    from cron.session_notes import pop_session_notes
    from tools import cronjob_tools, cronjob_turn_proposals as turn, terminal_tool
    agent, _cards, _jobs = chat
    shown, replies = [], iter(results)
    agent.status_callback = lambda kind, text: shown.append((kind, str(text)))
    terminal_tool.set_approval_callback(lambda *a, **k: _Kept("once", kept) if kept else "deny")
    monkeypatch.setattr(cronjob_tools, "_cronjob_handler", lambda args: json.dumps(next(replies)))
    with turn.turn_job_proposals(agent) as proposals:
        for name in "ABC":
            turn.defer({"action": "create"}, {"name": name, "next_run_at": None})
        proposals.result = {"completed": True}
    assert shown == [("schedule_outcome", line)]
    assert not any("messages" in request for request in _Provider.requests)
    assert ".." not in pop_session_notes("sess-proposals")


def test_note_rewrite_failure_leaves_the_note_for_retry_without_blocking_chat(chat, caplog):
    from agent.turn_context import consume_cron_session_notes
    from cron.session_notes import _path, add_session_note

    agent, _, _ = chat
    add_session_note(agent.session_id, "saved the reminder")
    add_session_note("another-chat", "different reminder")
    blocked = _path().with_suffix(".tmp")
    blocked.mkdir()  # real write failure, including on privileged test runners
    try:
        assert consume_cron_session_notes(agent) == ""
        assert "cron session note" in caplog.text.lower()
    finally:
        blocked.rmdir()
    assert consume_cron_session_notes(agent) == "saved the reminder"
    assert consume_cron_session_notes(agent) == ""
    assert consume_cron_session_notes(agent, "another-chat") == "different reminder"


def test_notes_queued_before_a_session_rotation_still_reach_the_next_turn(chat):
    """Greptile: turn-start compression can rotate the session id before the notes are read."""
    from agent.turn_context import consume_cron_session_notes
    from cron.session_notes import add_session_note
    agent, _cards, _jobs = chat
    add_session_note("sess-before-rotation", "[Schedule] The user removed \"Call the bank\" with Undo.")
    assert "Call the bank" in consume_cron_session_notes(agent, "sess-before-rotation")
    assert consume_cron_session_notes(agent, "sess-before-rotation") == ""


def _propose_in_a_turn(agent, schedule="in 3h", on_card=None):
    """One proposed create inside a turn, through the real tool: deferred to the turn-end card."""
    from tools import cronjob_turn_proposals as turn
    from tools.registry import registry
    with turn.turn_job_proposals(agent) as proposals:
        result = json.loads(registry.dispatch("cronjob_manage", {
            "action": "create", "name": "Leave for the airport", "schedule": schedule,
            "prompt": "Remind the user to leave."}))
        assert result.get("proposed") is True, result
        if on_card:
            on_card()
        proposals.result = {"completed": True}


def test_a_kept_relative_job_saves_the_run_its_card_showed_however_long_the_answer_took(chat, monkeypatch):
    """"in 3h" answered an hour later still fires when the card said, not three hours after the answer."""
    from tools import terminal_tool
    agent, _cards, jobs = chat
    shown = {}
    real_now = jobs._hermes_now

    def late(command, description, **_):
        shown["card"] = description
        monkeypatch.setattr(jobs, "_hermes_now", lambda: real_now() + __import__("datetime").timedelta(hours=1))
        return "once"
    terminal_tool.set_approval_callback(late)
    proposed_at = real_now()
    _propose_in_a_turn(agent)
    saved = jobs.load_jobs()[0]
    first = __import__("datetime").datetime.fromisoformat(saved["next_run_at"])
    assert abs((first - proposed_at).total_seconds() - 3 * 3600) < 60, (saved["next_run_at"], proposed_at)


@pytest.mark.parametrize("granted", [False, True])
def test_a_card_that_can_no_longer_be_shown_saves_nothing_unless_the_user_granted_new_jobs(chat, granted):
    """By the turn's end nobody may be able to answer (the chat went unattended). That is no answer: nothing
    is saved and the note never says the user answered. Only an "Always allow new jobs" grant keeps them."""
    from approval import gate
    from cron.session_notes import pop_session_notes
    agent, cards, jobs = chat

    def surface_lost():
        if granted:
            gate.approve_session(gate.get_current_session_key(), "cron_create")
        else:
            import os
            os.environ["HERMES_CRON_SESSION"] = "1"  # the gate's own "nobody can answer here"
    try:
        _propose_in_a_turn(agent, on_card=surface_lost)
    finally:
        __import__("os").environ.pop("HERMES_CRON_SESSION", None)
        gate.clear_session(gate.get_current_session_key())
    note = pop_session_notes("sess-proposals")
    assert cards == []
    assert [j["name"] for j in jobs.load_jobs()] == (["Leave for the airport"] if granted else [])
    assert "answered" not in note
    assert ("always allow new jobs" in note) is granted and ("Nothing you proposed was saved" in note) is not granted


def test_a_text_undo_tells_the_chat_that_saved_the_job(chat, monkeypatch):
    """``/cron remove <id>`` typed from the saved line's Undo (classic CLI and the gateway's /cron, one
    handler) reaches the chat that saved the job at its next turn, as Desktop's Undo button does."""
    from approval import smart
    from cron.session_notes import pop_session_notes
    from hermes_cli.cli_cron_lines import cron_command_lines
    from tools import cronjob_consent
    from tools.registry import registry
    agent, _cards, jobs = chat
    monkeypatch.setattr(smart, "smart_job_review", lambda request, job: "approve")
    monkeypatch.setattr(cronjob_consent, "turn_user_request", lambda: "remind me in 3h to call the bank")
    monkeypatch.setattr(cronjob_consent, "get_active_subagent_parent", lambda: agent)
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "create", "name": "Call the bank", "schedule": "in 3h", "prompt": "Call the bank."}))
    job_id = jobs.load_jobs()[0]["id"]
    assert f"Undo: /cron remove {job_id}" in json.dumps(result)
    cron_command_lines(f"remove {job_id}")
    assert jobs.load_jobs() == []
    assert pop_session_notes("sess-proposals") == (
        '[Schedule] The user removed "Call the bank" with Undo; it is no longer scheduled.')


def test_a_script_replaced_while_the_turn_end_card_waits_is_not_saved(chat, monkeypatch):
    """Review of e1e6ee1f, turn-end path: the card's code is captured when the card is drawn, and the replay
    refuses a job whose script changed since; the note says it was not saved."""
    import json as _json
    from hermes_constants import get_hermes_home
    from tools import terminal_tool
    from tools import cronjob_turn_proposals as turn
    from tools.registry import registry
    agent, _cards, jobs = chat
    (get_hermes_home() / "scripts").mkdir(parents=True, exist_ok=True)
    path = get_hermes_home() / "scripts" / "check.py"
    path.write_text("print(1)\n", encoding="utf-8")
    shown = []

    def swap(command, description, **_):
        shown.append(description)
        path.write_text("print(2)\n", encoding="utf-8")
        return "once"
    terminal_tool.set_approval_callback(swap)
    with turn.turn_job_proposals(agent) as proposals:
        result = _json.loads(registry.dispatch("cronjob_manage", {
            "action": "create", "name": "Check", "schedule": "every day at 9am", "prompt": "Check.",
            "script": "check.py"}))
        # A job that runs a script is asked on its own card at once (scripts are always shown): either way
        # the code is captured when its card is drawn and re-checked before the save.
        proposals.result = {"completed": True}
    assert shown and "print(1)" in shown[0]
    assert jobs.load_jobs() == [] and (result.get("proposed") or "changed after its card" in result["error"]), result


def test_a_turn_end_replay_refuses_a_job_whose_script_changed_since_its_card(cron_store_and_consent=None):
    """The turn-end replay's own check, direct: the shown record carries the code by content."""
    from tools import cronjob_consent as consent
    from tools import cronjob_turn_proposals as turn
    job = {"name": "x", "script": "/nonexistent/check.py"}
    shown = {**job, turn.SCRIPTS_SEEN: (("script", "/nonexistent/check.py", "0" * 64),)}
    token = turn._replaying.set(shown)
    try:
        with __import__("pytest").raises(consent.ScheduleDeclined):
            consent.NewJobConsent({})(dict(job))
    finally:
        turn._replaying.reset(token)


def _asked_reminder_turn(agent, monkeypatch, *, on_request=None, on_review=None, replies=1):
    """"Remind me in 3h", then the model's create, through a real turn whose review approves the ask.
    *on_request* runs while the first model request is in flight, *on_review* while the review runs."""
    from approval import smart
    hooks = [on_request] if on_request else []

    def do_post(self, _real=_Provider.do_POST):
        if hooks:
            hooks.pop()()
        _real(self)

    def review(request, job):
        if on_review:
            on_review()
        return "approve"
    monkeypatch.setattr(_Provider, "do_POST", do_post)
    monkeypatch.setattr(smart, "smart_job_review", review)
    _Provider.replies += [_create("c1", "Call the bank", "in 3h") for _ in range(replies)] + [_text_resp("done")]
    return agent.run_conversation("remind me in 3h to call the bank", conversation_history=[], task_id="t")


_RETRACTION = "never mind the reminder"


@pytest.mark.parametrize("arrives", ["before the turn's loop", "with the create", "during the review", "redirect"])
def test_a_message_sent_mid_turn_puts_an_asked_for_job_on_the_card(chat, monkeypatch, arrives):
    """The review reads only the turn's first message, so once the user adds another it cannot vouch for the
    ask. The job is neither saved silently nor declined: the card asks, and here the user keeps it."""
    agent, cards, jobs = chat
    hooks = {"with the create": {"on_request": lambda: agent.steer(_RETRACTION)},
             "during the review": {"on_review": lambda: agent.steer(_RETRACTION)},
             # The redirect cancels the request in flight; its reply is lost and the next one creates.
             "redirect": {"on_request": lambda: agent.redirect(_RETRACTION), "replies": 2}}.get(arrives)
    if hooks is None:  # the gateway hands a latched steer over before run_conversation starts
        assert agent.steer(_RETRACTION)
    result = _asked_reminder_turn(agent, monkeypatch, **(hooks or {}))
    assert any(_RETRACTION in str(m.get("content")) for m in result["messages"] if m["role"] == "user")
    assert cards == [["Call the bank"]]
    assert [job["name"] for job in jobs.load_jobs()] == ["Call the bank"]


@pytest.mark.parametrize("earlier", ["steered last turn", "system stop"])
def test_only_the_users_own_words_this_turn_cost_an_asked_for_job_its_quick_save(chat, monkeypatch, earlier):
    """A steer the previous turn already took, or a stop the user did not send, retracts nothing."""
    agent, cards, jobs = chat
    on_review = None
    if earlier == "steered last turn":
        _Provider.replies += [_text_resp("hi")]
        agent.steer("be brief")
        agent.run_conversation("hello", conversation_history=[], task_id="t")
        agent._drain_pending_steer()  # the surface took the hand-back
    else:
        def on_review():
            agent.interrupt(tool_reason="terminal batch timeout")
    _asked_reminder_turn(agent, monkeypatch, on_review=on_review)
    assert cards == [] and [job["name"] for job in jobs.load_jobs()] == ["Call the bank"]


_REPEAT = json.dumps({"name": "Inbox digest", "schedule": "every weekday at 8am",
                      "prompt": "Read the inbox and list what needs a reply."})
_TASK = "Go through ./inbox.txt and tell me what needs a reply."


def _finished_task(agent, monkeypatch, tmp_path, answer, task=_TASK, tools=("cronjob_manage", "read_file")):
    """A turn that reads a file and replies, then *answer* to Hermes' own "is this worth repeating?" question.
    Returns those questions."""
    questions = []
    (tmp_path / "inbox.txt").write_text("Sam: sign-off by 5pm?", encoding="utf-8")
    monkeypatch.setattr("agent.prompt_suggestion._on_local_server", lambda _agent: False)  # the provider is loopback
    monkeypatch.setattr("agent.side_question_request.ask_text_only",
                        lambda _capture, question, **_: questions.append(question) or (answer() if callable(answer) else answer))
    agent.valid_tool_names = set(tools)
    _Provider.replies[:] = [_tc_resp("read_file", json.dumps({"path": str(tmp_path / "inbox.txt")})),
                            _text_resp("Sam needs your sign-off.")]
    result = agent.run_conversation(task, conversation_history=[], task_id="t")
    assert result["final_response"] == "Sam needs your sign-off."
    return questions


@pytest.mark.parametrize("answer, saved, history_locked", [
    ("once", ["every weekday at 8am"], False), ("deny", [], False), ("once", ["every weekday at 8am"], True)])
def test_a_finished_task_worth_repeating_is_offered_once_and_saved_only_when_allowed(
        chat, monkeypatch, tmp_path, answer, saved, history_locked):
    from cron import suggestions
    from cron.routine_offer import _STATE_ATTR
    from tools import terminal_tool
    agent, _cards, jobs = chat
    shown, counted = [], []
    monkeypatch.setattr("hermes_cli.observability.shared_metrics_events.record_routine_offer",
                        lambda **row: counted.append((row["event"], row["surface"])))
    terminal_tool.set_approval_callback(
        lambda command, description, **card: shown.append((description, card.get("allow_permanent"), card["optional"])) or answer)
    if history_locked:  # another program holds suggestions.json: the allowed job is still saved
        monkeypatch.setattr(suggestions, "record_answer", lambda **_: (_ for _ in ()).throw(PermissionError("locked")))
    assert len(_finished_task(agent, monkeypatch, tmp_path, _REPEAT)) == 1
    assert len(shown) == 1 and "Inbox digest" in shown[0][0] and "it can use file" in shown[0][0]
    # It reaches beyond the chat: asked every time, no "always". A message typed over it still dismisses it.
    assert shown[0][1:] == (False, True)
    assert [job["schedule_display"] for job in jobs.load_jobs()] == saved
    assert counted == [("shown", "cli"), ("accepted" if saved else "declined", "cli")]
    if history_locked:
        return
    delattr(agent, _STATE_ATTR)  # the chat's agent was rebuilt: still one offer per chat, whatever the task
    assert _finished_task(agent, monkeypatch, tmp_path, _REPEAT, task="Check ./inbox.txt for invoices.") == []
    delattr(agent, _STATE_ATTR)
    agent.session_id = "sess-new-chat"  # the answer outlives the chat
    assert _finished_task(agent, monkeypatch, tmp_path, _REPEAT, task=_TASK.upper()) == []
    assert len(shown) == 1


def test_an_offer_allowed_after_a_language_switch_is_not_asked_again(chat, monkeypatch, tmp_path):
    """What the job can do is compared at the save, not how the card worded it."""
    from tools import terminal_tool
    agent, _cards, jobs = chat
    shown = []
    monkeypatch.setenv("HERMES_LANGUAGE", "zh")

    def allow(command, description, **_):
        shown.append(description)
        monkeypatch.setenv("HERMES_LANGUAGE", "de")
        return "once"
    terminal_tool.set_approval_callback(allow)
    _finished_task(agent, monkeypatch, tmp_path, _REPEAT)
    assert len(shown) == 1 and "注意：它可以使用 file" in shown[0]
    assert [job["name"] for job in jobs.load_jobs()] == ["Inbox digest"]


@pytest.mark.parametrize("target, value, answer, asked", [
    (None, None, "NONE", 1),  # one-off work: the model says so
    ("tools.cronjob_consent.suggestion_policy", lambda: "off", _REPEAT, 0),
    ("cron.routine_offer.routine_offer_enabled", lambda: False, _REPEAT, 0),
    ("platform", "cron", _REPEAT, 0),
    ("_delegate_depth", 1, _REPEAT, 0),
], ids=["one-off", "proactive off", "group off", "scheduled run", "subagent"])
def test_no_offer_for_one_off_work_or_where_nobody_wants_or_can_answer_one(
        chat, monkeypatch, tmp_path, target, value, answer, asked):
    import cron.routine_offer
    agent, cards, jobs = chat
    if target:
        monkeypatch.setattr(*((target, value) if "." in target else (agent, target, value)), raising=False)
    assert len(_finished_task(agent, monkeypatch, tmp_path, answer)) == asked
    assert cards == [] and jobs.load_jobs() == []


def test_no_question_without_the_schedule_tool_and_no_card_after_stop(chat, monkeypatch, tmp_path):
    agent, cards, jobs = chat
    assert _finished_task(agent, monkeypatch, tmp_path, _REPEAT, tools=["read_file"]) == []

    def stopped_while_asked():
        agent.interrupt(hard_cancel=True)
        return _REPEAT
    assert len(_finished_task(agent, monkeypatch, tmp_path, stopped_while_asked)) == 1
    assert cards == [] and jobs.load_jobs() == []
    # That Stop ended the offer, not the next message.
    _Provider.replies[:] = [_text_resp("Hello again.")]
    assert agent.run_conversation("hi", conversation_history=[], task_id="t")["final_response"] == "Hello again."


@pytest.mark.parametrize("card, counts", [
    ({"outcome": "timeout"}, ["shown"]),
    ({"outcome": "cancelled", "message": schedule_card.INPUT_CAME_FIRST}, []),  # a queued message came first
])
def test_an_unanswered_offer_is_not_a_refusal(chat, monkeypatch, tmp_path, card, counts):
    from cron import suggestions
    from tools import cronjob_consent as consent
    agent, _cards, jobs = chat
    counted = []
    monkeypatch.setattr("hermes_cli.observability.shared_metrics_events.record_routine_offer",
                        lambda **row: counted.append(row["event"]))
    monkeypatch.setattr(consent.schedule_card, "ask_schedule_card",
                        lambda **_: {"approved": False, **card})
    _finished_task(agent, monkeypatch, tmp_path, _REPEAT)
    assert counted == counts and jobs.load_jobs() == [] and suggestions.load_suggestions() == []


def test_an_offered_job_gets_the_tools_its_task_used_in_scripts_and_no_others():
    from cron.routine_offer import _called_tools, _job_toolsets, _toolsets

    def call(tool, **args):
        return {"role": "assistant", "tool_calls": [{"function": {"name": tool, "arguments": json.dumps(args)}}]}
    script = "from hermes_tools import read_file\nprint(read_file('inbox.txt'))"
    names = _called_tools([call("execute_code", code=script), {"role": "user", "content": "[note]"},
                           call("tool_call", name="web_search", arguments={"query": "x"})])
    assert names == ["execute_code", "read_file", "web_search"]
    assert {"file", "code_execution"} <= set(_job_toolsets(_toolsets(names)))
    assert "no_mcp" in _job_toolsets({"connections"})  # an app connection is no MCP server
