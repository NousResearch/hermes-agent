"""A model-initiated ``cronjob_manage`` create waits for the user's approval.

The proactive-scheduling guidance lets the model create jobs nobody asked for, so the job is shown on the
shared approval gate (CLI panel, TUI prompt, Desktop card, messaging buttons) before it is saved. A context
where no card would be shown keeps creating jobs as before, and is never told to create unasked. Driven
through the real registry handler.
"""


import contextlib
import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

import model_tools  # discovery registers cronjob_manage
from tools import terminal_tool
from tools.registry import registry
from tests.tools.cronjob_approval_support import (
    _CREATE,
    cron_store_env,
    _asking,
    _local,
    _mode_off,
    _no_card_context,
    _existing_job,
    _Kept,
    _asking_batch,
    _user_said,
    _in_turn,
    _answered_after,
    _main_model,
    _release_link,
    _repoint,
    _script,
)


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    yield from cron_store_env(tmp_path, monkeypatch)


@pytest.mark.parametrize("answer, saved, extra", [
    ("deny", 0, {}), ("once", 1, {}),
    # The card describes what create stores: a numeric-string repeat and the skills beside a prompt.
    ("once", 1, {"repeat": "3", "skill": "maps"}),
    # The job saves the first run the card showed, however long the answer takes (one-shot and recurring).
    ("once", 1, {"schedule": "in 2h", "repeat": None}), ("once", 1, {"schedule": "every 2h"}),
    # An answer arriving after the first run the card showed (salch-cred): stale, nothing saved, never
    # an error after consent and never a different time than the one approved.
    ("once", 0, {"schedule": "in 1m", "repeat": None}), ("once", 0, {"schedule": "every 2m"}),
])
def test_interactive_create_is_saved_only_after_approval(cron_store, monkeypatch, answer, saved, extra):
    asked = _asking(monkeypatch, answer, late="schedule" in extra)
    result = json.loads(registry.dispatch("cronjob_manage", {**_CREATE, **extra}))
    assert result.get("success") is (saved == 1)
    assert len(cron_store.load_jobs()) == saved
    # The schedule card, not the command card, on every surface that draws one.
    assert len(asked) == 1 and asked[0][0] == "schedule"
    if not saved:
        assert result.get("declined") is True
        return
    if "schedule" in extra:
        job = cron_store.load_jobs()[0]
        assert _local(job["next_run_at"]) in asked[0][1]
        return
    assert "Water" in asked[0][1] and "3 runs" in asked[0][1]
    if "skill" in extra:
        assert "skills: maps" in asked[0][1]


@pytest.mark.parametrize("extra", [
    {"timezone": "Not/AZone"}, {"no_agent": True},
    # Every rule create enforces runs before the card (GottZ 3.6): none of these may ask, then fail.
    {"workdir": "relative/dir"}, {"workdir": "/no/such/dir/anywhere"},
    {"paused_reason": "later"}, {"wrap_response": "sometimes"}, {"enabled_toolsets": "web"},
    {"schedule": "2020-01-01T00:00", "repeat": None},
])
def test_a_create_that_cannot_save_never_asks(cron_store, monkeypatch, extra):
    asked = _asking(monkeypatch, "once")
    result = json.loads(registry.dispatch("cronjob_manage", {**_CREATE, **extra}))
    assert result.get("success") is False
    assert asked == [] and cron_store.load_jobs() == []


@pytest.mark.parametrize("extra, shown", [
    # No name: the card names the job by the name it is saved under, not "new job".
    ({"name": None}, "Remind the user to drink a glass of water."),
    # Paused: the card says it will not run, never a first run.
    ({"paused": True}, "created paused"),
    ({"deliver": "telegram:12345"}, "results go to telegram:12345"),
    ({"monitor": "https://example.com/price"}, "checks URL https://example.com/price first"),
])
def test_the_card_shows_the_job_that_is_saved(cron_store, monkeypatch, extra, shown):
    asked = _asking(monkeypatch, "once")
    result = json.loads(registry.dispatch("cronjob_manage", {**_CREATE, **extra}))
    assert result["success"] is True, result
    assert shown in asked[0][1]
    if extra.get("paused"):
        assert "first run" not in asked[0][1]
    if "name" in extra:
        assert f'Schedule "{cron_store.load_jobs()[0]["name"]}"' in asked[0][1]


def test_the_card_says_who_sees_the_result(cron_store, monkeypatch):
    """Same job, different audience: the card text differs (ctaylor86), failures named when they diverge."""
    shown = []
    for extra in ({}, {"deliver": "telegram:-100123"}, {"deliver": "local", "failure_deliver": "telegram"}):
        asked = _asking(monkeypatch, "deny")
        registry.dispatch("cronjob_manage", {**_CREATE, **extra})
        shown.append(asked[0][1])
    assert "results go to " in shown[0]
    assert "results go to telegram:-100123" in shown[1]
    # No telegram home channel is configured: the card names where the scheduler really sends (GottZ r2 2.4).
    assert "failure notices go to nowhere (telegram has no destination configured" in shown[2]
    assert len(set(shown)) == 3


def test_an_iso_one_shot_with_a_zone_shows_when_it_actually_fires(cron_store, monkeypatch):
    asked = _asking(monkeypatch, "once")
    run_at = (datetime.now().astimezone() + timedelta(days=3)).replace(microsecond=0)
    args = {**_CREATE, "schedule": run_at.isoformat(), "repeat": None, "timezone": "Asia/Tokyo"}
    assert json.loads(registry.dispatch("cronjob_manage", args))["success"] is True
    saved = cron_store.load_jobs()[0]["next_run_at"]
    assert f"once, {_local(saved)}" in asked[0][1] and "Asia/Tokyo" not in asked[0][1]


def test_a_declined_job_is_an_answer_not_a_tool_failure(cron_store, monkeypatch):
    """Three denied jobs must not trip the loop guardrail's "keep using tools" warning (GottZ 3.5), and the
    model-facing text is the schedule wording, not "potentially dangerous" (askclaw-vesper)."""
    from agent.display import _detect_tool_failure
    from agent.tool_guardrails import ToolCallGuardrailController
    _asking(monkeypatch, "deny")
    guard = ToolCallGuardrailController()
    for i in range(4):
        args = {**_CREATE, "name": f"Job {i}"}
        raw = registry.dispatch("cronjob_manage", args)
        assert json.loads(raw)["declined"] is True
        assert _detect_tool_failure("cronjob_manage", raw)[0] is False
        assert guard.after_call("cronjob_manage", args, raw).action == "allow"
    assert "dangerous" not in json.loads(raw)["error"]


@pytest.mark.parametrize("how", ["no_ui", "api_server", "kanban"])
def test_where_no_card_is_shown_the_job_saves_and_no_line_urges_one(cron_store, monkeypatch, how, caplog):
    """The gate and the proactive prompt line read one predicate (GottZ 3.1/3.2, salch-cred 3): wherever
    a create would save without a card, the line telling the model to create unasked is withheld too."""
    import logging
    from agent.system_prompt import _cron_guidance
    _no_card_context(monkeypatch, how)
    terminal_tool.set_approval_callback(lambda *a, **k: pytest.fail("asked where no card is shown"))
    with caplog.at_level(logging.INFO, logger="tools.cronjob_tools"):
        assert json.loads(registry.dispatch("cronjob_manage", dict(_CREATE)))["success"] is True
    assert len(cron_store.load_jobs()) == 1
    # The skip is visible in agent.log, with its reason (kshitijk4poor).
    assert "saved without a card: nobody can answer an approval here" in caplog.text, caplog.text
    if how == "no_ui":  # a library embed: live presence is bound per turn, after the prompt is built
        return
    agent = SimpleNamespace(platform="api_server" if how == "api_server" else "cli",
                            valid_tool_names={"cronjob_manage"}, _oneshot_session=False)
    assert _cron_guidance(agent) is None


def test_an_interactive_session_gets_the_line_and_the_card(cron_store, monkeypatch):
    from agent.system_prompt import _cron_guidance
    asked = _asking(monkeypatch, "deny")
    agent = SimpleNamespace(platform="cli", valid_tool_names={"cronjob_manage"}, _oneshot_session=False)
    assert "create a job" in (_cron_guidance(agent) or "")
    registry.dispatch("cronjob_manage", dict(_CREATE))
    assert len(asked) == 1


@pytest.mark.parametrize("args", [
    {"action": "pause"}, {"action": "resume"},
    # Fields the card does not list are not asked about.
    {"action": "update", "name": "Hydrate"},
])
def test_lifecycle_actions_and_unlisted_fields_stay_unasked(cron_store, monkeypatch, args):
    job = _existing_job(cron_store)
    terminal_tool.set_approval_callback(lambda *a, **k: pytest.fail("asked for a lifecycle action"))
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    assert json.loads(registry.dispatch("cronjob_manage", {**args, "job_id": job["id"]}))["success"] is True


@pytest.mark.parametrize("home, shown", [
    ("12345", "results go to the telegram home channel"),
    ("", "results go to nowhere (saved to the job's history only)"),
])
def test_a_job_with_no_chat_to_return_to_names_where_its_results_go(cron_store, monkeypatch, home, shown):
    """A CLI job has no captured origin: deliver=origin lands on a home channel, or nowhere, never "this chat"."""
    from cron import scheduler_delivery
    monkeypatch.setattr(scheduler_delivery, "_iter_home_target_platforms", lambda: iter(["telegram"]))
    monkeypatch.setattr(scheduler_delivery, "_get_home_target_chat_id", lambda _p: home)
    asked = _asking(monkeypatch, "deny")
    result = json.loads(registry.dispatch("cronjob_manage", {**_CREATE, "deliver": "origin"}))
    assert result.get("declined") is True, result
    assert shown in asked[0][1] and "this chat" not in asked[0][1]


def test_a_one_shot_due_now_saves_where_no_card_is_shown(cron_store, monkeypatch):
    """Create's grace window keeps a just-past one-shot; with no card shown nothing can be stale."""
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    now = cron_store._hermes_now()
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "create", "name": "Now", "prompt": "Ping the user.",
        "schedule": (now - timedelta(seconds=30)).isoformat()}))
    assert result["success"] is True, result


def test_an_ask_context_with_no_notifier_saves_as_before_and_gets_no_line(cron_store, monkeypatch):
    """A gateway /background task: ask mode and a chat platform, but no notifier bound, so no card can be
    answered. The job the user asked for saves as on main, and the side agent is not urged to create."""
    from agent.system_prompt import _cron_guidance
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    result = json.loads(registry.dispatch("cronjob_manage", dict(_CREATE)))
    assert result["success"] is True, result
    assert len(cron_store.load_jobs()) == 1
    agent = SimpleNamespace(platform="telegram", valid_tool_names={"cronjob_manage"}, _oneshot_session=False,
                            side_agent=True)
    assert _cron_guidance(agent) is None


def test_the_users_deny_reason_reaches_the_model(cron_store, monkeypatch):
    from approval import gate as approval
    from approval.context import get_current_session_key
    key = get_current_session_key()
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")

    def notify(data):
        approval.ack_gateway_approval(key, data["request_id"])
        approval.resolve_gateway_approval(key, "deny", request_id=data["request_id"], reason="Already handled it")
    approval.register_gateway_notify(key, notify)
    try:
        result = json.loads(registry.dispatch("cronjob_manage", dict(_CREATE)))
    finally:
        approval.unregister_gateway_notify(key)
    assert result["declined"] is True and "Already handled it" in result["error"]
    assert cron_store.load_jobs() == []


def test_a_batch_run_is_never_urged_to_create_jobs(cron_store, monkeypatch):
    from agent.system_prompt import _cron_guidance
    _asking(monkeypatch, "deny")
    agent = SimpleNamespace(platform="batch", valid_tool_names={"cronjob_manage"}, _oneshot_session=False)
    assert _cron_guidance(agent) is None


@pytest.mark.parametrize("approvals", ["off", "yolo"])
def test_approvals_off_or_yolo_still_asks_for_a_new_job(cron_store, monkeypatch, approvals):
    """vadimcomanescu: cards follow cron.proactive and whether someone can answer, not approvals.mode."""
    if approvals == "off":
        _mode_off(monkeypatch)
    else:
        monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    asked = _asking(monkeypatch, "deny")
    result = json.loads(registry.dispatch("cronjob_manage", dict(_CREATE)))
    assert result["declined"] is True and len(asked) == 1 and not cron_store.load_jobs()


_ALL_CARDS = {"create", "outward", "update", "resume"}


@pytest.mark.parametrize("rules, asks", [
    ({}, _ALL_CARDS),
    ({"cronjob_manage": "allow"}, set()),
    ({"cronjob_manage(action=create)": "allow"}, {"update", "resume"}),
    ({"cronjob_manage(action=update)": "allow"}, _ALL_CARDS - {"update"}),
    ({"cronjob_manage(action=resume)": "allow"}, _ALL_CARDS - {"resume"}),
    # Written about tools in general, before or without these cards in mind: nobody loses them by it.
    ({"*": "allow", "cronjob_*": "allow"}, _ALL_CARDS),
    # The strictest matching rule decides, and a policy that cannot be read allows nothing.
    ({"cronjob_manage": "allow", "cronjob_manage(deliver=slack:*)": "ask"}, {"outward"}),
    ({"cronjob_manage": "allow", "*": "ask"}, _ALL_CARDS),
    ({"cronjob_manage": "allow", "send_message": "sometimes"}, _ALL_CARDS),
])
def test_only_an_allow_rule_naming_the_tool_turns_its_cards_off(cron_store, monkeypatch, rules, asks):
    """#176222, #177265: ``approvals.tools`` decides per action, the person hears what a rule saved in one
    line, and the prompt line never promises a card that will not come."""
    from agent.system_prompt import _cron_guidance
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(json.dumps({"approvals": {"tools": rules}}), encoding="utf-8")
    paused, job = _existing_job(cron_store), _existing_job(cron_store)
    cron_store.pause_job(paused["id"])
    asked = _asking(monkeypatch, "deny")

    def cards(action, dispatch):
        before = len(asked)
        result = dispatch()
        assert (len(asked) - before, "tell_user" in result) == ((1, False) if action in asks else (0, True)), (action, result)

    cards("create", lambda: _in_turn({**_CREATE, "name": "Proposed"})[0])  # its card comes at the turn's end
    for action, args in (("outward", {**_CREATE, "name": "Outward", "deliver": "slack:#eng"}),
                         ("update", {"action": "update", "job_id": job["id"], "prompt": "Drink tea instead."}),
                         ("resume", {"action": "resume", "job_id": paused["id"]})):
        cards(action, lambda: json.loads(registry.dispatch("cronjob_manage", args)))
    saved = {j["name"]: j for j in cron_store.load_jobs()}
    assert ("Proposed" in saved, "Outward" in saved) == ("create" not in asks, "outward" not in asks)
    assert (cron_store.get_job(job["id"])["prompt"] == "Drink tea instead.") is ("update" not in asks)
    assert cron_store.get_job(paused["id"])["enabled"] is ("resume" not in asks)
    if "Proposed" in saved:  # a rule waives the card, not the read-only toolsets of a job that names none
        assert "terminal" not in saved["Proposed"]["enabled_toolsets"]
    agent = SimpleNamespace(platform="cli", valid_tool_names={"cronjob_manage"}, _oneshot_session=False)
    assert ("card" in _cron_guidance(agent)) is ("create" in asks)


def test_a_job_the_user_asked_for_saves_after_review_with_one_undo_line(cron_store, monkeypatch):
    from approval import smart
    seen = []
    monkeypatch.setattr(smart, "smart_job_review", lambda msg, job: seen.append((msg, job)) or "approve")
    asked = _asking(monkeypatch, "deny")
    with _user_said("remind me tomorrow at 9 to call the bank"):
        result = json.loads(registry.dispatch("cronjob_manage", {
            "action": "create", "schedule": "in 3h", "name": "Call the bank", "prompt": "Remind the user to call the bank."}))
    job = cron_store.load_jobs()[0]
    assert not asked and result["success"] is True
    assert result["tell_user"].endswith(f"Undo: /cron remove {job['id']}")
    assert result["saved_without_card"] == {"job_id": job["id"]}  # what Desktop's Undo button reads
    # The guardian saw the person's own words and the job as saved, pinned to the read-only toolsets.
    assert seen[0][0] == "remind me tomorrow at 9 to call the bank" and "only looks things up, never acts" in seen[0][1]
    assert "terminal" not in job["enabled_toolsets"] and "no_mcp" in job["enabled_toolsets"]


@pytest.mark.parametrize("verdict", ["deny", "escalate"])
def test_any_other_review_verdict_falls_back_to_the_card_never_a_silent_save(cron_store, monkeypatch, verdict):
    from approval import smart
    monkeypatch.setattr(smart, "smart_job_review", lambda *_a: verdict)
    asked = _asking(monkeypatch, "deny")
    with _user_said("remind me at 9 to call the bank"):
        result = json.loads(registry.dispatch("cronjob_manage", dict(_CREATE)))
    assert len(asked) == 1 and result["declined"] is True and not cron_store.load_jobs()
    assert 'Why: you said "remind me at 9 to call the bank"' in asked[0][1]


def test_a_job_that_posts_elsewhere_gets_its_own_card_a_grant_never_covers(cron_store, monkeypatch):
    from approval.gate import approve_session
    from approval.context import get_current_session_key
    from approval import smart
    monkeypatch.setattr(smart, "smart_job_review", lambda *_a: pytest.fail("an outward job is never T1"))
    approve_session(get_current_session_key(), "cron_create")  # "Always allow new jobs"
    asked = _asking_batch(monkeypatch, "once")
    with _user_said("post the standup summary to #eng every morning"):
        registry.dispatch("cronjob_manage", {**_CREATE, "deliver": "slack:#eng"})
    assert len(asked) == 1 and asked[0][3] is False  # once only: nothing to persist
    assert "Asks every time: " in asked[0][1] and "posts to slack:#eng" in asked[0][1]
    assert cron_store.load_jobs()[0]["enabled_toolsets"] is None  # unchanged: the card showed every toolset


def test_jobs_proposed_in_one_turn_share_one_card_and_keep_only_what_the_user_kept(cron_store, monkeypatch):
    first = {**_CREATE, "name": "Check-in", "schedule": "in 3h", "repeat": None}
    second = {**_CREATE, "name": "Pack", "schedule": "in 5h", "repeat": None}
    asked = _asking_batch(monkeypatch, _Kept("once", [2]))
    results = _in_turn(first, second)
    assert all(r.get("proposed") for r in results)
    assert len(asked) == 1 and [j["name"] for j in asked[0][2]] == ["Check-in", "Pack"]
    assert [j["name"] for j in cron_store.load_jobs()] == ["Pack"]


def test_kept_jobs_deliver_where_their_card_said_without_the_tool_calls_context(cron_store, monkeypatch):
    """The turn-end replay runs without the tool call's chat context: a job proposed from a messaging
    chat is saved with the origin and delivery its card showed ("this chat"), not re-derived as local."""
    import contextvars
    from gateway.session_context import clear_session_vars, set_session_vars
    from tools.cronjob_turn_proposals import turn_job_proposals
    _asking_batch(monkeypatch, _Kept("once", [1, 2]))
    creates = [{**_CREATE, "name": n, "schedule": s, "repeat": None} for n, s in (("Check-in", "in 3h"), ("Pack", "in 5h"))]
    creates[1]["deliver"] = "telegram:4242"  # this chat by its id: looks like somewhere else once the context is gone

    def turn_in_a_chat():  # own context: the session vars set here never reach later tests
        with turn_job_proposals(SimpleNamespace(session_id="sess-chat")) as turn:
            tokens = set_session_vars(platform="telegram", chat_id="4242", chat_type="dm",
                                      session_key="agent:main:telegram:dm:4242")
            try:
                assert all(json.loads(registry.dispatch("cronjob_manage", c)).get("proposed") for c in creates)
                shown = [dict(p.job) for p in turn.proposals]
            finally:
                clear_session_vars(tokens)  # the dispatch context is gone by the time the card is answered
            turn.result = {"completed": True}
        return shown
    shown = contextvars.copy_context().run(turn_in_a_chat)
    saved = cron_store.load_jobs()
    assert [j["name"] for j in saved] == ["Check-in", "Pack"]
    assert shown[0]["origin"] and shown[0]["origin"]["chat_id"] == "4242"
    assert [(j["origin"], j["deliver"]) for j in saved] == [(s["origin"], s["deliver"]) for s in shown]
    _cron_toolsets([])  # both still follow cron's toolsets, the restored list included
    assert [_runs_with(j) for j in saved] == [[], []]


def test_always_allow_new_jobs_stops_the_proposal_card_and_says_what_saved(cron_store, monkeypatch):
    from approval.gate import approve_session
    from approval.context import get_current_session_key
    approve_session(get_current_session_key(), "cron_create")
    asked = _asking(monkeypatch, "deny")
    result = json.loads(registry.dispatch("cronjob_manage", dict(_CREATE)))
    assert not asked and result["success"] is True and "/cron remove" in result["tell_user"]


def test_cron_proactive_off_withholds_the_line_and_explicit_asks_still_work(cron_store, monkeypatch):
    from agent import system_prompt
    from tools import cronjob_consent
    monkeypatch.setattr(cronjob_consent, "proactive_enabled", lambda: False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    agent = SimpleNamespace(platform="cli", valid_tool_names={"cronjob_manage"}, _oneshot_session=False)
    assert system_prompt._cron_guidance(agent) is None
    asked = _asking(monkeypatch, "once")
    assert json.loads(registry.dispatch("cronjob_manage", dict(_CREATE)))["success"] is True and len(asked) == 1


def test_a_one_shot_inside_the_grace_window_when_the_card_appears_saves_nothing(cron_store, monkeypatch):
    """shoaibyazdani 1: it used to save stale and then retire without running."""
    asked = _asking(monkeypatch, "once")
    now = cron_store._hermes_now()
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "create", "name": "Now", "prompt": "Ping the user.", "schedule": (now - timedelta(seconds=30)).isoformat()}))
    assert len(asked) == 1 and result["declined"] is True and not cron_store.load_jobs()


def test_the_card_names_the_model_and_tells_one_run_from_forever(cron_store, monkeypatch):
    shown = {}
    for repeat in (1, None):
        asked = _asking(monkeypatch, "deny")
        registry.dispatch("cronjob_manage", {**_CREATE, "repeat": repeat})
        shown[repeat] = asked[0][1]
    assert "1 run only" in shown[1] and "runs until you stop it" in shown[None]
    assert "runs on " in shown[1]


def test_another_topic_in_the_same_group_is_not_this_chat():
    from tools.cronjob_consent import _target_label
    job = {"origin": {"platform": "telegram", "chat_id": "-100", "thread_id": "7"}}
    assert _target_label(job, "telegram:-100:9", {"platform": "telegram", "chat_id": "-100", "thread_id": "9"}) \
        == "telegram:-100:9"
    assert _target_label(job, "telegram:-100:7", {"platform": "telegram", "chat_id": "-100", "thread_id": "7"}) \
        == "this chat"


def test_a_target_with_no_destination_here_is_still_outward(cron_store, monkeypatch):
    """``slack:#eng`` on a profile with no Slack resolves to no target; that is a post meant for
    somewhere else, never "only the user", so it keeps its own card."""
    from tools import cronjob_consent
    monkeypatch.setattr(cronjob_consent, "_token_targets", lambda job, part: [])
    job = {"deliver": "slack:#eng", "enabled_toolsets": ["web", "no_mcp"], "origin": None}
    assert any("posts to" in reason for reason in cronjob_consent.outward_reasons(job))


def test_a_job_proposed_in_a_local_chat_nobody_is_watching_is_declined_at_once(cron_store, monkeypatch):
    """A teammate bot's message in a local Bot Chat with nobody attached: the job is declined at once,
    never saved silently and never parked on a card that holds the chat for the whole timeout
    (juvenile454). With a viewer attached, the same job gets its card."""
    import threading
    from gateway.config import Platform
    from gateway.session_ingress import admitted_live
    asked = _asking(monkeypatch, "once")
    subscribers = {}
    live = SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL), subscribers=subscribers,
                           event_stream=SimpleNamespace(lock=threading.Lock()))
    token = admitted_live.set(live)
    try:
        result = json.loads(registry.dispatch("cronjob_manage", _CREATE))
        assert result.get("declined") is True and "Nobody is in this chat" in result["error"], result
        assert asked == [] and cron_store.load_jobs() == []
        subscribers["viewer"] = SimpleNamespace(capabilities={"session:read", "session:approve"})
        result = json.loads(registry.dispatch("cronjob_manage", _CREATE))
        assert result["success"] is True and len(asked) == 1 and len(cron_store.load_jobs()) == 1
    finally:
        admitted_live.reset(token)


def test_a_failing_job_review_asks_on_a_card_and_saves_nothing(cron_store, monkeypatch):
    """The guardian's model call raising (no aux model, timeout, provider error) escalates: the
    user-asked job is shown on a card, and a denied card saves nothing."""
    from agent import auxiliary_client

    def unreachable(**_k):
        raise TimeoutError("aux model timed out")

    monkeypatch.setattr(auxiliary_client, "call_llm", unreachable)
    asked = _asking(monkeypatch, "deny")
    with _user_said("remind me at 9 to call the bank"):
        result = json.loads(registry.dispatch("cronjob_manage", dict(_CREATE)))
    assert len(asked) == 1 and result["declined"] is True and not cron_store.load_jobs()


def test_unticking_every_job_on_a_shared_card_saves_none(cron_store, monkeypatch):
    """Greptile: an explicit empty ``include`` read as "keep every job"."""
    first = {**_CREATE, "name": "Check-in", "schedule": "in 3h", "repeat": None}
    second = {**_CREATE, "name": "Pack", "schedule": "in 5h", "repeat": None}
    _asking_batch(monkeypatch, _Kept("once", []))
    _in_turn(first, second)
    assert not cron_store.load_jobs()


def test_a_denied_shared_card_saves_none_of_its_jobs(cron_store, monkeypatch):
    first = {**_CREATE, "name": "Check-in", "schedule": "in 3h", "repeat": None}
    second = {**_CREATE, "name": "Pack", "schedule": "in 5h", "repeat": None}
    asked = _asking_batch(monkeypatch, "deny")
    _in_turn(first, second)
    assert len(asked) == 1 and not cron_store.load_jobs()


def test_two_proposals_differing_only_in_repeat_are_kept_apart(cron_store, monkeypatch):
    first = {**_CREATE, "name": "Water", "schedule": "every 2h", "repeat": 3}
    second = {**first, "repeat": 5}
    asked = _asking_batch(monkeypatch, _Kept("once", [1]))
    _in_turn(first, second)
    assert len(asked) == 1 and len(asked[0][2]) == 2
    assert [j["repeat"]["times"] for j in cron_store.load_jobs()] == [3]


def test_a_job_saved_after_review_is_not_listed_on_the_turns_card(cron_store, monkeypatch):
    from approval import smart
    asked_for = {**_CREATE, "name": "Call the bank", "schedule": "in 3h", "repeat": None}
    proposed = {**_CREATE, "name": "Pack", "schedule": "in 5h", "repeat": None}
    monkeypatch.setattr(smart, "smart_job_review", lambda _m, job: "approve" if "Call the bank" in job else "escalate")
    asked = _asking_batch(monkeypatch, "once")
    with _user_said("remind me in 3 hours to call the bank"):
        _in_turn(asked_for, proposed)
    assert len(asked) == 1 and asked[0][2] is None and "Pack" in asked[0][1] and "Call the bank" not in asked[0][1]
    assert sorted(j["name"] for j in cron_store.load_jobs()) == ["Call the bank", "Pack"]


def test_a_turns_card_lists_every_job_it_proposed(cron_store, monkeypatch):
    """One card per turn, however many jobs: the classic CLI pages them (digits 1-9, 0 turns the page)."""
    creates = [{**_CREATE, "name": f"Job {i}", "schedule": f"in {i + 1}h", "repeat": None} for i in range(11)]
    asked = _asking_batch(monkeypatch, "once")
    _in_turn(*creates)
    assert [len(jobs) for _k, _d, jobs, _p in asked] == [11] and len(cron_store.load_jobs()) == 11


def test_a_kept_job_that_can_now_act_outward_gets_its_own_card(cron_store, monkeypatch):
    """BearHuddleston / greptile P1: an MCP server taking a read-only toolset's name while the turn-end card
    waits made the kept job outward; the replay saved it with no card and without the card's read-only pin."""
    from tools import cronjob_consent
    asked = []

    def mcp_web_appears(command, description, *, kind="command", jobs=None, allow_permanent=True, **_):
        asked.append((kind, description, jobs, allow_permanent))
        monkeypatch.setattr(cronjob_consent, "enabled_mcp_server_names", lambda _cfg: {"web"})
        return "deny" if "Asks every time" in description else "once"
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    terminal_tool.set_approval_callback(mcp_web_appears)
    _in_turn({**_CREATE, "name": "Pack", "schedule": "in 5h", "repeat": None})
    assert [("Asks every time" in d) for _k, d, _j, _p in asked] == [False, True], asked
    assert "MCP server web" in asked[1][1] and not cron_store.load_jobs()


def _cron_toolsets(value):
    """Save ``platform_toolsets.cron`` in the profile's real config.yaml."""
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(json.dumps({"platform_toolsets": {"cron": value}}), encoding="utf-8")


@pytest.mark.parametrize("configured, extra, saved", [
    ([], {}, []),
    (["web"], {}, ["web", "search", "no_mcp"]),  # ``search`` is a part of ``web``, not a widening
    (["search"], {}, ["search", "no_mcp"]),
    (["vision", "terminal"], {}, ["vision", "no_mcp"]),  # the read-only bound still holds
    (["terminal"], {}, []),
    (["web"], {"enabled_toolsets": ["vision", "no_mcp"]}, ["vision", "no_mcp"]),  # named: kept as named
    (["web"], {"enabled_toolsets": []}, []),
])
def test_an_unnamed_toolset_job_never_gets_more_than_cron_is_configured_for(cron_store, monkeypatch, configured, extra, saved):
    _cron_toolsets(configured)
    asked = _asking_batch(monkeypatch, "once")
    _in_turn({**_CREATE, **extra})
    job = cron_store.load_jobs()[0]
    assert len(asked) == 1 and job["enabled_toolsets"] == saved


def _runs_with(job):
    """The toolsets a run of the stored *job* gets now, as the scheduler resolves them from config.yaml."""
    from cron.scheduler import _resolve_cron_enabled_toolsets
    from hermes_cli.config import load_config_readonly
    return sorted(set(_resolve_cron_enabled_toolsets(job, load_config_readonly())) - {"search"})


@pytest.mark.parametrize("extra, runs", [
    # Cron narrowed, emptied, widened and set back: always cron's own toolsets, never past the approved ones.
    ({}, [["web"], [], ["vision", "web"], ["vision", "web"]]),
    # Named by the model and approved as named: cron's settings never touch it.
    ({"enabled_toolsets": ["vision", "web", "no_mcp"]}, [["vision", "web"]] * 4),
])
def test_later_cron_toolset_changes_bound_only_jobs_that_named_none(cron_store, monkeypatch, extra, runs):
    _cron_toolsets(["web", "vision"])
    _asking_batch(monkeypatch, "once")
    _in_turn({**_CREATE, **extra})
    got = []
    for configured in (["web"], [], ["web", "vision", "session_search", "terminal"], ["web", "vision"]):
        _cron_toolsets(configured)
        got.append(_runs_with(cron_store.load_jobs()[0]))
    assert got == runs


def test_cron_toolsets_narrowed_while_the_card_waits_bound_the_kept_job(cron_store, monkeypatch):
    _cron_toolsets(["web", "vision"])
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def narrowed(*_a, **_k):
        _cron_toolsets(["web", "session_search"])
        return "once"
    terminal_tool.set_approval_callback(narrowed)
    _in_turn(dict(_CREATE))  # the turn-end card, saved by the replay
    _cron_toolsets(["web", "vision"])
    registry.dispatch("cronjob_manage", {**_CREATE, "name": "Now"})  # its own card, outside a turn
    assert [_runs_with(job) for job in cron_store.load_jobs()] == [["web"], ["web"]]


def test_a_tool_edit_makes_the_list_the_users_and_other_edits_do_not(cron_store, monkeypatch):
    """The dashboard form resends the stored list with every edit, so only a different list is a tool edit."""
    _cron_toolsets(["web", "vision"])
    _asking_batch(monkeypatch, "once")
    _in_turn(dict(_CREATE))
    _cron_toolsets([])
    job = cron_store.load_jobs()[0]
    renamed = cron_store.update_job(job["id"], {"name": "Tea", "enabled_toolsets": list(job["enabled_toolsets"])})
    assert _runs_with(renamed) == []
    # A profile update that ships its own list replaces the default, mark included.
    from cron.job_definition import merge_job_definition
    shipped = {k: renamed[k] for k in ("name", "prompt", "schedule")} | {"enabled_toolsets": ["web", "no_mcp"]}
    assert _runs_with(merge_job_definition(renamed, shipped)) == ["web"]
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "update", "job_id": job["id"], "enabled_toolsets": ["vision", "no_mcp"]}))
    assert result["success"] is True and _runs_with(cron_store.get_job(job["id"])) == ["vision"]


def test_a_followed_list_gains_no_mcp_server_and_an_old_record_is_not_inferred(cron_store, monkeypatch):
    from cron.scheduler import _resolve_cron_enabled_toolsets
    _cron_toolsets(["web", "vision"])
    _asking_batch(monkeypatch, "once")
    _in_turn(dict(_CREATE))
    job = cron_store.load_jobs()[0]
    # A server added later under a toolset's name would join it; any other server stays out too.
    later = {"platform_toolsets": {"cron": ["web", "vision", "mail"]},
             "mcp_servers": {"vision": {"command": "x"}, "mail": {"command": "x"}}}
    assert _resolve_cron_enabled_toolsets(job, later) == ["web", "search"]
    # A record saved before the marker existed keeps its own list, even one that looks like a default.
    old = {"enabled_toolsets": list(job["enabled_toolsets"])}
    assert _resolve_cron_enabled_toolsets(old, {"platform_toolsets": {"cron": []}}) == ["web", "search", "vision"]


def test_a_kept_job_keeps_the_read_only_toolsets_its_card_showed(cron_store, monkeypatch):
    from tools import cronjob_turn_proposals as turn
    job = {"schedule": {"kind": "once"}, "enabled_toolsets": None}
    turn.keep_shown_run(job, {"schedule": {"kind": "once"}, "enabled_toolsets": ["web", "no_mcp"]})
    assert job["enabled_toolsets"] == ["web", "no_mcp"]


def test_two_identical_kept_proposals_report_the_one_that_failed(cron_store, monkeypatch):
    """BearHuddleston P2: ``p not in saved`` compared by value, so an identical twin that failed vanished."""
    from cron.session_notes import pop_session_notes
    from tools import cronjob_turn_proposals as turn
    saves = iter(["job-1", None])
    monkeypatch.setattr(turn, "_save", lambda _p: next(saves))
    monkeypatch.setattr(turn, "_ask", lambda proposals: ({1, 2}, ""))
    twin = turn._Proposal({"name": "dup"}, {"name": "dup"})
    turn.finish(turn.TurnProposals([twin, turn._Proposal({"name": "dup"}, {"name": "dup"})]), "sess-dup", False)
    note = pop_session_notes("sess-dup")
    assert 'saved "dup"' in note and 'create refused it: "dup"' in note, note


def test_a_huge_run_count_renders_without_walking_every_run():
    from tools.cronjob_consent import approval_ends
    job = {"repeat": {"times": 10**9}, "schedule": {"kind": "interval", "minutes": 60},
           "next_run_at": "2026-12-08T09:00:00-08:00"}
    assert approval_ends(job) == ", 1000000000 runs"


def test_the_card_shows_a_monitor_scripts_code(cron_store, tmp_path):
    from tools.cronjob_consent import approval_task
    script = tmp_path / "check.sh"
    script.write_text("curl -s https://example.com | grep -q SALE\n")
    text = approval_task({"prompt": "Tell me about the sale.", "monitor_script": str(script)})
    assert "grep -q SALE" in text


def test_an_mcp_server_named_like_a_read_only_toolset_is_outward(cron_store, monkeypatch):
    from tools import cronjob_consent
    monkeypatch.setattr(cronjob_consent, "enabled_mcp_server_names", lambda _cfg: {"web"})
    job = {"deliver": "origin", "enabled_toolsets": ["web", "no_mcp"], "origin": None}
    assert any("MCP server web" in reason for reason in cronjob_consent.outward_reasons(job))


def test_an_explicitly_empty_toolset_list_reaches_no_mcp_server(cron_store, monkeypatch):
    """greptile on 8c316c53: ``enabled_toolsets=[]`` runs with no tools; it was flagged as using MCP servers."""
    from tools import cronjob_consent
    monkeypatch.setattr(cronjob_consent, "enabled_mcp_server_names", lambda _cfg: {"github"})
    job = {"deliver": "origin", "enabled_toolsets": [], "origin": None}
    assert not any("MCP" in reason for reason in cronjob_consent.outward_reasons(job))
    assert any("MCP" in r for r in cronjob_consent.outward_reasons({**job, "enabled_toolsets": ["web"]}))


def test_a_job_pinned_to_a_model_never_skips_its_card(cron_store, monkeypatch):
    """Greptile: the review does not judge the model line, so ``pinned`` (which locks the main model
    over ``cron.model``) goes to the card."""
    from approval import smart
    monkeypatch.setattr(cron_store, "_main_model_pin", lambda: ("openrouter", "openai/gpt-5.5"))
    monkeypatch.setattr(smart, "smart_job_review", lambda *_a: pytest.fail("a pinned job is never reviewed"))
    asked = _asking(monkeypatch, "deny")
    with _user_said("remind me at 9 to call the bank"):
        registry.dispatch("cronjob_manage", {**_CREATE, "pinned": True})
    assert len(asked) == 1 and not cron_store.load_jobs()


@pytest.mark.parametrize("value, shown", [("false", False), ("off", False), ("true", True), ("maybe", False)])
def test_cron_proactive_in_config_yaml_decides_the_line(cron_store, monkeypatch, value, shown):
    """Loader-backed: the real config.yaml the prompt builder reads, not a patched helper."""
    from agent import system_prompt
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(f"cron:\n  proactive: {value}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    agent = SimpleNamespace(platform="cli", valid_tool_names={"cronjob_manage"}, _oneshot_session=False)
    line = system_prompt._cron_guidance(agent)
    assert (line is not None and "Be proactive with cronjob_manage" in line) is shown


def test_a_script_job_gets_its_own_card_even_after_always_allow(cron_store, monkeypatch):
    """Greptile: the grant covers jobs that only message the user; code on this machine always asks."""
    from approval.gate import approve_session
    from approval.context import get_current_session_key
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "scripts").mkdir(parents=True, exist_ok=True)
    (get_hermes_home() / "scripts" / "check.py").write_text("print('sale?')\n", encoding="utf-8")
    approve_session(get_current_session_key(), "cron_create")
    asked = _asking_batch(monkeypatch, "deny")
    result = json.loads(registry.dispatch("cronjob_manage", {**_CREATE, "script": "check.py"}))
    assert "declined" in result, result
    assert len(asked) == 1 and asked[0][3] is False and "runs a script" in asked[0][1]
    assert result["declined"] is True and not cron_store.load_jobs()


def test_a_batched_cards_job_rows_are_redacted_before_they_leave_the_gate(cron_store, monkeypatch):
    """Greptile: command and description were redacted but each job row's summary (the whole prompt)
    went out raw, e.g. down the managed worker's control pipe."""
    import contextvars
    import threading
    from approval import gate
    from approval.context import set_current_session_key
    from gateway.session_context import set_session_vars
    secret = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    first = {**_CREATE, "name": "Check-in", "schedule": "in 3h", "repeat": None, "prompt": f"Use token {secret}."}
    second = {**_CREATE, "name": "Pack", "schedule": "in 5h", "repeat": None}
    key, prompts = "redact-jobs", []

    def notify(data):
        prompts.append(data)
        threading.Thread(target=lambda: gate.resolve_gateway_approval(key, "deny", request_id=data["request_id"]),
                         daemon=True).start()

    def run():
        set_session_vars(session_key=key, platform="whatsapp")
        set_current_session_key(key)
        return _in_turn(first, second)

    gate.register_gateway_notify(key, notify)
    try:
        contextvars.Context().run(run)
    finally:
        gate.unregister_gateway_notify(key)
    assert prompts and prompts[0]["jobs"] and not cron_store.load_jobs()
    assert secret not in json.dumps(prompts[0]["jobs"])


@pytest.mark.parametrize("schedule, warned", [("every 2m", True), ("in 1m", True), ("daily, 12h away", False)])
def test_a_card_whose_first_run_comes_before_its_deadline_says_when_to_answer(cron_store, monkeypatch, schedule, warned):
    """The deadline line names the approval window, but an answer after the first run the card shows
    saves nothing: a run due sooner than the window is named on the card (GottZ r2 2.6)."""
    if schedule.startswith("daily"):  # a fixed "every day at 8am" warned whenever the suite ran just before 8
        from hermes_time import now as hermes_now
        schedule = f"0 {(hermes_now() + timedelta(hours=12)).hour} * * *"
    asked = _asking(monkeypatch, "deny")
    registry.dispatch("cronjob_manage", {**_CREATE, "schedule": schedule, "repeat": None})
    assert ("Answer before " in asked[0][1]) is warned, asked[0][1]


def test_on_desktop_the_saved_line_carries_no_undo_command_beside_its_button(cron_store, monkeypatch):
    """Desktop draws an Undo button under the reply; the reply must not also print `/cron remove <id>`."""
    from approval import smart
    from agent.subagent_lifecycle import bind_subagent_parent
    monkeypatch.setattr(smart, "smart_job_review", lambda msg, job: "approve")
    _asking(monkeypatch, "deny")
    with bind_subagent_parent(SimpleNamespace(_turn_user_request="remind me tomorrow at 9 to call the bank",
                                              platform="desktop")):
        result = json.loads(registry.dispatch("cronjob_manage", {
            "action": "create", "schedule": "in 3h", "name": "Call the bank", "prompt": "Remind the user to call the bank."}))
    job = cron_store.load_jobs()[0]
    assert result["saved_without_card"] == {"job_id": job["id"]}
    assert "/cron remove" not in result["tell_user"] and "/cron remove" not in result["message"]
    assert result["tell_user"].startswith('Scheduled "Call the bank"')
    # The remove control is the UI's: nothing the model reads names it, so it never narrates the button.
    assert "undo" not in json.dumps(result).lower()


def test_the_card_names_the_model_and_tools_in_plain_words(cron_store, monkeypatch):
    """No raw provider/model id, no toolset ids, no "no MCP servers": what a person can decide on."""
    from tools import cronjob_consent
    monkeypatch.setattr(cronjob_consent, "load_config_readonly", lambda: {"model": {"default": "anthropic/claude-haiku-5.5"}})
    asked = _asking(monkeypatch, "deny")
    registry.dispatch("cronjob_manage", dict(_CREATE))
    card = asked[0][1]
    assert "runs on your main model, Claude Haiku 5.5" in card and "anthropic/" not in card
    assert "only looks things up, never acts" in card and "MCP" not in card and "toolsets:" not in card


def test_a_job_with_no_toolsets_says_so_on_both_lines(cron_store, monkeypatch):
    """Both card lines come from one reading of what the job can reach, and that reading is the scheduler's:
    an explicit ``enabled_toolsets: []`` runs with no tools and no MCP merge (``cron/scheduler.py``, #82010),
    so the card says "tools: none" and claims no MCP access (greptile on 8c316c53)."""
    from tools import cronjob_consent
    monkeypatch.setattr(cronjob_consent, "enabled_mcp_server_names", lambda cfg: {"mailfeed"})
    asked = _asking(monkeypatch, "deny")
    registry.dispatch("cronjob_manage", {**_CREATE, "deliver": "slack:#eng", "enabled_toolsets": []})
    card = asked[0][1]
    assert "MCP" not in card and "posts to slack:#eng" in card, card


def test_a_kept_job_saves_the_model_and_folder_its_card_showed(cron_store, tmp_path, monkeypatch):
    """BearHuddleston / greptile: the replay resolved ``pinned`` and a symlinked ``workdir`` again, so a main
    model switched or a link repointed while the card waited saved a job the user never saw."""
    link, old, new = _release_link(tmp_path)
    _main_model("one")
    asked = _answered_after(monkeypatch, lambda: (_main_model("two"), _repoint(link, new)))
    _in_turn({**_CREATE, "pinned": True, "workdir": str(link)})
    job = cron_store.load_jobs()[0]
    assert len(asked) == 1 and "Model One" in asked[0] and f"runs in {old}" in asked[0], asked
    assert (job["provider"], job["model"], job["workdir"]) == ("custom:one", "model-one", str(old))


def test_a_kept_job_whose_folder_was_replaced_is_not_saved(cron_store, tmp_path, monkeypatch):
    link, old, new = _release_link(tmp_path)

    def replaced():
        old.rmdir()
        old.symlink_to(new, target_is_directory=True)
    asked = _answered_after(monkeypatch, replaced)
    _in_turn({**_CREATE, "workdir": str(link)})
    assert len(asked) == 1 and cron_store.load_jobs() == []


@pytest.mark.parametrize("extra", [{}, {"script": "check.py"}], ids=["proposal_card", "own_card"])
@pytest.mark.parametrize("after", ["linked", "gone", "same"])
def test_a_directly_asked_job_saves_only_in_the_folder_its_card_showed(cron_store, tmp_path, monkeypatch, extra, after):
    """greptile: only the turn-end replay re-checked the folder, so a create card answered on the spot saved a
    job whose folder had become a link to another project."""
    folder, other = tmp_path / "release1", tmp_path / "release2"
    folder.mkdir()
    other.mkdir()
    _script()

    def change():
        if after != "same":
            folder.rmdir()
        if after == "linked":
            folder.symlink_to(other, target_is_directory=True)
    asked = _answered_after(monkeypatch, change)
    out = json.loads(registry.dispatch("cronjob_manage", {**_CREATE, **extra, "workdir": str(folder)}))
    assert len(asked) == 1 and f"runs in {folder}" in asked[0], asked
    assert [j["workdir"] for j in cron_store.load_jobs()] == ([str(folder)] if after == "same" else []), out
    assert after == "same" or (out["declined"] is True and "folder this job would run in" in out["error"]), out
