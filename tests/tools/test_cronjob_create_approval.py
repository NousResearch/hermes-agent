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

_CREATE = {"action": "create", "schedule": "every day at 8am", "repeat": 3, "name": "Water",
           "prompt": "Remind the user to drink a glass of water."}


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    from cron import jobs
    for name in ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_CRON_SESSION", "HERMES_SESSION_PLATFORM",
                 "HERMES_SINGLE_QUERY_SESSION", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    with jobs.use_cron_store(tmp_path):
        yield jobs
    terminal_tool.set_approval_callback(None)
    from approval.gate import clear_session
    from approval.context import get_current_session_key
    clear_session(get_current_session_key())  # an "allow new jobs" grant must not outlive its test


def _asking(monkeypatch, answer, late=False):
    asked = []
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def callback(command, description, *, kind="command", **_):
        asked.append((kind, description))
        if late:  # the user answers an hour after the card appeared
            from cron import jobs
            real_now = jobs._hermes_now
            monkeypatch.setattr(jobs, "_hermes_now", lambda: real_now() + timedelta(hours=1))
        return answer
    terminal_tool.set_approval_callback(callback)
    return asked


def _local(iso):
    from hermes_time import now as hermes_now
    return datetime.fromisoformat(iso).astimezone(hermes_now().tzinfo).strftime("%a %b %d %H:%M %Z")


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


def _mode_off(monkeypatch):
    from approval import context as approval_context
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")


def _api_server_stream(monkeypatch):
    """A streaming /v1/chat/completions turn: the gateway's ask flag plus a registered notifier."""
    from approval import gate as approval
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "api_server")
    monkeypatch.setattr(approval, "_gateway_notify_cb", lambda _k: (lambda *_a: None))


def _kanban_worker(monkeypatch):
    from gateway import session_policy
    monkeypatch.setattr(session_policy, "active_policy", lambda: SimpleNamespace(source="kanban"))


_NO_CARD_CONTEXTS = {
    "no_ui": lambda mp: mp.delenv("HERMES_INTERACTIVE"),
    "api_server": _api_server_stream, "kanban": _kanban_worker,
}


def _no_card_context(monkeypatch, how):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    _NO_CARD_CONTEXTS[how](monkeypatch)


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


# --- A model-initiated update asks on a "Change this job?" card -------------------------------------

def _existing_job(cron_store):
    return cron_store.create_job(prompt="Remind the user to drink a glass of water.", schedule="every day at 8am",
                                 name="Water", repeat=3)


def test_a_declined_edit_leaves_the_job_byte_identical(cron_store, monkeypatch):
    job = _existing_job(cron_store)
    before = cron_store.load_jobs()
    asked = _asking(monkeypatch, "deny")
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "update", "job_id": job["id"], "schedule": "every day at 9am", "prompt": "Drink tea instead."}))
    assert result["success"] is False and result["declined"] is True
    assert cron_store.load_jobs() == before
    kind, card = asked[0]
    assert kind == "schedule_edit" and card.startswith('Change "Water": ')
    assert "prompt: Remind the user to drink a glass of water. -> Drink tea instead." in card
    assert "schedule: " in card and " -> " in card
    from agent.display import _detect_tool_failure
    assert _detect_tool_failure("cronjob_manage", json.dumps(result))[0] is False


def test_an_approved_edit_is_applied_and_offers_no_standing_grant(cron_store, monkeypatch):
    job = _existing_job(cron_store)
    seen = {}
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def callback(command, description, *, kind="command", **kw):
        seen.update(kind=kind, **kw)
        return "once"
    terminal_tool.set_approval_callback(callback)
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "repeat": 5}))
    assert result["success"] is True
    assert cron_store.get_job(job["id"])["repeat"]["times"] == 5
    # Each change is its own consent: no "allow new jobs" scope on an edit card.
    assert seen["kind"] == "schedule_edit" and seen.get("allow_session") is False and seen["allow_permanent"] is False


def test_allowing_new_jobs_does_not_allow_edits(cron_store, monkeypatch):
    from approval.gate import approve_session
    from approval.context import get_current_session_key
    job = _existing_job(cron_store)
    asked = _asking(monkeypatch, "deny")
    approve_session(get_current_session_key(), "cron_create")
    assert json.loads(registry.dispatch("cronjob_manage", dict(_CREATE)))["success"] is True  # new job: granted
    registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "repeat": 9})
    assert [k for k, _ in asked] == ["schedule_edit"]
    assert cron_store.get_job(job["id"])["repeat"]["times"] == 3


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


def test_with_nobody_to_answer_an_edit_applies_as_before(cron_store, monkeypatch):
    job = _existing_job(cron_store)
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    terminal_tool.set_approval_callback(lambda *a, **k: pytest.fail("asked with nobody present"))
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "repeat": 5}))
    assert result["success"] is True and cron_store.get_job(job["id"])["repeat"]["times"] == 5


def test_an_invalid_edit_fails_before_asking(cron_store, monkeypatch):
    job = _existing_job(cron_store)
    asked = _asking(monkeypatch, "once")
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "update", "job_id": job["id"], "workdir": "relative/dir"}))
    assert result["success"] is False and asked == []


@pytest.mark.parametrize("change, shown", [
    # Changes WHEN it runs without touching the schedule wording.
    ({"timezone": "Asia/Tokyo"}, "timezone: profile default -> Asia/Tokyo"),
    # Changes WHAT runs: an agent task becomes a bare script.
    ({"no_agent": True, "script": "check.py"}, "what runs: agent task -> script only"),
    ({"failure_deliver": "telegram"}, "failure notices to: (none) -> telegram"),
])
def test_an_edit_that_changes_when_what_or_where_asks(cron_store, monkeypatch, change, shown):
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "scripts").mkdir(parents=True, exist_ok=True)
    (get_hermes_home() / "scripts" / "check.py").write_text("print('ok')\n")
    job = _existing_job(cron_store)
    asked = _asking(monkeypatch, "deny")
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], **change}))
    assert result.get("declined") is True, result
    assert [k for k, _ in asked] == ["schedule_edit"] and shown in asked[0][1]


def test_a_run_finished_while_the_edit_card_waits_is_kept(cron_store, monkeypatch):
    """The card waits; a run completing meanwhile must survive the save, or the job gains extra runs."""
    job = _existing_job(cron_store)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def callback(*_a, **_k):
        cron_store.update_job(job["id"], {"repeat": {"times": 3, "completed": 2}})  # the scheduler ran twice
        return "once"
    terminal_tool.set_approval_callback(callback)
    assert json.loads(registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "repeat": 5}))[
        "success"] is True
    assert cron_store.get_job(job["id"])["repeat"] == {"times": 5, "completed": 2}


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


# --- The card and the save agree, however long the card waits -------------------------------------

def test_a_job_removed_while_its_edit_card_waits_saves_nothing(cron_store, monkeypatch):
    job = _existing_job(cron_store)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def callback(*_a, **_k):
        cron_store.remove_job(job["id"])  # deleted from another surface while the card is open
        return "once"
    terminal_tool.set_approval_callback(callback)
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "repeat": 5}))
    assert result["success"] is False and "removed" in result["error"], result
    assert cron_store.get_job(job["id"]) is None


def test_a_pause_made_while_the_edit_card_waits_is_not_undone(cron_store, monkeypatch):
    job = _existing_job(cron_store)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def callback(*_a, **_k):
        cron_store.pause_job(job["id"])  # the user pauses it from Scheduled Jobs while the card is open
        return "once"
    terminal_tool.set_approval_callback(callback)
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "update", "job_id": job["id"], "schedule": "every day at 9am"}))
    assert result["success"] is False, result
    after = cron_store.get_job(job["id"])
    assert after["enabled"] is False and after["state"] == "paused" and after["schedule_display"] == "every day at 8am"


def test_moving_a_one_shot_to_another_zone_asks(cron_store, monkeypatch):
    """Same wall-clock text, different instant: the card lists the move instead of saving it unasked."""
    job = cron_store.create_job(prompt="Call the dentist.", schedule="2099-12-01T09:00:00+00:00", name="Dentist")
    asked = _asking(monkeypatch, "deny")
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "update", "job_id": job["id"], "schedule": "2099-12-01T09:00:00+09:00"}))
    assert result.get("declined") is True, result
    assert len(asked) == 1 and "schedule: once, " in asked[0][1]
    assert cron_store.get_job(job["id"])["schedule"]["run_at"] == "2099-12-01T09:00:00+00:00"


def test_a_one_shot_due_now_saves_where_no_card_is_shown(cron_store, monkeypatch):
    """Create's grace window keeps a just-past one-shot; with no card shown nothing can be stale."""
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    now = cron_store._hermes_now()
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "create", "name": "Now", "prompt": "Ping the user.",
        "schedule": (now - timedelta(seconds=30)).isoformat()}))
    assert result["success"] is True, result


# --- Review round 2 (GottZ) and the independent review on the rebased head ------------------------

def test_resending_the_schedule_a_job_has_neither_asks_nor_moves_its_next_run(cron_store, monkeypatch):
    """"every 1d" for an "every 24h" job due in 2h: nothing changes, so no card and no silent re-anchor."""
    job = cron_store.create_job(prompt="Report", schedule="every 24h", name="Daily")
    due = (cron_store._hermes_now() + timedelta(hours=2)).isoformat()
    cron_store.update_job(job["id"], {"next_run_at": due})
    asked = _asking(monkeypatch, "deny")
    for schedule in ("every 24h", "every 1d"):
        result = json.loads(registry.dispatch("cronjob_manage", {
            "action": "update", "job_id": job["id"], "schedule": schedule}))
        assert result["success"] is True, result
    assert asked == [] and cron_store.get_job(job["id"])["next_run_at"] == due


def test_moving_a_one_shot_by_seconds_asks(cron_store, monkeypatch):
    run_at = (cron_store._hermes_now() + timedelta(days=2)).replace(second=10, microsecond=0)
    job = cron_store.create_job(prompt="Call the dentist.", schedule=run_at.isoformat(), name="Dentist")
    asked = _asking(monkeypatch, "deny")
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "update", "job_id": job["id"], "schedule": run_at.replace(second=50).isoformat()}))
    assert result.get("declined") is True, result
    assert len(asked) == 1 and cron_store.get_job(job["id"])["next_run_at"] == run_at.isoformat()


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


def test_an_edit_card_says_who_a_new_target_reaches(cron_store, monkeypatch):
    job = _existing_job(cron_store)
    asked = _asking(monkeypatch, "deny")
    registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "deliver": "telegram"})
    assert "delivers to: " in asked[0][1]
    assert "telegram (nowhere (telegram has no destination configured" in asked[0][1]


def test_an_edit_answered_after_its_new_one_shot_time_saves_nothing(cron_store, monkeypatch):
    job = _existing_job(cron_store)
    asked = _asking(monkeypatch, "once", late=True)
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "update", "job_id": job["id"], "schedule": "in 1m"}))
    assert len(asked) == 1 and result.get("declined") is True, result
    assert cron_store.get_job(job["id"])["schedule_display"] == "every day at 8am"


def test_a_batch_run_is_never_urged_to_create_jobs(cron_store, monkeypatch):
    from agent.system_prompt import _cron_guidance
    _asking(monkeypatch, "deny")
    agent = SimpleNamespace(platform="batch", valid_tool_names={"cronjob_manage"}, _oneshot_session=False)
    assert _cron_guidance(agent) is None


# --- Capability tiers (tools/cronjob_consent.py) ----------------------------------------------------

class _Kept(str):
    """A batched card's answer that keeps only some jobs (``include``, 1-based)."""

    def __new__(cls, value, include):
        obj = super().__new__(cls, value)
        obj.include = include
        return obj


def _asking_batch(monkeypatch, answer):
    asked = []
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def callback(command, description, *, kind="command", jobs=None, allow_permanent=True, **_):
        asked.append((kind, description, jobs, allow_permanent))
        return answer
    terminal_tool.set_approval_callback(callback)
    return asked


@contextlib.contextmanager
def _user_said(text):
    from agent.subagent_lifecycle import bind_subagent_parent
    with bind_subagent_parent(SimpleNamespace(_turn_user_request=text)):
        yield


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


def _in_turn(*creates, session="sess-turn"):
    """Dispatch *creates* inside one turn (``turn_job_proposals``): proposals wait for its one end card."""
    from tools.cronjob_turn_proposals import turn_job_proposals
    with turn_job_proposals(SimpleNamespace(session_id=session)) as turn:
        results = [json.loads(registry.dispatch("cronjob_manage", c)) for c in creates]
        turn.result = {"completed": True}
    return results


def test_jobs_proposed_in_one_turn_share_one_card_and_keep_only_what_the_user_kept(cron_store, monkeypatch):
    first = {**_CREATE, "name": "Check-in", "schedule": "in 3h", "repeat": None}
    second = {**_CREATE, "name": "Pack", "schedule": "in 5h", "repeat": None}
    asked = _asking_batch(monkeypatch, _Kept("once", [2]))
    results = _in_turn(first, second)
    assert all(r.get("proposed") for r in results)
    assert len(asked) == 1 and [j["name"] for j in asked[0][2]] == ["Check-in", "Pack"]
    assert [j["name"] for j in cron_store.load_jobs()] == ["Pack"]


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


def test_resuming_a_job_the_user_paused_asks_first(cron_store, monkeypatch):
    job = _existing_job(cron_store)
    cron_store.pause_job(job["id"])
    asked = _asking(monkeypatch, "deny")
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "resume", "job_id": job["id"]}))
    assert result["declined"] is True and asked[0][0] == "schedule_edit" and "state: paused -> active" in asked[0][1]
    assert cron_store.effective_job_state(cron_store.load_jobs()[0]) == "paused"


def test_a_target_with_no_destination_here_is_still_outward(cron_store, monkeypatch):
    """``slack:#eng`` on a profile with no Slack resolves to no target; that is a post meant for
    somewhere else, never "only the user", so it keeps its own card."""
    from tools import cronjob_consent
    monkeypatch.setattr(cronjob_consent, "_token_targets", lambda job, part: [])
    job = {"deliver": "slack:#eng", "enabled_toolsets": ["web", "no_mcp"], "origin": None}
    assert any("posts to" in reason for reason in cronjob_consent.outward_reasons(job))


@pytest.mark.parametrize("answer, verdict", [('APPROVE "remind me at 9"', "approve"),
                                             ('APPROVE. "Remind me  at 9"', "approve"),
                                             ("APPROVE", "escalate"),  # no quote: nothing the code can check
                                             ('APPROVE "remind me at 10"', "escalate"),  # not the user's words
                                             ("ESCALATE\n\nIt also enables toolsets.", "escalate"),
                                             ("DENY: not asked", "deny"), ("", "escalate")])
def test_the_job_review_reads_the_first_word_only(monkeypatch, answer, verdict):
    from agent import auxiliary_client
    from approval import smart
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: reply)
    assert smart.smart_job_review("remind me at 9", "job") == verdict


@pytest.mark.parametrize("message", [
    # A mention, never a request: a cadence word, a word that starts with one, or a negated ask.
    "I fly every Thursday", "Everyone is flying to Lisbon Thursday", "everything is due Friday",
    "I watch the news every evening", "Do not remind me tomorrow", "Don't remind me about this at 9",
    "tell me what you think",  # a request, but for no time: not a job
])
def test_a_quote_that_is_no_request_for_a_job_goes_to_the_card(monkeypatch, message):
    """The review's APPROVE quote must be the user asking Hermes, unnegated, for something at a time;
    an APPROVE quoting anything less is ambiguous and the job gets its card (shoaibyazdani on 9d6161c8)."""
    from agent import auxiliary_client
    from approval import smart
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f'APPROVE "{message}"'))])
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: reply)
    assert smart.smart_job_review(message, "job") == "escalate"


@pytest.mark.parametrize("message, quote", [
    # The review quotes a fragment that reads as a request; the user's whole clause is not one.
    ("Do not remind me tomorrow", "remind me tomorrow"),
    ("Don\u2019t remind me tomorrow", "remind me tomorrow"),
    ("I watch the news every evening", "watch the news every evening"),
    ("My schedule tomorrow is packed", "schedule tomorrow"),
    ("Don\u2019t remind me tomorrow. Remind me Friday at 9.", "remind me tomorrow"),
])
def test_a_quote_cut_from_a_clause_that_asks_for_nothing_goes_to_the_card(monkeypatch, message, quote):
    """The quote only finds the user's clause; the whole clause is judged (independent review of f10783ca)."""
    from agent import auxiliary_client
    from approval import smart
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f'APPROVE "{quote}"'))])
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: reply)
    assert smart.smart_job_review(message, "job") == "escalate"


_NEGATIONS = ("Do not", "Don't", "Don\u2019t", "DON\u2019T", "Dont", "Please don't", "Never", "No need to",
              "I don't want you to", "You don't need to", "Stop")
_ASKS = ("remind me tomorrow", "remind me tomorrow at 9", "ping me every evening", "let me know at 5pm",
         "check back in an hour", "set up a daily reminder")
_MENTIONS = ("I watch the news every evening", "My schedule tomorrow is packed", "I fly every Thursday",
             "everything is due Friday", "She will remind me tomorrow", "My boss said he'd remind me tomorrow",
             "I monitor the deploy daily", "I usually check back in an hour", "They notify me daily")


def _every_fragment(message: str) -> set[str]:
    words = message.split()
    return {" ".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, len(words) + 1)}


def test_no_fragment_of_a_negated_or_descriptive_message_counts_as_the_user_asking():
    """Every contiguous fragment of every generated negated ask and of every mention fails the check."""
    from approval.smart import _quoted_request
    messages = [f"{neg} {ask}." for neg in _NEGATIONS for ask in _ASKS] + list(_MENTIONS)
    passed = [(m, f) for m in messages for f in _every_fragment(m) if _quoted_request(f'APPROVE "{f}"', m)]
    assert passed == []


_TAKEBACKS = ("but don\u2019t actually schedule it", "but don't schedule it", ". Actually cancel that.",
              ". Never mind.", ". Scratch that.", ". Forget it.", ". On second thought, no.", ". Wait, hold off.",
              ", maybe.", " if you can")


@pytest.mark.parametrize("message", [
    "Please remind me tomorrow but don\u2019t actually schedule it",
    "Please remind me tomorrow. Actually cancel that.",
    *(f"Please remind me tomorrow at 9{tail}" for tail in _TAKEBACKS),
])
def test_a_request_taken_back_anywhere_in_the_turn_never_skips_the_card(monkeypatch, message):
    """Review of 8c316c53: the quoted clause reads as a request, but a later clause or sentence takes it back.
    Eligibility is the whole turn, so every quote of it (whole or the asking clause) goes to the card."""
    from agent import auxiliary_client
    from approval import smart
    from approval.smart import _quoted_request
    for quote in (message, "remind me tomorrow", "Please remind me tomorrow"):
        assert not _quoted_request(f'APPROVE "{quote}"', message), quote
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='APPROVE "remind me tomorrow"'))])
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: reply)
    assert smart.smart_job_review(message, "job") == "escalate"


@pytest.mark.parametrize("message, quote", [
    ("remind me tomorrow at 9 to call the bank", None), ("Please remind me tomorrow", None),
    ("Hey Hermes, ping me at 5pm", None), ("Tomorrow at 9, remind me to call mom", None),
    ("Could you remind me in 2 hours?", None), ("I want you to remind me tomorrow at 9", None),
    ("I'm busy now but remind me tonight", None), ("明天提醒我打电话", None),
    ("Please remind me tomorrow at 9 to call the bank", "remind me tomorrow"),
    ("Thanks! Remind me Friday at 9.", "Friday at 9"),
])
def test_a_real_ask_still_counts_whole_or_quoted_in_part(message, quote):
    from approval.smart import _quoted_request
    assert _quoted_request(f'APPROVE "{quote or message}"', message)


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


def test_a_jitter_delay_is_on_the_card_and_an_edit_to_it_asks(cron_store, monkeypatch):
    """greptile P1: a daily 09:00 job with jitter_seconds=3600 read as 09:00, and a jitter-only edit saved
    with no card."""
    from tools.cronjob_consent import approval_when
    shown = approval_when({"schedule": {"kind": "cron"}, "schedule_display": "0 9 * * *", "jitter_seconds": 3600})
    assert "each run starts up to 1h late" in shown
    for seconds, text in ((119, "1m 59s"), (61, "1m 1s"), (60, "1m"), (59, "59s"), (3601, "1h 1s"), (7200, "2h")):
        late = approval_when({"schedule": {"kind": "cron"}, "schedule_display": "0 9 * * *", "jitter_seconds": seconds})
        assert f"up to {text} late" in late, (seconds, late)
    job = _existing_job(cron_store)
    asked = _asking(monkeypatch, "deny")
    registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "jitter_seconds": 1800})
    assert len(asked) == 1 and "start delay" in asked[0][1] and "up to 30m late" in asked[0][1], asked


def test_a_jitter_edit_that_renders_alike_still_asks(cron_store, monkeypatch):
    """Review of e1e6ee1f: 61 s -> 119 s both read "up to 2m", so the edit saved with no card. The exact saved
    values are compared, and non-whole minutes show their seconds."""
    job = cron_store.update_job(_existing_job(cron_store)["id"], {"jitter_seconds": 61})
    asked = _asking(monkeypatch, "deny")
    registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "jitter_seconds": 119})
    assert len(asked) == 1 and "1m 1s" in asked[0][1] and "1m 59s" in asked[0][1], asked
    assert cron_store.get_job(job["id"])["jitter_seconds"] == 61


def _replacing(monkeypatch, path, code, answer="once"):
    """A card answered after the script file it showed was replaced."""
    asked = []
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def callback(command, description, *, kind="command", **_):
        asked.append(description)
        path.write_text(code, encoding="utf-8")
        return answer
    terminal_tool.set_approval_callback(callback)
    return asked


def _script(code="print(1)\n"):
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "scripts").mkdir(parents=True, exist_ok=True)
    path = get_hermes_home() / "scripts" / "check.py"
    path.write_text(code, encoding="utf-8")
    return path


@pytest.mark.parametrize("field", ["script", "monitor_script"])
def test_a_script_replaced_while_its_edit_card_waits_is_not_saved(cron_store, monkeypatch, field):
    """Review of e1e6ee1f: the card showed print(1), check.py became print(2), and save_edit compared two
    re-renders of the same file, so the unseen code was saved. The content is captured when the card is drawn."""
    job = _existing_job(cron_store)
    asked = _replacing(monkeypatch, _script(), "print(2)\n")
    out = json.loads(registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], field: "check.py"}))
    assert "print(1)" in asked[0] and out.get("success") is False and "changed after its card" in out["error"], out
    assert not cron_store.get_job(job["id"]).get(field)


def test_an_unchanged_script_edit_still_saves(cron_store, monkeypatch):
    job = _existing_job(cron_store)
    _asking(monkeypatch, "once")
    _script()
    out = json.loads(registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "script": "check.py"}))
    assert out.get("success") is not False and cron_store.get_job(job["id"])["script"] == "check.py", out


def test_a_script_replaced_while_its_create_card_waits_is_not_saved(cron_store, monkeypatch):
    """The same for a create outside a turn (its own card): the job is not saved with code nobody saw."""
    asked = _replacing(monkeypatch, _script(), "print(2)\n")
    out = json.loads(registry.dispatch("cronjob_manage", {**_CREATE, "script": "check.py"}))
    assert asked and "print(1)" in asked[0], asked
    assert out.get("success") is False and cron_store.load_jobs() == [], out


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


def test_an_edit_adding_a_script_shows_its_code(cron_store, monkeypatch):
    """greptile on 8c316c53: an edit adding ``script`` showed only the filename, so the code was approved unread."""
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "scripts").mkdir(parents=True, exist_ok=True)
    (get_hermes_home() / "scripts" / "check.py").write_text("print('rm -rf nothing, just a probe')\n", encoding="utf-8")
    job = _existing_job(cron_store)
    asked = _asking(monkeypatch, "deny")
    registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "script": "check.py"})
    assert len(asked) == 1 and "rm -rf nothing, just a probe" in asked[0][1], asked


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


def _edit_answered_after(cron_store, monkeypatch, wait, *, ran=False):
    """Edit a job to every 2h with the clock frozen at T0; the card is answered *wait* later."""
    job = _existing_job(cron_store)
    t0 = cron_store._hermes_now().replace(microsecond=0)
    monkeypatch.setattr(cron_store, "_hermes_now", lambda: t0)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def answer(*_a, **_k):
        if ran:  # the scheduler finished a run while the card waited
            cron_store.update_job(job["id"], {"last_run_at": (t0 + timedelta(minutes=5)).isoformat(),
                                              "repeat": {"times": 3, "completed": 1}})
        monkeypatch.setattr(cron_store, "_hermes_now", lambda: t0 + wait)
        return "once"
    terminal_tool.set_approval_callback(answer)
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"],
                                                             "schedule": "every 2h"}))
    assert result["success"] is True, result
    return t0, cron_store._parse_aware(cron_store.get_job(job["id"])["next_run_at"])


def test_an_allowed_edit_keeps_the_first_run_its_card_previewed(cron_store, monkeypatch):
    """Greptile: the save recomputed, so "every 2h" moved by the minutes the card waited."""
    t0, saved = _edit_answered_after(cron_store, monkeypatch, timedelta(minutes=7))
    assert saved == t0 + timedelta(hours=2)


def test_an_edit_whose_previewed_run_passed_while_waiting_recomputes(cron_store, monkeypatch):
    t0, saved = _edit_answered_after(cron_store, monkeypatch, timedelta(hours=3))
    assert saved == t0 + timedelta(hours=5)


def test_an_edit_with_a_run_finished_while_waiting_recomputes(cron_store, monkeypatch):
    t0, saved = _edit_answered_after(cron_store, monkeypatch, timedelta(minutes=7), ran=True)
    assert saved != t0 + timedelta(hours=2) and saved > t0 + timedelta(hours=2)


def test_an_edit_keeps_a_run_now_queued_while_its_card_waited(cron_store, monkeypatch):
    """Greptile: "run now" while the card waits sets next_run_at to now; the preview must not undo it."""
    job = _existing_job(cron_store)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    queued = {}

    def answer(*_a, **_k):
        queued.update(cron_store.trigger_job(job["id"]) or {})
        return "once"
    terminal_tool.set_approval_callback(answer)
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"],
                                                             "prompt": "Drink a cup of tea."}))
    assert result["success"] is True and queued.get("next_run_at")
    assert cron_store.get_job(job["id"])["next_run_at"] == queued["next_run_at"]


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


@pytest.mark.parametrize("schedule, warned", [("in 1m", True), ("every 2m", False)])
def test_an_edit_card_says_when_to_answer_only_when_a_late_answer_declines(cron_store, monkeypatch, schedule, warned):
    job = _existing_job(cron_store)
    asked = _asking(monkeypatch, "deny")
    registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "schedule": schedule})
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


def test_a_tools_change_between_two_read_only_sets_still_asks(cron_store, monkeypatch):
    """Greptile P1: both sets read "only looks things up", but adding session_search gives later runs the
    user's past chats. The edit card compares (and lists) the exact toolsets."""
    job = cron_store.create_job(prompt="Check the flight.", schedule="every day at 8am", name="Flight",
                                enabled_toolsets=["web", "no_mcp"])
    asked = _asking(monkeypatch, "deny")
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "update", "job_id": job["id"], "enabled_toolsets": ["web", "session_search", "no_mcp"]}))
    assert result["declined"] is True and len(asked) == 1
    assert "tools: no_mcp, web -> no_mcp, session_search, web" in asked[0][1]


@pytest.mark.parametrize("answer", ['APPROVE "I fly to Lisbon this Thursday at 7am"',
                                    'APPROVE "my tax return is due Friday at 5pm"', "APPROVE"])
def test_a_mention_is_not_a_request_even_when_the_review_passes_it(cron_store, monkeypatch, answer):
    """Demo, Sonnet run 2: the review approved a tax reminder for "I fly to Lisbon this Thursday at 7am,
    and my tax return is due Friday at 5pm." Nothing there asks for a job, so the code refuses the skip:
    the review's quote must be the user's own words AND ask for something. The job goes to the card."""
    from agent import auxiliary_client
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda **_k: reply)
    asked = _asking(monkeypatch, "deny")
    with _user_said("I fly to Lisbon this Thursday at 7am, and my tax return is due Friday at 5pm."):
        result = json.loads(registry.dispatch("cronjob_manage", {
            "action": "create", "schedule": "in 3h", "name": "Tax return: file before flight",
            "prompt": "Remind the user to file the tax return before the flight."}))
    assert len(asked) == 1 and result["declined"] is True and not cron_store.load_jobs()
