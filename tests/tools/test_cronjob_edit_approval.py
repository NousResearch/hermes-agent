"""A model-initiated ``cronjob_manage`` update (or resume) is shown on a "Change this job?" card before it
is saved, and the saved job is the one the card showed: removed, paused or edited meanwhile saves nothing,
a previewed first run is kept, and a script's code is checked by content at save."""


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
    _existing_job,
    _local,
    _replacing,
    _script,
    _edit_answered_after,
    _answered_after,
    _main_model,
    _release_link,
    _repoint,
)


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    yield from cron_store_env(tmp_path, monkeypatch)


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


def test_resuming_a_job_the_user_paused_asks_first(cron_store, monkeypatch):
    job = _existing_job(cron_store)
    cron_store.pause_job(job["id"])
    asked = _asking(monkeypatch, "deny")
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "resume", "job_id": job["id"]}))
    assert result["declined"] is True and asked[0][0] == "schedule_edit" and "state: paused -> active" in asked[0][1]
    assert cron_store.effective_job_state(cron_store.load_jobs()[0]) == "paused"


def _paused(cron_store, monkeypatch, schedule, late, **fields):
    """A job paused before its next run, looked at *late* after that run's time; ``(job, now)``."""
    job = cron_store.create_job(prompt="Drink water.", schedule=schedule, name="Water")
    skip_missed = fields.pop("skip_missed", False)
    if fields:
        cron_store.update_job(job["id"], fields)
    cron_store.pause_job(job["id"], skip_missed=skip_missed)
    now = cron_store._parse_aware(job["next_run_at"]) + late
    monkeypatch.setattr(cron_store, "_hermes_now", lambda: now)
    return cron_store.get_job(job["id"]), now


@pytest.mark.parametrize("fields, late, words, fires", [
    ({}, timedelta(hours=5), "next run right away, once, for the run missed at ", True),
    ({"catch_up": False}, timedelta(minutes=10), "next run right away, for the run missed at ", True),
    ({"catch_up": False}, timedelta(hours=5), " is skipped, next run ", False),
    ({"skip_missed": True}, timedelta(hours=5), "; next run ", False),
])
def test_a_resume_card_says_what_an_overdue_run_does(cron_store, monkeypatch, fields, late, words, fires):
    """The card printed the past time as the next run; what it says now is what the next tick does."""
    job, now = _paused(cron_store, monkeypatch, "every 24h", late, **fields)
    asked = _asking(monkeypatch, "once")
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "resume", "job_id": job["id"]}))
    assert result["success"] is True, result
    card = asked[0][1]
    assert words in card and ("right away" in card) is fires, card
    if not fires:
        assert f"next run {_local((now + timedelta(hours=24)).isoformat())}" in card, card
    assert [j["id"] for j in cron_store.get_due_jobs()] == ([job["id"]] if fires else [])


@pytest.mark.parametrize("schedule, late, skip_missed", [
    ("every 24h", timedelta(hours=-5), False),  # its run is still ahead
    ("every 24h", timedelta(hours=5), True),
    ("0 9 * * *", timedelta(hours=-5), False),
    ("in 1h", timedelta(minutes=-30), False),
])
def test_a_resume_card_previews_what_a_direct_resume_stores_and_saves_it_once(
        cron_store, monkeypatch, schedule, late, skip_missed):
    job, now = _paused(cron_store, monkeypatch, schedule, late, skip_missed=skip_missed)
    paused = cron_store.load_jobs()
    direct = cron_store.resume_job(job["id"])
    cron_store.save_jobs(paused)
    cards, saves, save = [], [], cron_store.save_jobs
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def answer(_command, description, **_k):
        cards.append(description)
        monkeypatch.setattr(cron_store, "_hermes_now", lambda: now + timedelta(minutes=1))
        monkeypatch.setattr(cron_store, "save_jobs", lambda jobs, *a, **k: (saves.append(1), save(jobs, *a, **k))[1])
        return "once"
    terminal_tool.set_approval_callback(answer)
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "resume", "job_id": job["id"]}))
    assert result["success"] is True and f"next run {_local(direct['next_run_at'])}" in cards[0], (cards, result)
    saved = cron_store.get_job(job["id"])
    if skip_missed:  # stamped when the resume is saved, a minute after the direct one
        assert saved.pop(cron_store.SKIP_MISSED_RESUMED_AT) and direct.pop(cron_store.SKIP_MISSED_RESUMED_AT)
    assert saved == direct and len(saves) == 1


@pytest.mark.parametrize("late, skip_missed", [(timedelta(hours=1), False), (timedelta(seconds=30), True)])
def test_resuming_an_expired_one_shot_is_refused_before_asking(cron_store, monkeypatch, late, skip_missed):
    job, _now = _paused(cron_store, monkeypatch, "in 1h", late, skip_missed=skip_missed)
    asked = _asking(monkeypatch, "once")
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "resume", "job_id": job["id"]}))
    with pytest.raises(ValueError) as refused:
        cron_store.resume_job(job["id"])
    assert asked == [] and result["success"] is False and str(refused.value) in result["error"], result
    assert cron_store.get_job(job["id"]) == job


@pytest.mark.parametrize("answered_after, saved", [(30, True), (180, False)])
def test_a_one_shot_resumed_inside_its_grace_window_runs_only_if_answered_in_it(
        cron_store, monkeypatch, answered_after, saved):
    job, now = _paused(cron_store, monkeypatch, "in 1h", timedelta(seconds=30))
    cards = []
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def answer(_command, description, **_k):
        cards.append(description)
        monkeypatch.setattr(cron_store, "_hermes_now", lambda: now + timedelta(seconds=answered_after))
        return "once"
    terminal_tool.set_approval_callback(answer)
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "resume", "job_id": job["id"]}))
    assert "next run right away" in cards[0] and result["success"] is saved, (cards, result)
    assert [j["id"] for j in cron_store.get_due_jobs()] == ([job["id"]] if saved else [])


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


def test_an_edit_adding_a_script_shows_its_code(cron_store, monkeypatch):
    """greptile on 8c316c53: an edit adding ``script`` showed only the filename, so the code was approved unread."""
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "scripts").mkdir(parents=True, exist_ok=True)
    (get_hermes_home() / "scripts" / "check.py").write_text("print('rm -rf nothing, just a probe')\n", encoding="utf-8")
    job = _existing_job(cron_store)
    asked = _asking(monkeypatch, "deny")
    registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "script": "check.py"})
    assert len(asked) == 1 and "rm -rf nothing, just a probe" in asked[0][1], asked


def test_an_allowed_edit_keeps_the_first_run_its_card_previewed(cron_store, monkeypatch):
    """Greptile: the save recomputed, so "every 2h" moved by the minutes the card waited."""
    t0, saved = _edit_answered_after(cron_store, monkeypatch, timedelta(minutes=7))
    assert saved == t0 + timedelta(hours=2)


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("change", [{"schedule": "every 2h"}, {"timezone": "Asia/Tokyo"}])
def test_an_allowed_edit_reaches_disk_once_with_the_run_its_card_showed(cron_store, monkeypatch, change, paused):
    """A first write with a recomputed run, corrected by a second, leaves a time nobody approved on disk
    if the process stops in between. A paused job's card shows no run, and its stored one stays."""
    job = cron_store.create_job(prompt="Drink water.", schedule="every 3h", name="Water")
    if paused:
        job = cron_store.pause_job(job["id"])
    t0 = cron_store._hermes_now()
    monkeypatch.setattr(cron_store, "_hermes_now", lambda: t0)
    on_disk, save = [], cron_store.save_jobs

    def saving(jobs, *args, **kwargs):
        save(jobs, *args, **kwargs)
        on_disk.append(cron_store.load_jobs()[0])

    def answered():
        monkeypatch.setattr(cron_store, "_hermes_now", lambda: t0 + timedelta(minutes=7))
        monkeypatch.setattr(cron_store, "save_jobs", saving)
    cards = _answered_after(monkeypatch, answered)
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], **change}))
    assert result["success"] is True and len(cards) == 1, result
    shown = job["next_run_at"] if paused else (t0 + timedelta(hours=2 if "schedule" in change else 3)).isoformat()
    assert [cron_store._parse_aware(saved["next_run_at"]) for saved in on_disk] == [cron_store._parse_aware(shown)]
    assert (f"next run {_local(shown)}" in cards[0]) is not paused
    assert (cron_store.effective_job_state(on_disk[0]) == "paused") is paused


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


@pytest.mark.parametrize("schedule, warned", [("in 1m", True), ("every 2m", False)])
def test_an_edit_card_says_when_to_answer_only_when_a_late_answer_declines(cron_store, monkeypatch, schedule, warned):
    job = _existing_job(cron_store)
    asked = _asking(monkeypatch, "deny")
    registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "schedule": schedule})
    assert ("Answer before " in asked[0][1]) is warned, asked[0][1]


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


def test_a_huge_script_preview_reads_a_bounded_head_and_says_it_continues(cron_store, monkeypatch):
    """greptile on e1e6ee1f: the preview read and split the whole file to show forty lines."""
    from tools import cronjob_consent
    path = _script("print('x')\n" * 400_000)  # ~4.4 MB
    reads = []
    real_open = type(path).open
    monkeypatch.setattr(type(path), "open", lambda self, *a, **k: reads.append(self) or real_open(self, *a, **k))
    shown = cronjob_consent._script_shown({"script": "check.py"})
    assert shown.count("\n") <= 42 and "the file continues" in shown and len(reads) == 1


def test_an_edit_fingerprint_reads_no_script_file(cron_store, monkeypatch):
    """The fingerprint taken under the jobs lock compares script paths; the code is checked by content."""
    from tools import cronjob_consent
    monkeypatch.setattr(cronjob_consent, "_script_shown", lambda *a, **k: pytest.fail("read under the jobs lock"))
    cronjob_consent._edit_fingerprint({"script": "check.py", "monitor_script": "m.py", "schedule": {}})


def test_an_allowed_edit_saves_the_model_and_folder_its_card_showed(cron_store, tmp_path, monkeypatch):
    """BearHuddleston: the save resolved ``pinned`` and the raw ``workdir`` again after the card was allowed."""
    link, old, new = _release_link(tmp_path)
    _main_model("one")
    job = _existing_job(cron_store)
    asked = _answered_after(monkeypatch, lambda: (_main_model("two"), _repoint(link, new)))
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "update", "job_id": job["id"], "pinned": True, "workdir": str(link)}))
    saved = cron_store.get_job(job["id"])
    assert result["success"] is True and len(asked) == 1, result
    assert "model: (none) -> custom:one/model-one" in asked[0] and f"workdir: (none) -> {old}" in asked[0], asked
    assert (saved["provider"], saved["model"], saved["workdir"]) == ("custom:one", "model-one", str(old))


@pytest.mark.parametrize("linked", [True, False])
def test_an_edit_whose_folder_was_replaced_while_its_card_waited_saves_nothing(cron_store, tmp_path, monkeypatch, linked):
    link, old, new = _release_link(tmp_path)
    job = _existing_job(cron_store)

    def replaced():
        old.rmdir()
        if linked:
            old.symlink_to(new, target_is_directory=True)
    _answered_after(monkeypatch, replaced)
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": "update", "job_id": job["id"], "workdir": str(link)}))
    assert result["success"] is False and "after its card was shown" in result["error"], result
    assert cron_store.get_job(job["id"])["workdir"] is None


@pytest.mark.parametrize("action", ["update", "resume"])
@pytest.mark.parametrize("when", ["before_the_card", "while_it_waits"])
def test_a_jobs_own_folder_replaced_while_its_card_waits_saves_nothing(cron_store, tmp_path, monkeypatch, action, when):
    """The card does not list an unchanged folder, but the job allowed is the one that ran there. A folder
    replaced before the card must not lock the job against every later edit."""
    _link, old, new = _release_link(tmp_path)
    job = _existing_job(cron_store)
    cron_store.update_job(job["id"], {"workdir": str(old)})
    if action == "resume":
        cron_store.pause_job(job["id"])

    def replaced():
        old.rmdir()
        old.symlink_to(new, target_is_directory=True)
    if when == "before_the_card":
        replaced()
    asked = _answered_after(monkeypatch, replaced if when == "while_it_waits" else lambda: None)
    result = json.loads(registry.dispatch("cronjob_manage", {
        "action": action, "job_id": job["id"], **({"prompt": "Drink tea."} if action == "update" else {})}))
    saved = cron_store.get_job(job["id"])
    applied = saved["prompt"] == "Drink tea." if action == "update" else saved["state"] != "paused"
    assert len(asked) == 1 and applied is (when == "before_the_card"), result
    assert applied or "folder this job would run in" in result["error"], result


def test_an_edit_card_carries_the_structured_diff(cron_store, monkeypatch):
    """The generic diff card gets metadata and changed fields beside the plain-text description:
    text fields as before / after, code-like fields (prompt, script) as a unified diff."""
    job = _existing_job(cron_store)
    seen = {}
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def callback(command, description, *, kind="command", card=None, **_):
        seen.update(kind=kind, card=card)
        return "deny"
    terminal_tool.set_approval_callback(callback)
    registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"],
                                         "prompt": "Drink tea instead.", "schedule": "every 2h"})
    assert seen["kind"] == "schedule_edit"
    card = seen["card"]
    assert card["title"] == 'Change "Water"' and card["icon"] == "watch"
    fields = {field["key"]: field for field in card["fields"]}
    assert fields["prompt"]["format"] == "diff"
    assert "-Remind the user to drink a glass of water." in fields["prompt"]["diff"]
    assert "+Drink tea instead." in fields["prompt"]["diff"]
    assert fields["schedule"]["format"] == "text"
    assert fields["schedule"]["before"] == "every day at 8am" and fields["schedule"]["after"] == "every 120m"
    assert card["facts"] == [{"label": "Next run", "value": card["facts"][0]["value"]}]
