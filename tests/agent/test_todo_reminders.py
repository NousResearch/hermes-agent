"""Stop-time todo reminder policy (agent/todo_reminders.py)."""

from types import SimpleNamespace

import pytest

from agent.todo_activity import get_activity
from agent.todo_reminders import (
    TodoReminderSettings,
    build_stop_reminder,
    reply_awaits_user,
)
from tools.todo_tool import TodoStore


def _agent(items, *, settings=None, tools=("todo_list", "terminal")):
    store = TodoStore()
    store.write(items)
    agent = SimpleNamespace(
        _todo_store=store,
        valid_tool_names=set(tools),
        _todo_reminder_settings=settings or TodoReminderSettings(),
        _todo_stop_reminders=0,
        session_id="s",
    )
    return agent


OPEN = [
    {"id": "1", "content": "Read config", "status": "completed"},
    {"id": "2", "content": "Patch parser", "status": "in_progress"},
    {"id": "3", "content": "Run tests", "status": "pending"},
]


def _worked(agent, changes=1):
    activity = get_activity(agent)
    for _ in range(changes):
        activity.record("terminal", {"command": "make"}, is_error=False)
    return activity


@pytest.mark.parametrize("reply", [
    "Which option do you want?",
    "I can patch it two ways. Should I go with the smaller change?",
    "Let me know if this looks right.",
    "If you confirm, I'll push the branch.",
    "Tu préfères quelle option ?",
    "Dis-moi si ça te va.",
    "Je peux continuer. Veux-tu que je lance les tests ?",
    "Pick one:\n\n- Keep the old parser\n- Switch to the new one\n\nWhich do you prefer?",
    "How should I proceed?\n- A: rewrite\n- B: patch",
    "Should I merge it or wait for review?\n\nMy recommendation: wait for review.",
])
def test_replies_that_hand_control_back_are_detected(reply):
    assert reply_awaits_user(reply) is True


@pytest.mark.parametrize("reply", [
    "Patched the parser. Next I'll run the tests.",
    "Done.",
    "What changed? The tokenizer now keeps quotes. Tests are next.",
    "The type is `foo?: string` in the interface.",
    "",
    None,
    "Summary:\n- fixed parser\n- updated docs",
])
def test_status_replies_are_not_questions(reply):
    assert reply_awaits_user(reply) is False


def test_reminds_once_listing_open_items():
    agent = _agent(OPEN)
    _worked(agent)
    text = build_stop_reminder(agent, "Patched the parser.")
    assert text is not None
    assert "2 open item(s)" in text
    assert "[in_progress] 2. Patch parser" in text and "[pending] 3. Run tests" in text
    assert "Reminder 1/3" in text
    assert "Read config" not in text


def test_no_reminder_without_open_items():
    agent = _agent([{"id": "1", "content": "x", "status": "completed"}])
    _worked(agent)
    assert build_stop_reminder(agent, "done") is None


def test_a_stale_list_does_not_fire_on_a_chat_turn():
    """List left open earlier; this turn wrote nothing and changed nothing."""
    agent = _agent(OPEN)
    get_activity(agent).record("read_file", {"path": "a"}, is_error=False)
    assert build_stop_reminder(agent, "Hi! How can I help?") is None
    assert build_stop_reminder(agent, "Sure, here is the summary.") is None


def test_writing_the_list_this_turn_is_enough():
    agent = _agent(OPEN)
    get_activity(agent).record("todo_list", {"todos": OPEN}, is_error=False)
    assert build_stop_reminder(agent, "Planned.") is not None


def test_acknowledging_without_work_gets_no_second_reminder():
    agent = _agent(OPEN)
    activity = _worked(agent)
    assert build_stop_reminder(agent, "Patched.") is not None
    # The model only says "ok" — no tool ran since the reminder.
    assert build_stop_reminder(agent, "Understood, continuing.") is None
    # After real progress, it may remind again.
    activity.record("terminal", {"command": "pytest"}, is_error=False)
    assert "Reminder 2/3" in build_stop_reminder(agent, "Ran tests.")


def test_cap_per_turn():
    agent = _agent(OPEN, settings=TodoReminderSettings(reminders_max=2))
    activity = _worked(agent)
    fired = 0
    for _ in range(5):
        activity.record("terminal", {"command": "x"}, is_error=False)
        if build_stop_reminder(agent, "Working on it."):
            fired += 1
    assert fired == 2


def test_questions_silent_replies_and_disabled_config_skip():
    agent = _agent(OPEN)
    _worked(agent)
    assert build_stop_reminder(agent, "Should I run the full suite?") is None
    assert build_stop_reminder(agent, "[SILENT]") is None
    off = _agent(OPEN, settings=TodoReminderSettings(reminders=False))
    _worked(off)
    assert build_stop_reminder(off, "Patched.") is None
    no_tool = _agent(OPEN, tools=("terminal",))
    _worked(no_tool)
    assert build_stop_reminder(no_tool, "Patched.") is None


def test_background_work_that_will_wake_the_agent_skips(monkeypatch):
    from terminal_backends import process_registry as pr

    monkeypatch.setattr(pr.process_registry, "list_sessions", lambda task_id=None, **_: [
        {"session_id": "p1", "status": "running", "notify_on_complete": True},
    ])
    agent = _agent(OPEN)
    _worked(agent)
    assert build_stop_reminder(agent, "Build started.", task_id="t1") is None

    monkeypatch.setattr(pr.process_registry, "list_sessions", lambda task_id=None, **_: [
        {"session_id": "p1", "status": "running"},  # nothing will wake us
    ])
    assert build_stop_reminder(agent, "Build started.", task_id="t1") is not None


def test_settings_from_config():
    assert TodoReminderSettings.from_config(None) == TodoReminderSettings()
    s = TodoReminderSettings.from_config({"reminders": "off", "reminders_max": "5"})
    assert s.reminders is False and s.reminders_max == 5
    assert TodoReminderSettings.from_config({"reminders_max": "x"}).reminders_max == 3


def test_default_config_ships_the_section():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    defaults = TodoReminderSettings.from_config(DEFAULT_CONFIG["todo"])
    assert defaults.reminders is True
    assert defaults.reminders_max >= 1


# ---------------------------------------------------------------------------
# Mid-run nudge
# ---------------------------------------------------------------------------

from agent.todo_reminders import (
    MID_RUN_NUDGE_THRESHOLD,
    apply_mid_run_nudge_to_tool_results,
    take_mid_run_nudge,
)


def test_nudge_fires_at_the_threshold_and_resets_the_runway():
    agent = _agent(OPEN)
    _worked(agent, MID_RUN_NUDGE_THRESHOLD - 1)
    assert take_mid_run_nudge(agent) is None
    _worked(agent, 1)
    text = take_mid_run_nudge(agent)
    assert "2 items are still open" in text
    assert take_mid_run_nudge(agent) is None  # runway restarted


def test_capped_allows_two_until_the_list_is_written():
    agent = _agent(OPEN)
    activity = get_activity(agent)
    fired = 0
    for _ in range(5):
        _worked(agent, MID_RUN_NUDGE_THRESHOLD)
        fired += bool(take_mid_run_nudge(agent))
    assert fired == 2
    activity.record("todo_list", {"op": "done", "task": "2"}, is_error=False)
    _worked(agent, MID_RUN_NUDGE_THRESHOLD)
    assert take_mid_run_nudge(agent) is not None


def test_backoff_doubles_the_runway():
    agent = _agent(OPEN, settings=TodoReminderSettings(mid_run_nudges="backoff"))
    _worked(agent, MID_RUN_NUDGE_THRESHOLD)
    assert take_mid_run_nudge(agent)
    _worked(agent, MID_RUN_NUDGE_THRESHOLD)
    assert take_mid_run_nudge(agent) is None
    _worked(agent, MID_RUN_NUDGE_THRESHOLD)
    assert take_mid_run_nudge(agent)


def test_nudge_off_and_reminders_off():
    for settings in (TodoReminderSettings(mid_run_nudges="off"), TodoReminderSettings(reminders=False)):
        agent = _agent(OPEN, settings=settings)
        _worked(agent, MID_RUN_NUDGE_THRESHOLD * 4)
        assert take_mid_run_nudge(agent) is None


def test_reads_do_not_count_toward_the_nudge():
    agent = _agent(OPEN)
    for _ in range(MID_RUN_NUDGE_THRESHOLD * 2):
        get_activity(agent).record("read_file", {"path": "a"}, is_error=False)
    assert take_mid_run_nudge(agent) is None


def test_nudge_rides_the_newest_tool_result_without_new_messages():
    agent = _agent(OPEN)
    _worked(agent, MID_RUN_NUDGE_THRESHOLD)
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]},
        {"role": "tool", "tool_call_id": "a", "content": "first"},
        {"role": "tool", "tool_call_id": "b", "content": "second"},
    ]
    apply_mid_run_nudge_to_tool_results(agent, messages, 2)
    assert len(messages) == 4
    assert messages[2]["content"] == "first"
    assert messages[3]["content"].startswith("second\n\n[Todo: 2 items are still open")


def test_nudge_on_multimodal_tool_content():
    agent = _agent(OPEN)
    _worked(agent, MID_RUN_NUDGE_THRESHOLD)
    messages = [{"role": "tool", "content": [{"type": "text", "text": "img"}]}]
    apply_mid_run_nudge_to_tool_results(agent, messages, 1)
    assert messages[0]["content"][-1]["text"].startswith("[Todo:")


def test_mid_run_mode_from_config():
    assert TodoReminderSettings.from_config({"mid_run_nudges": "BACKOFF"}).mid_run_nudges == "backoff"
    assert TodoReminderSettings.from_config({"mid_run_nudges": False}).mid_run_nudges == "off"
    assert TodoReminderSettings.from_config({"mid_run_nudges": "weird"}).mid_run_nudges == "capped"


# ---------------------------------------------------------------------------
# Eager plan note
# ---------------------------------------------------------------------------

from agent.todo_reminders import EAGER_PLAN_NOTE, eager_plan_note


def _eager_agent(items=(), eager="suggest", tools=("todo_list",)):
    return _agent(list(items), settings=TodoReminderSettings(eager=eager), tools=tools)


def test_eager_note_only_on_a_first_task_when_enabled():
    agent = _eager_agent()
    assert eager_plan_note(agent, "Refactor the parser and add tests", is_first_turn=True) == EAGER_PLAN_NOTE
    assert eager_plan_note(agent, "Refactor the parser", is_first_turn=False) is None
    assert eager_plan_note(agent, "What does the parser do?", is_first_turn=True) is None
    assert eager_plan_note(agent, "Great job!", is_first_turn=True) is None
    assert eager_plan_note(_eager_agent(eager="off"), "Refactor it", is_first_turn=True) is None
    assert eager_plan_note(_eager_agent(tools=("terminal",)), "Refactor it", is_first_turn=True) is None
    assert eager_plan_note(_eager_agent(items=OPEN), "Refactor it", is_first_turn=True) is None


def test_eager_mode_from_config_defaults_off():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert TodoReminderSettings.from_config(DEFAULT_CONFIG["todo"]).eager == "off"
    assert TodoReminderSettings.from_config({"eager": True}).eager == "suggest"
    assert TodoReminderSettings.from_config({"eager": "always"}).eager == "off"


def test_todo_list_behind_the_tool_call_bridge_counts_as_available(monkeypatch):
    """todo_list is deferred by default: only ``tool_call`` is in valid_tool_names."""
    from agent.todo_reminders import todo_available
    from session_rules.recovery import TOOL_CALL_NAME
    from tools import deferral, schemas

    agent = SimpleNamespace(valid_tool_names={TOOL_CALL_NAME, "terminal"})
    monkeypatch.setattr(schemas, "get_tool_definitions", lambda **_kw: [])
    monkeypatch.setattr(deferral, "scoped_deferrable_names", lambda _defs: frozenset({"todo_list"}))
    assert todo_available(agent)
    monkeypatch.setattr(deferral, "scoped_deferrable_names", lambda _defs: frozenset({"web_search"}))
    assert not todo_available(agent)
    assert not todo_available(SimpleNamespace(valid_tool_names={"terminal"}))
