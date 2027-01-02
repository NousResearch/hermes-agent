"""Every live-subagent surface names what a child runs on, without costing the task name on a narrow terminal."""

from types import SimpleNamespace

import pytest
from prompt_toolkit.utils import get_cwidth

from agent.subagents import registry
from hermes_cli.cli_subagent_monitor import SubagentMonitor, model_tag

LONG = "vendor/claude-haiku-5-5-extended-context-preview-20261231"
GOAL = "audit the payment retry path"


class _Child(SimpleNamespace):
    """Weak-referenceable, as a real child agent is."""


def _child(**over):
    fields = {"model": "claude-haiku-5-5", "provider": "anthropic",
              "reasoning_config": {"enabled": True, "effort": "low"}}
    return _Child(**{**fields, **over})


@pytest.fixture
def registered():
    ids = []

    def add(child, sid="sa-0-vis"):
        registry._register_subagent({"subagent_id": sid, "goal": GOAL, "agent": child, "status": "running",
                                     "model": child.model, "started_at": 1.0, "tool_count": 0})
        ids.append(sid)
        return next(r for r in registry.list_active_subagents() if r["subagent_id"] == sid)

    yield add
    for sid in ids:
        registry._unregister_subagent(sid)


def test_roster_row_names_provider_and_effort(registered):
    row = registered(_child())
    assert (row["provider"], row["reasoning_effort"]) == ("anthropic", "low")
    assert model_tag(row) == "claude-haiku-5-5 · anthropic · low"


def test_persistent_effort_reports_what_was_sent_not_the_setting(registered):
    child = _child(reasoning_config={"enabled": True, "effort": "persistent"},
                   _wire_reasoning_config={"enabled": True, "effort": "high"})
    assert registered(child)["reasoning_effort"] == "high"
    del child._wire_reasoning_config  # nothing sent yet: unknown, never the setting
    assert registry.list_active_subagents()[-1]["reasoning_effort"] is None


def _monitor(model):
    monitor = SubagentMonitor(SimpleNamespace(agent=SimpleNamespace(session_id="owner")))
    monitor.entries = [{"subagent_id": "sa-0-vis", "goal": GOAL, "model": model, "reasoning_effort": "low",
                        "elapsed": 7, "last_tool": "read_file", "status": "running"}]
    return monitor


def _roster_line(monitor, columns):
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from hermes_cli.cli_subagent_monitor import build_monitor_application

    with create_pipe_input() as pipe:
        output = DummyOutput()
        output.get_size = lambda: Size(rows=14, columns=columns)
        app = build_monitor_application(monitor, input=pipe, output=output)
        roster = app.layout.container.children[1].content.content
        return "".join(text for _, text in roster.text())


@pytest.mark.parametrize("columns", [40, 60, 72, 80, 100])
@pytest.mark.parametrize("surface", ["dock", "roster"])
def test_a_long_model_id_never_costs_the_task_name(surface, columns):
    def render(model):
        monitor = _monitor(model)
        return (monitor.dock_text(columns=columns, rows=30) if surface == "dock"
                else _roster_line(monitor, columns))

    without, with_model = render(None), render(LONG)
    assert (GOAL in without) <= (GOAL in with_model)
    assert all(get_cwidth(line) <= columns for line in with_model.splitlines())


@pytest.mark.parametrize("surface", ["dock", "roster"])
def test_a_wide_terminal_shows_the_whole_route_label(surface):
    monitor = _monitor(LONG)
    text = monitor.dock_text(columns=200, rows=30) if surface == "dock" else _roster_line(monitor, 200)
    assert GOAL in text and "extended-context-preview-20261231 · " in text


def test_progress_events_and_start_line_name_the_live_route():
    from agent.subagents.progress import _ChildProgressRelay

    events, lines = [], []
    relay = _ChildProgressRelay(0, GOAL, SimpleNamespace(print_above=lines.append),
                                lambda *a, **kw: events.append(kw), 1, "sa-0-vis", None, 0, "parent-model", None, {})
    child = _child()
    relay.stamp_route(child)
    relay("subagent.start")
    assert (events[-1]["model"], events[-1]["provider"], events[-1]["reasoning_effort"]) == (
        "claude-haiku-5-5", "anthropic", "low")
    assert "[claude-haiku-5-5 · anthropic · low]" in lines[0]
    child.provider = "openrouter"  # a fallback took over
    relay("subagent.start")
    assert events[-1]["provider"] == "openrouter"


def test_a_mixed_batch_completion_names_each_tasks_route():
    from agent.completion_notices.rendering import _format_batch_delegation
    from agent.subagents.batch import _batch_model_label

    assert _batch_model_label([_child(), _child(model="gpt-6-luna")]) == "mixed (see each task)"
    assert _batch_model_label([_child(), _child()]) == "claude-haiku-5-5"
    route = {"provider": "anthropic", "model": "claude-haiku-5-5", "reasoning_effort": "low"}
    text = _format_batch_delegation(
        {"goals": [GOAL, "other"], "results": [
            {"task_index": 0, "status": "completed", "summary": "done", "route": route},
            {"task_index": 1, "status": "completed", "summary": "done"}]}, "d1", 10.0)
    assert "model=claude-haiku-5-5 · anthropic · low" in text and text.count("model=") == 1


def test_agents_command_lists_each_live_childs_route(registered, monkeypatch):
    from hermes_cli import cli_commands_session_tools as tools

    registered(_child())
    printed = []
    monkeypatch.setattr(tools, "_cp", printed.append)
    view = SimpleNamespace(subagent_rows=lambda busy: registry.list_active_subagents())
    tools._print_live_subagents(None, view)
    assert any("sa-0-vis · running · claude-haiku-5-5 · anthropic · low" in line for line in printed)
