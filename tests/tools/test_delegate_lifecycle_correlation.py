"""Hooks fired for and inside a delegated child name the parent's ``delegate_task`` call."""

import json
import os
from pathlib import Path

from agent.subagents.spawn import delegate_task
from hermes_cli import plugins
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home


def test_every_hook_of_a_delegated_child_names_the_call_that_started_it(tmp_path, monkeypatch):
    """The real delegate_task with two same-goal children, then a continue of the first, only the model scripted.
    A call the parent makes itself never carries the field."""
    note = tmp_path / "note.txt"
    note.write_text("hi", encoding="utf-8")
    seen: list[tuple[str, dict]] = []
    hooks = plugins.get_plugin_manager()._hooks
    for name in ("subagent_start", "pre_tool_call", "post_tool_call", "subagent_stop"):
        monkeypatch.setitem(hooks, name, [lambda _name=name, **kw: seen.append((_name, kw))])

    def model(request):  # every turn reads the file once, then answers
        return Text("done") if request["body"]["messages"][-1]["role"] == "tool" else ToolCall("read_file", {"path": str(note)})

    def ids(start, hook, key="parent_tool_call_id"):
        return sorted(str(kw.get(key, "absent")) for name, kw in seen[start:] if name == hook)

    with FakeLLMServer(model) as srv:
        write_hermes_home(Path(os.environ["HERMES_HOME"]), srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW)
        db = open_persistence(profile_scope(home=Path(os.environ["HERMES_HOME"])))
        parent = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                         session_db=db, persistence=db, session_id="parent", quiet_mode=True, platform="cli",
                         enabled_toolsets=["file", "delegation"])
        parent.run_conversation("read the note")
        assert ids(0, "pre_tool_call") == ids(0, "post_tool_call") == ["absent"]

        spawned = len(seen)
        out = json.loads(delegate_task(tasks=[{"goal": "read the note file"}] * 2, parent_agent=parent,
                                       request_id="call-A"))
        assert "error" not in out, out
        for hook in ("subagent_start", "pre_tool_call", "post_tool_call", "subagent_stop"):
            assert ids(spawned, hook) == ["call-A", "call-A"], hook
        assert ids(spawned, "subagent_start", "task_index") == ids(spawned, "subagent_stop", "task_index") == ["0", "1"]

        first = next(kw["child_subagent_id"] for name, kw in seen if name == "subagent_start")
        continued = len(seen)
        out = json.loads(delegate_task(action="continue", subagent_id=first, message="read the note file again", parent_agent=parent,
                                       request_id="call-B"))
        assert "error" not in out, out
        for hook in ("subagent_start", "pre_tool_call", "post_tool_call", "subagent_stop"):
            assert ids(continued, hook) == ["call-B"], hook
        parent.close()
