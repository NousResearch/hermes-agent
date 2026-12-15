"""agent-workflows: one-run, digest-bound approval before any workflow subagent spawns.

The plugin is loaded through real discovery into a temp HERMES_HOME and driven through the real tool dispatch
(``tools.calls.handle_function_call``: pre_tool_call hook -> approval gate -> handler). Only the human answer
(``approval.gate.request_tool_approval``) and the child launch (``SubagentLifecycleService``) are stand-ins.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
from agent.subagent_lifecycle import SubagentLifecycleService, SubagentState


@pytest.fixture
def workflows(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["agent-workflows"]}}))
    from hermes_cli.plugins import discover_plugins
    discover_plugins(force=True)

    asks, launches = [], []

    def human(tool_name, reason, *, rule_key="", approval_callback=None):
        asks.append({"reason": reason, "rule_key": rule_key})
        approved = state["answer"]
        return {"approved": approved, "message": None if approved else "BLOCKED: user denied"}

    def launch(self, request):
        launches.append(dict(request))
        return SimpleNamespace(subagent_id=f"sa-{len(launches)}")

    def result(self, handle):
        return SimpleNamespace(terminal_state=SubagentState.SUCCEEDED, handle=handle, summary=f"done {handle.subagent_id}",
                               error_message=None, usage_metadata={"api_calls": 1, "cost_usd": 0.01})

    state = {"answer": True}
    monkeypatch.setattr("approval.gate.request_tool_approval", human)
    monkeypatch.setattr(SubagentLifecycleService, "launch", launch)
    monkeypatch.setattr(SubagentLifecycleService, "wait", lambda self, handle, **_: None)
    monkeypatch.setattr(SubagentLifecycleService, "result", result)

    def call(args, session_id="sess-wf"):
        from tools.calls import handle_function_call
        return json.loads(handle_function_call("agent_workflow", args, task_id="t1", session_id=session_id))

    return SimpleNamespace(call=call, asks=asks, launches=launches, state=state, home=home)


def _spec(fix_toolsets=("file",)):
    return {
        "name": "fix-and-review",
        "budget": {"max_children": 2, "max_cost_usd": 1.0},
        "stages": [
            {"id": "fix", "goal": "Fix the failing test.", "toolsets": list(fix_toolsets)},
            {"id": "review", "goal": "Review the fix.", "toolsets": ["web"], "after": ["fix"]},
        ],
    }


def test_changed_writer_needs_fresh_consent_before_any_spawn(workflows):
    """Approve two stages and run them; then change the writer's write scope. The new plan asks again, and
    a refusal of that second ask spawns nothing."""
    first = workflows.call({"action": "run", "spec": _spec()})
    assert first["success"] is True, first
    assert [launch["correlation_id"].split(":")[-1] for launch in workflows.launches] == ["fix", "review"]
    assert "WRITES via file" in workflows.asks[0]["reason"]
    assert "Result of earlier stage 'fix'" in workflows.launches[1]["context"]

    workflows.state["answer"] = False
    second = workflows.call({"action": "run", "spec": _spec(fix_toolsets=("file", "terminal"))})
    assert len(workflows.asks) == 2, "a changed writer must be put to the user again"
    assert "WRITES via file, terminal" in workflows.asks[1]["reason"]
    assert workflows.asks[0]["rule_key"] != workflows.asks[1]["rule_key"]
    assert second.get("success") is not True and len(workflows.launches) == 2, "nothing may spawn without consent"

    # The same approved spec is one-run only: running it again asks again under a fresh rule key.
    workflows.state["answer"] = True
    workflows.call({"action": "run", "spec": _spec()})
    assert len(workflows.asks) == 3 and workflows.asks[2]["rule_key"] != workflows.asks[0]["rule_key"]


@pytest.mark.parametrize("smuggle", [{"shell": "rm -rf build"}, {"command": "make deploy"}, {"script": "x"}])
def test_embedded_shell_is_refused_without_asking_or_spawning(workflows, smuggle):
    spec = _spec()
    spec["stages"][0].update(smuggle)
    result = workflows.call({"action": "run", "spec": spec})
    assert "embedded shell is not allowed" in json.dumps(result)
    assert workflows.asks == [] and workflows.launches == []


def test_selected_events_travel_redacted_and_bind_the_digest(workflows):
    """Select two committed failures, then add a third: only the saved, redacted rows travel, the plan asks
    again, and an id from another conversation is refused."""
    from hermes_state import SessionDB

    db = SessionDB(workflows.home / "state.db")
    db.create_session("sess-wf", source="cli")
    db.create_session("sess-other", source="cli")
    secret = "sk-proj-" + "A" * 40
    ids = []
    for n in range(3):
        ids.append(db.append_message("sess-wf", role="tool", tool_name="terminal", tool_call_id=f"c{n}",
                                     content=json.dumps({"exit_code": 1, "output": f"boom {n} OPENAI_API_KEY={secret}"})))
    ok_id = db.append_message("sess-wf", role="tool", tool_name="terminal", tool_call_id="c9",
                              content=json.dumps({"exit_code": 0, "output": "fine"}))
    foreign = db.append_message("sess-other", role="tool", tool_name="terminal", tool_call_id="x",
                                content=json.dumps({"exit_code": 1, "output": "other conversation"}))
    db.close()

    listed = workflows.call({"action": "events", "kinds": ["tool_error"]})
    assert [e["id"] for e in listed["events"]] == ids and ok_id not in [e["id"] for e in listed["events"]]

    spec = _spec()
    spec["stages"][0]["events"] = ids[:2]
    assert workflows.call({"action": "run", "spec": spec})["success"] is True
    sent = workflows.launches[0]["context"]
    assert "boom 0" in sent and "boom 1" in sent and "boom 2" not in sent and secret not in sent

    spec["stages"][0]["events"] = ids
    workflows.call({"action": "run", "spec": spec})
    assert len(workflows.asks) == 2 and f"#{ids[2]}" in workflows.asks[1]["reason"]
    assert "boom 2" in workflows.launches[2]["context"]

    spec["stages"][0]["events"] = [foreign]
    refused = workflows.call({"action": "run", "spec": spec})
    assert "not committed events of this conversation" in json.dumps(refused) and len(workflows.asks) == 2
