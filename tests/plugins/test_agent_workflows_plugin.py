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
from agent.subagent_lifecycle import SubagentHandle, SubagentLifecycleService, SubagentState


@pytest.fixture
def workflows(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["agent-workflows"]}}))
    from hermes_cli.plugins import discover_plugins
    discover_plugins(force=True)

    asks, launches = [], []

    def human(tool_name, reason, *, rule_key="", approval_callback=None, detail=""):
        asks.append({"reason": reason, "rule_key": rule_key, "detail": detail})
        if state.get("on_ask"):
            state.pop("on_ask")()
        approved = state["answer"]
        return {"approved": approved, "message": None if approved else "BLOCKED: user denied"}

    def launch(self, request):
        launches.append(dict(request))
        return SimpleNamespace(subagent_id=f"sa-{len(launches)}")

    resumes, cancels = [], []

    def result(self, handle):
        if any(sid == handle.subagent_id for sid, _ in resumes):  # the handle now reports its resumed turn
            if state["resume_refusal"]:
                return SimpleNamespace(terminal_state=SubagentState.FAILED, handle=handle, summary=None,
                                       error_classification="RESUME_REFUSED", error_message=state["resume_refusal"],
                                       usage_metadata={})
            return SimpleNamespace(terminal_state=SubagentState.SUCCEEDED, handle=handle, error_classification=None,
                                   summary=f"re-reviewed by {handle.subagent_id}", error_message=None,
                                   usage_metadata={"api_calls": 1, "cost_usd": 0.01})
        return SimpleNamespace(terminal_state=SubagentState.SUCCEEDED, handle=handle, summary=f"done {handle.subagent_id}",
                               error_classification=None, error_message=None,
                               usage_metadata={"api_calls": 1, "cost_usd": 0.01})

    def resume(self, handle, message, *, wait=True):
        resumes.append((handle.subagent_id, message))
        return SimpleNamespace(ready=False, handle=handle)

    def wait(self, handle, **_):
        return SimpleNamespace(completed=state["children_finish"])

    def cancel(self, handle, *, reason):
        cancels.append((handle.subagent_id, reason))
        state["children_finish"] = True

    state = {"answer": True, "resume_refusal": None, "children_finish": True}
    monkeypatch.setattr("approval.gate.request_tool_approval", human)
    monkeypatch.setattr(SubagentLifecycleService, "resume", resume)
    monkeypatch.setattr(SubagentLifecycleService, "launch", launch)
    monkeypatch.setattr(SubagentLifecycleService, "wait", wait)
    monkeypatch.setattr(SubagentLifecycleService, "cancel", cancel)
    monkeypatch.setattr(SubagentLifecycleService, "result", result)

    def call(args, session_id="sess-wf"):
        from tools.calls import handle_function_call
        return json.loads(handle_function_call("agent_workflow", args, task_id="t1", session_id=session_id))

    return SimpleNamespace(call=call, asks=asks, launches=launches, resumes=resumes, cancels=cancels, state=state,
                           home=home)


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
    assert "fix: WRITES [file]" in workflows.asks[0]["reason"]
    assert "Result of earlier stage 'fix'" in workflows.launches[1]["context"]

    workflows.state["answer"] = False
    second = workflows.call({"action": "run", "spec": _spec(fix_toolsets=("file", "terminal"))})
    assert len(workflows.asks) == 2, "a changed writer must be put to the user again"
    assert "fix: WRITES [file, terminal]" in workflows.asks[1]["reason"]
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


def test_reviewer_is_continued_with_both_fix_receipts_once_or_paused_for_reassignment(workflows):
    """review -> fix-a, fix-b -> the SAME reviewer subagent gets one turn carrying both receipts. When that
    subagent cannot be continued (expired, endpoint changed), the stage pauses and nothing after it runs."""
    spec = {"name": "review-loop", "budget": {"max_children": 5}, "stages": [
        {"id": "review", "goal": "Review the change.", "toolsets": ["file"]},
        {"id": "fix-a", "goal": "Fix finding A.", "toolsets": ["file"], "after": ["review"]},
        {"id": "fix-b", "goal": "Fix finding B.", "toolsets": ["file"], "after": ["review"]},
        {"id": "re-review", "continue": "review", "goal": "Check both fixes.", "receipts": ["fix-a", "fix-b"]},
        {"id": "ship", "goal": "Write the release note.", "toolsets": ["file"], "after": ["re-review"]},
    ]}
    ran = workflows.call({"action": "run", "spec": spec})
    assert ran["success"] is True, ran
    assert "re-review: continues review; gets fix-a, fix-b" in workflows.asks[0]["reason"]
    reviewer = "sa-1"  # the first launch
    assert [sid for sid, _ in workflows.resumes] == [reviewer], "one continued turn, on the original reviewer"
    message = workflows.resumes[0][1]
    assert message.count("done sa-2") == 1 and message.count("done sa-3") == 1, message

    twice = json.loads(json.dumps(spec))
    twice["stages"].insert(4, {"id": "again", "continue": "re-review", "goal": "x", "receipts": ["fix-a"]})
    assert "a second time" in json.dumps(workflows.call({"action": "preview", "spec": twice}))

    workflows.state["resume_refusal"] = "Subagent 'sa-6' ran on provider 'a', and its route now resolves to 'b'"
    paused = workflows.call({"action": "run", "spec": spec})
    stages = {s["id"]: s for s in paused["stages"]}
    assert paused["success"] is False and paused["paused"] == ["re-review"]
    assert "could not continue" in stages["re-review"]["reason"] and stages["ship"]["state"] == "SKIPPED"
    assert len(workflows.launches) == 4 + 3, "the paused run launched only review and the two fixes"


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


def test_old_compacted_events_stay_selectable_and_rewound_ones_are_refused(workflows):
    """An event older than the listing window is still selected by id, and one compression archived keeps
    its saved text; a rewound row is refused before any ask."""
    import sqlite3

    from hermes_state import SessionDB

    db = SessionDB(workflows.home / "state.db")
    db.create_session("sess-wf", source="cli")
    old = db.append_message("sess-wf", role="tool", tool_name="terminal", tool_call_id="old",
                            content=json.dumps({"output": "old boom", "exit_code": 2}))
    archived = db.append_message("sess-wf", role="tool", tool_name="terminal", tool_call_id="arc",
                                 content=json.dumps({"output": "archived boom", "exit_code": 3}))
    rewound = db.append_message("sess-wf", role="tool", tool_name="terminal", tool_call_id="rw",
                                content=json.dumps({"output": "rewound boom", "exit_code": 4}))
    for n in range(2100):
        db.append_message("sess-wf", role="assistant", content=f"step {n}")
    late = db.append_message("sess-wf", role="tool", tool_name="terminal", tool_call_id="late",
                             content=json.dumps({"output": "x" * 50000 + " late boom", "exit_code": 1}))
    db.close()
    with sqlite3.connect(workflows.home / "state.db") as conn:
        conn.execute("UPDATE messages SET active = 0, compacted = 1 WHERE id = ?", (archived,))
        conn.execute("UPDATE messages SET active = 0, compacted = 0 WHERE id = ?", (rewound,))

    spec = _spec()
    spec["stages"][0]["events"] = [old, archived, late]
    assert workflows.call({"action": "run", "spec": spec})["success"] is True
    sent = workflows.launches[0]["context"]
    assert "old boom" in sent and "archived boom" in sent and "bytes cut" in sent

    listed = workflows.call({"action": "events", "kinds": ["tool_error"]})
    assert [e["id"] for e in listed["events"]] == [late] and listed["more"] is True, listed

    spec["stages"][0]["events"] = [rewound]
    refused = json.dumps(workflows.call({"action": "run", "spec": spec}))
    assert "rewound" in refused and len(workflows.asks) == 1 and len(workflows.launches) == 2


def test_an_event_whose_compressed_copy_was_rewound_is_refused_even_after_approval(workflows):
    """Compression copies a failure into the child conversation; a rewind there removes the copy, so the
    parent's original id is no longer in the display history. Selecting it is refused, also when the rewind
    lands while the approval card is open."""
    from agent.context_compressor import SUMMARY_PREFIX
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    db = open_persistence(profile_scope())
    db.sessions.create(NewSession("sess-root", "cli"))
    call = {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    tail = [{"role": "user", "content": "run it"}, {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "content": json.dumps({"output": "undone boom", "exit_code": 2}),
             "tool_name": "terminal", "tool_call_id": "c1"}, {"role": "assistant", "content": "it failed"}]
    db.messages.append_batch("sess-root", [NewMessage.from_live(m) for m in [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, *tail]])
    original = next(r.as_wire_row()["id"] for r in db.messages.read_transcript_page(
        "sess-root", TranscriptRead(view=TranscriptView.DISPLAY)).rows if r.as_wire_row()["role"] == "tool")
    assert db.coordination.try_acquire_compression_lock(session_id="sess-root", holder="t")
    db.lineage.publish_compression_child("sess-root", CompressionChild(session_id="sess-wf", source="cli"), [
        NewMessage.from_live(m) for m in [{"role": "user", "content": SUMMARY_PREFIX + "\nsummary"}, *tail]],
        compression_lock_holder="t")
    db.coordination.release_compression_lock(session_id="sess-root", holder="t")

    spec = _spec()
    spec["stages"][0]["events"] = [original]
    workflows.state["on_ask"] = lambda: db.messages.rewind_user_turn("sess-wf", 0)
    during = json.dumps(workflows.call({"action": "run", "spec": spec}))
    assert len(workflows.asks) == 1 and workflows.launches == [] and "undone boom" not in during, during

    after = json.dumps(workflows.call({"action": "run", "spec": spec}))
    assert "rewound" in after and len(workflows.asks) == 1 and workflows.launches == [], after


def test_long_results_are_classified_by_their_outer_fields_and_skipped_by_prompt_searches(workflows):
    """A long result is a failure only when its own top-level fields say so (a nested ``error`` is data), and a
    search for prompts never classifies tool rows, so many long results cannot end it before the prompt."""
    from hermes_state import SessionDB

    db = SessionDB(workflows.home / "state.db")
    db.create_session("sess-wf", source="cli")
    pad = "x" * 20000
    prompt = db.append_message("sess-wf", role="user", content="please fix the parser")
    for n in range(20):
        db.append_message("sess-wf", role="tool", tool_name="terminal", tool_call_id=f"ok{n}",
                          content=json.dumps({"output": pad, "exit_code": 0}))
    nested = db.append_message("sess-wf", role="tool", tool_name="web", tool_call_id="nested",
                               content=json.dumps({"data": {"error": "example"}, "output": pad, "success": True}))
    failed = db.append_message("sess-wf", role="tool", tool_name="terminal", tool_call_id="bad",
                               content=json.dumps({"exit_code": 1, "output": pad}))
    db.close()

    prompts = workflows.call({"action": "events", "kinds": ["user"]})
    assert [e["id"] for e in prompts["events"]] == [prompt] and prompts["more"] is False, prompts
    errors = workflows.call({"action": "events", "kinds": ["tool_error"], "last": 2})
    assert [e["id"] for e in errors["events"]] == [failed], errors
    results = workflows.call({"action": "events", "kinds": ["tool_result"], "tools": ["web"]})
    assert [e["id"] for e in results["events"]] == [nested], results


def test_approval_shows_every_task_and_children_get_exactly_the_approved_tools(workflows):
    """The card's expandable body carries each stage's full task; children launch with exactly the approved
    toolsets; a stage with skills (skill_manage writes) is shown as a writer; an empty toolset list is refused."""
    spec = _spec()
    spec["stages"][1]["goal"] = "Review the fix. " + "Check every caller of parse_config carefully. " * 4
    spec["stages"][1]["toolsets"] = ["skills"]
    assert workflows.call({"action": "run", "spec": spec})["success"] is True
    assert spec["stages"][1]["goal"].strip() in workflows.asks[0]["detail"]
    assert "review: WRITES [skills]" in workflows.asks[0]["reason"]
    # Desktop's card shows only the body: it must carry the cap, ceiling and write scopes too.
    summary = workflows.asks[0]["reason"].splitlines()[:-1]
    assert summary == workflows.asks[0]["detail"].splitlines()[:len(summary)]
    # The ceiling says when it is checked and that a running stage can overshoot it, never "spend <= $X".
    assert "checked before each stage starts; a running stage can overshoot it" in summary[1]
    assert all(launch["exact_toolsets"] is True for launch in workflows.launches)
    empty = _spec(fix_toolsets=())
    assert "at least one toolset" in json.dumps(workflows.call({"action": "preview", "spec": empty}))


def test_stage_inputs_over_the_lifecycle_limits_are_refused_before_approval(workflows):
    spec = {"name": "loop", "budget": {"max_children": 6}, "stages": [
        {"id": "review", "goal": "Review.", "toolsets": ["file"]},
        *({"id": f"fix-{n}", "goal": "Fix.", "toolsets": ["file"], "after": ["review"]} for n in range(4)),
        {"id": "re-review", "continue": "review", "goal": "Check.", "receipts": [f"fix-{n}" for n in range(4)]},
    ]}
    refused = json.dumps(workflows.call({"action": "run", "spec": spec}))
    assert "the limit is 16000" in refused and workflows.asks == [] and workflows.launches == []


def test_interrupted_workflow_cancels_running_children_and_starts_nothing_more(workflows, monkeypatch):
    """The tool deadline or /stop sets the handler thread's interrupt bit: running children are cancelled
    and joined, and the later stage never launches."""
    workflows.state["children_finish"] = False
    monkeypatch.setattr("tools.context.is_interrupted", lambda: bool(workflows.launches))
    monkeypatch.setattr("tools.context.get_interrupt_reason", lambda: "tool timed out")
    ran = workflows.call({"action": "run", "spec": _spec()})
    stages = {s["id"]: s for s in ran["stages"]}
    assert ran["success"] is False and ran["cancelled"] == "tool timed out", ran
    assert [launch["correlation_id"].split(":")[-1] for launch in workflows.launches] == ["fix"]
    assert workflows.cancels and stages["review"]["state"] == "SKIPPED"


@pytest.mark.parametrize("backup_works", [True, False])
def test_a_stage_answered_by_a_fallback_names_the_model_that_answered(workflows, monkeypatch, backup_works):
    """When a fallback took over a stage, the result says which provider and model answered; a stage whose
    fallback failed too was answered by nobody. The child runs through the real ``_run_single_child`` and the
    real terminal result."""
    from agent.subagents.spawn import _run_single_child
    from tests.agent.subagents.test_delegate_stale_heartbeat_collect import _Child, _parent

    class Child(_Child):
        provider, model = "first-provider", "first-model"

        def run_conversation(self, **_kwargs):
            if self.session_id == "sa-2":  # what installing a fallback route leaves on the agent
                self.provider, self.model, self._fallback_activated = "backup-provider", "backup-model", True
                if not backup_works:
                    return {"final_response": "", "failed": True, "error": "402", "api_calls": 2, "messages": []}
            return {"final_response": "done", "completed": True, "api_calls": 1, "messages": []}

    def result(self, handle):
        entry = _run_single_child(0, "goal", child=Child(handle.subagent_id), parent_agent=_parent())
        launched = SubagentHandle(1, handle.subagent_id, None, None, 0.0, "first-provider", "first-model", "leaf", 1, "")
        return SubagentLifecycleService._finish(launched, entry, None, SubagentState.INTERRUPTED)

    monkeypatch.setattr(SubagentLifecycleService, "result", result)
    ran = workflows.call({"action": "run", "spec": _spec()})
    fix, review = ran["stages"]
    assert (fix["provider"], fix["model"]) == ("first-provider", "first-model") and "fallback" not in fix
    assert (review["provider"], review["model"], review["fallback"]) == ("backup-provider", "backup-model", True)
    assert review["state"] == ("SUCCEEDED" if backup_works else "FAILED")
    assert ran["answered_by_fallback"] == (["review"] if backup_works else [])
