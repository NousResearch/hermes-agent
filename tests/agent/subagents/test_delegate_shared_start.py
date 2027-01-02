"""Shared start: the skills and files a task names open its child's first message, the same bytes for every sibling."""

import json
import os
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

from tests.agent.subagents.test_delegate_after import MARK, _first_turn, _parent
from tests.fakes.fake_llm_provider import Text, ToolCall

def test_siblings_start_with_one_identical_block_and_a_repeat_load_sends_nothing_again(tmp_path, monkeypatch):
    from agent.subagents.prefix_gate import PrefixCacheGate
    from agent.subagents.spawn import delegate_task

    spec = tmp_path / "spec.md"
    spec.write_text("SPEC-LINE-1\napi_key=sk-proj-abcdefghijklmnopqrstuvwxyz0123456789ABCD\n", encoding="utf-8")

    first, at_gate, sent_early, answered = threading.Lock(), threading.Semaphore(0), [], threading.Event()
    wait = PrefixCacheGate._wait

    def signalling_wait(self, *args):
        at_gate.release()
        return wait(self, *args)

    monkeypatch.setattr(PrefixCacheGate, "_wait", signalling_wait)

    def responder(record):
        messages = record["body"]["messages"]
        done = sum(m["role"] == "tool" for m in messages)
        if done == 0:
            if first.acquire(blocking=False):
                assert all(at_gate.acquire(timeout=20) for _ in range(2)), "both siblings must reach the gate"
                answered.set()  # only now may the first child's reply begin
            elif not answered.is_set():
                sent_early.append(done)
            return ToolCall("skill_view", {"name": "team-rules"})
        return ToolCall("read_file", {"path": str(spec)}) if done == 1 else Text("done")

    shared = {"skills": ["team-rules"], "files": [str(spec)]}
    with _parent(responder, tmp_path) as (parent, srv):
        out = json.loads(delegate_task(tasks=[{"goal": f"review module number {i}", "context": f"own context {i}", **shared}
                                              for i in range(3)], parent_agent=parent))
        requests = srv.main_requests()

    assert [r["status"] for r in out["results"]] == ["completed"] * 3
    assert answered.is_set() and sent_early == [], "siblings wait until the first one's request filled the cache"
    firsts = [_first_turn(r) for r in requests if not any(m["role"] == "tool" for m in r["messages"])]
    assert len(firsts) == 3
    blocks = {text.partition("CONTEXT:\n")[0] for text in firsts}
    assert len(blocks) == 1, "every sibling must open with the same bytes"
    block = blocks.pop()
    assert MARK in block and "SPEC-LINE-1" in block
    assert "abcdefghijklmnopqrstuvwxyz0123456789" not in block  # read_file's secret masking applies
    assert sorted(t[len(block):] for t in firsts) == [
        f"CONTEXT:\nown context {i}\n\nTASK:\nreview module number {i}" for i in range(3)]
    repeats = [m["content"] for r in requests for m in r["messages"] if m["role"] == "tool"]
    assert repeats and all('"unchanged"' in t for t in repeats), "a child must not receive the material a second time"


def test_the_shared_block_has_its_own_cache_breakpoint_whatever_context_follows():
    from agent.prompt_caching import apply_anthropic_cache_control
    from agent.subagents.progress import child_task_message

    block = "SHARED MATERIAL:\n" + "y" * 3000 + "\n\n"
    planned = [apply_anthropic_cache_control([{"role": "system", "content": "sys"},
                                              {"role": "user", "content": child_task_message("do it", ctx, block)}])[1]["content"]
               for ctx in ("context one", "context two")]
    assert planned[0][0] == planned[1][0] and planned[0][0]["text"] == block and "cache_control" in planned[0][0]


def test_material_that_cannot_be_given_whole_refuses_the_call_before_any_request(tmp_path):
    from agent.subagents.registry import list_active_subagents
    from agent.subagents.spawn import delegate_task

    long_file = tmp_path / "long.txt"
    long_file.write_text("line\n" * 5000, encoding="utf-8")
    good = {"goal": "a task that is fine", "skills": ["team-rules"]}
    with _parent([], tmp_path) as (parent, srv):
        refused = json.loads(delegate_task(tasks=[
            good, {"goal": "needs a missing skill", "skills": ["no-such-skill"]},
            {"goal": "needs a huge file", "files": [str(long_file), str(tmp_path / "gone.md")]}], parent_agent=parent))
        assert srv.main_requests() == []
        assert list_active_subagents() == [] and parent._active_children == []
        assert json.loads(delegate_task(tasks=[good], parent_agent=parent))["results"][0]["status"] == "completed"
    for named in ("no-such-skill", "long.txt", "5000 lines", "gone.md", "No subagent was started"):
        assert named in refused["error"]


def test_a_waiting_tasks_file_its_source_never_wrote_stops_it_and_what_waits_for_it(tmp_path):
    from agent.subagents.spawn import delegate_task

    tasks = [{"goal": "build the feature now"},
             {"goal": "review what was built", "after": ["0"], "files": [str(tmp_path / "never.txt")]},
             {"goal": "fix what the review found", "after": ["1"]}]
    with _parent(lambda record: Text("built"), tmp_path) as (parent, srv):
        out = json.loads(delegate_task(tasks=tasks, parent_agent=parent))["results"]
        assert len(srv.main_requests()) == 1, "only the build may reach the model"
    assert out[0]["status"] == "completed" and out[1]["status"] != "completed"
    assert "never.txt" in out[1]["error"]
    assert out[2]["not_started"] is True and "task 1 (review what was built)" in out[2]["error"]


def test_what_a_child_may_not_load_is_refused_even_when_a_sibling_loaded_it(tmp_path, monkeypatch):
    from agent.subagents import spawn

    build, limits = spawn._build_child_agent, []

    def build_restricted(*args, **kwargs):
        child = build(*args, **kwargs)
        child.valid_tool_names = set(child.valid_tool_names) - limits.pop(0)
        return child

    monkeypatch.setattr(spawn, "_build_child_agent", build_restricted)
    spec = tmp_path / "spec.md"
    spec.write_text("SPEC-LINE-1", encoding="utf-8")
    shared = {"skills": ["team-rules"], "files": [str(spec)]}
    with _parent([], tmp_path) as (parent, srv):
        for missing in ("skill_view", "read_file"):
            limits[:] = [set(), {missing}]
            error = json.loads(spawn.delegate_task(
                tasks=[{"goal": "a full subagent", **shared}, {"goal": "a restricted one", **shared}],
                parent_agent=parent)).get("error", "")
            assert f"this subagent has no {missing} tool" in error and "Task 1" in error and "Task 0" not in error
        assert srv.main_requests() == []


def test_titles_and_previews_show_the_goal_not_the_material(tmp_path):
    from agent.subagents.spawn import delegate_task

    with _parent(lambda record: Text("done"), tmp_path) as (parent, _):
        delegate_task(tasks=[{"goal": "audit the billing module", "skills": ["team-rules"], "context": "be brief"},
                             {"goal": "summarise the audit", "after": ["0"]}], parent_agent=parent)
        db = parent._session_db
        with closing(sqlite3.connect(Path(os.environ["HERMES_HOME"]) / "state.db")) as conn:
            titles = dict(conn.execute("SELECT id, title FROM sessions WHERE source = 'subagent'"))
        previews = db.sessions.previews_for(list(titles))
    assert set(titles.values()) == {"Subagent: audit the billing module", "Subagent: summarise the audit"}
    assert set(previews.values()) == {"audit the billing module", "summarise the audit"}
