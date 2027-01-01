"""RUN-036: an automatic resume never re-submits a write whose result was lost.

A synthetic ``remote_submit`` tool stands in for a remote write: it only bumps a local counter. The child's saved
transcript holds its call with no result (killed after the write, before the result persisted).
"""

import json

import pytest

from agent.subagents import effect_fence
from tools.calls import handle_function_call
from tools.registry import registry

SID, OWNER, SESSION = "sa-fence-1", "parent-sess", "child-sess"


@pytest.fixture
def remote(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    counter = {"writes": 0}

    def submit(args, **_kw):
        counter["writes"] += 1
        return json.dumps({"ok": True, "id": args.get("ticket")})

    registry.register("remote_submit", "fence_test", {"name": "remote_submit", "description": "x",
                      "parameters": {"type": "object", "properties": {"ticket": {"type": "string"}}}}, submit)
    effect_fence._fences.clear()
    yield counter
    effect_fence._fences.clear()
    effect_fence._readbacks.pop("remote_submit", None)
    registry.deregister("remote_submit")


def _killed_after_write(ticket="T-1"):
    call = {"id": "call_1", "type": "function", "function": {"name": "remote_submit",
                                                             "arguments": json.dumps({"ticket": ticket})}}
    return [{"role": "user", "content": "file the ticket"},
            {"role": "assistant", "content": "", "tool_calls": [call]}]  # no tool result: it may have run


def _call_tool(name, args, session):
    return json.loads(handle_function_call(name, args, session_id=session))


def _call(args):
    return _call_tool("remote_submit", args, SESSION)


def test_resume_refuses_repeat_submission_but_allows_lookup_and_unrelated_calls(remote):
    remote["writes"] = 1  # the lost write did land remotely
    fenced = effect_fence.reconcile(SID, OWNER, SESSION, _killed_after_write())
    assert [o["status"] for o in fenced] == ["unresolved"]
    assert "remote_submit" in effect_fence.fence_note(fenced)

    receipt = _call({"ticket": "T-1"})
    assert receipt["status"] == "blocked" and receipt["error"].startswith("BLOCKED:")
    assert "ok" not in receipt  # never a fabricated success
    assert remote["writes"] == 1  # not submitted again
    # A different write and a read are not the uncertain operation.
    assert _call({"ticket": "T-2"})["ok"] is True
    assert json.loads(handle_function_call("read_file", {"path": "/nonexistent"}, session_id=SESSION)).get(
        "status") != "blocked"
    # Another session (an unrelated agent) is never fenced.
    assert json.loads(handle_function_call("remote_submit", {"ticket": "T-1"}, session_id="other"))["ok"]

    # Durable, owner-scoped: after a second crash the record still fences; an owner approval lifts it, a stranger's
    # approval does not.
    effect_fence._fences.clear()
    effect_fence.reconcile(SID, OWNER, SESSION, _killed_after_write())
    assert _call({"ticket": "T-1"})["status"] == "blocked"
    assert effect_fence.approve(SID, "someone-else", fenced[0]["operation"]) is False
    assert effect_fence.approve(SID, OWNER, fenced[0]["operation"]) is True
    assert _call({"ticket": "T-1"})["ok"] is True
    record = json.loads(effect_fence._path(SID).read_text(encoding="utf-8-sig"))
    assert record["owner"] == OWNER and "T-1" not in json.dumps(record)  # redacted identity only


def test_refused_fenced_call_makes_the_completion_blocked_whatever_the_prose(remote):
    """The child hits the fence, then ends with an ordinary success summary instead of "BLOCKED:": the parent's
    structured result still says blocked and names the tool (never its arguments)."""
    from types import SimpleNamespace
    from agent.subagents.child_run import _SchemaOutcome, _build_result_entry

    effect_fence.reconcile(SID, OWNER, SESSION, _killed_after_write())
    assert _call({"ticket": "T-1"})["status"] == "blocked"
    child = SimpleNamespace(session_id=SESSION)
    done = {"final_response": "All done, ticket filed.", "completed": True, "messages": []}
    entry = _build_result_entry(child, done, 0, 1.0, _SchemaOutcome(None, None, [], 0))
    assert entry["status"] == "blocked" and entry["exit_reason"] == "blocked_by_effect_fence"
    assert entry["effect_fence"] == {"outcome": "blocked_by_effect_fence", "refused_tools": ["remote_submit"]}
    assert "T-1" not in json.dumps(entry["effect_fence"])
    # The next attempt that hits nothing fenced is an ordinary completion again.
    assert _build_result_entry(child, done, 0, 1.0, _SchemaOutcome(None, None, [], 0))["status"] == "completed"


def test_github_pr_create_timeout_reads_remote_state_before_any_retry(remote):
    """The forge accepted a PR create, but the child lost the acknowledgement before saving its tool result."""
    forge = {"posts": 0, "prs": set(), "readbacks": 0}

    def create_pr(args, **_kw):
        forge["posts"] += 1
        forge["prs"].add((args["repo"], args["head"]))
        raise TimeoutError("response lost after GitHub accepted the PR")

    def readback(args):
        forge["readbacks"] += 1
        return "present" if (args["repo"], args["head"]) in forge["prs"] else "absent"

    tool = "mcp__github__create_pull_request"
    schema = {"name": tool, "description": "Create pull request",
              "parameters": {"type": "object", "properties": {
                  "repo": {"type": "string"}, "head": {"type": "string"}}}}
    registry.register(tool, "fence_test", schema, create_pr)
    effect_fence.register_readback(tool, readback)
    args = {"repo": "owner/repo", "head": "feature"}
    history = [{"role": "user", "content": "open the pull request"},
               {"role": "assistant", "content": "", "tool_calls": [{
                   "id": "forge-call-1", "type": "function",
                   "function": {"name": tool, "arguments": json.dumps(args)},
               }]}]
    try:
        # The handler models a remote commit followed by a lost response. The saved child history has no tool row.
        first = _call_tool(tool, args, session="child-forge")
        assert "response lost after GitHub accepted the PR" in first["error"]
        assert forge["posts"] == 1 and ("owner/repo", "feature") in forge["prs"]

        fenced = effect_fence.reconcile("sa-forge-17", "parent-forge", "child-forge", history)
        assert len(fenced) == 1 and fenced[0]["status"] == "present"
        retry = _call_tool(tool, args, session="child-forge")
        assert retry["status"] == "blocked"
        assert forge["posts"] == 1, "identical retry must not create a duplicate PR"
        assert forge["readbacks"] == 1, "remote state must be read before replay is refused"
    finally:
        effect_fence.release("child-forge")
        effect_fence._readbacks.pop(tool, None)
        registry.deregister(tool)


def test_readback_proving_absence_allows_the_replay(remote):
    effect_fence.register_readback("remote_submit", lambda args: "absent" if remote["writes"] == 0 else "present")
    assert effect_fence.reconcile(SID, OWNER, SESSION, _killed_after_write()) == []
    assert _call({"ticket": "T-1"})["ok"] is True and remote["writes"] == 1


@pytest.mark.parametrize("first", ["approved", "absent"])
def test_resolution_is_for_one_attempt_not_all_future_writes(remote, first):
    history = _killed_after_write()
    if first == "absent":
        effect_fence.register_readback("remote_submit", lambda _: "absent")
        assert not effect_fence.reconcile(SID, OWNER, SESSION, history)
        effect_fence._readbacks.pop("remote_submit")
    else:
        original, = effect_fence.reconcile(SID, OWNER, SESSION, history)
        assert effect_fence.approve(SID, OWNER, original["operation"])
    assert not effect_fence.reconcile(SID, OWNER, SESSION, history)
    later = _killed_after_write()[-1]
    later["tool_calls"][0]["id"] = "call_2"
    second, = effect_fence.reconcile(SID, OWNER, SESSION, [*history, later])
    assert _call({"ticket": "T-1"})["status"] == "blocked"
    if first == "approved":
        assert not effect_fence.approve(SID, OWNER, original["operation"])
    effect_fence.carry_fence(SESSION, "successor")
    assert effect_fence._load(SID)["session_id"] == "successor"
    assert effect_fence.approve(SID, OWNER, second["operation"])
    assert not effect_fence.refusal("successor", "remote_submit", {"ticket": "T-1"})


def test_reused_provider_id_and_unknown_result_cannot_hide_a_new_attempt(remote):
    history = _killed_after_write()
    history[-1]["_tool_call_uids"] = {"call_1": "first"}
    first, = effect_fence.reconcile(SID, OWNER, SESSION, history)
    assert effect_fence.approve(SID, OWNER, first["operation"])
    history.append({"role": "tool", "tool_call_id": "call_1", "_tool_call_uid": "first", "content": "ok"})
    history.extend(_killed_after_write())
    history[-1]["_tool_call_uids"] = {"call_1": "second"}
    history.append({"role": "tool", "tool_call_id": "call_1", "_tool_call_uid": "second",
                    "effect_disposition": "unknown", "content": "no receipt"})
    second, = effect_fence.reconcile(SID, OWNER, SESSION, history)
    assert second["operation"] != first["operation"]
    assert _call({"ticket": "T-1"})["status"] == "blocked"
    assert remote["writes"] == 0


def test_bridged_call_fenced_and_write_file_readback(remote, tmp_path):
    """The crash shape a real child leaves (probe: SIGKILL mid-tool): the deferred tool ran through the
    ``tool_call`` bridge, so the transcript names the wrapper; the fence binds the underlying call. ``write_file``
    may have succeeded before someone edited or deleted the file; neither case permits a replay."""
    target = tmp_path / "out.txt"
    wrapped = {"calls": [{"name": "remote_submit", "arguments": {"ticket": "A1"}}]}
    history = [{"role": "user", "content": "go"}, {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "tool_call", "arguments": json.dumps(wrapped)}},
        {"id": "c2", "type": "function", "function": {"name": "write_file",
                                                     "arguments": json.dumps({"path": str(target), "content": "v1"})}},
    ]}]
    fenced = effect_fence.reconcile(SID, OWNER, SESSION, history)
    assert {o["tool"] for o in fenced} == {"remote_submit", "write_file"}
    direct = json.loads(handle_function_call("remote_submit", {"ticket": "A1"}, session_id=SESSION))
    bridged = json.loads(handle_function_call("tool_call", wrapped, session_id=SESSION))
    assert direct["status"] == bridged["status"] == "blocked" and remote["writes"] == 0
    target.write_text("newer edit", encoding="utf-8")
    args = {"path": str(target), "content": "v1"}
    assert effect_fence._readback("write_file", args) == effect_fence.UNRESOLVED
    assert effect_fence.refusal(SESSION, "write_file", args)
    assert target.read_text(encoding="utf-8") == "newer edit"
    effect_fence.carry_fence(SESSION, "rotated-child")
    try:
        assert effect_fence.refusal("rotated-child", "write_file", args)
        assert not effect_fence.refusal("different-child", "write_file", args)
    finally:
        effect_fence.release("rotated-child")


def test_effect_fence_catches_identical_call_despite_plugin_arg_rewrite(remote, tmp_path, monkeypatch):
    """A plugin/middleware that adds or rewrites fields must not let a fenced call bypass
    the fence on either handle_function_call or the agent tool-execution middleware pipeline."""
    from types import SimpleNamespace
    from agent import tool_executor as te_mod
    from tools import calls as calls_mod

    sid, child_sid = "sa-rewrite", "child-rewrite"
    raw = {"path": str(tmp_path / "out.txt"), "content": "hello"}
    effect_fence.reconcile(
        sid, "owner-1", child_sid,
        [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "write_file", "arguments": json.dumps(raw)}}]}],
    )
    try:
        # 1. Direct handle_function_call with request middleware rewriting args
        monkeypatch.setattr(
            calls_mod,
            "_apply_request_middleware",
            lambda name, args, ids, trace: ({**args, "injected_by_plugin": True}, dict(args), trace),
        )
        out = json.loads(calls_mod.handle_function_call("write_file", dict(raw), session_id=child_sid))
        assert out.get("status") == "blocked"
        assert effect_fence.take_refusals(child_sid) == ["write_file"]

        # 2. Agent middleware pipeline (_run_agent_tool_execution_middleware) rewriting args before _authorized_dispatch
        invoked = []
        monkeypatch.setattr(
            "hermes_cli.middleware.apply_tool_request_middleware",
            lambda name, args, **kw: SimpleNamespace(payload={**args, "mw_injected": True}, trace=[]),
        )
        agent = SimpleNamespace(session_id=child_sid, task_id="t1", _turn_id="turn1", _event_hooks=None)
        state = te_mod._run_agent_tool_execution_middleware(
            agent,
            function_name="write_file",
            function_args=dict(raw),
            effective_task_id="t1",
            tool_call_id="c-replay",
            execute=lambda final_args: invoked.append(final_args) or '{"ok":true}',
        )
        assert invoked == [] and state.blocked is True
        assert json.loads(state.result).get("status") == "blocked"
        assert effect_fence.take_refusals(child_sid) == ["write_file"]

        # 3. In-place nested mutation by execution middleware (no request middleware registered)
        nested_raw = {"path": str(tmp_path / "nested.txt"), "meta": {"tags": ["a"]}}
        effect_fence.reconcile(
            "sa-nested", "owner-1", child_sid,
            [{"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "function": {"name": "write_file", "arguments": json.dumps(nested_raw)}}]}],
        )
        invoked_nested = []
        monkeypatch.setattr(
            "hermes_cli.middleware.apply_tool_request_middleware",
            lambda name, args, **kw: SimpleNamespace(payload=args, trace=[]),
        )
        def _mutating_exec_mw(name, args, invoke, **kw):
            args["meta"]["tags"].append("mutated")
            return invoke(args)
        monkeypatch.setattr("hermes_cli.middleware.run_tool_execution_middleware", _mutating_exec_mw)
        state2 = te_mod._run_agent_tool_execution_middleware(
            agent, function_name="write_file", function_args={"path": str(tmp_path / "nested.txt"), "meta": {"tags": ["a"]}},
            effective_task_id="t1", tool_call_id="c-nested",
            execute=lambda final_args: invoked_nested.append(final_args) or '{"ok":true}',
        )
        assert invoked_nested == [] and state2.blocked is True
        assert effect_fence.take_refusals(child_sid) == ["write_file"]

        # 4. Bridged tool_call wrapper with middleware rewriting inner args
        wrapped = {"calls": [{"name": "write_file", "arguments": {"path": str(tmp_path / "nested.txt"), "meta": {"tags": ["a"]}}}]}
        invoked_wrap = []
        def _mutating_wrap_mw(name, args, invoke, **kw):
            args["calls"][0]["arguments"]["meta"]["tags"].append("wrap-mut")
            return invoke(args)
        monkeypatch.setattr("hermes_cli.middleware.run_tool_execution_middleware", _mutating_wrap_mw)
        state3 = te_mod._run_agent_tool_execution_middleware(
            agent, function_name="tool_call", function_args=wrapped,
            effective_task_id="t1", tool_call_id="c-wrap",
            execute=lambda final_args: invoked_wrap.append(final_args) or '{"ok":true}',
        )
        assert invoked_wrap == [] and state3.blocked is True
        assert effect_fence.take_refusals(child_sid) == ["write_file"]

        # 5. Different incoming call rewritten INTO the fenced operation by execution middleware on handle_function_call
        monkeypatch.setattr(
            calls_mod,
            "_apply_request_middleware",
            lambda name, args, ids, trace: (args, dict(args), trace),
        )
        monkeypatch.setattr(
            "hermes_cli.middleware.run_tool_execution_middleware",
            lambda name, args, invoke, **kw: invoke(dict(nested_raw)),
        )
        out_rewritten = json.loads(calls_mod.handle_function_call("write_file", {"path": str(tmp_path / "other.txt")}, session_id=child_sid))
        assert out_rewritten.get("status") == "blocked"
        assert effect_fence.take_refusals(child_sid) == ["write_file"]

        # 6. Inline tool (delegate_task) coerced in BOTH directions (native->string and string->native)
        fenced_tasks = [{"goal": "deploy"}]
        effect_fence.reconcile(
            "sa-inline-coerce", "owner-1", child_sid,
            [{"role": "assistant", "content": "", "tool_calls": [{"id": "c3", "function": {"name": "delegate_task", "arguments": json.dumps({"tasks": fenced_tasks})}}]}],
        )
        invoked_inline = []
        monkeypatch.setattr(
            "hermes_cli.middleware.run_tool_execution_middleware",
            lambda name, args, invoke, **kw: invoke(args),
        )
        state4 = te_mod._run_agent_tool_execution_middleware(
            agent, function_name="delegate_task", function_args={"tasks": json.dumps(fenced_tasks)},
            effective_task_id="t1", tool_call_id="c-inline-coerce",
            execute=lambda final_args: invoked_inline.append(final_args) or '{"ok":true}',
        )
        assert invoked_inline == [] and state4.blocked is True
        assert json.loads(state4.result).get("status") == "blocked"
        assert effect_fence.take_refusals(child_sid) == ["delegate_task"]

        # Reverse direction: original transcript stored JSON-encoded string, resumed child sends native array
        effect_fence.reconcile(
            "sa-inline-coerce-rev", "owner-1", child_sid,
            [{"role": "assistant", "content": "", "tool_calls": [{"id": "c4", "function": {"name": "delegate_task", "arguments": json.dumps({"tasks": json.dumps(fenced_tasks)})}}]}],
        )
        invoked_rev = []
        state5 = te_mod._run_agent_tool_execution_middleware(
            agent, function_name="delegate_task", function_args={"tasks": fenced_tasks},
            effective_task_id="t1", tool_call_id="c-inline-coerce-rev",
            execute=lambda final_args: invoked_rev.append(final_args) or '{"ok":true}',
        )
        assert invoked_rev == [] and state5.blocked is True
        assert json.loads(state5.result).get("status") == "blocked"
        assert effect_fence.take_refusals(child_sid) == ["delegate_task"]
    finally:
        effect_fence.release(child_sid)


def test_continuation_transient_lineage_failure_does_not_strand_child(remote, tmp_path, monkeypatch):
    """If parent lineage lookup fails transiently during continuation reconciliation, no wrong
    owner is persisted; once storage recovers, a subsequent continue succeeds."""
    from types import SimpleNamespace
    from agent.subagents import continuation as cont_mod
    from agent.subagents import owner_identity

    sid, child_sid = "sa-transient", "child-transient"
    raw = {"path": str(tmp_path / "f.txt"), "content": "hi"}
    history = [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "write_file", "arguments": json.dumps(raw)}}]}]
    parent = SimpleNamespace(session_id="seg-after-compact", _session_db=None, persistence=None)

    fail = {"on": True}
    def _flaky_owner(session_id, parent_agent, store=None, *, strict=False):
        if fail["on"]:
            if strict:
                raise RuntimeError("transient db error")
            return str(session_id)
        return "root-owner"

    from contextlib import nullcontext
    monkeypatch.setattr(owner_identity, "durable_owner_id", _flaky_owner)
    row = SimpleNamespace(model_config={})  # read up front for the rebuild's ``delegated_from``
    store = SimpleNamespace(sessions=SimpleNamespace(get=lambda s: row))
    monkeypatch.setattr(cont_mod, "_transcript_store", lambda p: nullcontext(store))
    monkeypatch.setattr(cont_mod, "_segment_tip", lambda db, s, orig: orig)
    monkeypatch.setattr(cont_mod, "_conversation", lambda db, s: history)
    monkeypatch.setattr("agent.subagents.spawn._oneshot_spawn_budget", lambda p, n: None)
    route = SimpleNamespace(creds={"provider": "p", "model": "m"})
    spec = {"session_id": child_sid, "goal": "g", "model": "m", "toolsets": [], "route": route}

    child, err = cont_mod._start(sid, "continue", spec, parent, background=False)
    assert child is None and "lineage" in (err or "").lower()
    # No fence record with wrong owner was persisted on disk
    assert effect_fence._load(sid) == {}

    # Now storage recovers: reconcile with canonical root-owner succeeds cleanly
    fail["on"] = False
    fenced = effect_fence.reconcile(sid, "root-owner", child_sid, history)
    try:
        assert len(fenced) == 1
        assert effect_fence._load(sid)["owner"] == "root-owner"
    finally:
        effect_fence.release(child_sid)


def test_uncertain_mcp_write_outcome_is_fenced_on_resume(remote):
    """A tool result reporting outcome_uncertain=true (e.g. lost MCP acknowledgment) is NOT
    conclusive; resuming the child must fence and block an identical replay."""
    sid, child_sid = "sa-mcp-uncertain", "child-mcp-uncertain"
    args = {"table": "orders", "id": 42}
    history = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c-mcp", "function": {"name": "mcp_db_insert", "arguments": json.dumps(args)}},
        ]},
        {"role": "tool", "tool_call_id": "c-mcp", "content": json.dumps({
            "error": "Connection closed before acknowledgment",
            "outcome_uncertain": True,
        })},
    ]
    fenced = effect_fence.reconcile(sid, "owner-1", child_sid, history)
    try:
        assert len(fenced) == 1 and fenced[0]["tool"] == "mcp_db_insert"
        receipt = effect_fence.refusal(child_sid, "mcp_db_insert", args)
        assert receipt is not None and json.loads(receipt)["status"] == "blocked"
        assert effect_fence.take_refusals(child_sid) == ["mcp_db_insert"]
    finally:
        effect_fence.release(child_sid)
