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


def _call(args):
    return json.loads(handle_function_call("remote_submit", args, session_id=SESSION))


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
    from agent.conversation_compression import _hand_off_session_segment
    _hand_off_session_segment(SESSION, "rotated-child")
    try:
        assert effect_fence.refusal("rotated-child", "write_file", args)
        assert not effect_fence.refusal("different-child", "write_file", args)
    finally:
        effect_fence.release("rotated-child")
