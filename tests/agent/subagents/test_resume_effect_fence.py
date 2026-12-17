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
    record = json.loads(effect_fence._path(SID).read_text())
    assert record["owner"] == OWNER and "T-1" not in json.dumps(record)  # redacted identity only


def test_readback_proving_absence_allows_the_replay(remote):
    effect_fence.register_readback("remote_submit", lambda args: "absent" if remote["writes"] == 0 else "present")
    assert effect_fence.reconcile(SID, OWNER, SESSION, _killed_after_write()) == []
    assert _call({"ticket": "T-1"})["ok"] is True and remote["writes"] == 1
