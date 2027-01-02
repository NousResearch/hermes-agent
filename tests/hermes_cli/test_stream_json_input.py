"""``chat --input-format stream-json``: the duplex stdin contract over one gateway session."""

import asyncio
import io
import json

from hermes_cli.stream_json import StreamJsonEmitter
from hermes_cli.stream_json_input import EXIT_NEEDS_HUMAN, DuplexSession

SID = "local-s1"


class _Owner:
    """Stands in for the gateway's wire: admits prompts FIFO and publishes session events."""

    def __init__(self, approval_on=None):
        self.events, self.calls, self.n = asyncio.Queue(), [], 0
        self.approval_on = approval_on

    def publish(self, event_type, admission, **payload):
        self.events.put_nowait({"params": {"session_id": SID, "type": event_type, "admission_id": admission,
                                           "payload": payload}})

    async def rpc(self, method, **params):
        self.calls.append((method, params))
        if method == "prompt.submit":
            self.n += 1
            admission = f"a{self.n}"
            if params["text"] == self.approval_on:
                self.publish("approval.request", admission, prompt_id="p1", kind="approval",
                             choices=["once", "deny"], execution_generation=0)
            elif self.n == 1:
                asyncio.get_running_loop().call_later(0.2, lambda: (
                    self.publish("message.delta", admission, text="hi"),
                    self.publish("message.complete", admission, text="hi", status="completed")))
            return {"admission_id": admission, "status": "queued"}
        if method == "prompt.cancel":
            return {"status": "terminal", "outcome": "cancelled"}
        return {}


def _run(lines, owner, capsys):
    session = DuplexSession(owner, {"stored_session_id": SID}, StreamJsonEmitter(),
                            stdin=io.StringIO("".join(line + "\n" for line in lines)))
    code = asyncio.run(asyncio.wait_for(session.run(), 5))
    return code, [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def test_two_prompts_one_cancelled_and_bad_json_named_by_line(capsys):
    owner = _Owner()
    code, out = _run(['{"type":"user","id":"m1","text":"one"}', '{"type":"user","id":"m2","text":"two"}',
                      '{"type":"cancel","id":"m2"}', '{"type":"user", oops}', "plain piped text"], owner, capsys)
    assert code == 0
    done = {r["id"]: r["outcome"] for r in out if r["type"] == "turn_complete"}
    assert done == {"m1": "completed", "m2": "cancelled"}
    assert ("prompt.cancel", {"session_id": SID, "admission_id": "a2"}) in owner.calls
    assert [r["line"] for r in out if r["type"] == "error"] == [4, 5]
    assert [(r["id"], r["text"]) for r in out if r["type"] == "text"] == [("m1", "hi")]
    assert out[-1]["type"] == "result" and out[-1]["exit_code"] == 0


def test_eof_never_answers_a_pending_approval(capsys):
    owner = _Owner(approval_on="rm it")
    code, out = _run(['{"type":"user","id":"m1","text":"rm it"}'], owner, capsys)
    assert code == EXIT_NEEDS_HUMAN
    assert not [m for m, _ in owner.calls if m.endswith(".respond")]
    assert any(r["type"] == "approval_request" and r["id"] == "m1" for r in out)
    assert out[-1]["type"] == "result" and out[-1]["exit_code"] == EXIT_NEEDS_HUMAN
