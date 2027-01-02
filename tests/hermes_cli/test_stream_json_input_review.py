"""Duplex stdin review invariants: control lines keep flowing, failures end the run, records match one-shot."""

import asyncio
import io
import json
import os

import pytest

from hermes_cli.stream_json import StreamJsonEmitter
from hermes_cli.stream_json_input import MAX_IN_FLIGHT, DuplexSession

SID = "local-s1"


class _Gate:
    """Gateway wire stand-in: every prompt is held by an approval the caller must answer."""

    def __init__(self, terminal_ids=()):
        self.events, self.calls, self.n, self.terminal_ids = asyncio.Queue(), [], 0, set(terminal_ids)

    def publish(self, event_type, admission, **payload):
        self.events.put_nowait({"params": {"session_id": SID, "type": event_type, "admission_id": admission,
                                           "payload": payload}})

    async def rpc(self, method, **params):
        self.calls.append((method, params))
        if method == "prompt.submit":
            self.n += 1
            admission = f"a{self.n}"
            if params["input_id"] in self.terminal_ids:  # a --resume retry of a turn that already finished
                return {"admission_id": admission, "status": "terminal", "outcome": "completed"}
            self.publish("approval.request", admission, prompt_id=f"p{self.n}", kind="approval",
                         choices=["once", "deny"], execution_generation=0)
            for _ in range(1000):  # the pump renders the request before the receipt returns
                if self.events.empty():
                    break
                await asyncio.sleep(0)
            await asyncio.sleep(0)
            return {"admission_id": admission, "status": "started" if self.n == 1 else "queued"}
        if method == "prompt.receipt":
            return {"status": "terminal", "outcome": "completed", "result": {"final_response": "saved"}}
        if method == "approval.respond":
            admission = f"a{params['prompt_id'][1:]}"
            self.publish("approval.settled", admission, prompt_id=params["prompt_id"], choice=params["choice"])
            self.publish("tool.complete", admission, tool_name="terminal", tool_call_id="c1",
                         result="x" * 6000, duration_s=0.25)
            self.publish("message.complete", admission, text="ok", status="completed")
        return {}


def _records(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def test_full_window_still_reads_answers_rejects_overflow_and_bad_types(capsys):
    gate = _Gate()
    lines = [json.dumps({"type": "user", "id": f"m{i}", "text": "go"}) for i in range(1, MAX_IN_FLIGHT + 2)]
    lines += ['{"type": []}'] + [json.dumps({"type": "approval", "prompt_id": f"p{i}", "choice": "deny"})
                                 for i in range(1, MAX_IN_FLIGHT + 1)]
    session = DuplexSession(gate, {"stored_session_id": SID}, StreamJsonEmitter(),
                            stdin=io.StringIO("".join(line + "\n" for line in lines)))
    assert asyncio.run(asyncio.wait_for(session.run(), 5)) == 0  # answered, then EOF: nothing left pending
    out = _records(capsys)
    errors = {r["line"]: r for r in out if r["type"] == "error" and "line" in r}
    assert errors[MAX_IN_FLIGHT + 1]["id"] == f"m{MAX_IN_FLIGHT + 1}"  # overflow refused, not blocking
    assert MAX_IN_FLIGHT + 2 in errors  # {"type": []} named by line; the stream goes on
    assert ("approval.respond", {"session_id": SID, "execution_generation": 0, "prompt_id": "p1",
                                 "choice": "deny"}) in gate.calls
    requests = [r for r in out if r["type"] == "approval_request"]
    assert [r["id"] for r in requests] == [f"m{i}" for i in range(1, MAX_IN_FLIGHT + 1)]  # early gates attributed
    tool = next(r for r in out if r["type"] == "tool_result")
    assert tool["id"] == "m1" and "duration_ms" in tool and tool["output"].endswith("...")
    assert sorted(r["id"] for r in out if r["type"] == "turn_complete") == sorted(
        f"m{i}" for i in range(1, MAX_IN_FLIGHT + 1))


def test_resume_retry_of_finished_prompt_settles_and_disconnect_ends_run_with_stdin_open(capsys):
    gate = _Gate(terminal_ids={"m1"})
    session = DuplexSession(gate, {"stored_session_id": SID}, StreamJsonEmitter(),
                            stdin=io.StringIO('{"type":"user","id":"m1","text":"again"}\n'))
    assert asyncio.run(asyncio.wait_for(session.run(), 5)) == 0
    done = [r for r in _records(capsys) if r["type"] == "turn_complete"]
    assert [(r["id"], r["outcome"], r["text"]) for r in done] == [("m1", "completed", "saved")]

    read_fd, write_fd = os.pipe()  # the parent keeps stdin open and never writes again
    try:
        with os.fdopen(read_fd, "r", closefd=False) as held:
            gate = _Gate()
            gate.events.put_nowait(ConnectionError("gateway went away"))
            session = DuplexSession(gate, {"stored_session_id": SID}, StreamJsonEmitter(), stdin=held)
            assert asyncio.run(asyncio.wait_for(session.run(), 5)) == 1
    finally:
        os.close(write_fd)
        os.close(read_fd)
    assert _records(capsys)[-1]["type"] == "result"


@pytest.mark.platforms("posix")
def test_nonblocking_stdin_waits_for_input_and_a_read_error_ends_the_run(capsys, tmp_path):
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)  # writer open, nothing written yet: os.read raises BlockingIOError

    async def drive():
        session = DuplexSession(_Gate(terminal_ids={"m1"}), {"stored_session_id": SID}, StreamJsonEmitter(),
                                stdin=os.fdopen(read_fd, "r", closefd=False))
        run = asyncio.ensure_future(session.run())
        await asyncio.sleep(0.3)  # health: allow HX013 -- the reader must hit the empty pipe before the write
        os.write(write_fd, b'{"type":"user","id":"m1","text":"later"}\n')
        os.close(write_fd)
        return await asyncio.wait_for(run, 5)

    try:
        assert asyncio.run(drive()) == 0
    finally:
        os.close(read_fd)
    assert [r["id"] for r in _records(capsys) if r["type"] == "turn_complete"] == ["m1"]

    dir_fd = os.open(tmp_path, os.O_RDONLY)  # os.read on a directory fails: the reader must report it

    class _Unreadable:
        def fileno(self):
            return dir_fd

    try:
        session = DuplexSession(_Gate(), {"stored_session_id": SID}, StreamJsonEmitter(), stdin=_Unreadable())
        assert asyncio.run(asyncio.wait_for(session.run(), 5)) == 1
    finally:
        os.close(dir_fd)
    result = _records(capsys)[-1]
    assert result["type"] == "result" and "stdin" in result["error"]
