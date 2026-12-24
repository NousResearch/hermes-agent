"""The desktop rig's fake model: the replay grammar rides on top of the rig's own grammar, and the
replayed answer's ``done_t`` marks its last visible chunk, not the stop chunk that follows it."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from tests.waiting import wait_until

PROVIDER = Path(__file__).resolve().parents[2] / "scripts" / "desktop_rig" / "fake_provider.py"
TOOLS = [{"type": "function", "function": {"name": "terminal"}}]
# The provider runs with time.sleep recorded: every call's duration is appended to sleeps.jsonl beside
# the request log, and only the replay's 50 ms chunk pacing (which done_t is measured against) really
# sleeps. A test then asserts which pauses a request took, never how long it ran on this runner.
CHUNK_PACING_S = 0.05
_RECORDING_LAUNCHER = """
import json, runpy, sys, time
out, limit, sys.argv = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
real = time.sleep
def recorded(seconds):
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(seconds) + "\\n")
    if seconds <= limit:
        real(seconds)
time.sleep = recorded
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.fixture
def provider(tmp_path: Path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path / "requests.jsonl"
    env = dict(os.environ, RIG_CHILD_SECONDS="0.6")
    proc = subprocess.Popen([sys.executable, "-c", _RECORDING_LAUNCHER, str(_sleeps_file(log)), str(CHUNK_PACING_S), str(PROVIDER), str(port), str(log)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)

    def up() -> bool:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1).close()
            return True
        except OSError:
            return False

    try:
        wait_until(up, timeout=10)
        yield f"http://127.0.0.1:{port}/v1/chat/completions", log
    finally:
        proc.terminate()
        proc.wait(5)


def _sleeps_file(log: Path) -> Path:
    return log.with_name("sleeps.jsonl")


def _sleeps(log: Path) -> list[float]:
    """Every time.sleep duration the provider called so far, in order."""
    path = _sleeps_file(log)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _stream(url: str, messages: list[dict], tools: list[dict] = TOOLS) -> list[tuple[float, dict | None]]:
    """Each SSE event's arrival time and payload (``None`` for ``[DONE]``)."""
    body = json.dumps({"model": "fake-model", "stream": True, "tools": tools, "messages": messages}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    events = []
    with urllib.request.urlopen(req, timeout=30) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if line.startswith("data:"):
                payload = line[5:].strip()
                events.append((time.time(), None if payload == "[DONE]" else json.loads(payload)))
    return events


def _delta(event: dict | None) -> dict:
    return (event or {}).get("choices", [{}])[0].get("delta", {})


def test_replay_answer_done_t_marks_the_last_text_chunk_not_the_delayed_stop(provider):
    url, log = provider
    user = {"role": "user", "content": "[turn:t1] time it [replay:tool-first]"}
    first = _stream(url, [user])
    call = next(c for _, e in first for c in _delta(e).get("tool_calls", []))
    assert json.loads(call["function"]["arguments"]) == {"command": "sleep 2"}

    sent = time.time()
    answer = _stream(url, [user, {"role": "assistant", "tool_calls": [call]},
                           {"role": "tool", "tool_call_id": call["id"], "content": "ok"}])
    text = [t for t, e in answer if _delta(e).get("content")]
    stop = next(t for t, e in answer if e and e["choices"][0]["finish_reason"] == "stop")
    entry = [json.loads(line) for line in log.read_text().splitlines()][-1]
    assert (entry["replay"], entry["turn"]) == ("answer", "t1")
    assert "".join(_delta(e).get("content", "") for _, e in answer).startswith("REPLAY-ANSWER")
    # The provider sleeps 50 ms before every chunk, the stop chunk too. The answer was complete when
    # its last text chunk was written, so done_t lies after the request and before the stop chunk
    # arrives by at least half that pause; stamping after [DONE] lands ~50 ms late instead.
    assert sent < entry["done_t"] < stop - 0.025, (entry["done_t"] - text[-1], stop - entry["done_t"])


def test_rig_grammar_still_answers_beside_the_replay_markers(provider):
    url, log = provider
    lines = _stream(url, [{"role": "user", "content": "scroll [[stream: 2]]"}])
    assert "".join(_delta(e).get("content", "") for _, e in lines).count("of the long reply") == 2
    calls = _stream(url, [{"role": "user", "content": 'go rig-tool-call: {"name": "terminal", '
                                                      '"arguments": {"command": "pwd"}} [replay:tool-first]'}])
    call = next(c for _, e in calls for c in _delta(e).get("tool_calls", []))
    assert json.loads(call["function"]["arguments"]) == {"command": "pwd"}
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e.get("replay") for e in entries] == [None, None] and entries[-1]["tool_calls"] == 1


def test_a_same_session_review_request_is_not_the_replay_turn(provider):
    # A background review forks with the whole conversation, the [turn:id] and [replay:tool-first]
    # user message included, then asks its own question last. It is not the replayed turn: it must
    # get a plain answer and log no replay/turn, so generationDoneAt never takes its completion.
    url, log = provider
    user = {"role": "user", "content": "[turn:t7] time it [replay:tool-first]"}
    call = {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "sleep 2"}'}}
    history = [user, {"role": "assistant", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c1", "content": "ok"},
               {"role": "assistant", "content": "REPLAY-ANSWER the tool-first replay finished and the result is ready."}]
    events = _stream(url, history + [{"role": "user", "content": "Review the conversation above and consider saving to memory."}])
    assert not any(_delta(e).get("tool_calls") for _, e in events)
    assert "REPLAY-ANSWER" not in "".join(_delta(e).get("content", "") for _, e in events)
    entry = [json.loads(line) for line in log.read_text().splitlines()][-1]
    assert (entry.get("replay"), entry.get("turn"), entry.get("done_t")) == (None, None, None), entry


# ---- main's scripted [[steps]] and RIGFANOUT protocols ride beside the replay grammar ----
DELEGATE = TOOLS + [{"type": "function", "function": {"name": "delegate_task"}}]


def _post(url: str, messages: list[dict], tools: list[dict] = TOOLS) -> dict:
    body = json.dumps({"model": "fake-model", "tools": tools, "messages": messages}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def _calls(events) -> list[dict]:
    return [c for _, e in events for c in _delta(e).get("tool_calls") or []]


def _finish(events) -> str | None:
    return next((e["choices"][0]["finish_reason"] for _, e in events if e and e["choices"][0]["finish_reason"]), None)


def test_scripted_steps_play_one_reply_per_step_streamed_and_not(provider):
    url, log = provider
    user = {"role": "user", "content": "[[steps: {Thinking it over} Checking. > sleep 1 ; echo hi | All green.]]"}
    first = _stream(url, [user])
    calls = _calls(first)
    assert [json.loads(c["function"]["arguments"])["command"] for c in calls] == ["sleep 1", "echo hi"]
    assert "".join(_delta(e).get("content") or "" for _, e in first) == "Checking."
    assert "".join(_delta(e).get("reasoning_content") or "" for _, e in first) == "Thinking it over"
    assert _finish(first) == "tool_calls"
    after = [user, {"role": "assistant", "tool_calls": [{k: v for k, v in c.items() if k != "index"} for c in calls]},
             *({"role": "tool", "tool_call_id": c["id"], "content": "ok"} for c in calls)]
    last = _stream(url, after)
    assert not _calls(last) and _finish(last) == "stop"
    assert "".join(_delta(e).get("content") or "" for _, e in last) == "All green."
    plain = _post(url, [user])["choices"][0]
    assert plain["finish_reason"] == "tool_calls" and plain["message"]["reasoning_content"] == "Thinking it over"
    assert all(json.loads(line).get("replay") is None for line in log.read_text().splitlines())


def test_rigfanout_delegates_n_tasks_and_each_child_answers_after_its_delay(provider):
    url, log = provider
    user = {"role": "user", "content": "split it RIGFANOUT 3"}
    events = _stream(url, [user], DELEGATE)
    (call,) = _calls(events)
    assert call["function"]["name"] == "delegate_task" and _finish(events) == "tool_calls"
    goals = [t["goal"] for t in json.loads(call["function"]["arguments"])["tasks"]]
    assert [g.split(":")[0] for g in goals] == ["Rig task 0", "Rig task 1", "Rig task 2"]
    plain = _post(url, [user], DELEGATE)["choices"][0]
    assert plain["finish_reason"] == "tool_calls" and plain["message"]["tool_calls"][0]["function"]["name"] == "delegate_task"
    # without delegate_task on offer the trigger is inert
    assert _post(url, [user])["choices"][0]["message"] == {"role": "assistant", "content": "done"}
    # once the delegate result is back the parent answers
    back = _stream(url, [user, {"role": "assistant", "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": call["id"], "content": "3 done"}], DELEGATE)
    assert not _calls(back) and "".join(_delta(e).get("content") or "" for _, e in back) == "done"
    before = len(_sleeps(log))
    child = _stream(url, [{"role": "user", "content": goals[1]}])
    assert "".join(_delta(e).get("content") or "" for _, e in child) == "done"
    assert _sleeps(log)[before:] == [0.6]  # the child took its RIG_CHILD_SECONDS pause before answering


@pytest.mark.parametrize("other", ["[[steps: Checking. > echo nope | fine]]", "RIGFANOUT 2", "[[stream: 2]]", "[[slow: 2]]"])
def test_a_replay_marker_takes_precedence_over_the_other_grammars(provider, other):
    # do_POST: a rig-tool-call in the turn rules the replay out; otherwise a replay marker on a streamed
    # request with tools is answered and logged first and the handler returns. Only other requests reach
    # main's order: the [[slow]] pause, then rig-tool-call, [[steps]] (after its 1 s pause), the tool
    # loops, [[stream]], RIGFANOUT, the [delegate:..]] / [tool] marks and the default reply.
    url, log = provider
    events = _stream(url, [{"role": "user", "content": f"[turn:tp] time it [replay:tool-first] {other}"}], DELEGATE)
    assert [json.loads(c["function"]["arguments"]) for c in _calls(events)] == [{"command": "sleep 2"}]
    # the replay took only its chunk pacing: no [[slow]] pause and no step pause ran before (or for) it
    assert set(_sleeps(log)) == {CHUNK_PACING_S}
    entry = [json.loads(line) for line in log.read_text().splitlines()][-1]
    assert (entry["replay"], entry["turn"]) == ("tool", "tp")


def test_steps_take_precedence_over_the_stream_and_fanout_grammars(provider):
    url, _ = provider
    events = _stream(url, [{"role": "user", "content": "[[steps: Checking. > echo hi | fine]] [[stream: 2]] RIGFANOUT 2"}], DELEGATE)
    assert [json.loads(c["function"]["arguments"]) for c in _calls(events)] == [{"command": "echo hi"}]


# ---- main ce69b19d's usage / upstream / mark / summary grammar beside the replay ----
READ_FILE = TOOLS + [{"type": "function", "function": {"name": "read_file"}}]


def _lines(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def _usage_of(events) -> list[dict]:
    return [e["usage"] for _, e in events if e and e.get("usage")]


def test_every_log_line_carries_whether_tools_were_on_offer_the_replay_line_too(provider):
    url, log = provider
    _stream(url, [{"role": "user", "content": "[turn:tt] time it [replay:tool-first]"}])
    _post(url, [{"role": "user", "content": "plain"}])
    _post(url, [{"role": "user", "content": "summarize"}], [])
    entries = _lines(log)
    assert [(e.get("replay"), e["tools"]) for e in entries] == [("tool", True), (None, True), (None, False)]


def test_the_default_reply_reads_the_cache_usage_and_upstream_marks(provider):
    url, _ = provider
    events = _stream(url, [{"role": "user", "content": "go [cache:900/100] [upstream:Rig Up]"}])
    (usage,) = _usage_of(events)
    assert usage["prompt_tokens_details"] == {"cached_tokens": 900, "cache_write_tokens": 100}
    assert all(e.get("provider") == "Rig Up" for _, e in events if e)
    reads_only = _post(url, [{"role": "user", "content": "go [cache:900/-]"}])
    assert reads_only["usage"]["prompt_tokens_details"] == {"cached_tokens": 900}
    assert "usage" not in _post(url, [{"role": "user", "content": "go [usage:none]"}])


def test_a_toolless_request_gets_the_synthetic_summary_even_with_a_replay_marker(provider):
    url, log = provider
    reply = _post(url, [{"role": "user", "content": "[turn:ts] [replay:tool-first] compact this"}], [])
    assert reply["choices"][0]["message"]["content"].startswith("## Synthetic summary")
    assert reply["usage"]["completion_tokens"] == 20
    assert _lines(log)[-1].get("replay") is None


def test_delegate_and_tool_marks_make_the_turns_first_request_call_a_tool(provider):
    url, _ = provider
    delegated = _stream(url, [{"role": "user", "content": "[delegate:summarize the report [cache:5/5]]"}], DELEGATE)
    (call,) = _calls(delegated)
    assert call["function"]["name"] == "delegate_task"
    assert json.loads(call["function"]["arguments"]) == {"goal": "summarize the report [cache:5/5]"}
    child = _post(url, [{"role": "user", "content": "summarize the report [tool]"}], READ_FILE)["choices"][0]
    assert child["message"]["tool_calls"][0]["function"]["name"] == "read_file"


@pytest.mark.parametrize("marks", ["[cache:900/100] [upstream:Rig Up]", "[usage:none]", "[delegate:other goal [tool]]] [tool]"])
def test_the_replay_keeps_its_fixed_usage_and_dispatch_whatever_marks_ride_along(provider, marks):
    url, log = provider
    user = {"role": "user", "content": f"[turn:tm] time it [replay:tool-first] {marks}"}
    first = _stream(url, [user], DELEGATE + [{"type": "function", "function": {"name": "read_file"}}])
    (call,) = _calls(first)
    assert json.loads(call["function"]["arguments"]) == {"command": "sleep 2"}
    assert _usage_of(first) == [{"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}]
    assert not any(e.get("provider") for _, e in first if e)
    answer = _stream(url, [user, {"role": "assistant", "tool_calls": [call]},
                           {"role": "tool", "tool_call_id": call["id"], "content": "ok"}])
    assert "".join(_delta(e).get("content") or "" for _, e in answer).startswith("REPLAY-ANSWER")
    assert [(e["replay"], e["turn"], e["tools"]) for e in _lines(log)] == [("tool", "tm", True), ("answer", "tm", True)]
