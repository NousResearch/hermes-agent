"""Anthropic Messages wire conformance: compaction in a session full of signed thinking.

Real ``hermes chat -q`` / ``--resume`` turns run interleaved [thinking, tool_use] rounds
whose tool results are large, with the compaction trigger pinned low (documented
``compression.threshold_tokens``) so older history is summarised repeatedly. For EVERY request
the fake saw: tool_use/tool_result pairing holds (no orphan tool_result after a
summary cut), the latest assistant message still leads with ITS signed thinking
byte-exact unless a compaction just replaced the history it was signed against, and
the body validates against the SDK schema.
"""

from __future__ import annotations

import contextlib
import json
import re
import sys
import threading
from pathlib import Path

import pytest

from tests.e2e.core.providers._anthropic_helpers import (
    assistant_messages,
    blocks,
    dump,
    start_rig,
    thinking_of,
    tool_pairing_problems,
)
from tests.fakes.providers.anthropic_messages import Reply, Text, Thinking, ToolUse
from tests.waiting import wait_until

pytestmark = [pytest.mark.skipif(not sys.platform.startswith("linux"), reason="process-tree cleanup uses /proc"),
              pytest.mark.live_system_guard_bypass]

TURNS = 6
SUMMARY_TOKEN = "E2E-ANTHROPIC-SUMMARY-7f3a"


def _sig(i: int) -> str:
    return f"EqRound{i:02d}+/sigBytes{'x' * i}=="


def _think(i: int) -> str:
    return f"Round {i}: read the next chunk."


def _answer(n: int) -> str:
    return f"Answer {n}."


def _latest_summary(body: dict) -> int:
    """Number of the newest summary in the history, 0 before the first compaction."""
    found = re.findall(re.escape(SUMMARY_TOKEN) + r" (\d+):", json.dumps(body["messages"]))
    return max(map(int, found), default=0)


def _last_is_tool_result(body: dict) -> bool:
    last = (body.get("messages") or [{}])[-1]
    return last.get("role") == "user" and any(b.get("type") == "tool_result" for b in blocks(last))


@pytest.fixture
def rig(tmp_path: Path):
    lock = threading.Lock()
    state = {"calls": 0, "answers": 0, "summaries": 0}
    files: list[Path] = []

    def respond(record):
        body = record["body"]
        tokens = len(json.dumps(body)) // 4
        with lock:
            if _last_is_tool_result(body):
                state["answers"] += 1
                n = state["answers"]
                return Reply([Thinking(_answer(n), _sig(50 + n)), Text(f"TURN-{n}-DONE")], input_tokens=tokens)
            state["calls"] += 1
            i = state["calls"]
        return Reply([Thinking(_think(i), _sig(i)), ToolUse("read_file", {"path": str(files[i - 1])})],
                     input_tokens=tokens)

    def aux(record):
        with lock:
            state["summaries"] += 1
            n = state["summaries"]
        return Reply([Text(f"{SUMMARY_TOKEN} {n}: the assistant read chunks and is still reading.")],
                     input_tokens=len(json.dumps(record["body"])) // 4)

    r = start_rig(tmp_path / "r", respond, aux=aux, config={
        "model": {"context_length": 64000},
        "compression": {"threshold_tokens": 20000, "protect_last_n": 4},
    })
    for i in range(1, TURNS + 1):
        path = r.project / f"chunk{i}.txt"
        path.write_text("\n".join(f"chunk {i} line {n}: " + "lorem ipsum dolor sit amet " * 6
                                  for n in range(200)), encoding="utf-8")
        files.append(path)
    yield r
    r.stop()


def _drive_turns(rig) -> None:
    first = rig.run("chat", "-q", "Read chunk 1.", "-Q")
    assert first.returncode == 0 and "TURN-1-DONE" in first.stdout, first.stderr[-2000:]
    (session_id,) = rig.session_ids()
    for n in range(2, TURNS + 1):
        proc = rig.run("chat", "--resume", session_id, "-q", f"Read chunk {n}.", "-Q")
        assert proc.returncode == 0 and f"TURN-{n}-DONE" in proc.stdout, (n, proc.stderr[-2000:])


def test_compaction_keeps_pairing_and_signatures(rig) -> None:
    """Six resumed turns of [thinking, tool_use] -> [thinking, text] with ~9K-token tool results
    against a 20K trigger: history is summarised repeatedly. No request may carry an orphan
    tool_result. The latest assistant message leads with ITS signed thinking byte-exact while the history
    before it is unchanged; once a compaction replaces that history, no block signed against it is sent."""
    _drive_turns(rig)
    mains = [r["body"] for r in rig.srv.main_requests()]
    assert len(mains) == 2 * TURNS, f"expected {2 * TURNS} main requests, saw {len(mains)}"
    summarised = [i for i, b in enumerate(mains) if SUMMARY_TOKEN in json.dumps(b.get("messages"))]
    assert summarised, (
        f"precondition: the trigger never fired, nothing was compacted (last request "
        f"{len(json.dumps(mains[-1])) // 4} est. tokens)\n{rig.log_tail(pattern='compress', chars=6000)}")
    assert not rig.srv.schema_errors(), rig.srv.schema_errors()

    kept = retired = 0
    for n, body in enumerate(mains, start=1):
        assert not tool_pairing_problems(body), (f"request {n}", tool_pairing_problems(body), dump(body))
        if n == 1:
            continue
        in_flight = _last_is_tool_result(body)
        latest = assistant_messages(body)[-1]
        if in_flight:
            uses = [b for b in blocks(latest) if b.get("type") == "tool_use"]
            assert uses, f"request {n}: the in-flight tool_use turn was dropped: {dump(body)}"
            i = int(Path(uses[0]["input"]["path"]).stem.removeprefix("chunk"))
            signed = (_think(i), _sig(i))
        else:
            signed = (_answer(n // 2), _sig(50 + n // 2))
        if _latest_summary(body) != _latest_summary(mains[n - 2]):
            stale = [t for m in assistant_messages(body) for t in thinking_of(m)]
            assert not stale, f"request {n}: thinking signed before the compaction was sent after it: {stale}"
            retired += 1
            continue
        assert blocks(latest)[0].get("type") == "thinking", f"request {n}: signed thinking dropped {dump(body)}"
        assert thinking_of(latest)[0] == signed, f"request {n}: thinking/signature altered: {thinking_of(latest)}"
        kept += in_flight and _latest_summary(body) > 0
    assert kept, "no in-flight tool turn was sent after an earlier compaction; the byte-exact replay check is vacuous"
    assert retired, "no request carried a new summary; the retirement check is vacuous"


def test_a_long_task_finishes_when_the_summary_is_slower_than_the_next_step(tmp_path: Path) -> None:
    """Stock compression settings and no configured output cap, so every request carries the model's own
    64K cap: past the trigger the next request no longer fits a 200K window. The turn waits for the summary
    being written in the background and carries on; it does not stop with "compression is already running"."""
    steps, over_trigger_at = 14, 12
    calls: list[bool] = []
    compaction_waits = threading.Event()
    files = [tmp_path / "r" / "project" / f"f{i}.txt" for i in range(steps)]

    def respond(record):
        calls.append(SUMMARY_TOKEN in json.dumps(record["body"]))
        usage = 152_000 if len(calls) == over_trigger_at else 20_000
        if len(calls) <= steps:
            return Reply([ToolUse("read_file", {"path": str(files[len(calls) - 1])})], input_tokens=usage)
        return Reply([Text("LONG-TASK-DONE")], input_tokens=usage)

    def aux(_record):
        compaction_waits.wait(timeout=60)
        return Reply([Text(f"{SUMMARY_TOKEN}: the assistant is reading files one by one.")], input_tokens=500)

    r = start_rig(tmp_path / "r", respond, aux=aux)

    def release_when_waiting() -> None:
        with contextlib.suppress(AssertionError):  # never waits: the assertions below say what happened instead
            wait_until(lambda: "waiting for the running pass" in r.log_tail(chars=200_000), timeout=60, interval=0.1)
        compaction_waits.set()

    watcher = threading.Thread(target=release_when_waiting, daemon=True)
    try:
        for i, path in enumerate(files):
            path.write_text("\n".join(f"file {i} line {n} " + "lorem ipsum dolor " * 20 for n in range(60)), encoding="utf-8")
        watcher.start()
        proc = r.run("chat", "-q", "Read the files one by one.", "-Q")
        log = r.log_tail(pattern="compact", chars=4000)
    finally:
        compaction_waits.set()
        r.stop()
    assert proc.returncode == 0 and "LONG-TASK-DONE" in proc.stdout, (proc.stdout[-500:], proc.stderr[-1500:], log)
    assert calls[:over_trigger_at] == [False] * over_trigger_at and all(calls[over_trigger_at:]), calls
