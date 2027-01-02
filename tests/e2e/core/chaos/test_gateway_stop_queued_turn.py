"""A /stop that lands right after the session queue admitted the next message as a new turn (the
first turn's reply is still being delivered) ends that turn before any agent is built for it, and
a message sent after the /stop still gets its answer.

Real ``python -m gateway.run`` with the chaos fake platform and the scripted fake provider. The
first reply's platform send is held open (``hold_send``) so the /stop lands while the queued
message's turn is still in setup. Run directly
(``python -m tests.e2e.core.chaos.test_gateway_stop_queued_turn <dir>``) for a narrated timeline.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable

from tests.e2e.core.chaos._gateway_harness import GatewayProc
from tests.e2e.core.chaos._helpers import new_tag
from tests.fakes.fake_llm_provider import FakeLLMServer, Text

FIRST, QUEUED, LATER = "first question", "queued question", "later question"
FIRST_REPLY, QUEUED_REPLY, LATER_REPLY = (
    "answer to the first question", "answer to the queued question", "answer to the later question")
BUSY_QUEUE = "display:\n  busy_input_mode: queue\n"
# Logged by the agent when a built agent's run is aborted before its first model call.
AGENT_ABORTED = "session turn lease wait aborted by interrupt"
# The /stop replies that prove it ended the claimed turn in setup: the run-generation path
# (gateway.stop.stopped_pending) or a Stop latched for the claim (STOPPED_BEFORE_START).
SETUP_STOP_ACKS = ("The agent hadn't started yet", "Stopped before this turn started")


def _last_user(record: dict[str, Any]) -> str:
    for msg in reversed(record.get("body", record).get("messages") or []):
        if msg.get("role") == "user":
            content = msg.get("content")
            return content if isinstance(content, str) else str(content)
    return ""


def responder(record: dict[str, Any]):
    last = _last_user(record)
    if QUEUED in last:
        return Text(QUEUED_REPLY)
    if LATER in last:
        return Text(LATER_REPLY)
    # Slow enough (~2 s) that the queued question lands while this turn is still running.
    return Text(FIRST_REPLY, chunk_chars=2, delay_per_chunk=0.15)


def _agent_log(gw: GatewayProc) -> str:
    path = gw.hermes_home / "logs" / "agent.log"
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def run(root: Path, say: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    with FakeLLMServer(responder) as srv:
        gw = GatewayProc(root, srv.base_url, new_tag(), extra_config=BUSY_QUEUE)
        say("starting a real `python -m gateway.run` (fake HOME, fake platform, scripted provider)")
        gw.start()
        try:
            gw.send_op("hold_send", match=FIRST_REPLY)
            say(f"user: {FIRST!r}  (the platform will hold the reply send open)")
            gw.send_user(FIRST)
            srv.wait_for_requests(1, timeout=60)
            say(f"user: {QUEUED!r}  (arrives while the first turn runs: queued)")
            queued_id = gw.send_user(QUEUED)
            held = gw.wait_for(lambda e: e.ev == "send_held", 60, "first reply send held")
            assert held is not None, gw.log_tail()
            # The queued question's own processing start: the queue claimed it as a new turn, whose
            # setup now waits on the first turn's lease (held by the open send). A /stop before this
            # would only drop it from the queue and never reach the setup guard.
            claimed = gw.wait_for(lambda e: e.ev == "start" and e.data.get("id") == queued_id, 30,
                                  "queued question claimed as a turn")
            say(f"queue claimed the queued question as a new turn: {'yes' if claimed else 'NO'}")
            mark = gw.mark()
            say("user: '/stop'  (lands while that turn is still setting up)")
            gw.send_user("/stop")
            ack = gw.wait_for(lambda e: e.ev == "send" and any(a in (e.data.get("text") or "") for a in SETUP_STOP_ACKS),
                              30, "stop acknowledged as a setup stop", since=mark)
            say(f"stop acknowledged as a setup stop: {(ack.data.get('text') or '')[:60]!r}" if ack else
                "stop acknowledged as a setup stop: NO")
            say("platform finishes delivering the first reply")
            gw.send_op("release_send")
            # Past the stop grace (3 s) the stopped turn has done whatever it does; a reply to the
            # queued question in that window is itself a failure (checked again on all sends below).
            stray = gw.wait_for(lambda e: e.ev == "send" and QUEUED_REPLY in (e.data.get("text") or ""), 5,
                                "a reply to the queued question", since=mark)
            assert stray is None, gw.log_tail()
            aborted = _agent_log(gw).count(AGENT_ABORTED)
            say(f"agents built and aborted for the stopped turn: {aborted}")
            after = gw.mark()
            say(f"user: {LATER!r}  (sent after /stop: must still be answered)")
            gw.send_user(LATER)
            later = gw.wait_for(lambda e: e.ev == "send" and LATER_REPLY in (e.data.get("text") or ""), 60,
                                "answer to the later question", since=after)
            say(f"later question answered: {'yes' if later else 'NO'}")
            queued_calls = sum(QUEUED in _last_user(r) for r in srv.main_requests())
            sends = gw.sends_since(0)
            say(f"model calls for the queued question after /stop: {queued_calls}")
            for text in sends:
                say(f"  sent to chat: {text[:70]!r}")
            return {"claimed": claimed is not None, "stop_acked": ack is not None, "queued_calls": queued_calls,
                    "aborted_agents": aborted, "later_answered": later is not None, "sends": sends}
        finally:
            gw.stop()


def _ok(outcome: dict[str, Any]) -> bool:
    return (outcome["claimed"] and outcome["stop_acked"] and outcome["queued_calls"] == 0 and outcome["aborted_agents"] == 0 and outcome["later_answered"]
            and not any(QUEUED_REPLY in s for s in outcome["sends"]))


def test_stop_of_an_admitted_queued_turn_builds_no_agent(tmp_path):
    outcome = run(tmp_path)
    assert _ok(outcome), outcome


if __name__ == "__main__":
    t0 = time.monotonic()
    result = run(Path(sys.argv[1]), lambda m: print(f"[{time.monotonic() - t0:5.1f}s] {m}", flush=True))
    ok = _ok(result)
    print(f"[{time.monotonic() - t0:5.1f}s] RESULT: "
          f"{'PASS: stopped turn built no agent, later question answered' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)
