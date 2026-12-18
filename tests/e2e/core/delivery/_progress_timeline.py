"""When does a messaging user first see USEFUL progress? A content-free timeline per turn.

A deterministic tool-first replay through the REAL gateway (``_fake_platform.GatewayProcess``) and
the scripted fake model. Every turn reports durations from the inbound message, never text:

* ``ack_ms``         - first sign of life the user sees: a typing indicator, or a visible message
                       that carries nothing from this turn's work (a generic "still on it" heartbeat).
* ``evidence_ms``    - first VISIBLE text only this turn's work could produce: the tool progress line
                       naming the scripted command, or the scripted answer. Typing and boilerplate
                       never count, however early they arrive.
* ``generation_ms``  - when the model finished the final answer (the fake provider's ``done_t``).
* ``final_ms``       - when the complete final answer became visible on the platform.
* ``delivery_stall_ms`` - ``final_ms - generation_ms``: time the finished answer spent waiting on the
                       platform send, reported apart from generation so a stalled send is not read as
                       a slow model.

Evidence is classified positively from the replay script (``Replay.evidence``), so the rule cannot
be gamed by a new kind of boilerplate: anything visible that lacks this turn's tool argument or
answer text is acknowledgement, not progress.

Standalone: ``python -m tests.e2e.core.delivery._progress_timeline <out-dir>`` runs the cold, warm,
reconnect, boilerplate-heartbeat and stalled-final fixtures and prints one JSON report.
"""

from __future__ import annotations

import json
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from tests.e2e.core.delivery._fake_platform import GatewayProcess, read_jsonl, wait_until
from tests.fakes.fake_llm_provider import FakeLLMServer, Response, Text, ToolCall

PLATFORMS = {"fk_tg": "telegram", "fk_ne": "noedit"}
# fk_ne: no streaming, no tool progress lines, and the generic long-running heartbeat, so the only
# early visible message is pure boilerplate.
EXTRA_CONFIG = (
    "display:\n"
    "  platforms:\n"
    "    fk_ne:\n"
    "      streaming: false\n"
    "      tool_progress: 'off'\n"
    "      long_running_notifications: generic\n"
)
HEARTBEAT_SECONDS = 1


@dataclass(frozen=True)
class Replay:
    """One scripted tool-first turn: a terminal command, then a streamed answer."""

    token: str
    command: str
    answer: str

    @property
    def evidence(self) -> tuple[str, ...]:
        return (self.command, self.answer.split()[0])

    def script(self) -> list[Response]:
        return [ToolCall("terminal", {"command": self.command}),
                Text(self.answer, chunk_chars=12, delay_per_chunk=0.03)]


@dataclass(frozen=True)
class ProgressTimeline:
    fixture: str
    platform: str
    ack_ms: Optional[int]
    ack_kind: Optional[str]
    evidence_ms: Optional[int]
    generation_ms: Optional[int]
    final_ms: Optional[int]
    delivery_stall_ms: Optional[int]
    boilerplate_before_evidence: int


class ReplayDirector:
    """Answers each main request from the replay owning the newest ``[in:<token>]`` user message."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queues: dict[str, list[Response]] = {}
        self.done_t: dict[str, float] = {}

    def arm(self, replay: Replay) -> None:
        with self._lock:
            self._queues[replay.token] = replay.script()

    def __call__(self, record: dict) -> Response:
        users = [m for m in record["body"].get("messages", []) if m.get("role") == "user"]
        last = str(users[-1].get("content") or "") if users else ""
        with self._lock:
            token = next((t for t in self._queues if f"[in:{t}]" in last), None)
            queue = self._queues.get(token or "")
            resp = queue.pop(0) if queue else Text("unscripted")
        if token and isinstance(resp, Text):
            record["replay_token"] = token
        return resp


def _ms(t: Optional[float], t0: float) -> Optional[int]:
    return None if t is None else round((t - t0) * 1000)


def timeline(gw: GatewayProcess, llm: FakeLLMServer, replay: Replay, *, fixture: str, platform: str,
             chat_id: str, message_id: str) -> ProgressTimeline:
    """Build the content-free timeline of one finished turn from the platform's own journals."""
    ops = [o for o in gw.ops() if o.get("platform") == platform and o.get("chat_id") == chat_id]
    inbound = next(o for o in ops if o["op"] == "inbound" and o.get("message_id") == message_id)
    t0 = inbound["t"]
    journal = read_jsonl(gw.spool / "platform.jsonl")
    mine = {r["message_id"] for r in journal
            if r["kind"] == "post" and r["platform"] == platform and r["chat_id"] == chat_id}
    visible = [r for r in journal if r["kind"] in ("post", "edit") and r["message_id"] in mine and r["t"] >= t0]
    typing = next((o["t"] for o in ops if o["op"] == "typing" and o["t"] >= t0), None)

    evidence_t = next((r["t"] for r in visible if any(e in r["text"] for e in replay.evidence)), None)
    boilerplate = [r["t"] for r in visible if evidence_t is None or r["t"] < evidence_t]
    first_boilerplate = boilerplate[0] if boilerplate else None
    ack_candidates = [(t, k) for t, k in ((typing, "typing"), (first_boilerplate, "boilerplate")) if t is not None]
    ack_t, ack_kind = min(ack_candidates) if ack_candidates else (None, None)

    done = [r["done_t"] for r in llm.requests if r.get("replay_token") == replay.token and "done_t" in r]
    generation_t = max(done) if done else None
    final_t = next((r["t"] for r in visible if replay.answer in r["text"]), None)
    stall = None if (final_t is None or generation_t is None) else max(0, _ms(final_t, generation_t) or 0)
    return ProgressTimeline(fixture, platform, _ms(ack_t, t0), ack_kind, _ms(evidence_t, t0),
                            _ms(generation_t, t0), _ms(final_t, t0), stall, len(boilerplate))


class ReplayBench:
    """One real gateway + fake model serving every fixture in sequence."""

    def __init__(self, root: Path) -> None:
        self.director = ReplayDirector()
        self.llm = FakeLLMServer(self.director)
        self.root = root
        self.gw: Optional[GatewayProcess] = None
        self._n = 0

    def __enter__(self) -> ReplayBench:
        self.llm.start()
        self.gw = GatewayProcess(self.root, platforms=PLATFORMS, llm_base_url=self.llm.base_url,
                                 extra_config=EXTRA_CONFIG)
        cfg = self.gw.hermes_home / "config.yaml"
        cfg.write_text(cfg.read_text().replace(
            "agent:\n", f"agent:\n  gateway_notify_interval: {HEARTBEAT_SECONDS}\n", 1))
        self.gw.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.gw is not None:
            self.gw.stop()
        self.llm.stop()

    def turn(self, fixture: str, platform: str, chat_id: str, *, sleep_s: float = 2.0,
             fault: Optional[dict[str, Any]] = None) -> ProgressTimeline:
        gw = self.gw
        assert gw is not None
        self._n += 1
        token = f"r{self._n}"
        replay = Replay(token, f"sleep {sleep_s:g}", f"ANSWER{self._n} the scripted result is ready")
        self.director.arm(replay)
        if fault:
            gw.fault(platform=platform, contains=f"ANSWER{self._n}", **fault)
        message_id = f"m-{token}"
        gw.inject(platform, f"please check [in:{token}]", message_id, chat_id)
        wait_until(lambda: any(replay.answer in m.text for m in gw.platform_view().visible(platform, chat_id)),
                   f"final answer of {fixture}", proc=gw.proc, log=gw.log)
        gw.wait_idle([chat_id], f"{fixture} idle")
        return timeline(gw, self.llm, replay, fixture=fixture, platform=platform, chat_id=chat_id,
                        message_id=message_id)

    def reconnect(self, platform: str) -> None:
        gw = self.gw
        assert gw is not None
        old = gw.rpc("reconnect", platform=platform)["id"]
        wait_until(lambda: gw.rpc("adapter_id", platform=platform)["id"] not in (None, old),
                   f"{platform} adapter reconnected", proc=gw.proc, log=gw.log)


def run_fixtures(root: Path) -> list[ProgressTimeline]:
    with ReplayBench(root) as bench:
        cold = bench.turn("cold", "fk_tg", "c-tg")
        warm = bench.turn("warm", "fk_tg", "c-tg")
        bench.reconnect("fk_tg")
        reconnect = bench.turn("reconnect", "fk_tg", "c-tg")
        heartbeat = bench.turn("boilerplate-heartbeat", "fk_ne", "c-ne", sleep_s=3)
        stalled = bench.turn("stalled-final-send", "fk_ne", "c-ne",
                             fault={"op": "send", "kind": "rate_limit", "retry_after": 2.5})
    return [cold, warm, reconnect, heartbeat, stalled]


if __name__ == "__main__":  # pragma: no cover - manual report entry point
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd() / "progress-timeline"
    print(json.dumps([asdict(t) for t in run_fixtures(out)], indent=1))
