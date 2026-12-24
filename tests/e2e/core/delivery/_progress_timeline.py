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
* ``delivery_stall_ms`` - ``final_ms - generation_ms`` floored at 0: time the finished answer spent
                       waiting on the platform send, reported apart from generation so a stalled send
                       is not read as a slow model.
* ``delivery_stall_raw_ms`` - the same difference, signed, so a clock or log offset stays visible.

A follow-up queued behind an earlier turn on the same chat is timed from its own receipt, but the
typing indicators and posts it is credited with start only once that earlier turn's answer is
visible: typing carries no turn id, and until then it belongs to the turn still working.

Evidence is classified positively from the replay script (``Replay.evidence``), so the rule cannot
be gamed by a new kind of boilerplate: anything visible that lacks this turn's tool argument or
answer text is acknowledgement, not progress.

Standalone: ``python -m tests.e2e.core.delivery._progress_timeline <out-dir>`` runs the cold, warm,
reconnect, boilerplate-heartbeat and stalled-final fixtures and prints one JSON report.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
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
    delivery_stall_raw_ms: Optional[int]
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


def _holds(text: str, token: str) -> bool:
    """``token`` in ``text`` as a whole token: "sleep 2" is not in "sleep 20", "ANSWER1" not in "ANSWER10"."""
    return re.search(re.escape(token) + r"(?![\w.])", text) is not None


def _ms(t: Optional[float], t0: float) -> Optional[int]:
    return None if t is None else round((t - t0) * 1000)


def timeline(gw: GatewayProcess, llm: FakeLLMServer, replay: Replay, *, fixture: str, platform: str,
             chat_id: str, message_id: str, others: tuple[Replay, ...] = ()) -> ProgressTimeline:
    """Build the content-free timeline of one finished turn from the platform's own journals.

    ``others`` are the replays sent earlier on this chat: whatever they show after this turn's receipt,
    up to the last of their answers, is theirs.
    """
    ops = [o for o in gw.ops() if o.get("platform") == platform and o.get("chat_id") == chat_id]
    inbound = next(o for o in ops if o["op"] == "inbound" and o.get("message_id") == message_id)
    t0 = inbound["t"]
    journal = read_jsonl(gw.spool / "platform.jsonl")
    mine = {r["message_id"] for r in journal
            if r["kind"] == "post" and r["platform"] == platform and r["chat_id"] == chat_id}
    visible = [r for r in journal if r["kind"] in ("post", "edit") and r["message_id"] in mine and r["t"] >= t0]
    # Ownership by order, never by shared text (turns repeat commands): what an earlier turn shows
    # after this receipt ends with that turn's answer; everything after the last such answer is this
    # turn's. Until then, typing on this chat is the earlier turn's, not this one's.
    prior = [i for i, r in enumerate(visible) if any(o.answer in r["text"] for o in others)]
    own_from = visible[prior[-1]]["t"] if prior else t0
    visible = [r for r in visible[prior[-1] + 1 if prior else 0:] if not any(o.answer in r["text"] for o in others)]
    typing = next((o["t"] for o in ops if o["op"] == "typing" and o["t"] >= own_from), None)

    evidence_t = next((r["t"] for r in visible if any(_holds(r["text"], e) for e in replay.evidence)), None)
    boilerplate = [r["t"] for r in visible if evidence_t is None or r["t"] < evidence_t]
    first_boilerplate = boilerplate[0] if boilerplate else None
    ack_candidates = [(t, k) for t, k in ((typing, "typing"), (first_boilerplate, "boilerplate")) if t is not None]
    ack_t, ack_kind = min(ack_candidates) if ack_candidates else (None, None)

    done = [r["done_t"] for r in llm.requests if r.get("replay_token") == replay.token and "done_t" in r]
    generation_t = max(done) if done else None
    final_t = next((r["t"] for r in visible if replay.answer in r["text"]), None)
    raw = None if (final_t is None or generation_t is None) else _ms(final_t, generation_t)
    return ProgressTimeline(fixture, platform, _ms(ack_t, t0), ack_kind, _ms(evidence_t, t0),
                            _ms(generation_t, t0), _ms(final_t, t0), None if raw is None else max(0, raw), raw,
                            len(boilerplate))


class ReplayBench:
    """One real gateway + fake model serving every fixture in sequence."""

    def __init__(self, root: Path, *, extra_config: str = "") -> None:
        self.director = ReplayDirector()
        self.llm = FakeLLMServer(self.director)
        self.root = root
        self.extra_config = extra_config
        self.gw: Optional[GatewayProcess] = None
        self._n = 0
        self.turns: dict[str, tuple[Replay, str, str, str]] = {}  # fixture -> (replay, platform, chat, message id)

    def __enter__(self) -> ReplayBench:
        # Every run restarts at m-r1 / ANSWER1 / the same chats, and the gateway and fake platform reopen
        # and replay whatever spool and home they find: a previous run's records would be read as this
        # run's. Refuse instead of reusing (or deleting) them.
        prior = [d for d in ("spool", "home") if (self.root / d).exists()]
        if prior:
            raise RuntimeError(f"{self.root} already holds a previous run ({', '.join(prior)}/); use a fresh directory")
        self.llm.start()
        self.gw = GatewayProcess(self.root, platforms=PLATFORMS, llm_base_url=self.llm.base_url,
                                 extra_config=EXTRA_CONFIG + self.extra_config)
        cfg = self.gw.hermes_home / "config.yaml"
        cfg.write_text(cfg.read_text().replace(
            "agent:\n", f"agent:\n  gateway_notify_interval: {HEARTBEAT_SECONDS}\n", 1))
        self.gw.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.gw is not None:
            self.gw.stop()
        self.llm.stop()

    def send(self, fixture: str, platform: str, chat_id: str, *, sleep_s: float = 2.0,
             fault: Optional[dict[str, Any]] = None) -> Replay:
        """Arm a replay and inject its message without waiting for the answer."""
        gw = self.gw
        assert gw is not None
        self._n += 1
        token = f"r{self._n}"
        replay = Replay(token, f"sleep {sleep_s:g}", f"ANSWER{self._n} the scripted result is ready")
        self.director.arm(replay)
        if fault:
            gw.fault(platform=platform, contains=f"ANSWER{self._n}", **fault)
        message_id = f"m-{token}"
        self.turns[fixture] = (replay, platform, chat_id, message_id)
        gw.inject(platform, f"please check [in:{token}]", message_id, chat_id)
        return replay

    def settle(self, *fixtures: str) -> list[ProgressTimeline]:
        """Wait for every fixture's final answer and an idle chat; return their timelines."""
        gw = self.gw
        assert gw is not None
        for fixture in fixtures:
            replay, platform, chat_id, _ = self.turns[fixture]
            wait_until(lambda: any(replay.answer in m.text for m in gw.platform_view().visible(platform, chat_id)),
                       f"final answer of {fixture}", proc=gw.proc, log=gw.log)
        gw.wait_idle(sorted({self.turns[f][2] for f in fixtures}), f"{', '.join(fixtures)} idle")
        return [self.retime(f) for f in fixtures]

    def turn(self, fixture: str, platform: str, chat_id: str, *, sleep_s: float = 2.0,
             fault: Optional[dict[str, Any]] = None) -> ProgressTimeline:
        self.send(fixture, platform, chat_id, sleep_s=sleep_s, fault=fault)
        return self.settle(fixture)[0]


    def retime(self, fixture: str) -> ProgressTimeline:
        """The fixture's timeline rebuilt from the journals as they are now (after later work)."""
        assert self.gw is not None
        replay, platform, chat_id, message_id = self.turns[fixture]
        order = list(self.turns)
        others = tuple(r for f, (r, _, c, _) in self.turns.items()
                       if c == chat_id and order.index(f) < order.index(fixture))  # sent earlier on this chat
        return timeline(self.gw, self.llm, replay, fixture=fixture, platform=platform, chat_id=chat_id,
                        message_id=message_id, others=others)

    def reconnect(self, platform: str) -> None:
        gw = self.gw
        assert gw is not None
        old = gw.rpc("reconnect", platform=platform)["id"]
        wait_until(lambda: gw.rpc("adapter_id", platform=platform)["id"] not in (None, old),
                   f"{platform} adapter reconnected", proc=gw.proc, log=gw.log)


def run_fixtures(root: Path) -> list[ProgressTimeline]:
    """Run every fixture in a fresh directory created beneath ``root``; earlier runs there are kept."""
    root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    print(f"progress timeline run: {run_dir}", file=sys.stderr)
    with ReplayBench(run_dir) as bench:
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
