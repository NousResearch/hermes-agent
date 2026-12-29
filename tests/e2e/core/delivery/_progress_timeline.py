"""When does a messaging user first see USEFUL progress? A content-free timeline per turn.

A deterministic tool-first replay through the REAL gateway (``_fake_platform.GatewayProcess``) and
the scripted fake model. Every turn reports durations from the inbound message, never text:

* ``ack_ms``         - first sign of life the user sees: a typing indicator, or a visible message
                       that carries nothing from this turn's work (a generic "still on it" heartbeat).
* ``evidence_ms``    - first VISIBLE text only this turn's work could produce: the tool progress line
                       naming the scripted command, or the scripted answer. Typing and boilerplate
                       never count, however early they arrive, whatever their text.
* ``generation_ms``  - when the model finished the final answer (the fake provider's ``done_t``).
* ``final_ms``       - when the complete final answer became visible on the platform.
* ``delivery_stall_ms`` - ``final_ms - generation_ms`` floored at 0: time the finished answer spent
                       waiting on the platform send, reported apart from generation so a stalled send
                       is not read as a slow model.
* ``delivery_stall_raw_ms`` - the same difference, signed, so a clock or log offset stays visible.

Every platform record belongs to the turn that produced it, judged from the journals' own turn
boundaries, never from text (two turns may share their command and their whole answer):

* each turn is its inbound message (ops ``inbound``: message id, ``[in:<token>]`` content) and its agent
  run: the first model request whose newest user message carries that token, and the first output that
  request returned (``done_t``). A chat runs one agent turn at a time;
* a post anchored (``reply_to``) to a turn that has not started its run is that turn's receipt
  acknowledgement (a busy/queued notice); otherwise a post belongs to the turn whose run started last
  before it. A queued follow-up's answer is anchored to the ORIGINAL message, so anchors alone cannot
  say whose a record is;
* a post landing after a later turn's run start but not strictly after that turn's first model output
  cannot be attributed (the earlier turn's progress sender is only awaited after its slot is released)
  and the timeline refuses to guess (``OwnershipUnresolved``); edits belong to their post;
* a later turn's run may be live before the provider records its first request (its heartbeat ticks from
  the run's start). It cannot be live before the earlier turn's last output when its first request
  already carries that turn's whole exchange (one assistant message per earlier main request, each done):
  ``ChatTurn.live_from``. A status-class post (``interim`` / ``plain``) while another turn may be live
  before its first request is not the latest started turn's by default; nor is a post at an arrival's
  exact timestamp or at a run start two turns share;
* such a post is still resolved when it was EDITED and exactly one turn's run can be live both when it was
  sent and at its last edit: only a run edits a message, and only one it sent itself (heartbeat, progress,
  stream and final-reconcile edits; no gateway-level notice is edited), and an earlier run sends nothing
  after a later run's first output. An unedited post there is refused: an unanchored, unedited status
  send can also be a gateway notice that belongs to no turn.

A follow-up queued behind an earlier turn on the same chat is timed from its own receipt, but the
typing indicators it is credited with start only once the earlier turn's last record before the
follow-up's own run is visible: typing carries no turn id, and until then it belongs to the turn still
working.

Within a turn every record is classified by HOW the gateway sent it, which the fake platform journals
beside the text (``via``, from the send's own metadata markers: ``_fake_platform.send_provenance``), and
only then by text. A replay's answer may be any text, including this turn's own heartbeat phrase or its
tool command, so text alone cannot tell them apart:

* ``interim`` (the long-running heartbeat, status bubbles) is acknowledgement, never evidence or final;
* ``plain`` (tool progress) is evidence when it names the scripted command, and never the final answer;
* ``stream`` / ``final`` (the answer stream, the turn-final send) is evidence when it holds the answer's
  first word and the final answer when it holds the whole answer;
* a record without provenance is refused (``ProvenanceMissing``), never guessed.

Evidence is still positive (``Replay.evidence``): anything visible that lacks this turn's tool argument or
answer is acknowledgement, not progress.

Standalone: ``python -m tests.e2e.core.delivery._progress_timeline <out-dir>`` runs the cold, warm,
reconnect, boilerplate-heartbeat and stalled-final fixtures and prints one JSON report.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import threading
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Optional

from tests.e2e.core.delivery._fake_platform import DEADLINE, GatewayProcess, read_jsonl, wait_until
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


class OwnershipUnresolved(RuntimeError):
    """A record inside a turn's window that the journals cannot attribute to one turn."""


class ProvenanceMissing(RuntimeError):
    """A record of this turn whose journal entry does not say how the gateway sent it."""


# how each send provenance can count for a turn (``_fake_platform.send_provenance``)
ACK, TOOL, ANSWER = "ack", "tool", "answer"
_ROLE = {"interim": ACK, "plain": TOOL, "stream": ANSWER, "final": ANSWER}


@dataclass(frozen=True)
class ChatTurn:
    """One turn on a chat as the journals record it."""

    message_id: str
    t_in: float
    run_t: Optional[float]  # first model request carrying this turn's [in:<token>] as the newest user message
    out_t: Optional[float]  # earliest first output (done_t) among those requests
    # earliest time this turn's run can be live: t_in, or later when its first request proves it ran after
    # earlier turns' runs (``follows``: their message ids) had produced their last output
    live_from: Optional[float] = None
    follows: tuple[str, ...] = ()


_IN_TOKEN = re.compile(r"\[in:([^\]\s]+)\]")


def _newest_user_token(request: dict) -> Optional[str]:
    messages = (request.get("body") or {}).get("messages") or []
    users = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    found = _IN_TOKEN.search(str(users[-1].get("content") or "")) if users else None
    return found.group(1) if found else None


def _messages_by_user_token(request: dict) -> list[tuple[Optional[str], int]]:
    """Per user message of the request: its [in:<token>] (or None) and how many assistant messages follow it
    before the next user message."""
    messages = [m for m in (request.get("body") or {}).get("messages") or [] if isinstance(m, dict)]
    out: list[tuple[Optional[str], int]] = []
    for m in messages:
        if m.get("role") == "user":
            found = _IN_TOKEN.search(str(m.get("content") or ""))
            out.append((found.group(1) if found else None, 0))
        elif m.get("role") == "assistant" and out:
            out[-1] = (out[-1][0], out[-1][1] + 1)
    return out


def chat_turns(ops: list[dict], requests: list[dict]) -> list[ChatTurn]:
    """The chat's turns in receipt order, each with its agent run's first request and first output."""
    by_token: dict[str, list[dict]] = {}
    for r in requests:
        token = _newest_user_token(r)
        if token and "t" in r:
            by_token.setdefault(token, []).append(r)
    inbound = [o for o in ops if o["op"] == "inbound"]
    token_of = {}
    for o in inbound:
        found = _IN_TOKEN.search(str(o.get("content") or ""))
        token_of[o["message_id"]] = found.group(1) if found else None
    turns = []
    for o in inbound:
        token = token_of[o["message_id"]]
        reqs = by_token.get(token, []) if token else []
        outs = [r["done_t"] for r in reqs if r.get("done_t") is not None]
        live_from, follows = o["t"], []
        mains = sorted((r for r in reqs if r.get("kind") == "main"), key=lambda r: r["t"])
        if mains:
            for other, (prior, n_assistant) in ((m, x) for m in token_of for x in _messages_by_user_token(mains[0])
                                                 if token_of[m] is not None and x[0] == token_of[m] != token):
                done = [r.get("done_t") for r in by_token.get(prior, []) if r.get("kind") == "main"]
                if done and n_assistant == len(done) and all(d is not None for d in done):
                    live_from = max(live_from, max(done))
                    follows.append(other)
        turns.append(ChatTurn(o["message_id"], o["t"], min((r["t"] for r in reqs), default=None), min(outs, default=None),
                              live_from, tuple(follows)))
    return turns


def _live_from(turn: ChatTurn) -> float:
    return turn.t_in if turn.live_from is None else turn.live_from


def _may_be_live(turn: ChatTurn, t: float, turns: list[ChatTurn]) -> bool:
    """``turn``'s run may be live at ``t``: arrived, not before ``live_from``, and no later turn proven to run
    after it has produced its first output yet."""
    ended = any(turn.message_id in later.follows and later.out_t is not None and later.out_t < t for later in turns)
    return turn.t_in <= t and _live_from(turn) <= t and not ended


def _edited_owner(post: dict, turns: list[ChatTurn], edited_t: Optional[float]) -> Optional[str]:
    """An edited post is its creator run's (only a run edits, and only its own sends): the one turn whose run
    may be live when it was sent and at its last edit; an answer-class send also needs that run's request."""
    if edited_t is None:
        return None
    t, answer = post["t"], _ROLE.get(post.get("via")) == ANSWER
    owners = [turn for turn in turns if _may_be_live(turn, t, turns) and _may_be_live(turn, edited_t, turns)
              and not (answer and (turn.run_t is None or turn.run_t > t))]
    return owners[0].message_id if len(owners) == 1 and owners[0].t_in < t else None


def record_owner(post: dict, turns: list[ChatTurn], edited_t: Optional[float] = None) -> Optional[str]:
    """The message id of the turn that produced ``post``, or None when the journals cannot tell.

    ``edited_t``: the time of the post's last edit, if it was edited."""
    t, anchor = post["t"], post.get("reply_to")
    for turn in turns:  # receipt acknowledgement, before the anchored turn's own run
        if anchor == turn.message_id and turn.t_in < t and (turn.run_t is None or t < turn.run_t):
            return turn.message_id
    if any(turn.t_in == t for turn in turns):
        return None  # at an arrival's own timestamp: before or after that arrival cannot be told
    received = [turn for turn in turns if turn.t_in < t]
    if len(received) <= 1:
        return received[0].message_id if received else None
    started = [turn for turn in received if turn.run_t is not None and turn.run_t < t]
    if not started:
        return _edited_owner(post, turns, edited_t)
    latest = max(started, key=lambda turn: turn.run_t or 0.0)
    if any(turn is not latest and turn.run_t == latest.run_t for turn in started):
        return None  # two runs share the latest start
    if any(turn.run_t is not None and turn.run_t < (latest.run_t or 0.0) for turn in turns) and (
            latest.out_t is None or t <= latest.out_t):
        # not strictly after the later turn's first output: an earlier turn's flush can land here
        return _edited_owner(post, turns, edited_t)
    status = _ROLE.get(post.get("via")) != ANSWER
    if any(turn is not latest and turn.t_in <= t and _live_from(turn) <= t and (turn.run_t is None or turn.run_t >= t)
           and (status or turn.run_t == t) for turn in turns):
        # another turn's run may already be live before the provider saw its first request
        return _edited_owner(post, turns, edited_t)
    return latest.message_id


class ReplayDirector:
    """Answers each main request from the replay owning the newest ``[in:<token>]`` user message."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queues: dict[str, list[Response]] = {}
        self._held: dict[str, threading.Event] = {}
        self._held_finish: dict[str, threading.Event] = {}
        self.done_t: dict[str, float] = {}

    def arm(self, replay: Replay) -> None:
        with self._lock:
            self._queues[replay.token] = replay.script()

    def hold_answer(self, replay: Replay) -> threading.Event:
        """Hold ``replay``'s answer request in the provider until the returned event is set (the request is
        recorded on arrival, as always; only the response waits). Set it in a ``finally``."""
        release = threading.Event()
        with self._lock:
            self._held[replay.token] = release
        return release

    def hold_finish(self, replay: Replay) -> threading.Event:
        """Hold the end of ``replay``'s answer stream until the returned event is set: its last visible chunk is
        written (``done_t`` stamped) and the client keeps reading a finished answer, so the turn's run, and its
        heartbeat, outlive its last output. Set it in a ``finally``."""
        release = threading.Event()
        with self._lock:
            self._held_finish[replay.token] = release
        return release

    def __call__(self, record: dict) -> Response:
        users = [m for m in record["body"].get("messages", []) if m.get("role") == "user"]
        last = str(users[-1].get("content") or "") if users else ""
        with self._lock:
            token = next((t for t in self._queues if f"[in:{t}]" in last), None)
            queue = self._queues.get(token or "")
            resp = queue.pop(0) if queue else Text("unscripted")
            held = self._held.pop(token, None) if token and isinstance(resp, Text) else None
            finish = self._held_finish.pop(token, None) if token and isinstance(resp, Text) else None
        if token and isinstance(resp, Text):
            record["replay_token"] = token
        if held is not None and not held.wait(DEADLINE):
            raise AssertionError(f"the held answer of {token} was never released")
        if finish is not None:
            def wait_finish(release: threading.Event = finish, token: str = token) -> None:
                if not release.wait(DEADLINE):
                    raise AssertionError(f"the held stream end of {token} was never released")
            resp = replace(resp, after_output=wait_finish)
        return resp


def _holds(text: str, token: str) -> bool:
    """``token`` in ``text`` as a whole token: "sleep 2" is not in "sleep 20", "ANSWER1" not in "ANSWER10"."""
    return re.search(re.escape(token) + r"(?![\w.])", text) is not None


def _ms(t: Optional[float], t0: float) -> Optional[int]:
    return None if t is None else round((t - t0) * 1000)


def timeline(gw: GatewayProcess, llm: FakeLLMServer, replay: Replay, *, fixture: str, platform: str,
             chat_id: str, message_id: str) -> ProgressTimeline:
    """Build the content-free timeline of one finished turn from the platform's own journals.

    Every other turn on the chat is read from the same journals (``chat_turns``); a record is this turn's
    only if ``record_owner`` says so. Raises ``OwnershipUnresolved`` rather than guess.
    """
    ops = [o for o in gw.ops() if o.get("platform") == platform and o.get("chat_id") == chat_id]
    inbound = next(o for o in ops if o["op"] == "inbound" and o.get("message_id") == message_id)
    t0 = inbound["t"]
    turns = chat_turns(ops, list(llm.requests))
    me = next(turn for turn in turns if turn.message_id == message_id)
    journal = read_jsonl(gw.spool / "platform.jsonl")
    posts = {r["message_id"]: r for r in journal
             if r["kind"] == "post" and r["platform"] == platform and r["chat_id"] == chat_id}
    edited_t: dict[str, float] = {}
    for r in journal:
        if r["kind"] == "edit" and r["message_id"] in posts:
            edited_t[r["message_id"]] = max(edited_t.get(r["message_id"], r["t"]), r["t"])
    owner = {mid: record_owner(post, turns, edited_t.get(mid)) for mid, post in posts.items()}  # an edit is its post's
    shown = [r for r in journal if r["kind"] in ("post", "edit") and r["message_id"] in posts and r["t"] >= t0]
    visible = [r for r in shown if owner[r["message_id"]] == message_id]
    role = {}  # an edit is its post's: a heartbeat edited is still a heartbeat, a stream edited still the answer
    for r in visible:
        via = posts[r["message_id"]].get("via")
        if via not in _ROLE:
            raise ProvenanceMissing(f"{fixture}: record {r['message_id']} at t={r['t']:.3f} has no known send "
                                    f"provenance ({via!r}); it cannot be classified as ack, tool evidence or final")
        role[r["message_id"]] = _ROLE[via]
    final_t = next((r["t"] for r in visible if role[r["message_id"]] == ANSWER and replay.answer in r["text"]), None)
    unresolved = [r for r in shown if owner[r["message_id"]] is None and (final_t is None or r["t"] <= final_t)]
    if unresolved:
        raise OwnershipUnresolved(f"{fixture}: {len(unresolved)} record(s) in this turn's window cannot be attributed "
                                  f"to one turn (first at t={unresolved[0]['t']:.3f}, message {unresolved[0]['message_id']})")
    # Typing carries no turn id: until the last record an earlier turn shows before this turn's own run,
    # typing on this chat is the earlier turn's.
    earlier = {turn.message_id for turn in turns if turn.t_in < t0}
    own_from = max([t0] + [r["t"] for r in shown if owner[r["message_id"]] in earlier
                           and (me.run_t is None or r["t"] < me.run_t)])
    typing = next((o["t"] for o in ops if o["op"] == "typing" and o["t"] >= own_from), None)

    command, first_word = replay.evidence
    evidence_t = next((r["t"] for r in visible
                       if (role[r["message_id"]] == TOOL and _holds(r["text"], command))
                       or (role[r["message_id"]] == ANSWER and _holds(r["text"], first_word))), None)
    boilerplate = [r["t"] for r in visible if evidence_t is None or r["t"] < evidence_t]
    first_boilerplate = boilerplate[0] if boilerplate else None
    ack_candidates = [(t, k) for t, k in ((typing, "typing"), (first_boilerplate, "boilerplate")) if t is not None]
    ack_t, ack_kind = min(ack_candidates) if ack_candidates else (None, None)

    done = [r["done_t"] for r in llm.requests if r.get("replay_token") == replay.token and "done_t" in r]
    generation_t = max(done) if done else None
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
        # Python runs __exit__ only once __enter__ returned: a failure after the provider started or the gateway
        # child spawned (construction, config, readiness, RPC connect) must release what was acquired here.
        try:
            self.llm.start()
            self.gw = GatewayProcess(self.root, platforms=PLATFORMS, llm_base_url=self.llm.base_url,
                                     extra_config=EXTRA_CONFIG + self.extra_config)
            cfg = self.gw.hermes_home / "config.yaml"
            cfg.write_text(cfg.read_text().replace(
                "agent:\n", f"agent:\n  gateway_notify_interval: {HEARTBEAT_SECONDS}\n", 1))
            self.gw.start()
        except BaseException as error:
            try:
                self._release()
            except BaseException as cleanup:  # the original failure is the one that surfaces
                error.add_note(f"releasing the bench's resources also failed: {cleanup!r}")
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        self._release()

    def _release(self) -> None:
        """The gateway's child group, then the provider: each even if the step before it raised."""
        gw = self.gw
        try:
            if gw is not None:
                try:
                    gw.stop()
                finally:
                    gw.reap()  # ends the child group if stop raised before ending it; a no-op after a clean stop
        finally:
            self.llm.stop()

    def send(self, fixture: str, platform: str, chat_id: str, *, sleep_s: float = 2.0,
             fault: Optional[dict[str, Any]] = None, answer: Optional[str] = None) -> Replay:
        """Arm a replay and inject its message without waiting for the answer.

        ``answer`` replaces the numbered default (turns may share their whole answer)."""
        gw = self.gw
        assert gw is not None
        self._n += 1
        token = f"r{self._n}"
        replay = Replay(token, f"sleep {sleep_s:g}", answer or f"ANSWER{self._n} the scripted result is ready")
        self.director.arm(replay)
        if fault:
            gw.fault(platform=platform, contains=replay.answer.split()[0], **fault)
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
            wait_until(lambda: self.answer_shown(replay, platform, chat_id), f"final answer of {fixture}",
                       proc=gw.proc, log=gw.log)
        gw.wait_idle(sorted({self.turns[f][2] for f in fixtures}), f"{', '.join(fixtures)} idle")
        return [self.retime(f) for f in fixtures]

    def answer_shown(self, replay: Replay, platform: str, chat_id: str) -> bool:
        """The answer is on screen in an answer-class record (never a heartbeat or tool row sharing its text)."""
        assert self.gw is not None
        journal = read_jsonl(self.gw.spool / "platform.jsonl")
        answers = {r["message_id"] for r in journal if r["kind"] == "post" and r["platform"] == platform
                   and r["chat_id"] == chat_id and _ROLE.get(r.get("via")) == ANSWER}
        return any(r["kind"] in ("post", "edit") and r["message_id"] in answers and replay.answer in r["text"]
                   for r in journal)

    def heartbeat_after(self, chat_id: str, t: float) -> bool:
        """A long-running heartbeat (an unedited ``interim`` send) posted on ``chat_id`` after ``t``."""
        assert self.gw is not None
        return any(r["kind"] == "post" and r.get("chat_id") == chat_id and r.get("via") == "interim" and r["t"] > t
                   for r in read_jsonl(self.gw.spool / "platform.jsonl"))

    def queue_behind(self, first: Replay, fixture: str, platform: str, chat_id: str, **send: Any) -> Replay:
        """Send ``fixture`` while ``first``'s tool runs, so it is queued behind ``first`` (busy_input_mode queue),
        on the one schedule the timeline can attribute.

        ``first``'s heartbeat ticks every HEARTBEAT_SECONDS while its run lasts. One that lands after ``first``'s
        answer is done (the follower may be live from then) and before the follower's run starts belongs to no
        single turn: the timeline refuses it (``OwnershipUnresolved``), so an unaligned schedule is ambiguous
        whenever ``first`` happens to finish just before a tick. Here the provider holds ``first``'s answer until a
        heartbeat of ``first`` is seen after the answer was requested, then serves it: ``first`` finishes a whole
        interval before its next tick. The loop ends for good when its first tick finds no agent yet; then
        ``first`` has posted no heartbeat by its answer request, a whole tool run later, and none can come, so the
        answer is served at once. The follower's receipt, its wait behind ``first`` and every ownership rule are
        untouched.
        """
        gw = self.gw
        assert gw is not None
        release = self.director.hold_answer(first)
        try:
            wait_until(lambda: any(r.get("replay_token") is None and f"[in:{first.token}]" in json.dumps(r["body"])
                                   for r in list(self.llm.requests) if r["body"]),
                       f"{first.token}'s tool call requested", proc=gw.proc, log=gw.log)
            follower = self.send(fixture, platform, chat_id, **send)  # first's run is live: queued behind it
            asked = wait_until(lambda: next((r["t"] for r in list(self.llm.requests)
                                             if r.get("replay_token") == first.token), None),
                               f"{first.token}'s answer requested", proc=gw.proc, log=gw.log)
            if self.heartbeat_after(chat_id, 0.0):
                wait_until(lambda: self.heartbeat_after(chat_id, asked),
                           f"a heartbeat of {first.token} after its answer was requested", proc=gw.proc, log=gw.log)
        finally:
            release.set()
        return follower

    def turn(self, fixture: str, platform: str, chat_id: str, *, sleep_s: float = 2.0,
             fault: Optional[dict[str, Any]] = None) -> ProgressTimeline:
        self.send(fixture, platform, chat_id, sleep_s=sleep_s, fault=fault)
        return self.settle(fixture)[0]


    def retime(self, fixture: str) -> ProgressTimeline:
        """The fixture's timeline rebuilt from the journals as they are now (after later work)."""
        assert self.gw is not None
        replay, platform, chat_id, message_id = self.turns[fixture]
        return timeline(self.gw, self.llm, replay, fixture=fixture, platform=platform, chat_id=chat_id,
                        message_id=message_id)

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
