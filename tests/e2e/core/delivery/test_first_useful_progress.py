"""First useful progress on a messaging platform, through the REAL gateway.

A deterministic tool-first replay (terminal ``sleep`` then a streamed answer) is timed from the
inbound message to: the first acknowledgement, the first VISIBLE evidence of this turn's work, the
model finishing, and the final answer becoming visible. See ``_progress_timeline`` for the rules.

Contracts:

* a typing indicator or a generic heartbeat is acknowledgement, never evidence, even when it is the
  only thing visible for seconds;
* a final send the platform stalls is reported as delivery stall, apart from generation time.
"""

from __future__ import annotations

import hashlib
import json
import time
from types import SimpleNamespace

import pytest

from tests.e2e.core.delivery._fake_platform import read_jsonl, wait_until
from tests.e2e.core.delivery._progress_timeline import (
    OwnershipUnresolved,
    ProgressTimeline,
    ProvenanceMissing,
    Replay,
    ReplayBench,
    run_fixtures,
    timeline,
)

pytestmark = pytest.mark.platforms("posix")  # POSIX process-group gateway harness


@pytest.fixture(scope="module")
def report_root(tmp_path_factory):
    return tmp_path_factory.mktemp("progress-gw")


@pytest.fixture(scope="module")
def report(report_root) -> dict[str, ProgressTimeline]:
    return {t.fixture: t for t in run_fixtures(report_root)}


@pytest.mark.parametrize("fixture", ["cold", "warm", "reconnect"])
def test_tool_progress_is_evidence_and_typing_is_only_acknowledgement(report, fixture):
    t = report[fixture]
    assert t.ack_kind == "typing", t
    assert t.ack_ms is not None and t.evidence_ms is not None and t.generation_ms is not None, t
    # The tool line naming the scripted command is the first evidence: it lands while the tool runs,
    # after the typing indicator and before the model has written the answer.
    assert t.ack_ms < t.evidence_ms < t.generation_ms <= (t.final_ms or 0), t
    # not stalled: shorter than the same path with its 2 s injected send hold (relative, not a runner bound)
    stalled = report["stalled-final-send"].delivery_stall_ms
    assert t.delivery_stall_ms is not None and stalled is not None and t.delivery_stall_ms < stalled, (t, stalled)
    # done_t marks the answer's last text chunk, written before the gateway could show it.
    assert t.delivery_stall_raw_ms is not None and t.delivery_stall_raw_ms >= 0, t


def test_heartbeat_boilerplate_never_counts_as_evidence_and_a_stalled_send_is_not_generation(report):
    beat = report["boilerplate-heartbeat"]
    # Tool progress is off here, so the only early message is the generic heartbeat.
    assert beat.boilerplate_before_evidence >= 1, beat
    assert beat.ack_ms is not None and beat.evidence_ms is not None and beat.ack_ms < beat.evidence_ms, beat
    assert beat.evidence_ms == beat.final_ms, beat

    stalled = report["stalled-final-send"]
    assert stalled.generation_ms is not None and stalled.final_ms is not None, stalled
    assert stalled.delivery_stall_ms is not None and stalled.delivery_stall_ms >= 2000, stalled
    assert stalled.generation_ms <= stalled.final_ms - 2000, stalled


@pytest.mark.parametrize(("final_after_done", "stall", "raw"), [(0.040, 40, 40), (-0.050, 0, -50)])
def test_delivery_stall_keeps_its_sign_beside_the_floored_value(tmp_path, final_after_done, stall, raw):
    # Journals for one finished turn: inbound at t0, the model done at t0+2 s, the answer shown
    # final_after_done later. A negative gap is a clock or log offset; only the raw value shows it.
    replay = Replay("tok", "sleep 1", "ANSWER-TEXT for the stall check")
    t0 = 1_000.0
    (tmp_path / "platform.jsonl").write_text(json.dumps(
        {"kind": "post", "platform": "fk", "chat_id": "c", "message_id": "m1", "t": t0 + 2 + final_after_done,
         "text": replay.answer, "via": "final"}) + "\n")
    gw = SimpleNamespace(spool=tmp_path, ops=lambda: [
        {"op": "inbound", "platform": "fk", "chat_id": "c", "message_id": "in1", "t": t0}])
    llm = SimpleNamespace(requests=[{"replay_token": "tok", "done_t": t0 + 2}])
    t = timeline(gw, llm, replay, fixture="pure", platform="fk", chat_id="c", message_id="in1")
    assert (t.generation_ms, t.delivery_stall_ms, t.delivery_stall_raw_ms) == (2000, stall, raw), t


REVIEW_PROMPT = "Review the conversation above"


def _last_user(body: dict) -> str:
    users = [m for m in body.get("messages", []) if m.get("role") == "user"]
    content = users[-1].get("content") if users else ""
    return content if isinstance(content, str) else str(content)


def test_a_background_review_fork_in_the_same_session_never_moves_the_turns_timing(tmp_path):
    # The memory review runs after every turn here: an auxiliary agent with the turn's session id
    # whose request carries the whole conversation, the user's [in:<token>] message included. Only
    # the turn's own answer may supply its generation time; the review's later completion must not.
    with ReplayBench(tmp_path, extra_config="memory:\n  nudge_interval: 1\n") as bench:
        first = bench.turn("review", "fk_ne", "c-review")
        forks = wait_until(lambda: [r for r in list(bench.llm.requests)
                                    if r["body"] and REVIEW_PROMPT in _last_user(r["body"])],
                           "the background review's model request", proc=bench.gw.proc, log=bench.gw.log)
        token = bench.turns["review"][0].token
        assert any(f"[in:{token}]" in json.dumps(r["body"]) for r in forks), "review never saw the turn"
        wait_until(lambda: all("response" in r for r in forks), "review request answered")
        again = bench.retime("review")
    answers = [r for r in bench.llm.requests if r.get("replay_token") == token and "done_t" in r]
    assert [r.get("replay_token") for r in forks] == [None] * len(forks)
    assert len(answers) == 1, [r["body"]["messages"][-1].get("role") for r in answers]
    assert again == first, (first, again)


def test_a_follow_up_queued_behind_a_slow_turn_is_timed_from_its_own_receipt(tmp_path):
    # Learned case queued-followup-total-loses-receipt: B arrives while A's 3 s tool still runs and
    # waits behind it (busy_input_mode queue). B's clock starts when the platform received B, so its
    # final answer includes the wait behind A; generation is B's own completion, never A's.
    #
    # A's heartbeat may tick between A's answer and B's run, where no single turn owns it; bench.queue_behind sends B
    # on the schedule the timeline can attribute (test_a_heartbeat_between_a_queued_answer_and_its_successor_is_refused
    # keeps the other schedule refused).
    with ReplayBench(tmp_path, extra_config="  busy_input_mode: queue\n") as bench:
        a = bench.send("slow-a", "fk_ne", "c-q", sleep_s=3)
        bench.queue_behind(a, "queued-b", "fk_ne", "c-q", sleep_s=0.2)  # A's run is live: B arrives and is queued
        ta, tb = bench.settle("slow-a", "queued-b")
        ops = bench.gw.ops()
        t_in = {o["message_id"]: o["t"] for o in ops if o["op"] == "inbound"}
        journal = [r for r in read_jsonl(bench.gw.spool / "platform.jsonl") if r["kind"] in ("post", "edit")]
    a_final = min(r["t"] for r in journal if a.answer in r["text"])
    waited_ms = round((a_final - t_in["m-r2"]) * 1000)
    assert waited_ms > 1000, waited_ms  # B really waited behind A
    print("OBSERVED " + json.dumps({"a": ta.__dict__, "b": tb.__dict__, "b_waited_behind_a_ms": waited_ms}))
    # Typing while A still works carries no turn id and is A's: B's acknowledgement is its own, after
    # A's answer is shown, and A's answer post is never B's boilerplate.
    assert tb.ack_kind == "typing" and tb.ack_ms is not None and tb.ack_ms >= waited_ms, (tb, waited_ms)
    assert tb.boilerplate_before_evidence == 0, tb
    assert tb.final_ms is not None and tb.final_ms >= waited_ms, (tb, waited_ms)
    assert tb.generation_ms is not None and tb.generation_ms >= waited_ms, (tb, waited_ms)
    assert tb.evidence_ms is not None and tb.evidence_ms >= waited_ms, (tb, waited_ms)


def test_a_turn_answered_twice_takes_its_latest_completion(tmp_path):
    # A retried answer request logs the same replay token again: generation is the latest done_t.
    replay = Replay("tok", "sleep 1", "ANSWER-TEXT for the retry check")
    t0 = 1_000.0
    (tmp_path / "platform.jsonl").write_text(json.dumps(
        {"kind": "post", "platform": "fk", "chat_id": "c", "message_id": "m1", "t": t0 + 12.05,
         "text": replay.answer, "via": "final"}) + "\n")
    gw = SimpleNamespace(spool=tmp_path, ops=lambda: [
        {"op": "inbound", "platform": "fk", "chat_id": "c", "message_id": "in1", "t": t0}])
    llm = SimpleNamespace(requests=[{"replay_token": "tok", "done_t": t0 + 2}, {"replay_token": "other", "done_t": t0 + 13},
                                    {"replay_token": "tok", "done_t": t0 + 12}])
    t = timeline(gw, llm, replay, fixture="pure", platform="fk", chat_id="c", message_id="in1")
    assert (t.generation_ms, t.final_ms, t.delivery_stall_raw_ms) == (12000, 12050, 50), t


def _journal_case(tmp_path, records, turns):
    """A pure journal shaped like the real one.

    ``turns`` = [(token, command, answer, inbound_t, run_t, out_t)]: the inbound op carries ``[in:<token>]``,
    the fake model logs the turn's first request at ``run_t`` (its newest user message carries the token)
    and its first output at ``out_t``. ``records`` = [(t, text)], [(t, text, reply_to)] or
    [(t, text, reply_to, via)] posts; ``via`` (how the gateway sent it) defaults to ``plain`` for a
    ``terminal: ...`` progress line and ``final`` for anything else.
    """
    (tmp_path / "platform.jsonl").write_text("".join(json.dumps(
        {"kind": "post", "platform": "fk", "chat_id": "c", "message_id": f"p{i}", "t": rec[0], "text": rec[1],
         "reply_to": rec[2] if len(rec) > 2 else None,
         "via": rec[3] if len(rec) > 3 else "plain" if rec[1].startswith("terminal: ") else "final"}) + "\n"
        for i, rec in enumerate(records)))
    ops = [{"op": "inbound", "platform": "fk", "chat_id": "c", "message_id": f"in-{tok}", "t": t0,
            "content": f"please check [in:{tok}]"} for tok, _, _, t0, _, _ in turns]
    gw = SimpleNamespace(spool=tmp_path, ops=lambda: ops)
    llm = SimpleNamespace(requests=[{"t": run, "done_t": out, "body": {"messages": [
        {"role": "user", "content": f"please check [in:{tok}]"}]}} for tok, _, _, _, run, out in turns])
    replays = [Replay(tok, cmd, ans) for tok, cmd, ans, *_ in turns]
    return [timeline(gw, llm, r, fixture=r.token, platform="fk", chat_id="c", message_id=f"in-{r.token}")
            for r in replays]


@pytest.mark.parametrize(("first", "second"), [
    (("sleep 2", "ANSWER1 one is ready"), ("sleep 2", "ANSWER2 two is ready")),     # same command
    (("sleep 2", "ANSWER1 one is ready"), ("sleep 20", "ANSWER10 ten is ready")),  # prefixes of each other
    (("sleep 2", "DONE result ready"), ("sleep 2", "DONE result ready")),          # the same whole answer (R3)
])
@pytest.mark.parametrize("queued", [False, True])
def test_each_turn_owns_its_own_tool_line_whatever_text_it_shares(tmp_path, first, second, queued):
    # Turn A runs at 0.05 s, shows its tool line at 0.3 s and its answer at 2.4 s; B is received at 1.0 s
    # (queued behind A: its run starts at 2.5 s, after A's answer) or 3.0 s (after it: run at 3.05 s), shows
    # its own tool line 0.2-0.25 s into its run, then its answer. A queued follow-up's answer is anchored
    # to A's message, as the gateway anchors it.
    b_in, b_run = (1.0, 2.5) if queued else (3.0, 3.05)
    b_tool = 2.7 if queued else 3.3
    records = [(0.3, f"terminal: {first[0]}"), (2.4, first[1], "in-a"), (b_tool, f"terminal: {second[0]}"),
               (b_tool + 2.1, second[1], "in-a" if queued else "in-b")]
    a, b = _journal_case(tmp_path, records, [("a", first[0], first[1], 0.0, 0.05, 0.06),
                                             ("b", second[0], second[1], b_in, b_run, b_run + 0.01)])
    assert (a.evidence_ms, a.final_ms) == (300, 2400), a
    assert (b.evidence_ms, b.final_ms) == (round((b_tool - b_in) * 1000), round((b_tool + 2.1 - b_in) * 1000)), b
    assert b.boilerplate_before_evidence == 0, b


def test_the_reviewers_identical_answer_witness_keeps_b_its_own_window(tmp_path):
    # Astra r3 #2 verbatim: sequential A and B on one chat, distinct replay tokens, both "sleep 2" and the
    # answer "DONE result ready"; B receipt -> B typing -> B tool post -> B final.
    records = [(0.3, "terminal: sleep 2"), (2.4, "DONE result ready", "in-a"),
               (3.3, "terminal: sleep 2"), (5.4, "DONE result ready", "in-b")]
    turns = [("a", "sleep 2", "DONE result ready", 0.0, 0.05, 0.06), ("b", "sleep 2", "DONE result ready", 3.0, 3.05, 3.06)]
    a, b = _journal_case(tmp_path, records, turns)
    assert (a.evidence_ms, a.final_ms) == (300, 2400), a
    assert (b.evidence_ms, b.final_ms, b.boilerplate_before_evidence) == (300, 2400, 0), b


def test_a_receipt_notice_anchored_to_a_waiting_turn_is_that_turns_acknowledgement(tmp_path):
    # B arrives while A works; the gateway answers B's receipt at once with a busy notice anchored to B.
    # It is B's own acknowledgement (never A's boilerplate); B's tool line and answer come from B's run.
    records = [(0.3, "terminal: sleep 2"), (1.1, "Queued: I'll answer after the current task", "in-b", "interim"),
               (2.4, "DONE result ready", "in-a"), (2.7, "terminal: sleep 2"), (4.8, "DONE result ready", "in-a")]
    a, b = _journal_case(tmp_path, records, [("a", "sleep 2", "DONE result ready", 0.0, 0.05, 0.06),
                                             ("b", "sleep 2", "DONE result ready", 1.0, 2.5, 2.51)])
    assert (a.evidence_ms, a.final_ms, a.boilerplate_before_evidence) == (300, 2400, 0), a
    assert (b.ack_ms, b.ack_kind, b.boilerplate_before_evidence) == (100, "boilerplate", 1), b
    assert (b.evidence_ms, b.final_ms) == (1700, 3800), b


@pytest.mark.parametrize("at", [2.5, 2.505, 2.51])
def test_a_record_the_journals_cannot_attribute_is_refused_not_guessed(tmp_path, at):
    # A record after B's run start (2.5 s) but not strictly after B's first model output (2.51 s) may be
    # A's cancel-time progress flush or B's own: the timeline refuses rather than guess. At B's run start
    # itself too: B's run is live from its arrival (2.45 s) before the provider records its request, and a
    # run sends unmarked notices before its first request (the real gateway credited B's pre-request
    # heartbeat to A under the old rule: p30 delay-rb captures).
    turns = [("a", "sleep 2", "DONE result ready", 0.0, 0.05, 0.06), ("b", "sleep 2", "DONE result ready", 2.45, 2.5, 2.51)]
    records = [(0.3, "terminal: sleep 2"), (2.4, "DONE result ready", "in-a"), (at, "terminal: sleep 2"),
               (2.7, "terminal: sleep 2"), (4.8, "DONE result ready", "in-b")]
    with pytest.raises(OwnershipUnresolved, match="cannot be attributed"):
        _journal_case(tmp_path, records, turns)


@pytest.mark.parametrize(("at", "owner"), [(2.44, "a"), (2.52, "b")])
def test_records_around_a_later_turns_run_start_resolve_by_its_boundaries(tmp_path, at, owner):
    # Before B arrives a record can only be A's; strictly after B's first model output it is B's.
    turns = [("a", "sleep 2", "DONE result ready", 0.0, 0.05, 0.06), ("b", "sleep 2", "DONE result ready", 2.45, 2.5, 2.51)]
    records = [(0.3, "terminal: sleep 2"), (2.4, "DONE result ready", "in-a"), (at, "terminal: sleep 2"),
               (2.7, "terminal: sleep 2"), (4.8, "DONE result ready", "in-b")]
    _, b = _journal_case(tmp_path, records, turns)
    assert b.evidence_ms == round(((at if owner == "b" else 2.7) - 2.45) * 1000), b


@pytest.mark.parametrize(("platform", "queue"), [("fk_tg", False), ("fk_ne", True)])
def test_two_real_turns_sharing_command_and_whole_answer_each_keep_their_own_records(tmp_path, platform, queue):
    # Astra r3 #2 through the real gateway: A then B on one chat, both "sleep 2" and "DONE result ready".
    # fk_tg: B sent after A is idle (the reviewer's schedule). fk_ne queue mode: B queued behind A; its
    # answer is anchored to A's message. Oracle from the inputs: B's first record naming the command and
    # first record holding the answer after B's own first model request.
    answer = "DONE result ready"
    with ReplayBench(tmp_path, extra_config="  busy_input_mode: queue\n" if queue else "") as bench:
        a = bench.send("a", platform, "c-same", sleep_s=2, answer=answer)
        if queue:  # B queued behind A on the attributable schedule (see bench.queue_behind)
            b = bench.queue_behind(a, "b", platform, "c-same", sleep_s=2, answer=answer)
        else:
            bench.settle("a")
            b = bench.send("b", platform, "c-same", sleep_s=2, answer=answer)
        ta, tb = bench.settle("a", "b")
        ops = bench.gw.ops()
        journal = [r for r in read_jsonl(bench.gw.spool / "platform.jsonl") if r["kind"] in ("post", "edit")]
        b_run = min(r["t"] for r in bench.llm.requests
                    if r["body"] and f"[in:{b.token}]" in str([m for m in r["body"]["messages"] if m.get("role") == "user"][-1]))
    t_b = next(o["t"] for o in ops if o["op"] == "inbound" and o.get("message_id") == "m-r2")
    final_t = min(r["t"] for r in journal if r["t"] > b_run and answer in r.get("text", ""))
    tool = [r["t"] for r in journal if r["t"] > b_run and "sleep 2" in r.get("text", "")]
    posts = {r["message_id"]: r for r in journal if r["kind"] == "post"}
    b_boilerplate = [p for p in posts.values() if b_run < p["t"] < final_t
                     and "sleep 2" not in p["text"] and answer not in p["text"]]  # e.g. fk_ne's heartbeat
    print("OBSERVED " + json.dumps({"a": ta.__dict__, "b": tb.__dict__, "b_boilerplate": [p["text"][:40] for p in b_boilerplate]}))
    assert ta.final_ms is not None and tb.final_ms == round((final_t - t_b) * 1000), (tb, final_t - t_b)
    assert tb.boilerplate_before_evidence == len(b_boilerplate if not tool else [p for p in b_boilerplate if p["t"] < tool[0]]), tb
    assert tb.evidence_ms == round(((tool[0] if tool else final_t) - t_b) * 1000), tb
    assert tb.ack_ms is not None and tb.ack_ms <= tb.evidence_ms, tb
    assert tb.generation_ms is not None and tb.generation_ms <= tb.final_ms + 500, tb


def test_a_heartbeat_between_a_queued_answer_and_its_successor_is_refused(tmp_path):
    # Astra R7 #2's schedule, forced instead of left to the timer's phase: the identical-answer fk_ne queue shape,
    # but A's stream is held open after its last visible chunk (done_t stamped) until A's own heartbeat is posted.
    # That heartbeat lands after A's answer is done (B may be live from then) and before B's first request: no single
    # turn owns it, and the timeline must refuse it rather than credit either turn.
    answer = "DONE result ready"
    with ReplayBench(tmp_path, extra_config="  busy_input_mode: queue\n") as bench:
        # the loop ends for good when its first tick finds no agent yet (a cold worker's first turn): warm up first
        bench.turn("warm", "fk_ne", "c-warm", sleep_s=0.1)
        a = bench.send("a", "fk_ne", "c-same", sleep_s=2, answer=answer)
        release = bench.director.hold_finish(a)
        try:
            wait_until(lambda: any(f"[in:{a.token}]" in json.dumps(r["body"]) for r in list(bench.llm.requests) if r["body"]),
                       "A's first model request", proc=bench.gw.proc, log=bench.gw.log)
            bench.send("b", "fk_ne", "c-same", sleep_s=2, answer=answer)
            done = wait_until(lambda: next((r["done_t"] for r in list(bench.llm.requests)
                                            if r.get("replay_token") == a.token and r.get("done_t")), None),
                              "A's last answer chunk written", proc=bench.gw.proc, log=bench.gw.log)
            assert bench.heartbeat_after("c-same", 0.0), "A's heartbeat loop ended at its first tick"
            wait_until(lambda: bench.heartbeat_after("c-same", done), "a heartbeat of A after A's answer was done",
                       proc=bench.gw.proc, log=bench.gw.log)
        finally:
            release.set()
        beat = next(r for r in read_jsonl(bench.gw.spool / "platform.jsonl")
                    if r["kind"] == "post" and r.get("chat_id") == "c-same" and r.get("via") == "interim" and r["t"] > done)
        with pytest.raises(OwnershipUnresolved, match=beat["message_id"]):
            bench.settle("a", "b")


# ---- Astra r4 #2: an answer whose text is this turn's own heartbeat or tool row ----


def _one_turn(tmp_path, records, *, command="sleep 2", answer):
    """One turn received at 0 s, its run at 0.05 s; ``records`` as in _journal_case."""
    (t,) = _journal_case(tmp_path, records, [("a", command, answer, 0.0, 0.05, 0.06)])
    return t


@pytest.mark.parametrize("answer", ["still on it", "still waiting on the result"])
def test_a_heartbeat_sharing_the_answers_text_is_only_acknowledgement(tmp_path, answer):
    # fk_ne: no tool rows; the generic heartbeat "still on it" every second (interim sends), then the real
    # final send of an answer that IS the heartbeat phrase, or shares its first word. Only the final send
    # is evidence and final; the heartbeats are acknowledgement.
    records = [(1.0, "still on it", None, "interim"), (2.0, "still on it", None, "interim"),
               (3.0, "still on it", None, "interim"), (3.6, answer, "in-a", "final")]
    t = _one_turn(tmp_path, records, answer=answer)
    assert (t.evidence_ms, t.final_ms, t.boilerplate_before_evidence) == (3600, 3600, 3), t
    assert (t.ack_ms, t.ack_kind) == (1000, "boilerplate"), t


def test_a_tool_row_equal_to_the_answer_is_evidence_but_never_the_final(tmp_path):
    # fk_tg: the progress line names the command "sleep 2" (a plain send) and the answer is "sleep 2" too.
    t = _one_turn(tmp_path, [(0.3, "💻 Running sleep 2", None, "plain"), (1.0, "⏳ Working", None, "interim"),
                             (2.4, "sleep 2", "in-a", "final")], answer="sleep 2")
    assert (t.evidence_ms, t.final_ms, t.boilerplate_before_evidence) == (300, 2400, 0), t


def test_a_record_without_send_provenance_is_refused(tmp_path):
    # A journal that does not say how the gateway sent a record cannot tell a heartbeat from the answer.
    with pytest.raises(ProvenanceMissing, match="no known send provenance"):
        _one_turn(tmp_path, [(1.0, "still on it", None, None), (3.6, "still on it", "in-a", "final")],
                  answer="still on it")


PINNED_HEARTBEAT = "  status_phrases:\n    mode: replace\n    status:\n    - still on it\n    generic:\n    - still on it\n"


def test_real_answers_colliding_with_heartbeat_and_tool_row_keep_ack_evidence_and_final_apart(tmp_path):
    # Astra r4 #2 through the real gateway. The status catalog is pinned to the one phrase "still on it" (a
    # documented user setting), so every heartbeat collides: fk_ne answers "still on it" and "still waiting
    # on the result" behind 1 s heartbeats; fk_tg answers "sleep 2", the command its tool row names. A first
    # turn warms the gateway (the heartbeat loop gives up when the first tick finds no agent yet). Waiting is
    # on the model's completion and an idle chat, never on text a heartbeat already shows.
    cases = [("warm", "fk_ne", "c-warm", 1, None), ("hb-whole", "fk_ne", "c-hb1", 3, "still on it"),
             ("hb-first", "fk_ne", "c-hb2", 3, "still waiting on the result"), ("tool", "fk_tg", "c-tool", 2, "sleep 2")]
    got = {}
    with ReplayBench(tmp_path, extra_config=PINNED_HEARTBEAT) as bench:
        for name, platform, chat, sleep_s, answer in cases:
            replay = bench.send(name, platform, chat, sleep_s=sleep_s, answer=answer)
            wait_until(lambda: any(r.get("replay_token") == replay.token and "done_t" in r for r in list(bench.llm.requests)),
                       f"{name}: the model finished", proc=bench.gw.proc, log=bench.gw.log)
            got[name] = bench.settle(name)[0]
        journal = read_jsonl(bench.gw.spool / "platform.jsonl")
    print("OBSERVED " + json.dumps({k: v.__dict__ for k, v in got.items()}))
    beats = {chat: [r for r in journal if r["kind"] == "post" and r.get("chat_id") == chat and r.get("via") == "interim"]
             for _, _, chat, _, _ in cases}
    assert all(b["text"] == "still on it" for chat in ("c-hb1", "c-hb2") for b in beats[chat]), beats  # fk_ne: generic
    assert beats["c-hb1"] or beats["c-hb2"], "no pinned heartbeat showed: the collision never occurred"
    for name, chat in (("hb-whole", "c-hb1"), ("hb-first", "c-hb2")):
        t = got[name]
        # every heartbeat is acknowledgement; evidence and final are the answer itself, after the model
        assert t.boilerplate_before_evidence == len(beats[chat]), (t, beats[chat])
        assert t.evidence_ms == t.final_ms and t.generation_ms is not None and t.generation_ms <= t.final_ms, t
        assert t.delivery_stall_raw_ms is not None and t.delivery_stall_raw_ms >= 0, t
        if beats[chat]:
            assert t.ack_kind is not None and t.ack_ms is not None and t.ack_ms < t.evidence_ms, t
    tool = got["tool"]
    # the tool row is evidence (it lands while the tool runs); the final is the answer itself, after the model
    assert tool.evidence_ms is not None and tool.generation_ms is not None and tool.final_ms is not None, tool
    assert tool.evidence_ms < tool.generation_ms <= tool.final_ms, tool
    assert tool.delivery_stall_raw_ms is not None and tool.delivery_stall_raw_ms >= 0, tool

def test_consecutive_turns_with_the_same_command_time_their_own_tool_line(tmp_path):
    # Real gateway, as run_fixtures runs it: cold and warm on one chat, both ``sleep 2``. The oracle is
    # the first visible record naming the command after the turn's own first model request.
    with ReplayBench(tmp_path) as bench:
        bench.turn("cold", "fk_tg", "c-same")
        warm = bench.turn("warm", "fk_tg", "c-same")
        replay, _, _, mid = bench.turns["warm"]
        start = min(r["t"] for r in bench.llm.requests
                    if r["body"] and f"[in:{replay.token}]" in str((r["body"]["messages"] or [{}])[-1]))
        t0 = next(o["t"] for o in bench.gw.ops() if o["op"] == "inbound" and o.get("message_id") == mid)
        journal = read_jsonl(bench.gw.spool / "platform.jsonl")
    tool_t = min(r["t"] for r in journal if r["kind"] in ("post", "edit") and r["t"] >= start
                 and replay.command in r.get("text", ""))
    assert warm.evidence_ms == round((tool_t - t0) * 1000), (warm, round((tool_t - t0) * 1000))
    assert warm.evidence_ms < warm.final_ms, warm  # the tool line, posted before the answer, not the answer itself


def test_a_second_report_into_the_same_root_times_only_its_own_turns(report, report_root):
    # The standalone report run again with the same output root (its default included). Every run
    # restarts at m-r1 / ANSWER1 / the same chats; the second must neither read the first's journal nor
    # touch the caller's data.
    (first_dir,) = sorted(report_root.glob("run-*"))
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in first_dir.rglob("*") if p.is_file() and "spool" in p.parts}
    started = time.time()
    second = {t.fixture: t for t in run_fixtures(report_root)}
    (new_dir,) = [d for d in report_root.glob("run-*") if d != first_dir]
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before} == before  # first run kept as it was
    # oracle: the second run's own cold inbound and the first ANSWER1 post after it, in its own journal
    ops = read_jsonl(new_dir / "spool" / "ops.jsonl")
    t0 = next(o["t"] for o in ops if o["op"] == "inbound" and o.get("message_id") == "m-r1")
    final_t = next(r["t"] for r in read_jsonl(new_dir / "spool" / "platform.jsonl")
                   if r["kind"] in ("post", "edit") and r["t"] >= t0 and "ANSWER1 the scripted result is ready" in r.get("text", ""))
    cold = second["cold"]
    assert t0 >= started, (t0, started)
    assert cold.final_ms == round((final_t - t0) * 1000), (cold, round((final_t - t0) * 1000))
    assert cold.delivery_stall_raw_ms is not None and cold.delivery_stall_raw_ms > -500, cold  # one clock domain
    with pytest.raises(RuntimeError, match="previous run"):
        ReplayBench(first_dir).__enter__()  # a directory holding a run is refused, never reused or wiped
