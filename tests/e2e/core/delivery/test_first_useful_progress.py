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
from tests.e2e.core.delivery._progress_timeline import ProgressTimeline, Replay, ReplayBench, run_fixtures, timeline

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
         "text": replay.answer}) + "\n")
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
    with ReplayBench(tmp_path, extra_config="  busy_input_mode: queue\n") as bench:
        a = bench.send("slow-a", "fk_ne", "c-q", sleep_s=3)
        wait_until(lambda: any(r.get("replay_token") is None and f"[in:{a.token}]" in json.dumps(r["body"])
                               for r in list(bench.llm.requests)),
                   "A's tool call requested", proc=bench.gw.proc, log=bench.gw.log)
        bench.send("queued-b", "fk_ne", "c-q", sleep_s=0.2)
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
         "text": replay.answer}) + "\n")
    gw = SimpleNamespace(spool=tmp_path, ops=lambda: [
        {"op": "inbound", "platform": "fk", "chat_id": "c", "message_id": "in1", "t": t0}])
    llm = SimpleNamespace(requests=[{"replay_token": "tok", "done_t": t0 + 2}, {"replay_token": "other", "done_t": t0 + 13},
                                    {"replay_token": "tok", "done_t": t0 + 12}])
    t = timeline(gw, llm, replay, fixture="pure", platform="fk", chat_id="c", message_id="in1")
    assert (t.generation_ms, t.final_ms, t.delivery_stall_raw_ms) == (12000, 12050, 50), t


def _journal_case(tmp_path, records, turns):
    """A pure journal: ``turns`` = [(token, command, answer, inbound_t)], records = [(t, text)] posts."""
    (tmp_path / "platform.jsonl").write_text("".join(json.dumps(
        {"kind": "post", "platform": "fk", "chat_id": "c", "message_id": f"p{i}", "t": t, "text": text}) + "\n"
        for i, (t, text) in enumerate(records)))
    ops = [{"op": "inbound", "platform": "fk", "chat_id": "c", "message_id": f"in-{tok}", "t": t0}
           for tok, _, _, t0 in turns]
    gw = SimpleNamespace(spool=tmp_path, ops=lambda: ops)
    llm = SimpleNamespace(requests=[])
    replays = [Replay(tok, cmd, ans) for tok, cmd, ans, _ in turns]
    return [timeline(gw, llm, r, fixture=r.token, platform="fk", chat_id="c", message_id=f"in-{r.token}",
                     others=tuple(replays[:i])) for i, r in enumerate(replays)]


@pytest.mark.parametrize(("first", "second"), [
    (("sleep 2", "ANSWER1 one is ready"), ("sleep 2", "ANSWER2 two is ready")),     # same command
    (("sleep 2", "ANSWER1 one is ready"), ("sleep 20", "ANSWER10 ten is ready")),  # prefixes of each other
])
@pytest.mark.parametrize("queued", [False, True])
def test_each_turn_owns_its_own_tool_line_whatever_text_it_shares(tmp_path, first, second, queued):
    # Turn A shows its tool line at 0.3 s and its answer at 2.4 s; B is received at 1.0 s (queued behind
    # A) or 3.0 s (after it), shows its own tool line 0.3 s after A's answer, then its answer.
    b_in = 1.0 if queued else 3.0
    b_tool = (2.7 if queued else 3.3)
    records = [(0.3, f"terminal: {first[0]}"), (2.4, first[1]), (b_tool, f"terminal: {second[0]}"), (b_tool + 2.1, second[1])]
    a, b = _journal_case(tmp_path, records, [("a", first[0], first[1], 0.0), ("b", second[0], second[1], b_in)])
    assert (a.evidence_ms, a.final_ms) == (300, 2400), a
    assert (b.evidence_ms, b.final_ms) == (round((b_tool - b_in) * 1000), round((b_tool + 2.1 - b_in) * 1000)), b
    assert b.boilerplate_before_evidence == 0, b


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
