"""Who produced a chat record: ``record_owner`` over hand-built journals (no gateway).

Each case is a schedule the real gateway produces (p30 captures of #169773) reduced to the turn boundaries the
timeline reads. Times are seconds from A's inbound. A and B share one chat; B's first request carries A's whole
exchange (A made two main requests, both done), so B's run cannot be live before A's last output at 3.8.
"""
from __future__ import annotations

from typing import Optional

import pytest

from tests.e2e.core.delivery._progress_timeline import ChatTurn, chat_turns, record_owner


def _req(t: float, done: Optional[float], users: list[str], assistants_after: list[int], kind: str = "main") -> dict:
    messages: list[dict] = [{"role": "system", "content": "s"}]
    for token, n in zip(users, assistants_after):
        messages.append({"role": "user", "content": f"please check [in:{token}]"})
        for _ in range(n):
            messages += [{"role": "assistant", "content": ""}, {"role": "tool", "content": "{}"}]
    rec = {"t": t, "kind": kind, "body": {"messages": messages, **({"tools": [{}]} if kind == "main" else {})}}
    if done is not None:
        rec["done_t"] = done
    return rec


OPS = [{"op": "inbound", "message_id": "m-ra", "t": 0.0, "content": "please check [in:ra]"},
       {"op": "inbound", "message_id": "m-rb", "t": 0.02, "content": "please check [in:rb]"}]


def _turns(b_first: float = 3.95, b_out: Optional[float] = 3.95, *, b_carries_a: bool = True, a_first: float = 1.35,
           b_requests: bool = True) -> list[ChatTurn]:
    reqs = [_req(a_first, a_first, ["ra"], [0]), _req(3.76, 3.8, ["ra"], [1])]
    if b_requests:
        reqs.append(_req(b_first, b_out, ["ra", "rb"] if b_carries_a else ["rb"], [2, 0] if b_carries_a else [0]))
    return chat_turns(OPS, reqs)


def post(t: float, via: str = "interim", reply_to: Optional[str] = None) -> dict:
    return {"t": t, "via": via, "reply_to": reply_to}


def test_live_from_comes_from_the_carried_exchange():
    a, b = _turns()
    assert (a.live_from, b.live_from, b.follows) == (0.0, 3.8, ("m-ra",))
    _, b = _turns(b_carries_a=False)
    assert (b.live_from, b.follows) == (0.02, ())


def test_same_tick_edited_heartbeat_before_any_request_is_the_first_turns():
    """The p29 witness: A's heartbeat posted at 1.23 (before A's request at 1.35), edited at 2.23 and 3.23."""
    assert record_owner(post(1.23), _turns(), edited_t=3.23) == "m-ra"


def test_single_unedited_heartbeat_before_any_request_is_refused():
    """Unedited and unanchored: it may be a gateway notice that belongs to no turn; origin unproven."""
    assert record_owner(post(1.23), _turns()) is None


def test_edited_pre_run_post_refused_when_the_later_run_may_be_live():
    """Without the carried exchange B's run may be live from its arrival: two candidates."""
    assert record_owner(post(1.23), _turns(b_carries_a=False), edited_t=3.23) is None


def test_gap_status_post_is_refused_unless_edited_after_the_later_first_output():
    """B's run is live from 3.8 but the provider records its request only at 5.5 (slow network)."""
    turns = _turns(b_first=5.5, b_out=5.5)
    assert record_owner(post(4.9), turns) is None                       # A may still flush, B may be live
    assert record_owner(post(4.9), turns, edited_t=5.3) is None         # both still possible at the last edit
    assert record_owner(post(4.9), turns, edited_t=6.9) == "m-rb"       # A sends nothing after B's first output
    assert record_owner(post(4.9, "plain"), turns) is None


def test_answer_post_before_the_later_request_stays_the_earlier_turns():
    """A stream/final send needs that run's model output: B (request at 5.5) cannot have sent it at 4.9."""
    assert record_owner(post(4.9, "stream", "m-ra"), _turns(b_first=5.5, b_out=5.5)) == "m-ra"
    assert record_owner(post(3.81, "stream", "m-ra"), _turns()) == "m-ra"


def test_delayed_earlier_flush_window_is_refused():
    turns = _turns(b_first=3.95, b_out=4.1)
    assert record_owner(post(4.0, "plain"), turns) is None
    assert record_owner(post(4.2, "plain"), turns) == "m-rb"


def test_receipt_ack_is_the_anchored_turns():
    assert record_owner(post(0.1, "plain", "m-rb"), _turns()) == "m-rb"


def test_queued_follow_up_answer_anchored_to_the_original_is_the_follow_ups():
    assert record_owner(post(6.2, "final", "m-ra"), _turns()) == "m-rb"


def test_missing_run_keeps_later_status_posts_unresolved():
    """B never reached the provider: its run may be live from its arrival, so A's late status posts are refused."""
    turns = _turns(b_requests=False)
    assert record_owner(post(1.5, "plain"), turns) is None
    assert record_owner(post(1.5, "plain"), turns, edited_t=2.0) is None
    assert record_owner(post(3.81, "stream", "m-ra"), turns) == "m-ra"


@pytest.mark.parametrize("t", [0.0, 0.02])
def test_post_at_an_arrival_timestamp_is_refused(t):
    assert record_owner(post(t, "plain"), _turns(), edited_t=1.0) is None


def test_tied_run_starts_are_refused():
    turns = [ChatTurn("m-ra", 0.0, 1.0, 1.1), ChatTurn("m-rb", 0.02, 1.0, 1.2)]
    assert record_owner(post(2.0, "plain"), turns) is None


def test_one_received_turn_owns_its_records():
    assert record_owner(post(0.01, "plain"), _turns()) == "m-ra"
