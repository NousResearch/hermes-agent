"""Answer text a Responses stream sends beside a tool call, without that message item's done event,
must reach the assistant turn (#143893).

The assembler only synthesized a message from buffered text deltas when the stream carried no tool
call. With a commentary item done and a call pending, the normalizer's ``output_text`` fallback is
skipped too, so the narration vanished from the turn: no bubble, an empty stored assistant row.
"""

import threading
from types import SimpleNamespace as NS

import pytest

from agent.codex_responses_adapter import _normalize_codex_response
from agent.codex_runtime import _consume_codex_event_stream
from agent.turn_response_check import _derive_finish_reason

NARRATION = "Let me read the file first."


def _stream(with_commentary: bool):
    msg = NS(id="msg_1", type="message", role="assistant", status="in_progress", content=[])
    call = NS(id="fc_1", type="function_call", call_id="call_1", name="read_file", arguments="",
              status="in_progress")
    done_call = NS(id="fc_1", type="function_call", call_id="call_1", name="read_file",
                   arguments='{"path": "a.txt"}', status="completed")
    events = [NS(type="response.created", response=NS(id="resp_1"))]
    if with_commentary:
        commentary = NS(id="msg_c", type="message", role="assistant", status="completed", phase="commentary",
                        content=[NS(type="output_text", text="Planning.")])
        events += [NS(type="response.output_item.added", output_index=0, item=NS(**{**vars(commentary), "content": []})),
                   NS(type="response.output_text.delta", item_id="msg_c", output_index=0, delta="Planning."),
                   NS(type="response.output_item.done", output_index=0, item=commentary)]
    events += [
        NS(type="response.output_item.added", output_index=1, item=call),
        NS(type="response.output_item.added", output_index=2, item=msg),
        NS(type="response.output_text.delta", item_id="msg_1", output_index=2, delta=NARRATION),
        NS(type="response.function_call_arguments.delta", item_id="fc_1", output_index=1, delta='{"path": "a.txt"}'),
        NS(type="response.output_item.done", output_index=1, item=done_call),
        NS(type="response.completed", response=NS(id="resp_1", status="completed", output=None,
                                                  usage=NS(input_tokens=1, output_tokens=1, total_tokens=2))),
    ]
    return events


def test_narration_beside_a_commentary_item_and_a_call_reaches_the_turn():
    response = _consume_codex_event_stream(iter(_stream(with_commentary=True)), model="m")
    assistant, _finish = _normalize_codex_response(response)
    assert NARRATION in (assistant.content or "")
    assert [c.function.name for c in assistant.tool_calls] == ["read_file"]


def test_narration_beside_a_call_is_carried_once():
    response = _consume_codex_event_stream(iter(_stream(with_commentary=False)), model="m")
    assistant, _finish = _normalize_codex_response(response)
    assert (assistant.content or "").count(NARRATION) == 1
    assert [c.function.name for c in assistant.tool_calls] == ["read_file"]


def test_a_stream_cut_before_its_terminal_frame_still_fails_for_a_retry():
    """Answer announced, partial text, a call announced, then the connection ends with no terminal frame: the
    turn must fail and retry, never complete on the cut-off sentence with the announced call dropped. Later
    commentary named by its item id stays narration, never fused into the recovered answer."""
    cut = _stream(with_commentary=False)[:4]  # created, call added, answer added, partial answer delta
    with pytest.raises(RuntimeError, match="did not emit a terminal response"):
        _consume_codex_event_stream(iter(cut), model="m")

    commentary = NS(id="msg_c", type="message", role="assistant", status="in_progress", phase="commentary", content=[])
    events = _stream(with_commentary=False)
    events[4:4] = [NS(type="response.output_item.added", output_index=3, item=commentary),
                   NS(type="response.output_item.added", output_index=4,
                      item=NS(id="fc_2", type="function_call", call_id="call_2", name="read_file", arguments="",
                              status="in_progress")),
                   NS(type="response.output_text.delta", item_id="msg_c", output_index=3, delta="more planning")]
    assistant, _finish = _normalize_codex_response(_consume_codex_event_stream(iter(events), model="m"))
    assert "more planning" not in (assistant.content or "")
    assert NARRATION in (assistant.content or "")


def _answer(*deltas, reasoning=False):
    events = [NS(type="response.created", response=NS(id="resp_1"))]
    if reasoning:
        rs = NS(id="rs_1", type="reasoning", status="completed", summary=[])
        events += [NS(type="response.output_item.added", output_index=0, item=rs),
                   NS(type="response.output_item.done", output_index=0, item=rs)]
    events.append(NS(type="response.output_item.added", output_index=1, item=NS(
        id="msg_1", type="message", role="assistant", phase="final_answer", status="in_progress", content=[])))
    return events + [NS(type="response.output_text.delta", item_id="msg_1", output_index=1, delta=d) for d in deltas]


DONE = NS(type="response.output_item.done", output_index=1, item=NS(
    id="msg_1", type="message", role="assistant", phase="final_answer", status="completed",
    content=[NS(type="output_text", text="Hello")]))
TEXT_DONE = NS(type="response.output_text.done", item_id="msg_1", output_index=1, text="Hello")
FINAL = NS(type="response.completed", response=NS(id="resp_1", status="completed"))


PART_TWO = NS(type="response.output_text.delta", item_id="msg_1", output_index=1, content_index=1, delta=" Bye no")
COMMENTARY = [
    NS(type="response.output_item.added", output_index=0, item=NS(
        id="msg_c", type="message", role="assistant", phase="commentary", status="in_progress", content=[])),
    NS(type="response.output_text.delta", item_id="msg_c", output_index=0, delta="Planning."),
    NS(type="response.output_item.done", output_index=0, item=NS(
        id="msg_c", type="message", role="assistant", phase="commentary", status="completed",
        content=[NS(type="output_text", text="Planning.")]))]
SEARCH = [NS(type="response.output_item.done", output_index=0, item=NS(id="ws_1", type="web_search_call", status="completed"))]


@pytest.mark.parametrize(("events", "cut"), [
    (_answer("Hel"), True),
    (_answer("Hel", reasoning=True), True),
    (_answer("Hel", "lo") + [FINAL], False),
    (_answer("Hel", "lo") + [DONE], False),
    (_answer("Hel", "lo") + [TEXT_DONE], False),
    ([NS(type="response.output_text.delta", delta="Hello")], False),
], ids=["cut", "cut-after-reasoning", "final-event", "item-done", "text-done", "bare-deltas"])
def test_only_an_announced_answer_that_never_finished_counts_as_cut_off(events, cut):
    answer = _consume_codex_event_stream(iter(events), model="m")
    assert answer.cut_answer is cut
    assert _normalize_codex_response(answer)[0].content == ("Hel" if cut else "Hello")


@pytest.mark.parametrize(("events", "received"), [
    (_answer("Hel", "lo") + [TEXT_DONE, PART_TWO], "Hello Bye no"),
    (_answer("Hel", "lo") + [TEXT_DONE, DONE] + _answer("Bye no")[1:], "Hello\n\nBye no"),
    (COMMENTARY + _answer("Hel"), "Hel"),
    (SEARCH + _answer("Hel"), "Hel"),
], ids=["second-part", "second-message", "after-commentary", "after-web-search"])
def test_a_cut_is_continued_whatever_finished_before_it(events, received):
    """What the turn goes on from is all the answer text shown, each part once."""
    ask, calls, _shown = _asker("https://chatgpt.com/backend-api/codex", events)
    answer = ask()
    assert _derive_finish_reason(NS(api_mode="codex_responses"), answer, []) == ("length", False)
    assert (_normalize_codex_response(answer)[0].content, len(calls)) == (received, 1)


@pytest.mark.parametrize(("events", "verdict"), [
    (_answer("Hel"), ("length", False)), (_answer("Hel", "lo") + [TEXT_DONE], ("stop", False)),
], ids=["mid-sentence", "text-complete"])
def test_a_silent_stream_the_watchdog_closed_keeps_its_answer(events, verdict):
    """Closing it reads as a receive error on a chunked response; the text on screen is not asked for again."""
    import httpx

    from agent.codex_runtime import _codex_watchdog_state_var
    state = NS(token=None, lock=threading.Lock(), last_event_ts=None, last_progress_ts=None, retry_started_ts=None,
               phase_aware=False, killed=False)

    def silent():
        yield from events
        state.killed = True
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")

    ask, calls, shown = _asker("https://relay.example/v1", silent())
    token = _codex_watchdog_state_var.set(state)
    try:
        answer = ask()
    finally:
        _codex_watchdog_state_var.reset(token)
    assert _derive_finish_reason(NS(api_mode="codex_responses"), answer, []) == verdict
    assert (answer.output_text, len(calls)) == ("".join(shown), 1)


def _asker(base_url, *attempts):
    """run_codex_stream over scripted connections; returns ``ask() -> response``, the requests made and the shown text."""
    from agent.codex_runtime import run_codex_stream
    from tests.agent.test_codex_stream_supersession import _agent

    (agent, live), calls, left = _agent(supersede_after_checks=10**6), [], list(attempts)

    class Client:
        responses = NS(create=lambda **kw: calls.append(1) or iter(left.pop(0)))

    Client.base_url = base_url
    return lambda: run_codex_stream(agent, {"model": "m", "input": []}, client=Client()), calls, live["deltas"]


@pytest.mark.parametrize(("base_url", "first"), [
    ("https://chatgpt.com/backend-api/codex", None),
    ("https://eu.api.openai.com/v1", None),
    ("https://relay.example/v1", _answer("Hi") + [FINAL]),
], ids=["openai", "openai-regional", "seen-sending-final-events"])
def test_a_cut_off_answer_is_continued_not_asked_again(base_url, first):
    ask, calls, shown = _asker(base_url, *([first] if first else []), _answer("Hel"))
    if first:
        ask()
        calls.clear(), shown.clear()
    answer = ask()
    assert _derive_finish_reason(NS(api_mode="codex_responses"), answer, []) == ("length", False)
    assert (answer.output_text, shown, len(calls)) == ("Hel", ["Hel"], 1)


def test_an_endpoint_without_final_events_shows_each_answer_once():
    ask, calls, shown = _asker("https://relay.example/v1", _answer("Hel", "lo"), _answer("Hel", "lo"))
    for n in (1, 2):
        answer = ask()
        assert _derive_finish_reason(NS(api_mode="codex_responses"), answer, []) == ("stop", False)
        assert (answer.output_text, "".join(shown), len(calls)) == ("Hello", "Hello" * n, n)
