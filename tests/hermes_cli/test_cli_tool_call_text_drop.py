"""Regression: assistant text sharing a message with a tool call must reach rendered output."""
from types import SimpleNamespace

import pytest


def _cli_stub(monkeypatch):
    from cli import HermesCLI
    import cli as climod

    cli = HermesCLI.__new__(HermesCLI)
    cli.show_reasoning = False
    cli.final_response_markdown = "raw"
    cli.show_timestamps = False
    cli._modern_layout = False
    cli._reset_stream_state()
    cli._streamed_text_this_turn = ""
    cli._last_turn_interrupted = False
    emitted = []
    printed = []
    monkeypatch.setattr(climod, "_cprint", lambda s: emitted.append(s))
    monkeypatch.setattr(climod, "_terminal_width_for_streaming", lambda: 74)
    monkeypatch.setattr(HermesCLI, "_scrollback_box_width", lambda self: 74)
    monkeypatch.setattr(climod, "ChatConsole", lambda: SimpleNamespace(print=printed.append))
    return cli, emitted, printed


def test_tool_call_turn_content_reaches_rendered_output(monkeypatch):
    cli, emitted, printed = _cli_stub(monkeypatch)
    # Simulate a suppressed tool-call turn whose content was recorded but never
    # delivered as the final response: only the footer line is final_response.
    cli._streamed_text_this_turn = "ANSWER TEXT HERE"
    turn = SimpleNamespace(use_streaming_tts=False, box_opened=False,
                           result={"completed": True, "final_response": "footer line"})
    cli._chat_print_response_panel(turn, "footer line")
    out = " ".join(str(x) for x in printed + emitted)
    # The rendered Panel wraps the answer text in its renderable.
    for p in printed:
        r = getattr(p, "renderable", None)
        if r is not None:
            out += " " + str(r)
    assert "ANSWER TEXT HERE" in out, (printed, emitted)


def test_suffix_only_still_prints(monkeypatch):
    cli, _emitted, _printed = _cli_stub(monkeypatch)
    cli._streamed_text_this_turn = "footer line"
    turn = SimpleNamespace(use_streaming_tts=False, box_opened=False,
                           result={"completed": True, "final_response": "footer line"})
    cli._chat_print_response_panel(turn, "footer line")
    panels = [str(getattr(p, "renderable", "")) for p in _printed]
    assert len(panels) == 1, _printed
    assert panels[0].count("footer line") == 1, panels[0]


def test_disjoint_final_response_is_not_dropped(monkeypatch):
    """A later final answer must survive earlier tool-call-turn text."""
    cli, _emitted, printed = _cli_stub(monkeypatch)
    cli._streamed_text_this_turn = "The tool finished processing and saved the requested file."
    turn = SimpleNamespace(use_streaming_tts=False, box_opened=False,
                           result={"completed": True, "final_response": "Done."})
    cli._chat_print_response_panel(turn, "Done.")
    panels = [getattr(p, "renderable", None) for p in printed]
    assert len(panels) == 1, printed
    assert "The tool finished processing" in str(panels[0])
    assert "Done." in str(panels[0]), panels[0]


def test_short_tool_call_text_before_longer_final_is_kept(monkeypatch):
    """Tool-call text shorter than the final answer must not be dropped."""
    cli, _emitted, printed = _cli_stub(monkeypatch)
    cli._streamed_text_this_turn = "Saved the report to disk."
    final = "Here is a much longer final explanation of everything that happened in this turn."
    turn = SimpleNamespace(use_streaming_tts=False, box_opened=False,
                           result={"completed": True, "final_response": final})
    cli._chat_print_response_panel(turn, final)
    panels = [str(getattr(p, "renderable", "")) for p in printed]
    assert len(panels) == 1, printed
    assert "Saved the report to disk." in panels[0], panels[0]
    assert "much longer final explanation" in panels[0], panels[0]


def test_final_that_contains_the_streamed_text_is_rendered_once(monkeypatch):
    cli, _emitted, printed = _cli_stub(monkeypatch)
    cli._streamed_text_this_turn = "Checking the file."
    final = "Checking the file. It has 3 errors on lines 4, 9 and 12."
    turn = SimpleNamespace(use_streaming_tts=False, box_opened=False,
                           result={"completed": True, "final_response": final})
    cli._chat_print_response_panel(turn, final)
    panels = [str(getattr(p, "renderable", "")) for p in printed]
    assert len(panels) == 1, printed
    assert panels[0].count("Checking the file.") == 1, panels[0]


def test_live_emitted_tool_text_is_not_printed_again_by_the_panel(monkeypatch):
    """Text that reached the stream box is already on screen: a final reply that was not
    streamed must not re-render the accumulated text a second time."""
    cli, emitted, printed = _cli_stub(monkeypatch)
    cli._stream_delta("Saved the report to disk.\n")
    cli._stream_delta(None)  # tool-call boundary: flush the box, reset segment state
    turn = SimpleNamespace(use_streaming_tts=False, box_opened=False,
                           result={"completed": True, "final_response": "Done."})
    cli._chat_print_response_panel(turn, "Done.")
    live = " ".join(str(x) for x in emitted)
    panels = " ".join(str(getattr(p, "renderable", "")) for p in printed)
    assert "Saved the report to disk." in live
    assert "Saved the report to disk." not in panels
    assert "Done." in panels


def _streaming_call(agent):
    from agent.chat_completion_helpers import _StreamingCall

    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.on_first_delta = None
    call.first_delta_fired = {"done": False}
    call.deltas_were_sent = {"yes": False}
    return call


def _routing_agent(*, held=False, silence_held=False):
    """Agent stub exposing the two delivery routes _route_suppressed_text picks between."""
    from agent.agent_runtime_helpers import strip_think_blocks

    emitted, suppressed, recorded = [], [], []
    agent = SimpleNamespace(
        stream_delta_callback=suppressed.append,
        _fire_stream_delta=emitted.append,
        _record_streamed_assistant_text=recorded.append,
        _strip_think_blocks=lambda content: strip_think_blocks(None, content),
        _hold_stream=held,
        _hold_silence_reply=silence_held,
    )
    return agent, emitted, suppressed, recorded


def test_route_suppressed_text_emits_long_tool_call_text_as_answer_text():
    agent, emitted, suppressed, _recorded = _routing_agent()
    call = _streaming_call(agent)
    text = "Writing the updated config file now."
    assert len(text) >= 24
    call._route_suppressed_text(text)
    assert emitted == [text]
    assert suppressed == []
    assert call.deltas_were_sent["yes"] is True


def test_route_suppressed_text_keeps_short_preamble_on_the_delta_callback_route():
    agent, emitted, suppressed, recorded = _routing_agent()
    call = _streaming_call(agent)
    text = "Let me check the file."
    assert len(text) < 24
    call._route_suppressed_text(text)
    assert suppressed == [text]
    assert recorded == [text]
    assert emitted == []
    assert call.deltas_were_sent["yes"] is False


@pytest.mark.parametrize("visible_len,emitted_expected", [(23, False), (24, True)])
def test_route_suppressed_text_threshold_counts_visible_characters(visible_len, emitted_expected):
    agent, emitted, suppressed, _recorded = _routing_agent()
    call = _streaming_call(agent)
    # A long <think> block is not visible text: it must not lift a short preamble over the bar.
    call._route_suppressed_text("<think>reasoning words that are hidden</think>" + "x" * visible_len)
    assert bool(emitted) is emitted_expected
    assert bool(suppressed) is not emitted_expected


@pytest.mark.parametrize("hold_kw", ["held", "silence_held"])
@pytest.mark.parametrize("text", ["Let me check the file.", "Writing the updated config file now."])
def test_route_suppressed_text_routes_nothing_while_the_reply_is_held(hold_kw, text):
    agent, emitted, suppressed, recorded = _routing_agent(**{hold_kw: True})
    call = _streaming_call(agent)
    call._route_suppressed_text(text)
    assert emitted == []
    assert suppressed == []
    assert recorded == []
    assert call.deltas_were_sent["yes"] is False
