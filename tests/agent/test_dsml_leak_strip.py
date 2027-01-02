"""DeepSeek's own tool-call markup (DSML) leaking into the reply text.

The live stream, the stored reply and the CLI replay all go through one scanner: the call
disappears, the words around it and any text that explains the markup stay.
"""

import pytest

from agent.agent_runtime_helpers import strip_think_blocks
from agent.dsml_markup import StreamingDsmlScrubber
from agent.stream_delivery import StreamDeliveryMixin
from agent.think_scrubber import StreamingThinkScrubber
from cli import _strip_reasoning_tags
from tests.agent import test_length_continuation_window_headroom as length_cut
from tests.agent.test_run_agent import _mock_response

loop_agent = length_cut.loop_agent
P = "\uff5c"  # fullwidth vertical bar


def _call(bars=P, gap="", wrapper=None):
    o, c = f"<{bars}DSML{bars}{gap}", f"</{bars}DSML{bars}{gap}"
    call = f'{o}invoke name="terminal">\n{o}parameter name="command" string="true">ls ```{c}parameter>\n{c}invoke>'
    return f"{o}{wrapper}>\n{call}\n{c}{wrapper}>" if wrapper else call


LEAKS = [
    (f"Hello {_call()} end", "Hello  end"),
    (_call(), ""),
    (f"Hello\n{_call(wrapper='tool_calls')}\n\nDone.", "Hello\n\n\nDone."),
    (f"{_call(gap=' ', wrapper='calls')}", ""),  # DeepSeek V4.1
    (f"{_call(bars=P + P, gap=' ', wrapper='calls')}", ""),
    (f"{_call(bars='|', wrapper='function_calls')}ok", "ok"),
    (f"one</{P}DSML{P}invoke> two</{P}DSML{P}tool_calls>\n- three", "one two\n- three"),
    (f'Waiting. <{P}DSML{P}invoke name="terminal">partial', "Waiting."),  # cut inside the call
    (f"Checking.\n\n<{P}DSML{P}function_calls", "Checking."),  # Bedrock: cut inside the tag
]
KEPT = [
    f"DeepSeek writes:\n```xml\n{_call(wrapper='tool_calls').replace(' ```', '')}\n```\nand stops.",
    f'Use `<{P}DSML{P}invoke name="x">` to open a call.',
    f"The <{P}DSML{P}invoke> tag sits inside <{P}DSML{P}tool_calls> tags.",
    "DSML is a markup language. a < b | c, <calls> too.",
]
# An example that never closes, in code: it and the text after it stay.
OPEN = f'<{P}DSML{P}invoke name="x">'
KEPT += [before + OPEN + after for before, after in [
    ("Use `a\n", " b` here.\nTrailing text."),  # a code span over a line break
    ("```md\n> ```\n", "\n```\nTrailing text."),  # a quoted fence line does not close a plain fence
    ("```md\n    ```\n", "\n```\nTrailing text."),  # nor does an indented one
    ("Type \\` then `", "`.\nTrailing text."),  # an escaped backtick opens nothing
    ("~~~ a`b\n", "\n~~~\nTrailing text."),
    ("1. Like so:\n   ```\n   ", "\n   ```\nTrailing text."),
]]
# Code that has ended protects nothing after it.
LEAKS += [(before + _call() + "\nDone.", before + "\nDone.") for before in [
    f"> ```md\n> {OPEN}\n\n",  # leaving the quote closes its fence
    "> a stray ` here\n>\n> ",
    "```\nls\n```\n",
]]


class _Stream(StreamDeliveryMixin):
    """The real delta path with a recording display."""

    session_id = model = provider = platform = ""
    _stream_callback = reasoning_callback = None

    def __init__(self):
        self.shown = []
        self.stream_delta_callback = self.shown.append
        self._stream_think_scrubber = StreamingThinkScrubber()
        self._stream_dsml_scrubber = StreamingDsmlScrubber()

    def _strip_think_blocks(self, text):
        return strip_think_blocks(self, text)


def _stream(text, size):
    agent = _Stream()
    for i in range(0, len(text), size):
        agent._fire_stream_delta(text[i:i + size])
    agent._reset_stream_delivery_tracking()
    return "".join(agent.shown)


@pytest.mark.parametrize("text, expected", LEAKS + [(text, text) for text in KEPT])
def test_leaked_call_is_hidden_and_explained_markup_stays(text, expected):
    assert strip_think_blocks(None, text).strip() == expected
    assert _strip_reasoning_tags(text) == expected
    for size in (1, 7, 33, len(text)):
        assert _stream(text, size).strip() == expected, size


def test_retry_after_a_stream_cut_inside_a_call_shows_its_text():
    agent = _Stream()
    agent._claim_stream_writer()
    agent._fire_stream_delta(f'<{P}DSML{P}invoke name="terminal">par')
    agent._claim_stream_writer()
    agent._fire_stream_delta("The answer.")
    assert "".join(agent.shown) == "The answer."


def test_answer_after_a_length_cut_inside_a_call_is_kept(loop_agent):
    loop_agent.client.chat.completions.create.side_effect = [
        length_cut._length_response(f'Checking. <{P}DSML{P}invoke name="terminal">par', prompt_tokens=4_000),
        _mock_response(content="The answer is 4."),
    ]
    assert length_cut._run(loop_agent, "go")["final_response"] == "Checking. The answer is 4."
