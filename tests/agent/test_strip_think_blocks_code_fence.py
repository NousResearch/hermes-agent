"""Markdown code regions survive ``strip_think_blocks`` (#133845).

A literal ``<tool_call>`` quoted inside a fenced block or inline code is user-visible
text (documentation, examples, logs), not model output.
"""

from agent.agent_runtime_helpers import strip_think_blocks


def test_variable_length_fence_with_shorter_run_inside() -> None:
    # A 4-backtick fence stays open across a bare 3-backtick line; the inner run is
    # content, not the closing fence.
    text = "````\n```\n<tool_call>x</tool_call>\n```\n````\ntail"
    assert strip_think_blocks(None, text) == text


def test_tilde_fence_tool_call_literal_preserved() -> None:
    text = "~~~\n<function_call>{'name': 'f'}</function_call>\n~~~\nAfter."
    assert strip_think_blocks(None, text) == text


def test_unclosed_fence_runs_to_end() -> None:
    text = "intro\n```python\n<tool_call>\nstill literal"
    assert strip_think_blocks(None, text) == text


def test_inline_code_surrounded_prose_sanitized_independently() -> None:
    text = "use `<tool_call>x</tool_call>` then <think>secret</think> done"
    out = strip_think_blocks(None, text)
    assert "`<tool_call>x</tool_call>`" in out
    assert "secret" not in out
    assert "done" in out


def test_unpaired_backticks_leave_prose_untouched() -> None:
    text = "a ` b <think>hidden</think> c"
    out = strip_think_blocks(None, text)
    assert "a ` b" in out
    assert "hidden" not in out


def test_real_tool_call_block_before_fence_removed() -> None:
    text = (
        "<tool_call>\n"
        "{'name': 'f', 'arguments': {}}\n"
        "</tool_call>\n"
        "```text\n"
        "<tool_call>quoted</tool_call>\n"
        "```"
    )
    out = strip_think_blocks(None, text)
    assert "{'name': 'f', 'arguments': {}}" not in out
    assert "<tool_call>quoted</tool_call>" in out


def test_stray_closer_after_inline_code_still_removed() -> None:
    text = "see `docs` then\n</tool_call>\nend"
    out = strip_think_blocks(None, text)
    assert "</tool_call>" not in out
    assert "see `docs` then" in out
    assert "end" in out
