import re
from io import StringIO

import pytest
from rich.console import Console

from cli import _render_final_assistant_content


def _render_to_text(renderable) -> str:
    buf = StringIO()
    Console(file=buf, width=80, force_terminal=False, color_system=None).print(renderable)
    return buf.getvalue()


def test_final_assistant_content_keeps_non_path_markdown_escapes():
    renderable = _render_final_assistant_content(r"1\. Not an ordered list")

    output = _render_to_text(renderable)
    assert "1. Not an ordered list" in output
    assert r"1\." not in output






def test_strip_mode_preserves_lists():
    renderable = _render_final_assistant_content(
        "**Formatting**\n- Ran prettier\n- Files changed\n- Verified clean",
        mode="strip",
    )

    output = _render_to_text(renderable)
    assert "- Ran prettier" in output
    assert "- Files changed" in output
    assert "- Verified clean" in output
    assert "**" not in output




def test_strip_mode_preserves_blockquotes():
    renderable = _render_final_assistant_content(
        "> This is quoted text\n> Another quoted line",
        mode="strip",
    )

    output = _render_to_text(renderable)
    assert "> This is quoted" in output
    assert "> Another quoted" in output






def test_strip_mode_preserves_cron_asterisks_in_plain_text():
    renderable = _render_final_assistant_content("* * * * *", mode="strip")

    output = _render_to_text(renderable)
    assert "* * * * *" in output

    # Still treat the canonical 3-asterisk Markdown horizontal rule as decoration.
    renderable = _render_final_assistant_content("* * *", mode="strip")
    output = _render_to_text(renderable)
    assert "* * *" not in output




def test_strip_mode_preserves_intraword_underscores_in_snake_case_identifiers():
    renderable = _render_final_assistant_content(
        "Let me look at test_case_with_underscores and SOME_CONST "
        "then /tmp/snake_case_dir/file_with_name.py",
        mode="strip",
    )

    output = _render_to_text(renderable)
    assert "test_case_with_underscores" in output
    assert "SOME_CONST" in output
    assert "snake_case_dir" in output
    assert "file_with_name" in output


def test_strip_mode_still_strips_boundary_underscore_emphasis():
    renderable = _render_final_assistant_content(
        "say _hi_ and __bold__ now",
        mode="strip",
    )

    output = _render_to_text(renderable)
    assert "say hi and bold now" in output


@pytest.mark.parametrize("streaming", [True, False])
def test_code_blocks_print_as_written_and_the_prose_around_them_is_cleaned(monkeypatch, streaming):
    """In the default display (markdown stripped, prose wrapped) every row of a fenced block reaches
    the screen as the model wrote it, finished or streamed: two globs, a comment, a table-shaped row,
    a shorter fence. The prose, its table and a sentence that starts with a code span are cleaned."""
    import cli as climod
    from hermes_cli.cli_chat_turn_mixin import print_reply_box

    code = ["# **build** `date`", "", "", "pip install dist/*.whl", "ls dist/*.whl", "def __init__(self, **kw): a**2 + b**2",
            "| key | __init__ |", "|---|---|", "| a | b |", "```", "$x \\neq y$<br>"]
    answer = "\n".join(["```x``` is **bold**", "", "````python", *code, "````", "| **k** | v |", "|---|---|", "| long | x |", "",
                        "~~~", "_raw_", "~~~", "Then **done**"])
    printed = StringIO()
    monkeypatch.setattr(climod, "_cprint", lambda row: print(re.sub(r"\x1b\[[\d;]*m", "", row), file=printed))
    monkeypatch.setattr(climod, "ChatConsole", lambda: Console(width=80, file=printed))
    cli = climod.HermesCLI.__new__(climod.HermesCLI)
    cli._modern_layout = cli._answer_wrap_word = True
    cli.show_reasoning = cli.show_timestamps = False
    cli.final_response_markdown = "strip"
    cli._reset_stream_state()
    if streaming:
        for start in range(0, len(answer), 5):
            cli._stream_delta(answer[start:start + 5])
        cli._flush_stream()
    else:
        print_reply_box(cli, answer)
    rows = [row.rstrip() for row in printed.getvalue().split("\n")]

    start = rows.index(code[0])
    assert rows[start:start + len(code)] == code
    assert "x is bold" in rows and "_raw_" in rows and "Then done" in rows
    assert "| k    | v   |" in rows
