"""Streaming display: logical lines are emitted ONLY at real newlines.

The July 2026 TTFT force-flush hard-wrapped long partial lines at
terminal width, baking real '\\n's into every long paragraph — exactly
what polluted highlight-copy/paste. Now paragraphs stay one logical
line (the terminal soft-wraps them and rejoins on copy, matching the
TUI's selection copy), and TTFT perception is served by mirroring the
partial line's tail into the spinner status text instead.
"""
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def _strip_ansi(s: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


@pytest.fixture
def cli_stub(monkeypatch):
    from cli import HermesCLI
    import cli as climod

    cli = HermesCLI.__new__(HermesCLI)
    cli.show_reasoning = False
    cli.final_response_markdown = "raw"
    cli.show_timestamps = False
    cli._reset_stream_state()
    cli._spinner_text = ""
    cli._invalidate = lambda *a, **kw: None

    emitted = []
    monkeypatch.setattr(climod, "_cprint", lambda s: emitted.append(s))
    monkeypatch.setattr(climod, "_terminal_width_for_streaming", lambda: 74)
    return cli, emitted


class TestLogicalLineStreaming:
    def test_visible_text_across_split_tags_and_tool_boundaries(self, cli_stub):
        cli, emitted = cli_stub
        for chunk in ("first", " line\n", "<", "Thi", "Nk>", "hidden", "</thi", "nk>", "second", None,
                      "<思", "考>", "hidden", "</思考>", "x < y", "\n", "done ✅"):
            cli._stream_delta(chunk)
        cli._flush_stream()
        assert "hidden" not in "".join(emitted)
        assert cli._streamed_text_this_turn == "first line\nsecondx < y\ndone ✅"
        cli._streamed_text_this_turn = ""
        cli._reset_stream_state()
        cli._stream_delta("new turn")
        assert cli._streamed_text_this_turn == "new turn"

    def test_long_paragraph_not_hard_wrapped_before_newline(self, cli_stub):
        cli, emitted = cli_stub
        text = (
            "This is a long opening paragraph that previously got chopped "
            "into terminal-width chunks with real newlines, which is what "
            "made copy/paste come out full of broken lines. "
        ) * 3
        for i in range(0, len(text), 12):
            cli._stream_delta(text[i : i + 12])
        # No newline seen yet → no content lines printed (box header only).
        plain = _strip_ansi("\n".join(emitted))
        assert "opening paragraph" not in plain
        # The paragraph is still buffered as ONE logical line.
        assert cli._stream_buf.startswith("This is a long opening")

    def test_no_content_lost_across_stream(self, cli_stub):
        cli, emitted = cli_stub
        words = [f"word{i}" for i in range(120)]
        text = " ".join(words)
        for i in range(0, len(text), 7):
            cli._stream_delta(text[i : i + 7])
        cli._flush_stream()
        plain = " ".join(_strip_ansi("\n".join(emitted)).split())
        for w in words:
            assert w in plain, f"lost {w}"


    def test_table_rows_not_previewed_in_spinner(self, cli_stub):
        cli, emitted = cli_stub
        row = "| " + " | ".join(f"cell{i}" for i in range(20)) + " |"
        cli._stream_delta(row)  # no newline
        plain = _strip_ansi("\n".join(emitted))
        assert "cell19" not in plain
        assert cli._spinner_text == ""

    def test_unbreakable_run_stays_single_line(self, cli_stub):
        cli, emitted = cli_stub
        blob = "x" * 300  # no spaces
        cli._stream_delta(blob)
        cli._flush_stream()
        plain = _strip_ansi("\n".join(emitted))
        assert plain.count("x") == 300
        content = [
            _strip_ansi(e) for e in emitted if "x" in _strip_ansi(e)
        ]
        assert len(content) == 1, "unbreakable run was hard-wrapped"


    def test_model_call_end_keeps_the_unfinished_line_on_the_spinner(self, cli_stub):
        """A short reply stays visible from its first token until its line prints: the model
        call's end (thinking stop) must not blank it in between."""
        cli, emitted = cli_stub
        cli._stream_delta("@@@@")
        cli._on_thinking("")
        assert cli._spinner_text == "… @@@@"
        cli._flush_stream()
        assert cli._spinner_text == "" and "@@@@" in _strip_ansi("\n".join(emitted))
        # With no reply text on it, a thinking stop still clears the spinner.
        cli._on_thinking("(¬‿¬) pondering...")
        cli._on_thinking("")
        assert cli._spinner_text == ""

    def test_agent_thread_end_wakes_the_turn_monitor(self):
        """The reply's last line prints when the agent thread ends, not at the monitor's next poll;
        the wake never reaches the user's typed input."""
        import queue
        import threading
        import time
        from cli import HermesCLI

        class NoPollQueue(queue.Queue):  # only a put can wake the monitor before 5 s
            def get(self, block=True, timeout=None):
                return super().get(block, 5.0)

        cli = HermesCLI.__new__(HermesCLI)
        cli._interrupt_queue, cli._pending_input = NoPollQueue(), queue.Queue()
        cli.agent, cli._voice_mode, cli._clarify_state, cli._clarify_freetext = None, False, None, None
        cli._invalidate = lambda *a, **kw: None
        finished = threading.Event()
        cli._chat_run_agent = lambda turn, message: finished.wait(5)
        worker = threading.Thread(target=cli._chat_run_agent_then_wake, args=(None, "hi"), daemon=True)
        worker.start()
        threading.Timer(0.05, finished.set).start()
        started = time.monotonic()
        assert cli._chat_monitor_agent_thread(object(), worker) is None
        assert time.monotonic() - started < 2.5 and not worker.is_alive()
        cli._interrupt_queue.put("next")
        cli._drain_interrupt_queue_to_pending_input()
        assert list(cli._pending_input.queue) == ["next"]

    def test_first_token_reaches_the_spinner_at_once(self, cli_stub):
        """The first words show while the line is still short, painted past the repaint throttle."""
        cli, _emitted = cli_stub
        paints = []
        cli._invalidate = lambda min_interval=0.25: paints.append(min_interval)
        cli._stream_delta("Hello")
        assert (cli._spinner_text, paints) == ("… Hello", [0.0])
        cli._stream_delta(" world")
        assert (cli._spinner_text, paints) == ("… Hello world", [0.0, 0.25])
        # A printed line's preview is cleared (its print repaints), and stays cleared while a table buffers.
        cli._stream_delta("\n| a | b |\n|---|---|\n")
        assert cli._spinner_text == ""
        # A new segment (after a tool boundary) paints its first preview at once again, even
        # while the previous segment's preview is still on the spinner.
        cli._stream_delta(None)
        cli._spinner_text = "… earlier segment"
        del paints[:]
        cli._stream_delta("Next")
        assert (cli._spinner_text, paints) == ("… Next", [0.0])
        # A word starting right at the 60-char window edge is whole and kept, whatever the
        # whitespace before it (space, tab, ideographic space).
        for before, gap, xs in ((" ", " ", 54), ("\t", " ", 53), ("\u3000", " ", 53)):
            cli._stream_delta(None)
            cli._stream_delta("a" + before + "Hello" + gap + "x" * xs)
            assert cli._spinner_text == "… Hello " + "x" * xs, repr(before)
        # Unthrottled repaints are bounded per segment: 100 short printed lines skip it at most twice.
        cli._stream_delta(None)
        del paints[:]
        for _ in range(100):
            cli._stream_delta("x")
            cli._stream_delta("\n")
        assert paints.count(0.0) <= 2 and cli._spinner_text == "", paints.count(0.0)
        # ...a table start with no preview showing repaints nothing, and a previewed row that
        # turns out to start a table repaints once (nothing prints while it buffers).
        cli._stream_delta(None)
        del paints[:]
        cli._stream_delta("|a|b|\n\n" * 100)
        assert paints.count(0.0) == 0, paints.count(0.0)
        cli._stream_delta(None)
        cli._stream_delta("a | b")
        del paints[:]
        cli._stream_delta(" |\n")
        assert (cli._spinner_text, paints) == ("", [0.0])
