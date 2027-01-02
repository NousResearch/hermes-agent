"""ChatConsole.print hides OSC payloads from the classic CLI without losing the lines around them.

prompt_toolkit's ANSI parser drops the ESC of an OSC sequence and shows its payload as text, so
``ChatConsole.print`` removes OSC sequences (``utils.text.CONTROL_STRING_RE``) from Rich's output and keeps
the colours.
"""

import os
import time

import pytest
from rich.text import Text

import cli
from hermes_cli.cli_render import ChatConsole
from utils.text import CONTROL_STRING_RE


def _render(monkeypatch, renderable):
    lines = []
    monkeypatch.setattr(cli, "_cprint", lambda line="": lines.append(line))
    monkeypatch.setattr("shutil.get_terminal_size", lambda *a, **k: os.terminal_size((120, 40)))
    ChatConsole().print(renderable)
    return "\n".join(lines)


@pytest.mark.parametrize(
    "payload",
    ["52;c;QUJD\nREVGb\nR0g=", "1337;File=inline=1:QUJD\nREVGb"],
    ids=["clipboard", "inline-image"],
)
def test_wrapped_clipboard_and_image_payloads_stay_hidden(monkeypatch, payload):
    # Rich drops BEL from rendered text, so only ST-terminated codes reach this filter whole.
    shown = _render(monkeypatch, Text(f"before\x1b]{payload}\x1b\\after"))
    assert shown == "beforeafter"


def test_tmux_and_screen_wrappers_leave_nothing_behind(monkeypatch):
    tmux = "\x1bPtmux;\x1b\x1b]52;c;QUJD\x1b\x1b\\\x1b\\"
    screen = "\x1bP\x1b]52;c;QUJD\x1b\\"
    assert _render(monkeypatch, Text(f"a{tmux}b{screen}c")) == "abc"


def test_unclosed_title_keeps_the_lines_after_it(monkeypatch):
    body = Text("\x1b]0;my title\nbuild step 1\nERROR: boom\n")
    body.append("later ", style="bold")
    body.append("link", style="link https://example.com/z")
    shown = _render(monkeypatch, body)
    assert "build step 1" in shown and "ERROR: boom" in shown and "link" in shown
    assert "example.com" not in shown


def test_unclosed_titles_stay_linear():
    raw = "".join(f"\x1b]0;t{i}\nline {i}\n" for i in range(20_000)) + "\x07"
    started = time.perf_counter()
    shown = CONTROL_STRING_RE.sub("", raw)
    assert time.perf_counter() - started < 2.0
    assert shown.count("line ") == 20_000
