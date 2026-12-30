"""`chat -Q` / `-z` print model text through GatewayChatView: on a terminal only colour/style may reach
it (no OSC 52 clipboard write, OSC 0 title, screen clear), however the stream was cut into chunks; a pipe
gets the bytes unchanged."""
import io

import pytest

from hermes_cli.gateway_chat_view import GatewayChatView

ESC = "\x1b"
HOSTILE = (f"start {ESC}]0;{ESC}[31mPWNED{ESC}\\{ESC}]52;c;UFdORUQ=\x07{ESC}P1;2qPWNED{ESC}\\"
           f"{ESC}[31mred{ESC}[0m {ESC}[2J{ESC}[H\x07plain [31m text\r\nend")
SAFE = f"start {ESC}[31mred{ESC}[0m plain [31m text\nend"


class _Stream(io.StringIO):
    def __init__(self, tty):
        super().__init__(newline="")
        self._tty = tty

    def isatty(self):
        return self._tty


@pytest.mark.parametrize("tty, expected", [(True, SAFE), (False, HOSTILE)], ids=["terminal", "pipe"])
def test_a_streamed_reply_reads_the_same_wherever_its_chunks_are_cut(monkeypatch, tty, expected):
    for cut in range(len(HOSTILE) + 1):
        for streamed in (HOSTILE, HOSTILE[:cut]):  # the settled reply repeats the stream, or finishes it
            out = _Stream(tty)
            monkeypatch.setattr("sys.stdout", out)
            view = GatewayChatView(None, {"stored_session_id": "s"})
            for chunk in filter(None, (streamed[:cut], streamed[cut:])):
                view._delta("a1", {"text": chunk})
            view._complete("a1", {"text": HOSTILE})
            assert out.getvalue() == expected + "\n", (cut, streamed == HOSTILE)


def test_an_unfinished_sequence_never_swallows_the_words_after_it(monkeypatch):
    out = _Stream(True)
    monkeypatch.setattr("sys.stdout", out)
    view = GatewayChatView(None, {"stored_session_id": "s"})
    for chunk in (f"before {ESC}]0;", "the rest of the reply"):
        view._delta("a1", {"text": chunk})
    view._complete("a1", {"text": f"before {ESC}]0;the rest of the reply"})
    assert "before " in out.getvalue() and "the rest of the reply" in out.getvalue()
    assert ESC not in out.getvalue()
