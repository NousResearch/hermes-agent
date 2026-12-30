"""`chat -Q` / `-z` print model text through GatewayChatView: on a terminal only colour/style may reach
it (no OSC 52 clipboard write, OSC 0 title, screen clear), however the stream was cut into chunks; a pipe
gets the bytes unchanged."""
import asyncio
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


LINK = f"{ESC}]8;;https://files.test/report.pdf"  # the model's link never reached its end mark
OPEN, CLEANED = f"Result: {LINK}", "Result: 8;;https://files.test/report.pdf"
GAP = ("session.replay_gap", {})
CLOSED_LINK = f"See {ESC}]8;;https://files.test/{ESC}\\this{ESC}]8;;{ESC}\\ instead"


def _failed(text=""):
    return "message.complete", {"text": text, "outcome": "failed"}


class _Owner:
    """The gateway side: the turn is still running at a replay gap, or ended in it without a reply."""

    def __init__(self, events, running):
        self.events, self.running = asyncio.Queue(), running
        for kind, payload in events:
            self.events.put_nowait({"params": {"session_id": "s", "type": kind, "admission_id": "a", "payload": payload}})
        self.events.put_nowait(ConnectionError("gateway gone"))  # ends render()

    async def rpc(self, method, **_params):
        if method == "session.resume":
            return {"pending": [{"admission_id": "a", "status": "started"}] if self.running else []}
        return {"status": "terminal", "outcome": "failed", "result": {"final_response": ""}}


@pytest.mark.asyncio
@pytest.mark.parametrize("events, running, terminal, pipe", [
    pytest.param([_failed()], True, f"{CLEANED}\n\n", f"{OPEN}\n\n", id="failed-without-text"),
    pytest.param([_failed("Sorry")], True, f"{CLEANED}\nSorry\n", f"{OPEN}\nSorry\n", id="different-final-text"),
    pytest.param([GAP], False, f"{CLEANED}\n", OPEN, id="ended-in-the-gap-without-text"),
    pytest.param([GAP, _failed()], True, f"{CLEANED}\n", OPEN, id="failed-after-the-gap"),
    pytest.param([GAP, _failed(CLOSED_LINK)], True, f"{CLEANED}\n[output resumed]\nSee this instead\n",
                 f"{OPEN}\n[output resumed]\n{CLOSED_LINK}\n", id="different-final-text-after-the-gap"),
    pytest.param([GAP, _failed(f"{OPEN}{ESC}\\the report")], True, "Result: the report\n",
                 f"{OPEN}{ESC}\\the report\n", id="finished-after-the-gap"),
])
async def test_text_held_after_an_unfinished_sequence_is_shown_however_the_turn_ends(
        monkeypatch, events, running, terminal, pipe):
    for tty, expected in ((True, terminal), (False, pipe)):
        out = _Stream(tty)
        monkeypatch.setattr("sys.stdout", out)
        view = GatewayChatView(_Owner([("message.delta", {"text": OPEN}), *events], running), {"stored_session_id": "s"})
        await asyncio.wait_for(view.render(), 5)
        assert out.getvalue() == expected


@pytest.mark.asyncio
async def test_text_held_at_a_replay_gap_is_shown_before_the_next_tool_call(monkeypatch):
    for tty, expected in ((True, f"{CLEANED}\n"), (False, OPEN)):
        out = _Stream(tty)
        monkeypatch.setattr("sys.stdout", out)
        events = [("message.delta", {"text": OPEN}), GAP, ("tool.start", {"tool_name": "terminal", "args": {}})]
        await asyncio.wait_for(GatewayChatView(_Owner(events, True), {"stored_session_id": "s"}).render(), 5)
        assert out.getvalue().startswith(expected) and "terminal" in out.getvalue()[len(expected):]
