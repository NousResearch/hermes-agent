"""`chat -Q` / `-z` print model text through GatewayChatView: on a terminal only colour/style may reach
it (no OSC 52 clipboard write, OSC 0 title, screen clear), however the stream was cut into chunks; a pipe
gets the bytes unchanged."""
import asyncio
from contextlib import nullcontext
import io

import pytest

from hermes_cli.gateway_chat_view import GatewayChatView
from hermes_cli.gateway_client import DISCONNECTED, GatewayClientError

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


class _Chat:
    """The gateway side of an interactive chat: the turn streams ``text`` and never settles."""

    def __init__(self, text):
        self.events, self.text = asyncio.Queue(), text

    def send(self, text):
        self.events.put_nowait({"params": {"session_id": "s", "type": "message.delta", "admission_id": "a",
                                           "payload": {"text": text}}})

    async def rpc(self, method, **params):
        if method == "prompt.submit":
            self.send(self.text)
            return {"admission_id": "a"}
        if method == "session.interrupt":  # the connection drops while this request is in flight
            self.events.put_nowait(GatewayClientError(DISCONNECTED))
            raise GatewayClientError(DISCONNECTED)
        if method == "session.mutate":
            return {"status": "committed", "branched_session_id": "s2"}
        if method == "session.resume":
            return {"stored_session_id": params["session_id"], "execution_generation": 1, "revision": 1}
        return {}


async def _leave(monkeypatch, tty, text, leave, *, quiet=False):
    """Type a message, let ``text`` stream, then ``leave``; stdout and stderr as one screen."""
    out, client = _Stream(tty), _Chat(text)

    class Input:
        def __init__(self, **_kwargs):
            # None: nobody types any more, the lost connection has to end the chat
            self.lines = iter(["hi", None if leave == "drop" else leave, None if leave == "/stop" else "/quit"])

        async def prompt_async(self, _symbol):
            line = next(self.lines)
            if line != "hi":
                await view.changed.wait()  # the turn's text was handled first
                if leave == "drop":
                    client.events.put_nowait(GatewayClientError(DISCONNECTED))
            if line is None:
                await asyncio.Event().wait()
            return line

    monkeypatch.setattr("prompt_toolkit.PromptSession", Input)
    monkeypatch.setattr("prompt_toolkit.patch_stdout.patch_stdout", nullcontext)
    monkeypatch.setattr("sys.stdout", out)
    monkeypatch.setattr("sys.stderr", out)
    view = GatewayChatView(client, {"stored_session_id": "s"}, quiet=quiet)
    try:
        await asyncio.wait_for(view.run(), 5)
    except GatewayClientError as exc:
        print(f"Error: {exc}")
    return out.getvalue().partition("● hi\n")[2]


LOST = f"Error: {DISCONNECTED}\n"
EXITS = [pytest.param("drop", LOST, id="connection-lost"), pytest.param("/stop", LOST * 2, id="lost-during-a-command"),
         pytest.param("/quit", "", id="quit"), pytest.param("/branch", "branch: s2\n", id="session-switch")]


@pytest.mark.asyncio
@pytest.mark.parametrize("leave, after", EXITS)
async def test_held_text_is_shown_once_when_the_chat_leaves_a_running_turn(monkeypatch, leave, after):
    assert await _leave(monkeypatch, True, OPEN, leave) == f"{CLEANED}\n{after}"
    assert await _leave(monkeypatch, False, OPEN, leave) == f"{OPEN}{after}"


@pytest.mark.asyncio
@pytest.mark.parametrize("leave, after", EXITS)
async def test_leaving_a_turn_with_nothing_held_adds_nothing(monkeypatch, leave, after):
    for tty in (True, False):
        assert await _leave(monkeypatch, tty, "All of it", leave) == f"All of it{after}"
        assert OPEN not in (quiet := await _leave(monkeypatch, tty, OPEN, leave, quiet=True))
        assert CLEANED not in quiet and "Result" not in quiet


@pytest.mark.asyncio
async def test_attaching_the_same_session_again_keeps_the_running_turn_filtered(monkeypatch):
    out = _Stream(True)
    monkeypatch.setattr("sys.stdout", out)
    view = GatewayChatView(None, {"stored_session_id": "s"})
    view._delta("a", {"text": OPEN})
    await view.adopt({"stored_session_id": "s", "execution_generation": 1})
    view._delta("a", {"text": f"{ESC}\\the report"})
    assert out.getvalue() == "Result: the report"
