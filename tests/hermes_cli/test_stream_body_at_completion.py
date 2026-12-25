"""A streamed reply's last line prints and its box closes at ``message.complete``, not after
``run_conversation`` returns and ``_chat_settle_turn`` runs. That keeps queued credit notices
flushed at the end of ``_chat_run_agent`` outside the reply box, and prints each line once."""
import asyncio
import re
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

import cli as cli_module
from cli import HermesCLI
from hermes_cli.cli_stream_output import seal_worker
from hermes_cli.gateway_agent import GatewayAgent
from hermes_cli.gateway_connection import GatewayConnection
from tests.hermes_cli import test_classic_cli_gateway_session as sessions

SID = sessions.SID
LONG = " ".join(f"word{i}" for i in range(60))
# reply -> (its last visible text, every text that must print exactly once)
REPLIES = {
    "one line": ("twelve chars", ["twelve chars"]),
    "last line unterminated": ("second line", ["first line", "second line"]),
    "table last": ("longer cell", ["| a ", "longer cell", "| d"]),
    "long paragraph": (LONG, [LONG]),
}
TEXT = {
    "one line": "twelve chars",
    "last line unterminated": "first line\nsecond line",
    "table last": "| a | b |\n|---|---|\n| longer cell | d |",
    "long paragraph": LONG,
}


class StreamingClient(sessions.FakeClient):
    """The owner streams ``reply`` in deltas, then completes; ``prompt.receipt`` records the screen."""

    def __init__(self, reply, screen):
        super().__init__()
        self.reply, self.screen, self.at_receipt = reply, screen, None

    async def rpc(self, method, *, _timeout=None, **params):
        if method == "prompt.receipt":
            self.at_receipt = list(self.screen)
            return {"result": {"final_response": self.reply}}
        if method == "prompt.submit":
            for i in range(0, len(self.reply), 5):
                self._event("message.delta", {"text": self.reply[i:i + 5]})
            self._event("message.complete", {"text": self.reply, "outcome": "completed"})
            return {"admission_id": "adm-1", "status": "queued", "execution_generation": 7}
        return await super().rpc(method, _timeout=_timeout, **params)

    def _event(self, kind, payload):
        self.events.put_nowait({"jsonrpc": "2.0", "method": "event", "params": {
            "type": kind, "session_id": SID, "admission_id": "adm-1", "payload": payload}})


def _cli(monkeypatch, screen):
    cli = HermesCLI.__new__(HermesCLI)
    cli.show_reasoning = cli.show_timestamps = cli._last_turn_interrupted = False
    cli.final_response_markdown = "raw"
    cli._spinner_text = ""
    cli._invalidate = lambda *a, **k: None
    cli._reset_stream_state()
    cli._streamed_text_this_turn = ""
    monkeypatch.setattr(cli_module, "_cprint", lambda s="": screen.append(re.sub(r"\x1b\[[0-9;]*m", "", str(s))))
    monkeypatch.setattr(cli_module, "_terminal_width_for_streaming", lambda: 200)
    return cli


@pytest.fixture
def streaming_gateway(request):
    screen = []
    client = StreamingClient(TEXT[request.param], screen)

    @asynccontextmanager
    async def connect():
        client.events = asyncio.Queue()  # each gateway life is a new socket
        yield client
    conn = GatewayConnection(connect=connect)
    conn.start(5)
    conn.reattach(SID)
    yield conn, client, screen, REPLIES[request.param]
    conn.close()


@pytest.mark.parametrize("streaming_gateway", list(REPLIES), indirect=True)
def test_the_reply_is_whole_on_screen_at_its_completion_and_printed_once(streaming_gateway, monkeypatch):
    conn, client, screen, (last, each_once) = streaming_gateway
    cli = _cli(monkeypatch, screen)
    agent = GatewayAgent(connection=conn, session_id=SID, stream_delta_callback=cli._stream_delta)
    agent.reply_before_card_callback = cli._reply_before_card
    out = []
    worker = threading.Thread(target=lambda: out.append(agent.run_conversation("hi")), daemon=True)
    worker.start()
    worker.join(10)
    assert out, "run_conversation did not return"
    # The receipt read follows message.complete: the reply's last line and its box footer are already up.
    shown = "\n".join(client.at_receipt or [])
    assert last in shown and shown.count("╰") == 1, shown
    assert cli._spinner_text == "", "the spinner still previews a printed line"

    cli._flush_stream()  # _chat_settle_turn: nothing is left to print
    cli._chat_print_response_panel(SimpleNamespace(result=out[0], use_streaming_tts=False, box_opened=False),
                                   out[0]["final_response"])
    assert screen == client.at_receipt, "the settlement printed the reply again"
    for text in each_once:
        assert "\n".join(screen).count(text) == 1, (text, screen)


@pytest.mark.parametrize("streaming_gateway", ["one line", "last line unterminated"], indirect=True)
def test_credit_notice_prints_after_closed_reply_box(streaming_gateway, monkeypatch):
    conn, _client, screen, (last, _each_once) = streaming_gateway
    cli = _cli(monkeypatch, screen)
    cli._pending_credit_notices = [("warn", "Low credits: 10 remaining")]
    agent = GatewayAgent(connection=conn, session_id=SID, stream_delta_callback=cli._stream_delta)
    agent.reply_before_card_callback = cli._reply_before_card
    out = []
    worker = threading.Thread(target=lambda: out.append(agent.run_conversation("hi")), daemon=True)
    worker.start()
    worker.join(10)
    assert out, "run_conversation did not return"

    # Matches _chat_run_agent's finally block followed by _chat_settle_turn.
    cli._flush_credit_notices()
    cli._flush_stream()

    rendered = "\n".join(screen)
    last_idx = rendered.index(last)
    footer_idx = rendered.index("╰")
    notice_idx = rendered.index("Low credits: 10 remaining")
    assert last_idx < footer_idx < notice_idx, screen
    assert rendered.count("╰") == 1, screen


def test_flush_error_at_completion_does_not_discard_completed_turn(monkeypatch):
    screen = []
    client = StreamingClient("twelve chars", screen)

    @asynccontextmanager
    async def connect():
        client.events = asyncio.Queue()
        yield client

    conn = GatewayConnection(connect=connect)
    conn.start(5)
    conn.reattach(SID)
    try:
        cli = _cli(monkeypatch, screen)
        agent = GatewayAgent(connection=conn, session_id=SID, stream_delta_callback=cli._stream_delta)

        def broken_flush(_unstreamed=""):
            raise OSError("broken pipe")

        agent.reply_before_card_callback = broken_flush
        result = agent.run_conversation("hi")
        assert client.at_receipt is not None, "prompt.receipt was skipped after flush error"
        assert result["final_response"] == "twelve chars"
        assert result.get("completed") is True
    finally:
        conn.close()


def test_credit_notice_prints_after_closed_reply_box_on_disconnect(monkeypatch):
    screen = []

    class DisconnectClient(sessions.FakeClient):
        async def rpc(self, method, *, _timeout=None, **params):
            if method == "prompt.submit":
                self.events.put_nowait({"jsonrpc": "2.0", "method": "event", "params": {
                    "type": "message.delta", "session_id": SID, "admission_id": "adm-1",
                    "payload": {"text": "first line\nsecond line"}}})
                self.events.put_nowait(ConnectionError("gateway disconnected"))
                return {"admission_id": "adm-1", "status": "queued", "execution_generation": 7}
            return await super().rpc(method, _timeout=_timeout, **params)

    client = DisconnectClient()

    @asynccontextmanager
    async def connect():
        client.events = asyncio.Queue()
        yield client

    conn = GatewayConnection(connect=connect)
    conn.start(5)
    conn.reattach(SID)
    try:
        cli = _cli(monkeypatch, screen)
        cli._pending_credit_notices = [("warn", "Low credits: 10 remaining")]
        agent = GatewayAgent(connection=conn, session_id=SID, stream_delta_callback=cli._stream_delta)
        agent.reply_before_card_callback = cli._reply_before_card
        result = agent.run_conversation("hi")
        assert result.get("failure_reason") == "gateway_connection"

        cli._flush_credit_notices()
        cli._flush_stream()

        rendered = "\n".join(screen)
        assert rendered.index("second line") < rendered.index("╰") < rendered.index("Low credits: 10 remaining"), screen
        assert rendered.count("╰") == 1, screen
    finally:
        conn.close()


def test_abandoned_nonblocking_flush_does_not_duplicate_active_flush(monkeypatch):
    screen = []
    entered = threading.Event()
    release = threading.Event()
    cli = _cli(monkeypatch, screen)
    cli._stream_delta("tail")

    def blocking_cprint(s=""):
        text = re.sub(r"\x1b\[[0-9;]*m", "", str(s))
        if "tail" in text:
            entered.set()
            assert release.wait(5), "worker flush was never released"
        screen.append(text)

    monkeypatch.setattr(cli_module, "_cprint", blocking_cprint)
    worker = threading.Thread(target=cli._flush_stream, daemon=True)
    worker.start()
    assert entered.wait(5), "worker did not enter _flush_stream"

    # Settling an abandoned turn must not block on the stuck printer or print the tail a second time.
    seal_worker(cli, worker)
    release.set()
    worker.join(5)
    assert not worker.is_alive()

    rendered = "\n".join(screen)
    assert rendered.count("tail") == 1, screen
    assert rendered.count("╰") == 1, screen
