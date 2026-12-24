"""After ``_chat_settle_turn`` gives up on an interrupted turn and closes its reply box, nothing that
turn's worker streams later reaches the screen: no stray line below the closed box, and nothing in a
later turn's box. A worker that returns before the settlement still flushes its own reply first, so
credit notices print outside the box (#175802)."""
import asyncio
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

from hermes_cli.cli_abandoned_turn import AbandonedTurn
from hermes_cli.gateway_agent import GatewayAgent
from hermes_cli.gateway_connection import GatewayConnection
from tests.hermes_cli import test_classic_cli_gateway_session as sessions
from tests.hermes_cli.test_stream_body_at_completion import _cli

SID = sessions.SID


class OpenStreamClient(sessions.FakeClient):
    """The owner streams one unfinished line and never completes; the test feeds later deltas."""

    async def rpc(self, method, *, _timeout=None, **params):
        if method == "prompt.submit":
            self.delta("first")
            return {"admission_id": "adm-1", "status": "queued", "execution_generation": 7}
        return await super().rpc(method, _timeout=_timeout, **params)

    def delta(self, text, into=None):
        (into.put if into is not None else self.events.put_nowait)(
            {"jsonrpc": "2.0", "method": "event", "params": {
                "type": "message.delta", "session_id": SID, "admission_id": "adm-1", "payload": {"text": text}}})


def _until(predicate, what):
    deadline = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < deadline, what
        time.sleep(0.01)


def _turn_one(monkeypatch, screen):
    client = OpenStreamClient()

    @asynccontextmanager
    async def connect():
        client.events = asyncio.Queue()
        yield client

    conn = GatewayConnection(connect=connect)
    conn.start(5)
    conn.reattach(SID)
    cli = _cli(monkeypatch, screen)
    cli.session_id, cli._prompt_start_time = SID, None
    agent = GatewayAgent(connection=conn, session_id=SID, stream_delta_callback=cli._stream_delta)
    agent.reply_before_card_callback = cli._reply_before_card
    cli.agent = agent
    out = []
    worker = threading.Thread(target=lambda: out.append(agent.run_conversation("hi")), daemon=True)
    worker.start()
    _until(lambda: cli._stream_buf == "first", "turn 1 never streamed")
    return conn, client, cli, agent, worker, out


def _abandon(cli, agent, worker):
    """The monitor's post-interrupt wait ran out with the worker alive, and the CLI settles the turn."""
    agent._interrupt_sent_at = time.monotonic()
    turn = SimpleNamespace(result=None, use_streaming_tts=False, text_queue=None)
    cli._abandoned_turn = AbandonedTurn(turn, worker, agent)
    cli._chat_settle_turn(turn)


def _late_delta_then_expire(client, agent, worker, out, text):
    delivered, paint = threading.Event(), agent.stream_delta_callback

    def delta_then_signal(chunk):
        paint(chunk)
        if chunk == text:
            delivered.set()
    agent.stream_delta_callback = delta_then_signal
    client.delta(text, into=agent.connection.events)  # the frame queue the worker's pump reads
    assert delivered.wait(5), "the worker never handed the late delta to the CLI"
    agent._interrupt_sent_at = time.monotonic() - 60  # the worker's own settle wait runs out
    worker.join(5)
    assert out, "run_conversation did not return"


def test_late_delta_after_the_abandoned_box_closed_prints_nothing(monkeypatch):
    screen = []
    conn, client, cli, agent, worker, out = _turn_one(monkeypatch, screen)
    try:
        _abandon(cli, agent, worker)
        closed = list(screen)
        assert "\n".join(closed).count("╰") == 1 and "first" in "\n".join(closed), closed
        _late_delta_then_expire(client, agent, worker, out, "late tail\nlate row")
        assert screen == closed, screen
    finally:
        conn.close()


def test_late_delta_of_an_abandoned_turn_stays_out_of_the_next_reply(monkeypatch):
    screen = []
    conn, client, cli, agent, worker, out = _turn_one(monkeypatch, screen)
    try:
        _abandon(cli, agent, worker)
        cli._reset_stream_state()  # the next turn (a rebuilt agent) starts while the old worker lives
        cli._stream_delta("second turn")
        _late_delta_then_expire(client, agent, worker, out, " late tail")
        assert cli._stream_buf == "second turn" and cli._stream_box_live, (cli._stream_buf, screen)
        cli._flush_stream()
        rendered = "\n".join(screen)
        assert "late tail" not in rendered and rendered.count("╰") == 2, screen
    finally:
        conn.close()


def test_a_worker_that_returns_before_settlement_still_closes_its_box_before_notices(monkeypatch):
    screen = []
    conn, _client, cli, agent, worker, out = _turn_one(monkeypatch, screen)
    try:
        cli._pending_credit_notices = [("warn", "Low credits: 10 remaining")]
        agent._interrupt_sent_at = time.monotonic() - 60  # settle wait expired; the CLI has not settled
        worker.join(5)
        assert out, "run_conversation did not return"
        cli._flush_credit_notices()  # _chat_run_agent's finally, on the worker
        cli._chat_settle_turn(SimpleNamespace(result=None, use_streaming_tts=False, text_queue=None))
        rendered = "\n".join(screen)
        assert rendered.index("first") < rendered.index("╰") < rendered.index("Low credits"), screen
        assert rendered.count("╰") == 1, screen
    finally:
        conn.close()
