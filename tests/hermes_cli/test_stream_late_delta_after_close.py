"""After ``_chat_settle_turn`` gives up on an interrupted turn and closes its reply box, nothing that
turn's worker paints later reaches the screen or the shared stream state: no stray line below the
closed box, nothing in a later turn's box, and its credit notices stay queued for a clean boundary.
A callback the worker is already running when the CLI settles finishes inside the box, which then
closes once. A worker that returns before the settlement still flushes its own reply first, so
credit notices print outside the box (#175802)."""
import asyncio
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import cli as cli_module
from hermes_cli.cli_abandoned_turn import AbandonedTurn
from hermes_cli.gateway_agent import GatewayAgent
from hermes_cli.gateway_connection import GatewayConnection
from tests.hermes_cli import test_classic_cli_gateway_session as sessions
from tests.hermes_cli.test_stream_body_at_completion import _cli
from tests.waiting import wait_until

SID = sessions.SID


class OpenStreamClient(sessions.FakeClient):
    """The owner streams *opening* and never completes; the test feeds later frames."""

    def __init__(self, opening):
        super().__init__()
        self.opening = opening

    async def rpc(self, method, *, _timeout=None, **params):
        if method == "prompt.submit":
            self.frame("message.delta", {"text": self.opening})
            return {"admission_id": "adm-1", "status": "queued", "execution_generation": 7}
        return await super().rpc(method, _timeout=_timeout, **params)

    def frame(self, kind, payload, into=None):
        (into.put if into is not None else self.events.put_nowait)(
            {"jsonrpc": "2.0", "method": "event", "params": {
                "type": kind, "session_id": SID, "admission_id": "adm-1", "payload": payload}})


def _turn_one(monkeypatch, screen, *, then=None, opening="first", paint=None):
    """Turn 1 streams *opening* on a worker wired like ``_init_agent``; *then* runs on the worker
    after ``run_conversation`` returns, as ``_chat_run_agent``'s ``finally`` does. *paint* wraps the
    screen's ``_cprint`` before the worker starts."""
    client = OpenStreamClient(opening)

    @asynccontextmanager
    async def connect():
        client.events = asyncio.Queue()
        yield client

    conn = GatewayConnection(connect=connect)
    conn.start(5)
    conn.reattach(SID)
    cli = _cli(monkeypatch, screen)
    cli.session_id, cli._prompt_start_time = SID, None
    if paint is not None:
        monkeypatch.setattr(cli_module, "_cprint", paint(cli_module._cprint))
    agent = GatewayAgent(connection=conn, session_id=SID, stream_delta_callback=cli._stream_delta,
                         tool_gen_callback=cli._on_tool_gen_start, reasoning_callback=cli._stream_reasoning_delta)
    agent.reply_before_card_callback = cli._reply_before_card
    agent.inline_diff_callback = cli._print_inline_diff
    agent._print_fn = cli._worker_status_print
    cli.agent = agent
    out = []

    def run():
        out.append(agent.run_conversation("hi"))
        if then is not None:
            then(cli)
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    if paint is None:
        wait_until(lambda: cli._stream_buf == opening, timeout=5, what="turn 1 never streamed")
    return conn, client, cli, agent, worker, out


def _abandon(cli, agent, worker):
    """The monitor's post-interrupt wait ran out with the worker alive, and the CLI settles the turn."""
    agent._interrupt_sent_at = time.monotonic()
    turn = SimpleNamespace(result=None, use_streaming_tts=False, text_queue=None)
    cli._abandoned_turn = AbandonedTurn(turn, worker, agent)
    cli._chat_settle_turn(turn)


def _expire(agent, worker, out):
    agent._interrupt_sent_at = time.monotonic() - 60  # the worker's own settle wait runs out
    worker.join(5)
    assert out, "run_conversation did not return"


def _late_frames_then_expire(client, agent, worker, out, frames):
    """Feed *frames* to the worker's pump, then a ``tool.progress`` frame whose callback proves the
    pump dispatched every frame before it (frames are dispatched in order on the worker)."""
    delivered = threading.Event()
    agent.tool_progress_callback = lambda event, name, *a, **k: name == "end-marker" and delivered.set()
    for kind, payload in [*frames, ("tool.progress", {"name": "end-marker"})]:
        client.frame(kind, payload, into=agent.connection.events)  # the frame queue the worker's pump reads
    assert delivered.wait(5), "the worker never dispatched the late frames"
    _expire(agent, worker, out)


def test_late_delta_after_the_abandoned_box_closed_prints_nothing(monkeypatch):
    screen = []
    conn, client, cli, agent, worker, out = _turn_one(monkeypatch, screen)
    try:
        _abandon(cli, agent, worker)
        closed = list(screen)
        assert "\n".join(closed).count("╰") == 1 and "first" in "\n".join(closed), closed
        _late_frames_then_expire(client, agent, worker, out, [("message.delta", {"text": "late tail\nlate row"})])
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
        _late_frames_then_expire(client, agent, worker, out, [("message.delta", {"text": " late tail"})])
        assert cli._stream_buf == "second turn" and cli._stream_box_live, (cli._stream_buf, screen)
        cli._flush_stream()
        rendered = "\n".join(screen)
        assert "late tail" not in rendered and rendered.count("╰") == 2, screen
    finally:
        conn.close()


def test_late_reasoning_tool_and_status_output_of_an_abandoned_turn_paint_nothing(monkeypatch):
    """Bear P2 (thread 5049330818): every display callback, not only deltas, stops at the seal."""
    screen = []
    conn, client, cli, agent, worker, out = _turn_one(monkeypatch, screen)
    try:
        _abandon(cli, agent, worker)
        cli._reset_stream_state()  # the next turn starts; nothing of it is on screen yet
        before = list(screen)
        _late_frames_then_expire(client, agent, worker, out, [
            ("reasoning.delta", {"text": "late thought\n"}),
            ("tool.generating", {"name": "write_file"}),
            ("tool.complete", {"tool_id": "c1", "name": "patch", "result": "{}", "inline_diff": "+late diff"}),
            ("message.interim", {"text": "late interim"})])
        assert screen == before, screen
        assert not cli._reasoning_box_opened
        cli._stream_delta("second turn\n")
        cli._flush_stream()
        turn_two = screen[len(before):]
        assert sum("╭" in row for row in turn_two) == 1 and sum("╰" in row for row in turn_two) == 1, turn_two
    finally:
        conn.close()


def test_late_tool_generation_of_an_abandoned_turn_keeps_the_next_reply_one_box(monkeypatch):
    """Bear's probe: the late "preparing" line cleared ``_stream_box_opened`` under turn 2's open box,
    so turn 2's next text opened a second header that one footer closed."""
    screen = []
    conn, client, cli, agent, worker, out = _turn_one(monkeypatch, screen)
    try:
        _abandon(cli, agent, worker)
        cli._reset_stream_state()
        start = len(screen)
        cli._stream_delta("second turn\n")
        _late_frames_then_expire(client, agent, worker, out, [("tool.generating", {"name": "write_file"})])
        cli._stream_delta("more\n")
        cli._flush_stream()
        turn_two = screen[start:]
        assert sum("╭" in row for row in turn_two) == 1 and sum("╰" in row for row in turn_two) == 1, turn_two
        assert not any("┊" in row for row in turn_two), turn_two
    finally:
        conn.close()


def test_a_delta_in_flight_when_the_cli_settles_finishes_inside_the_box_that_then_closes_once(monkeypatch):
    """Bear P2 / Greptile (threads 5049330827, 5049313234): the worker is painting a delta (its box
    header) when the CLI seals it. The settlement does not wait for it; the rest of that delta lands
    in the box, above the one footer."""
    screen = []
    entered, release = threading.Event(), threading.Event()

    def pause_at_the_header(paint):
        def paint_pausing(text=""):
            paint(text)
            if "╭" in str(text) and not entered.is_set():
                entered.set()
                assert release.wait(5), "the test never released the worker"
        return paint_pausing
    conn, _client, cli, agent, worker, out = _turn_one(
        monkeypatch, screen, opening="hello\nworld", paint=pause_at_the_header)
    try:
        assert entered.wait(5), "the worker never started painting its first delta"
        settled = threading.Thread(target=_abandon, args=(cli, agent, worker), daemon=True)
        settled.start()
        settled.join(5)
        assert not settled.is_alive(), "the settlement waited for the worker's paint"
        release.set()
        _expire(agent, worker, out)
        rows = [row.strip() for row in screen if row.strip()]
        assert [row[0] for row in rows] == ["╭", "h", "w", "╰"] and rows[1:3] == ["hello", "world"], rows
    finally:
        release.set()
        conn.close()


def test_a_tool_generation_in_flight_when_the_cli_settles_still_closes_the_box(monkeypatch):
    """Greptile P2 (thread 5050179459): ``_on_tool_gen_start`` was admitted and the CLI seals the
    worker before its nested ``_flush_stream``. That nested flush belongs to the admitted callback and
    must run: skipped, the callback still cleared ``_stream_box_opened`` and the owed settlement flush
    then saw no open box, so the reply never got its footer."""
    screen = []
    entered, release = threading.Event(), threading.Event()
    conn, client, cli, agent, worker, out = _turn_one(
        monkeypatch, screen, opening="hello\n", paint=lambda paint: paint)
    try:
        wait_until(lambda: any("hello" in str(row) for row in screen), timeout=5, what="turn 1 never painted")
        flush = cli._flush_stream

        def flush_after_the_seal():
            if threading.current_thread() is worker and not entered.is_set():
                entered.set()
                assert release.wait(5), "the test never released the worker"
            flush()
        monkeypatch.setattr(cli, "_flush_stream", flush_after_the_seal)
        client.frame("tool.generating", {"name": "write_file"}, into=agent.connection.events)
        assert entered.wait(5), "the worker never reached the nested flush"
        settled = threading.Thread(target=_abandon, args=(cli, agent, worker), daemon=True)
        settled.start()
        settled.join(5)
        assert not settled.is_alive(), "the settlement waited for the worker's callback"
        release.set()
        _expire(agent, worker, out)
        rows = [str(row).strip() for row in screen if str(row).strip()]
        assert sum("╭" in row for row in rows) == 1 and sum("╰" in row for row in rows) == 1, rows
        assert [row[0] for row in rows[:3]] == ["╭", "h", "╰"], rows
    finally:
        release.set()
        conn.close()


def test_credit_notices_of_an_abandoned_worker_wait_for_a_clean_boundary(monkeypatch):
    """The worker's ``finally`` drains the shared credit-notice queue; sealed, it leaves the notice
    queued instead of printing it inside the next turn's open box."""
    screen = []
    conn, _client, cli, agent, worker, out = _turn_one(
        monkeypatch, screen, then=lambda owner: owner._flush_credit_notices())
    try:
        _abandon(cli, agent, worker)
        cli._reset_stream_state()
        cli._stream_delta("second turn\n")
        cli._pending_credit_notices = [("warn", "Low credits: 10 remaining")]
        _expire(agent, worker, out)
        assert not any("Low credits" in row for row in screen), screen
        cli._flush_stream()  # turn 2's own settlement, then its worker's finally
        cli._flush_credit_notices()
        rendered = "\n".join(screen)
        assert rendered.rindex("╰") < rendered.index("Low credits"), screen
    finally:
        conn.close()


def test_a_worker_that_returns_before_settlement_still_closes_its_box_before_notices(monkeypatch):
    screen = []
    conn, _client, cli, agent, worker, out = _turn_one(monkeypatch, screen)
    try:
        cli._pending_credit_notices = [("warn", "Low credits: 10 remaining")]
        _expire(agent, worker, out)  # settle wait expired; the CLI has not settled
        cli._flush_credit_notices()  # _chat_run_agent's finally, on the worker
        cli._chat_settle_turn(SimpleNamespace(result=None, use_streaming_tts=False, text_queue=None))
        rendered = "\n".join(screen)
        assert rendered.index("first") < rendered.index("╰") < rendered.index("Low credits"), screen
        assert rendered.count("╰") == 1, screen
    finally:
        conn.close()
