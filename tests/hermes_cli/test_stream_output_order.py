"""The CLI settles an interrupted turn while its worker is in the middle of a paint: the settlement
never waits for that worker, the paint finishes inside the reply box (the calls it nests included),
the box closes once, and every terminal line requested after the settlement prints below that box,
in order, before the next turn's reply (Bear, threads 5053667807 and 5053667823).

The screen is recorded below the real ``_cprint``, so what reaches the terminal is checked, not
what was requested; ``Screen.pause_on`` holds the painting worker at a real row, with events."""
import asyncio
import queue
import re
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from types import SimpleNamespace

import cli as cli_module
from cli import HermesCLI
from hermes_cli import cli_render
from hermes_cli.cli_abandoned_turn import AbandonedTurn
from hermes_cli.gateway_agent import GatewayAgent
from hermes_cli.gateway_connection import GatewayConnection
from tests.hermes_cli import test_classic_cli_gateway_session as sessions
from tests.waiting import wait_until

SID = sessions.SID
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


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


class Screen:
    """Terminal rows as painted (``_pt_print_ansi``, the real ``_cprint``'s write without an app).
    The first row containing *pause_on* holds the thread painting it until ``release`` is set; so
    does the first row containing *then_pause_on* painted after that, until ``release_then``."""

    def __init__(self, pause_on=None, then_pause_on=None):
        self.rows, self.pause_on, self.then_pause_on = [], pause_on, then_pause_on
        self.entered, self.release = threading.Event(), threading.Event()
        self.entered_then, self.release_then = threading.Event(), threading.Event()

    def __call__(self, text, raw=""):
        self.rows.append(_ANSI.sub("", str(text)))
        if self.pause_on is not None and self.pause_on in str(text) and not self.entered.is_set():
            self.entered.set()
            assert self.release.wait(5), "the test never released the painting thread"
        elif (self.then_pause_on is not None and self.entered.is_set() and self.then_pause_on in str(text)
              and not self.entered_then.is_set()):
            self.entered_then.set()
            assert self.release_then.wait(5), "the test never released the painting thread"

    def lines(self):
        return [line.strip() for row in self.rows for line in row.split("\n") if line.strip()]


def _cli(monkeypatch, screen):
    cli = HermesCLI.__new__(HermesCLI)
    cli.show_reasoning = cli.show_timestamps = cli._last_turn_interrupted = False
    cli.final_response_markdown = "raw"
    cli._spinner_text = ""
    cli._invalidate = lambda *a, **k: None
    cli._interrupt_queue, cli._pending_input = queue.Queue(), queue.Queue()
    cli._voice_continuous = cli._voice_tts = False
    cli._sync_program_status = cli._ring_bell = lambda *a, **k: None
    monkeypatch.setattr(cli_module, "_cprint", cli_render._cprint)
    monkeypatch.setattr(cli_module, "_pt_print_ansi", screen)
    monkeypatch.setattr(cli_module, "_terminal_width_for_streaming", lambda: 200)
    monkeypatch.setattr(cli_module, "_OUTPUT_HISTORY", deque(maxlen=200))
    cli._reset_stream_state()
    cli._streamed_text_this_turn = ""
    return cli


def _turn_one(monkeypatch, screen, opening, *, show_reasoning=False):
    """Turn 1 streams *opening* on a worker running the real ``GatewayAgent._pump``."""
    client = OpenStreamClient(opening)

    @asynccontextmanager
    async def connect():
        client.events = asyncio.Queue()
        yield client

    conn = GatewayConnection(connect=connect)
    conn.start(5)
    conn.reattach(SID)
    cli = _cli(monkeypatch, screen)
    cli.session_id, cli._prompt_start_time, cli.show_reasoning = SID, None, show_reasoning
    agent = GatewayAgent(connection=conn, session_id=SID, stream_delta_callback=cli._stream_delta,
                         tool_gen_callback=cli._on_tool_gen_start, reasoning_callback=cli._stream_reasoning_delta)
    cli.agent = agent
    out = []
    worker = threading.Thread(target=lambda: out.append(agent.run_conversation("hi")), daemon=True)
    worker.start()
    return conn, client, cli, agent, worker, out


def _settle(cli, agent, worker):
    """The monitor's post-interrupt wait ran out with the worker alive; the CLI settles the turn."""
    agent._interrupt_sent_at = time.monotonic()
    turn = SimpleNamespace(result=None, use_streaming_tts=False, text_queue=None)
    cli._abandoned_turn = AbandonedTurn(turn, worker, agent)
    cli._chat_settle_turn(turn)
    return turn


def _without_waiting(what, fn, *args):
    """Run *fn* on the CLI's side; it must return while the worker is still held mid-paint."""
    done = threading.Thread(target=fn, args=args, daemon=True)
    done.start()
    done.join(5)
    assert not done.is_alive(), f"{what} waited for the worker's paint"


def _expire(agent, worker, out):
    agent._interrupt_sent_at = time.monotonic() - 60  # the worker's own settle wait runs out
    worker.join(5)
    assert out, "run_conversation did not return"


def test_text_after_a_closing_reasoning_tag_lands_when_the_cli_seals_during_the_reasoning_paint(monkeypatch):
    """Bear 5053667807: ``b</think>answer`` is admitted; the seal lands while its reasoning box
    prints. The nested ``_stream_delta("answer")`` belongs to that paint and must still print, inside
    a reply box that then closes once."""
    screen = Screen(pause_on="┌")
    conn, client, cli, agent, worker, out = _turn_one(monkeypatch, screen, "<think>a", show_reasoning=True)
    try:
        wait_until(lambda: cli._stream_prefilt == "a", timeout=5, what="turn 1 never streamed its reasoning")
        client.frame("message.delta", {"text": "b</think>answer\n"}, into=agent.connection.events)
        assert screen.entered.wait(5), "the worker never started the reasoning paint"
        _without_waiting("the settlement", _settle, cli, agent, worker)
        screen.release.set()
        _expire(agent, worker, out)
        lines = screen.lines()
        assert "answer" in lines and [line[0] for line in lines].count("╰") == 1, lines
        assert lines.index("answer") < [line[0] for line in lines].index("╰"), lines
    finally:
        screen.release.set()
        conn.close()


def test_cli_lines_after_the_settlement_print_below_the_box_a_paint_in_flight_still_owes(monkeypatch):
    """Bear 5053667823: the worker is painting its box when the CLI settles and renders the turn.
    Neither waits for it; "sending after interrupt" prints below the footer, the message is queued
    once, and the next turn's reply follows in its own box."""
    screen = Screen(pause_on="╭")
    conn, _client, cli, agent, worker, out = _turn_one(monkeypatch, screen, "hello\nworld")
    try:
        assert screen.entered.wait(5), "the worker never started painting its first delta"
        turns = []
        _without_waiting("the settlement", lambda: turns.append(_settle(cli, agent, worker)))
        _without_waiting("the render", cli._chat_render_turn, turns[0], worker, "next")
        assert list(cli._pending_input.queue) == ["next"]
        screen.release.set()
        _expire(agent, worker, out)
        cli._reset_stream_state()  # the next turn
        cli._stream_delta("second\n")
        cli._flush_stream()
        lines = screen.lines()
        heads = [line[0] for line in lines]
        sending = next(i for i, line in enumerate(lines) if "next" in line)
        assert heads[:4] == ["╭", "h", "w", "╰"] and lines[1:3] == ["hello", "world"], lines
        assert sending == 4 and heads[5:] == ["╭", "s", "╰"] and lines[6] == "second", lines
        assert list(cli._pending_input.queue) == ["next"]
    finally:
        screen.release.set()
        conn.close()


def test_a_line_printed_while_the_owed_footer_paints_still_waits_behind_the_earlier_queued_line(monkeypatch):
    """The queue drains under the worker's lock after the footer; a line requested while that
    drain runs (here: while the footer itself paints) joins the end of the queue, never jumps it."""
    screen = Screen(pause_on="╭", then_pause_on="╰")
    conn, _client, cli, agent, worker, out = _turn_one(monkeypatch, screen, "hello\n")
    try:
        assert screen.entered.wait(5), "the worker never started painting its first delta"
        _without_waiting("the settlement", _settle, cli, agent, worker)
        _without_waiting("the first line", cli_module._cprint, "first line")
        screen.release.set()
        assert screen.entered_then.wait(5), "the owed footer never painted"
        _without_waiting("the second line", cli_module._cprint, "second line")
        screen.release_then.set()
        _expire(agent, worker, out)
        lines = screen.lines()
        assert [line[0] for line in lines] == ["╭", "h", "╰", "f", "s"], lines
    finally:
        screen.release.set()
        screen.release_then.set()
        conn.close()


def test_a_line_kept_out_of_the_output_history_stays_out_when_it_prints_after_the_owed_footer(monkeypatch):
    """The interrupted marker prints under ``_suspend_output_history``; deferred behind the footer,
    it must still not be recorded (a redraw would print it twice), while an ordinary line is."""
    screen = Screen(pause_on="╭")
    conn, _client, cli, agent, worker, out = _turn_one(monkeypatch, screen, "hello\n")
    try:
        assert screen.entered.wait(5), "the worker never started painting its first delta"
        _without_waiting("the settlement", _settle, cli, agent, worker)

        def render():
            with cli_module._suspend_output_history():
                cli_module._cprint("marker line")
            cli_module._cprint("recorded line")
        _without_waiting("the render", render)
        screen.release.set()
        _expire(agent, worker, out)
        lines = screen.lines()
        assert [line[0] for line in lines] == ["╭", "h", "╰", "m", "r"], lines
        history = [str(line).strip() for line in cli_module._OUTPUT_HISTORY]
        assert "marker line" not in history and "recorded line" in history, history
    finally:
        screen.release.set()
        conn.close()


def test_with_no_paint_in_flight_the_settlement_closes_the_box_and_cli_lines_print_at_once(monkeypatch):
    """Control: the worker sits in its pump (no paint) when the CLI settles. The box closes during
    the settlement, the render's line prints right below it, and a late delta paints nothing."""
    screen = Screen()
    conn, client, cli, agent, worker, out = _turn_one(monkeypatch, screen, "first")
    try:
        wait_until(lambda: cli._stream_buf == "first", timeout=5, what="turn 1 never streamed")
        turn = _settle(cli, agent, worker)
        assert [line[0] for line in screen.lines()] == ["╭", "f", "╰"], screen.lines()
        cli._chat_render_turn(turn, worker, "next")
        assert "next" in screen.lines()[3], screen.lines()
        before = screen.lines()
        client.frame("message.delta", {"text": " late\n"}, into=agent.connection.events)
        _expire(agent, worker, out)
        assert screen.lines() == before, screen.lines()
    finally:
        conn.close()
