"""Text + Enter arriving in ONE read (``tmux send-keys 'text' Enter``, a PTY write of ``text\\r``)
submits, while Enters inside an unbracketed multi-line paste stay newlines (#10994).

The real prompt_toolkit Buffer carries the text; the app exposes the two things the handler reads
from prompt_toolkit: the key processor's queue (keys of the same read still to be processed) and
the event loop, whose ``call_later`` is captured so the quiet-window callback runs on demand. The
burst clock is a controlled one, advanced explicitly, so a slow runner cannot change the verdict.
"""
from __future__ import annotations

import asyncio
import os
import queue
import selectors
from collections import deque
from types import SimpleNamespace

import pytest
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.key_binding.key_processor import KeyPress
from prompt_toolkit.keys import Keys

from hermes_cli import cli_enter_burst
from hermes_cli.cli_enter_burst import BURST_END_QUIET_S, RAPID_INPUT_ENTER_WINDOW_S


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class _Loop:
    def __init__(self, clock):
        self.clock = clock
        self.scheduled = []

    def call_later(self, delay, callback, *args):
        self.scheduled.append((delay, callback, args))

    def call_soon(self, callback, *args):  # no input arrives between hops
        callback(*args)

    def run_scheduled(self):
        """Let the quiet window elapse with no input, then fire what was scheduled."""
        pending, self.scheduled = self.scheduled, []
        for delay, callback, args in pending:
            self.clock.advance(delay)
            callback(*args)


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(cli_enter_burst, "monotonic", fake)
    return fake


def _shell():
    from cli import HermesCLI
    shell = object.__new__(HermesCLI)
    shell._tui_enter_overlay = lambda event: False
    shell._tui_multiline_shortcuts = False
    shell._attached_images = []
    shell._agent_running = False
    shell._pending_input = queue.Queue()
    shell._tui_enter_inline_command = lambda *a, **k: False
    shell._inline_pastes = lambda buffer: None
    shell._tui_paste_counter = 0
    shell.config = {}
    shell._tui_prev_text_len = shell._tui_prev_newline_count = 0
    shell._tui_paste_just_collapsed = shell._skip_paste_collapse = False
    return shell


def _rig(clock):
    shell, buf, loop = _shell(), Buffer(), _Loop(clock)
    buf.on_text_changed += shell._tui_on_text_changed
    app = SimpleNamespace(current_buffer=buf, invalidate=lambda: None, is_running=True,
                          loop=loop, key_processor=SimpleNamespace(input_queue=deque()))
    return shell, buf, loop, app


def _enter(shell, app, *, more_keys_in_read: bool, queued=None):
    app.key_processor.input_queue = deque(queued if queued is not None else (["next-key"] if more_keys_in_read else []))
    shell._tui_handle_enter(SimpleNamespace(app=app))


def _submitted(shell):
    items = []
    while not shell._pending_input.empty():
        items.append(shell._pending_input.get_nowait())
    return items


def test_text_and_enter_in_one_write_submits_after_the_quiet_window(clock):
    shell, buf, loop, app = _rig(clock)
    buf.insert_text("/help")
    _enter(shell, app, more_keys_in_read=False)   # same read, same instant as the text
    # Not an ordinary submit: a provisional newline waits for the quiet window.
    assert _submitted(shell) == []
    assert buf.text == "/help\n"
    assert [delay for delay, *_ in loop.scheduled] == [BURST_END_QUIET_S]
    loop.run_scheduled()                          # input stayed quiet
    assert _submitted(shell) == ["/help"]
    assert buf.text == ""


def test_scripted_edit_inside_a_draft_submits_the_whole_draft(clock):
    """A script moves the cursor into an existing draft and writes text + Enter: the provisional
    newline lands at the cursor, so settling must restore the pre-Enter draft, not drop its last
    character."""
    shell, buf, loop, app = _rig(clock)
    buf.document = Document("hello world", cursor_position=5)
    clock.advance(10)                             # the draft was typed long ago
    buf.insert_text(", big")                      # the scripted write: text...
    _enter(shell, app, more_keys_in_read=False)   # ...+ Enter in the same read
    assert buf.text == "hello, big\n world"
    loop.run_scheduled()
    assert _submitted(shell) == ["hello, big world"]


def test_enter_after_a_pause_is_an_ordinary_submit(clock):
    shell, buf, loop, app = _rig(clock)
    buf.insert_text("hi")
    clock.advance(RAPID_INPUT_ENTER_WINDOW_S * 2)  # a human-scale gap before Enter
    _enter(shell, app, more_keys_in_read=False)
    assert _submitted(shell) == ["hi"]
    assert loop.scheduled == []


def test_unbracketed_multiline_paste_keeps_newlines_and_never_submits(clock):
    """One read: line + Enter + line + Enter + line + Enter (tmux paste-buffer without -p, with
    a trailing newline), then a paste split across reads; nothing is submitted in either."""
    shell, buf, loop, app = _rig(clock)
    buf.insert_text("line one")
    _enter(shell, app, more_keys_in_read=True)
    buf.insert_text("line two")
    _enter(shell, app, more_keys_in_read=True)
    buf.insert_text("line three")
    _enter(shell, app, more_keys_in_read=False)   # trailing newline of the paste
    loop.run_scheduled()
    assert buf.text == "line one\nline two\nline three\n"
    assert _submitted(shell) == []

    shell, buf, loop, app = _rig(clock)
    buf.insert_text("chunk one")
    _enter(shell, app, more_keys_in_read=False)   # the read ended right after this Enter...
    clock.advance(BURST_END_QUIET_S / 5)
    buf.insert_text("chunk two")                  # ...and the next read arrived in the window
    loop.run_scheduled()
    assert buf.text == "chunk one\nchunk two"
    assert _submitted(shell) == []


def test_paste_whose_reads_continue_past_the_quiet_window_never_submits(clock):
    """A multi-line paste split into reads 100 ms apart, newlines only in the first and last read:
    the paste is still arriving when the last Enter lands, so it stays a newline even though the
    previous newline is older than the quiet window."""
    shell, buf, loop, app = _rig(clock)
    buf.insert_text("one")
    _enter(shell, app, more_keys_in_read=False)
    for chunk in ("two", " continued", " again", " end"):
        clock.advance(0.1)
        buf.insert_text(chunk)
    _enter(shell, app, more_keys_in_read=False)   # the paste's trailing newline
    loop.run_scheduled()
    assert buf.text == "one\ntwo continued again end\n"
    assert _submitted(shell) == []


def _type_read(shell, buf, clock, text, *, gap=0.0):
    """One ConPTY read: every character dispatched within the same loop tick (gap ~0
    between characters), the read itself arriving ``gap`` after the previous change."""
    clock.advance(gap)
    for ch in text:
        buf.insert_text(ch)


def test_enter_coalesced_behind_fast_typing_then_typed_ahead_submits(clock):
    """ConPTY coalescing makes a whole word arrive back-to-back (gap ~0), exactly the gap a
    relay chunk has. Typing a sentence, hitting Enter microseconds behind the last character,
    and typing on at human cadence must still SUBMIT the first sentence: per-character gap
    classification misreads the coalesced words as paste content and leaves the provisional
    newline forever -- the stray newline that then desyncs the cursor from the painted rows.
    The follow-up arrival has the last word; a burst is relay only while it never pauses.
    """
    shell, buf, loop, app = _rig(clock)
    _type_read(shell, buf, clock, "please check the log")
    _enter(shell, app, more_keys_in_read=False)   # Enter coalesced right behind the text
    assert buf.text.endswith("\n")                # provisional newline, quiet window open
    _type_read(shell, buf, clock, " and", gap=0.04)
    _type_read(shell, buf, clock, " the", gap=0.05)
    _type_read(shell, buf, clock, " config", gap=0.04)
    loop.run_scheduled()
    assert _submitted(shell) == ["please check the log"]
    assert buf.text == " and the config"          # typed ahead: already the next draft


def test_sustained_relay_flood_cancels_the_held_enter(clock):
    """Counterpart to the typed-ahead ruling: a paste continuing through the quiet window at
    relay speed (reads 2 ms apart, characters microseconds apart, sustained beyond any
    coalesced keystroke burst) keeps the newline and never submits."""
    shell, buf, loop, app = _rig(clock)
    _type_read(shell, buf, clock, "chunk one")
    _enter(shell, app, more_keys_in_read=False)
    for word in (" chunk", " two", " three"):     # 20 back-to-back characters
        clock.advance(0.002)
        for ch in word:
            buf.insert_text(ch)
    loop.run_scheduled()
    assert buf.text == "chunk one\n chunk two three"
    assert _submitted(shell) == []


class _StallingSelector(selectors.DefaultSelector):
    """One select() returns no events after the loop stalled past its deadline, as CPython does
    when a signal handler interrupts the wait and the deadline has passed by the time it returns."""

    stall = None

    def select(self, timeout=None):
        if self.stall is not None:
            stall, self.stall = self.stall, None
            stall()
            return []
        return super().select(timeout)


@pytest.mark.platforms("posix")  # Windows selectors cannot watch an os.pipe() descriptor
def test_chunk_waiting_through_an_event_loop_stall_is_read_before_the_quiet_window_ends(clock):
    """Under host load the loop can stall past the quiet window while the rest of a paste already
    waits in stdin, and reach the quiet-window timer before reading it. The waiting text keeps the
    provisional newline, and the paste's own trailing Enter (read with it) stays a newline too.
    A real selector loop and pipe, on the controlled clock."""
    shell, buf, _fake_loop, app = _rig(clock)
    selector = _StallingSelector()
    loop = asyncio.SelectorEventLoop(selector)
    loop.time = clock
    app.loop = loop
    read_fd, write_fd = os.pipe()
    try:
        def _read():  # what prompt_toolkit's reader does with a read of text + Enter
            text, enter, _ = os.read(read_fd, 1024).decode().partition("\r")
            buf.insert_text(text)
            if enter:
                _enter(shell, app, more_keys_in_read=False)

        loop.add_reader(read_fd, _read)
        buf.insert_text("one")
        _enter(shell, app, more_keys_in_read=False)

        def _stall():  # the window elapses and the next chunk lands meanwhile
            clock.advance(BURST_END_QUIET_S + 0.15)
            os.write(write_fd, b"two end\r")

        selector.stall = _stall
        for advance in (0, BURST_END_QUIET_S):  # the stalled passes, then a quiet window later
            clock.advance(advance)
            for _ in range(4):  # stop() queued first: each run_forever() is one zero-timeout pass
                loop.call_soon(loop.stop)
                loop.run_forever()
    finally:
        loop.remove_reader(read_fd)
        loop.close()
        os.close(read_fd)
        os.close(write_fd)
    assert buf.text == "one\ntwo end\n"
    assert _submitted(shell) == []


def test_fast_typist_enter_submits_and_typing_ahead_starts_the_next_draft(clock):
    """A human at keystroke tempo is not a paste: Enters coalesced right behind the last
    characters (ConPTY batches reads) submit, and characters typed ahead while the provisional
    newline waits out the quiet window survive as the next draft."""
    shell, buf, loop, app = _rig(clock)
    for ch in "hello":
        buf.insert_text(ch)
        clock.advance(0.025)
    clock.advance(0.008)                            # Enter batched into the same read
    _enter(shell, app, more_keys_in_read=False)
    clock.advance(0.08)
    buf.insert_text("/")                            # the human starts the next command
    loop.run_scheduled()
    assert _submitted(shell) == ["hello"]
    assert buf.text == "/"


def test_terminal_response_queued_behind_enter_is_not_paste_content(clock):
    """A CPR reply -- the renderer's own ESC[6n, provoked by wrap redraws -- queued behind Enter
    in the same read is a terminal response, not the next chunk of a paste; Enter still submits."""
    shell, buf, loop, app = _rig(clock)
    buf.insert_text("one")
    clock.advance(0.008)
    _enter(shell, app, more_keys_in_read=False,
           queued=[KeyPress(Keys.CPRResponse, "12;43")])
    loop.run_scheduled()
    assert _submitted(shell) == ["one"]


def test_leaked_terminal_response_in_the_draft_never_holds_an_enter(clock):
    """A leaked terminal response (ESC already stripped, the visible ^[[3;14R form) lands in the
    draft and is stripped by the text-changed hook. Neither the leak nor the strip is the user
    typing: an Enter at human spacing after them submits the draft."""
    shell, buf, loop, app = _rig(clock)
    buf.insert_text("hello")
    clock.advance(0.3)                              # the draft was typed a while ago
    buf.insert_text("^[[3;14R")                     # leak arrives, strip removes it
    assert buf.text == "hello"
    clock.advance(0.03)
    _enter(shell, app, more_keys_in_read=False)
    loop.run_scheduled()
    assert _submitted(shell) == ["hello"]
