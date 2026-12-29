"""Keys typed after launching the classic CLI and before its prompt is up reach the prompt.

A child runs the real ``HermesCLI.run`` on a real PTY (only the gateway-facing startup and the turn are
stubbed); this side is the terminal: it types before the child has even started, then answers the
background-colour probe the way a terminal does.
"""

import os
import re
import select
import sys
import time
from types import SimpleNamespace

import pytest
from hypothesis import event, example, given, settings
from hypothesis import strategies as st

from hermes_cli import cli_typeahead

_CHILD = r"""
import os, threading
import cli
from agent.shell_hooks.consent import _prompt_and_record
from hermes_cli.cli_single_query import _run_single_query_mode

shell = cli.HermesCLI(compact=True, max_turns=1)
drawn, first, second = threading.Event(), threading.Event(), threading.Event()
submitted = []

def submit(item):
    submitted.append(str(item))
    (second if first.is_set() else first).set()

def on_app_built():  # the last startup step before the app runs
    shell._app.after_render += lambda app: drawn.set()

shell._claim_active_session = lambda *a, **k: True
def startup():
    if os.environ["START"] == "question":
        _prompt_and_record("e", "c", accept_hooks=False)
    elif os.environ["START"] == "menu":  # curses fails, so the menu falls back to numbered input
        import curses
        from hermes_cli.curses_ui import curses_radiolist
        def no_curses(*a):
            raise curses.error("no terminal")
        curses.wrapper = no_curses
        curses_radiolist("Pick one", ["a", "b"])

shell._tui_print_startup = startup
shell._tui_process_one_input = submit
shell._tui_install_signal_handlers = on_app_built
shell._tui_idle_tick = lambda: None

def report():
    app = shell._app
    print(f"RESULT:{submitted!r}|{app.current_buffer.text!r}:END", flush=True)
    app.exit()

def watch():
    drawn.wait()
    if first.wait(2):     # far past the quiet window after which a lone Enter submits
        second.wait(0.5)  # a second submit would be a bug
    shell._app.loop.call_soon_threadsafe(report)

shell._tui_shutdown = lambda: os._exit(0)
threading.Thread(target=watch, daemon=True).start()
if os.environ["START"] == "seeded":  # hermes chat -q hello
    _run_single_query_mode(shell, "hello", None, False, False)
else:
    shell.run()
"""


def _launch_and_type(typed: bytes, start: str) -> str:
    import pty

    env = {k: v for k, v in os.environ.items() if not k.startswith(("SSH_", "HERMES_TUI", "HERMES_LIGHT", "COLORFGBG"))}
    env.update(TERM="xterm-256color", PYTHONPATH=os.pathsep.join(p for p in sys.path if p), START=start)
    pid, master = pty.fork()
    if pid == 0:
        os.execvpe(sys.executable, [sys.executable, "-c", _CHILD], env)
    os.write(master, typed)
    out, colour_answered, question_answered = b"", False, False
    deadline = time.monotonic() + 60
    try:
        while (left := deadline - time.monotonic()) > 0 and not re.search(rb"RESULT:.*:END", out, re.DOTALL):
            if not select.select([master], [], [], left)[0]:
                break
            try:
                out += os.read(master, 65536)
            except OSError:
                break  # the child is gone
            if not colour_answered and b"\x1b]11;?" in out:
                colour_answered = os.write(master, b"\x1b]11;rgb:1e1e/1e1e/2e2e\x1b\\\x1b[?62;22c")
            if not question_answered and (b"[y/N]" in out or b"Choice [" in out):
                question_answered = os.write(master, b"n\r" if b"[y/N]" in out else b"1\r")
    finally:
        os.close(master)
        os.waitpid(pid, 0)
    found = re.search(rb"RESULT:(.*):END", out, re.DOTALL)
    assert found, out.decode("utf-8", "replace")
    return found.group(1).decode()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("typed", "start", "result"), [
    pytest.param(b"fix the tests\r", "plain", "['fix the tests']|''", id="message-submits-once"),
    pytest.param(b"!touch x\r", "plain", "[]|'!touch x'", id="shell-command-stays-a-draft"),
    pytest.param(b"one\rtwo\rthree\r", "plain", r"[]|'one\ntwo\nthree'", id="multi-line-paste-stays-a-draft"),
    pytest.param(b"fix the tests\r", "question", "[]|'fix the tests'", id="typed-before-a-startup-question-stays-a-draft"),
    pytest.param(b"fix the tests\r", "menu", "[]|'fix the tests'", id="typed-before-a-numbered-fallback-menu-stays-a-draft"),
    pytest.param(b"fix the tests\r", "seeded", "['hello']|'fix the tests'", id="never-interrupts-the-q-message"),
])
def test_keys_typed_during_launch_reach_the_prompt(typed, start, result):
    assert _launch_and_type(typed, start) == result


# One key per entry. The strings are what a terminal sends for it.
_KEYS = ["fix it", " now", "!ls", "\x7f", "\x15", "\x17", "\r", "\x1b", "\x04"]


def _line_mode(keys, unfinished=""):
    """What the kernel has queued after *keys* in line mode: finished lines, and the line it can still edit."""
    done = ""
    for key in keys:
        if key == "\r" or key == "\x04":  # Ctrl+D also ends the editable line, and reads back as NUL
            done, unfinished = done + unfinished + ("\n" if key == "\r" else "\0"), ""
        else:
            unfinished = _typed_line(unfinished, key)
    return done, unfinished


def _typed_line(line, key):
    if key == "\x7f":
        return line[:-1]
    if key == "\x15":
        return ""
    if key == "\x17":
        return line.rstrip(" ").rpartition(" ")[0] + " " if " " in line.rstrip(" ") else ""
    return line + key


@pytest.mark.platforms("posix")
def test_line_completed_during_drain_stays_separate_from_gap_key(monkeypatch):
    import termios

    # The tty returns the unerasable cbreak key, then the line finished after Ctrl+U.
    chunks = iter([b"x", b"hello\n", b""])
    monkeypatch.setattr(cli_typeahead, "_kept", [])
    monkeypatch.setattr(termios, "tcsetattr", lambda *args: None)
    monkeypatch.setattr(select, "select", lambda *args: ([0], [], []))
    monkeypatch.setattr(os, "read", lambda fd, size: next(chunks))
    cli_typeahead.end_probe(0, [], b"")
    assert cli_typeahead._one_finished_line(cli_typeahead._kept, b"") is None
    assert b"".join(cli_typeahead._kept) == b"xhello\n"


def _replay_start(monkeypatch, tty, *, before, during, gap, after, raw):
    """One start: *before* a probe, *during* it, in the *gap* after its last read and before line mode is
    back, *after* it, then *raw* once the prompt owns the terminal. Returns ``(submitted lines, box text)``."""
    monkeypatch.setattr(cli_typeahead, "_kept", [])
    monkeypatch.setattr(cli_typeahead, "_draft_only", False)
    done, unfinished = _line_mode(before)
    probed = (done + unfinished + "".join(during) + "\x1b]11;rgb:1e/1e/2e\x07\x1b[?62c").encode()
    if gap:
        tty.send_text("".join(gap))  # not line mode yet: queued as it is, out of reach of later erase keys
    cli_typeahead.end_probe(tty.fileno(), [0] * 6 + [[b"\0"] * 32], probed)  # a pipe: no termios to restore
    done, unfinished = _line_mode(after)
    if waiting := done + unfinished + "".join(raw):
        tty.send_text(waiting)
    sent, box = [], []
    processor = SimpleNamespace(feed_multiple=sent.extend, process_keys=lambda: None)
    cli_typeahead._replay(SimpleNamespace(
        input=tty, is_running=True, key_processor=processor, invalidate=lambda: None,
        current_buffer=SimpleNamespace(insert_text=box.append)))
    typed = "".join(key.data for key in sent)
    assert typed.count("\r") == (1 if typed else 0)
    return ([typed[:-1]] if typed else []), "".join(box)


@st.composite
def _starts(draw) -> tuple[tuple[str, ...], int, int, int, int]:
    """Keys, then where the probe's read starts and ends, where the gap after it ends and where the prompt
    takes the raw terminal: ``0 <= start <= end <= gap_end <= raw_at <= len(keys)``."""
    # Text keys are drawn more often and half the draws end with Enter, so many starts hold a line that could
    # be sent: uniform keys almost never make one, and then the oracle has nothing to check.
    keys = draw(st.lists(st.one_of(st.sampled_from(_KEYS[:2]), st.sampled_from(_KEYS)), max_size=9))
    keys = tuple(keys + ["\r"] if draw(st.booleans()) or not keys else keys)
    # A probe that reads nothing and a prompt that takes the terminal only after the last key are drawn often:
    # those are the starts that can send, so the oracle bites there.
    start = draw(st.one_of(st.just(0), st.integers(0, len(keys))))
    end = draw(st.one_of(st.just(start), st.integers(start, len(keys))))
    gap_end = min(end + draw(st.integers(0, 3)), len(keys))  # the gap lasts microseconds: a few keys at most
    return keys, start, end, gap_end, draw(st.one_of(st.just(len(keys)), st.integers(gap_end, len(keys))))


_PLAIN = [("fix it", "\r"), ("fix it", " now", "\r")]


@pytest.mark.platforms("posix")
@settings(max_examples=1500, deadline=None)
@given(_starts())
@example((("fix it", "\x15", "fix it", "\r"), 0, 0, 1, 4))  # erased in the gap, retyped after: red on 474d279
@example((("fix it", "\x7f", "\r"), 0, 0, 1, 3))  # what Hypothesis shrinks that bug to
@example((("!ls", "\x15", "fix it", "\r"), 0, 0, 1, 4))  # an erased ! line typed in the gap
@example((("fix it", "\x15", "fix it", "\r"), 0, 1, 1, 4))  # erased after the probe already took it
@example((_PLAIN[0], 0, 0, 0, 0))
@example((_PLAIN[0], 0, 2, 2, 2))
@example((_PLAIN[1], 0, 0, 0, 3))
@example((_PLAIN[1], 1, 3, 3, 3))
def test_only_a_line_the_user_finished_is_ever_sent(case):
    """Any key sequence, with the probe anywhere in it and keys typed in the gap between the probe's last read
    and line mode coming back. The kernel drops an erase key when a probe already took the line, so a start
    cannot always know the final text; then it must not send. Nothing erased or unfinished is sent, nothing is
    sent twice (``_replay_start`` checks one Enter) and no ``!`` line is sent."""
    from prompt_toolkit.input import create_pipe_input

    keys, begin, end, gap_end, raw_at = case
    finished, line = [], ""
    for key in keys:
        if key == "\r":
            finished, line = [*finished, line], ""
        else:
            line = _typed_line(line, key)
    phases = {"before": keys[:begin], "during": keys[begin:end], "gap": keys[end:gap_end],
              "after": keys[gap_end:raw_at], "raw": keys[raw_at:]}
    with pytest.MonkeyPatch.context() as monkeypatch, create_pipe_input() as tty:
        sent, box = _replay_start(monkeypatch, tty, **phases)
    event("sent" if sent else "draft")
    assert not (sent and box), phases
    if sent:
        assert sent == finished and not line, phases
        assert not sent[0].startswith("!"), phases
    elif keys in _PLAIN and end in {0, len(keys)} and gap_end == end:
        raise AssertionError(f"a plain message was not sent: {phases}")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("probed", "waiting", "box"), [
    pytest.param("café".encode()[:-1], "café".encode()[-1:] + b" noir\n", "café noir", id="character-cut-in-half"),
    pytest.param(b"hi\x1b]11;rgb:1e1e/1", b"e1e/2e2e\x1b\\\x1b[?62;22c there\n", "hi there", id="late-colour-reply"),
    pytest.param(b"\x1b]10;rgb:ff/ff/ff\x1b\\\x1bP>|term 1\x1b\\\x1b[>1;2c\x1b[?2026;2$y\x1b[?1uhi\n", b"", "hi", id="other-replies"),
    pytest.param(b"teh\x7f\x7fhe tests\n", b"", "the tests", id="edited-while-the-probe-read"),
    pytest.param(b"", b"x" * 1023 + b"\n", "x" * 1023, id="line-the-kernel-may-have-cut"),
])
def test_an_uncertain_line_is_a_clean_draft(monkeypatch, probed, waiting, box):
    from prompt_toolkit.input import create_pipe_input

    monkeypatch.setattr(cli_typeahead, "_kept", [probed])
    monkeypatch.setattr(cli_typeahead, "_draft_only", False)
    inserted = []
    with create_pipe_input() as tty:
        if waiting:
            tty.send_bytes(waiting)
        cli_typeahead._replay(SimpleNamespace(  # no key_processor: sending would raise
            input=tty, is_running=True, invalidate=lambda: None,
            current_buffer=SimpleNamespace(insert_text=inserted.append)))
    assert inserted == [box]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("probe", "reply"), [("colour", b"\x1b[?62;22c"), ("vscode-images", b"")],
                         ids=["colour", "vscode-images"])
def test_ctrl_c_while_a_probe_drains_restores_the_terminal(monkeypatch, probe, reply):
    """Otherwise the shell the user returns to neither echoes nor edits a line."""
    import pty
    import termios

    from agent import terminal_image
    from hermes_cli.cli_render import _query_osc11_background

    for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM_PROGRAM", "vscode")
    monkeypatch.setattr(terminal_image, "_VSCODE_IMAGES", None)
    monkeypatch.setattr(cli_typeahead, "_kept", [])
    real_select, calls = select.select, []

    def interrupted_in_the_drain(*args):
        calls.append(args)
        if len(calls) > 1:
            raise KeyboardInterrupt
        return real_select(*args)

    terminal, tty_fd = pty.openpty()
    try:
        with os.fdopen(tty_fd, "r+b", buffering=0) as raw, open(os.dup(tty_fd), "w", encoding="utf-8") as out:
            before = termios.tcgetattr(raw)
            monkeypatch.setattr(sys, "stdin", raw)
            monkeypatch.setattr(sys, "stdout", out)
            monkeypatch.setattr(select, "select", interrupted_in_the_drain)
            os.write(terminal, reply)
            with pytest.raises(KeyboardInterrupt):
                (_query_osc11_background if probe == "colour" else terminal_image.probe_vscode_images)()
            after = termios.tcgetattr(raw)
            # macOS marks input left over from the probe for re-echo (PENDIN) when line mode comes back.
            after[3] &= ~getattr(termios, "PENDIN", 0)
            assert after == before
    finally:
        os.close(terminal)
