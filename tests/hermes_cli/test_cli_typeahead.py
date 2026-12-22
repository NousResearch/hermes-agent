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

from hermes_cli import cli_typeahead

_CHILD = r"""
import os, threading
import cli
from agent.shell_hooks.consent import _prompt_and_record

shell = cli.HermesCLI(compact=True, max_turns=1)
drawn, first, second = threading.Event(), threading.Event(), threading.Event()
submitted = []

def submit(item):
    submitted.append(str(item))
    (second if first.is_set() else first).set()

def on_app_built():  # the last startup step before the app runs
    shell._app.after_render += lambda app: drawn.set()

shell._claim_active_session = lambda *a, **k: True
shell._tui_print_startup = lambda: os.environ.get("ASK") and _prompt_and_record("e", "c", accept_hooks=False)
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
shell.run()
"""


def _launch_and_type(typed: bytes, *, ask: bool) -> str:
    import pty

    env = {k: v for k, v in os.environ.items() if not k.startswith(("SSH_", "HERMES_TUI", "HERMES_LIGHT", "COLORFGBG"))}
    env.update(TERM="xterm-256color", PYTHONPATH=os.pathsep.join(p for p in sys.path if p), **({"ASK": "1"} if ask else {}))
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
            if ask and not question_answered and b"[y/N]" in out:
                question_answered = os.write(master, b"n\r")
    finally:
        os.close(master)
        os.waitpid(pid, 0)
    found = re.search(rb"RESULT:(.*):END", out, re.DOTALL)
    assert found, out.decode("utf-8", "replace")
    return found.group(1).decode()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("typed", "ask", "result"), [
    pytest.param(b"fix the tests\r", False, "['fix the tests']|''", id="message-submits-once"),
    pytest.param(b"one\rtwo\rthree\r", False, r"[]|'one\ntwo\nthree\n'", id="multi-line-paste-stays-a-draft"),
    pytest.param(b"fix the tests\r", True, "[]|'fix the tests'", id="typed-before-a-startup-question-stays-a-draft"),
])
def test_keys_typed_during_launch_reach_the_prompt(typed, ask, result):
    assert _launch_and_type(typed, ask=ask) == result


@pytest.mark.platforms("posix")
def test_a_character_cut_by_a_probe_read_survives():
    """A probe stops reading at the terminal's reply, which can be in the middle of a character."""
    from prompt_toolkit.input import create_pipe_input

    typed = "café déjà vu".encode()
    cut = typed.index("é".encode()) + 1
    keys = []
    with create_pipe_input() as tty:
        cli_typeahead.keep_typeahead(typed[:cut])
        tty.send_bytes(typed[cut:] + b"\n")
        processor = SimpleNamespace(feed_multiple=keys.extend, process_keys=lambda: None)
        cli_typeahead._replay(SimpleNamespace(input=tty, is_running=True, key_processor=processor))
    assert "".join(key.data for key in keys) == "café déjà vu\r"
