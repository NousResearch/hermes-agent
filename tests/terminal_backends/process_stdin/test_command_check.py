"""Text sent with ``process_manage`` write / submit passes the terminal command check first.

``terminal()`` checks the command that starts a background process; what is typed into that
process afterwards used to reach it unchecked. Refs #161341 (item 1), #128674, #22557.

The check judges finished lines: text split over several calls is judged as the line it forms
when the line ends (a line end, an end-of-input character, or close).

Real sinks, driven through the registered tool: a child on a real PTY (raw mode, so every byte it
is sent is readable at once) and a child on a real pipe. Each child only records the bytes it
reads; nothing typed here is ever run.
"""

from __future__ import annotations

import contextlib
import json
import shlex
import subprocess
import sys

import pytest

import hermes_cli.config as hermes_config
from approval import gate
from hermes_constants import get_hermes_home
from terminal_backends import process_registry as pr
from terminal_backends.process_stdin.command_check import MAX_KEPT_CHARS
from tests.waiting import wait_until
from tools import process_manage_tool as pm
from tools import terminal_tool
from tools.registry import registry as tools

pytestmark = pytest.mark.platforms("posix")

TASK = "t-stdin-check"
FLAGGED = "chmod -R 777 /srv/stdin-check-probe"  # asks for approval as a terminal command
HARDLINE = "rm -rf /"  # refused as a terminal command whatever the approval settings
_CLEARED = ("HERMES_INTERACTIVE", "HERMES_EXEC_ASK", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION",
            "HERMES_SINGLE_QUERY_SESSION", "HERMES_SESSION_PLATFORM", "HERMES_YOLO_MODE")

# Records every byte read from stdin, unbuffered. On a PTY: raw mode, so nothing waits for a line end.
_SINK = """
import os, sys
if os.isatty(0):
    import tty
    tty.setraw(0)
with open(sys.argv[1], "ab", buffering=0) as seen:
    os.write(1, b"READY")
    while chunk := os.read(0, 65536):
        seen.write(chunk)
"""


class _Person:
    """The person at the CLI prompt: records each command put to them and gives one fixed answer."""

    def __init__(self, answer: str) -> None:
        self.answer, self.asked = answer, []

    def __call__(self, command, description, **_kwargs) -> str:
        self.asked.append(command)
        return self.answer


class _Sink:
    def __init__(self, registry, session, seen_path, enter: str) -> None:
        self.registry, self.session, self.seen_path, self.enter = registry, session, seen_path, enter

    def call(self, action: str, data: str | None = None) -> dict:
        args = {"action": action, "session_id": self.session.id, **({} if data is None else {"data": data})}
        return json.loads(tools.dispatch("process_manage", args, task_id=TASK))

    def seen(self) -> bytes:
        return self.seen_path.read_bytes()

    def wait_seen(self, expected: bytes) -> None:
        wait_until(lambda: self.seen() == expected, what=f"the child to have read exactly {expected!r}, read {self.seen()!r}")


@pytest.fixture
def registry(monkeypatch):
    # A live pgid would start the owner-death supervisor for this test process.
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    fresh = pr.ProcessRegistry()
    monkeypatch.setattr(pr, "process_registry", fresh)
    monkeypatch.setattr(pm, "process_registry", fresh)
    return fresh


@pytest.fixture
def approvals(monkeypatch):
    """Write ``approvals:`` to the test home's config.yaml and start from a context nobody attends."""
    for name in _CLEARED:
        monkeypatch.delenv(name, raising=False)

    def write(**settings) -> None:
        path = get_hermes_home() / "config.yaml"
        path.write_text(json.dumps({"approvals": {"mode": "manual", **settings}}), encoding="utf-8")
        hermes_config._LOAD_CONFIG_CACHE.clear()
        gate.load_permanent_allowlist()

    write()
    yield write
    hermes_config._LOAD_CONFIG_CACHE.clear()


@pytest.fixture
def person(monkeypatch, approvals):
    """An interactive CLI session whose approval prompt is answered by the returned person."""
    def attend(answer: str) -> _Person:
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        someone = _Person(answer)
        terminal_tool.set_approval_callback(someone)
        return someone

    yield attend
    terminal_tool.set_approval_callback(None)


@contextlib.contextmanager
def _open_sink(kind: str, registry, tmp_path):
    script, seen = tmp_path / "sink.py", tmp_path / "seen.bin"
    script.write_text(_SINK, encoding="utf-8")
    seen.write_bytes(b"")
    argv = [sys.executable, str(script), str(seen)]
    if kind == "pty":
        session = registry.spawn_local(shlex.join(argv), cwd=str(tmp_path), task_id=TASK, use_pty=True)
        assert session._pty is not None, session.pty_fallback
    else:
        child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace", cwd=str(tmp_path))
        session = registry.adopt_local(child, command="stdin sink", cwd=str(tmp_path), task_id=TASK,
                                       notify_on_complete=False)
    try:
        wait_until(lambda: "READY" in session.output_buffer, what="the sink child to be reading")
        # submit ends a line with the Enter of its sink: CR on a PTY, LF on a pipe.
        yield _Sink(registry, session, seen, "\r" if kind == "pty" else "\n")
    finally:
        registry.kill_process(session.id)


@pytest.fixture(params=["pty", "pipe"])
def sink(request, registry, tmp_path):
    with _open_sink(request.param, registry, tmp_path) as opened:
        yield opened


@pytest.fixture
def pty_sink(registry, tmp_path):
    with _open_sink("pty", registry, tmp_path) as opened:
        yield opened


@pytest.fixture
def pipe_sink(registry, tmp_path):
    with _open_sink("pipe", registry, tmp_path) as opened:
        yield opened


def test_ordinary_text_arrives_and_nobody_is_asked(sink, person):
    someone = person("deny")

    assert sink.call("write", "hello ") == {"status": "ok", "bytes_written": 6}
    assert sink.call("submit", "world")["status"] == "ok"

    sink.wait_seen(f"hello world{sink.enter}".encode())
    assert someone.asked == []


def test_flagged_text_is_not_written_when_the_person_says_no(sink, person):
    someone = person("deny")

    refused = sink.call("submit", FLAGGED)
    assert sink.call("write", "after")["status"] == "ok"

    assert refused["status"] == "blocked" and "denied" in refused["error"]
    assert someone.asked == [FLAGGED]
    sink.wait_seen(b"after")


def test_flagged_text_is_written_once_the_person_approves_it(sink, person):
    someone = person("once")

    result = sink.call("submit", FLAGGED)

    assert result == {"status": "ok", "bytes_written": len(FLAGGED) + 1}
    assert someone.asked == [FLAGGED]
    sink.wait_seen(f"{FLAGGED}{sink.enter}".encode())


def test_text_the_terminal_always_refuses_is_refused_here_too(sink, person, approvals):
    """The floor under every approval setting: an approving person is not asked, and
    ``approvals.mode: off`` does not let it through either."""
    someone = person("once")
    first = sink.call("submit", HARDLINE)
    approvals(mode="off")
    second = sink.call("write", f"{HARDLINE}\n")
    assert sink.call("write", "after")["status"] == "ok"

    assert [first["status"], second["status"]] == ["blocked", "blocked"]
    assert "hardline" in first["error"] and "hardline" in second["error"]
    assert someone.asked == []
    sink.wait_seen(b"after")


def test_a_deny_rule_refuses_matching_text_even_with_approvals_off(sink, approvals):
    approvals(mode="off", deny=["touch *"])

    refused = sink.call("submit", "touch marker")
    passed = sink.call("submit", FLAGGED)  # approvals are off: flagged text is not asked about

    assert refused["status"] == "blocked" and "deny rule" in refused["error"]
    assert passed["status"] == "ok"
    sink.wait_seen(f"{FLAGGED}{sink.enter}".encode())


def test_an_unattended_job_under_cron_mode_deny_loses_flagged_text_only(sink, approvals, monkeypatch):
    approvals(cron_mode="deny")
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")

    refused = sink.call("submit", FLAGGED)
    passed = sink.call("submit", "echo done")

    assert refused["status"] == "blocked" and "cron" in refused["error"]
    assert passed["status"] == "ok"
    sink.wait_seen(f"echo done{sink.enter}".encode())


def test_nobody_is_asked_about_a_process_that_cannot_take_input(registry, person, tmp_path):
    """A process that has exited, or runs without stdin, answers as before: no prompt, no refusal."""
    someone = person("once")
    gone = registry.spawn_local("true", cwd=str(tmp_path), task_id=TASK, use_pty=True)
    no_stdin = registry.spawn_local("sleep 30", cwd=str(tmp_path), task_id=TASK)
    try:
        wait_until(lambda: gone.exited, what="the short child to exit")
        results = [json.loads(tools.dispatch("process_manage", {"action": "submit", "session_id": s.id,
                                                                "data": text}, task_id=TASK))
                   for s in (gone, no_stdin) for text in (FLAGGED, HARDLINE)]
    finally:
        registry.kill_process(no_stdin.id)

    assert [r["status"] for r in results] == ["already_exited", "already_exited", "error", "error"]
    assert "without stdin" in results[2]["error"]
    assert someone.asked == []


_SPLITS = {
    "two parts": [FLAGGED[:10], FLAGGED[10:]],
    "one character a call": list(FLAGGED),
    "uneven parts": [FLAGGED[:1], FLAGGED[1:7], FLAGGED[7:8], FLAGGED[8:20], FLAGGED[20:33], FLAGGED[33:]],
}


@pytest.mark.parametrize("parts", _SPLITS.values(), ids=_SPLITS.keys())
@pytest.mark.parametrize("finish", ["write the line end", "submit nothing"])
def test_a_line_split_over_calls_is_judged_as_the_line_it_forms(sink, person, parts, finish):
    someone = person("deny")

    typed = [sink.call("write", part)["status"] for part in parts]
    refused = sink.call("write", sink.enter) if finish == "write the line end" else sink.call("submit", "")
    assert sink.call("write", "after")["status"] == "ok"

    assert typed == ["ok"] * len(parts)
    assert refused["status"] == "blocked" and str(len(FLAGGED)) in refused["note"]
    assert someone.asked == [FLAGGED]
    sink.wait_seen(f"{FLAGGED}after".encode())  # the parts arrived; the line end that would run them did not


def test_a_split_line_the_person_approves_arrives_and_is_asked_about_once(sink, person):
    someone = person("once")

    statuses = [sink.call("write", part)["status"] for part in (FLAGGED[:10], FLAGGED[10:], sink.enter)]

    assert statuses == ["ok", "ok", "ok"]
    assert someone.asked == [FLAGGED]
    sink.wait_seen(f"{FLAGGED}{sink.enter}".encode())


def test_a_refused_line_cannot_be_finished_by_a_later_call(sink, person):
    """The process still holds what was typed, so it stays part of every later judgment."""
    someone = person("deny")
    assert sink.call("write", FLAGGED)["status"] == "ok"

    statuses = [sink.call("submit", "")["status"], sink.call("write", "\n")["status"],
                sink.call("submit", "echo done")["status"]]
    assert sink.call("write", "after")["status"] == "ok"

    assert statuses == ["blocked", "blocked", "blocked"]
    assert someone.asked == [FLAGGED, FLAGGED, f"{FLAGGED}echo done"]
    sink.wait_seen(f"{FLAGGED}after".encode())


def test_closing_stdin_finishes_the_line_typed_so_far(sink, person):
    someone = person("deny")
    assert sink.call("write", FLAGGED)["status"] == "ok"

    refused = sink.call("close")
    assert sink.call("write", "after")["status"] == "ok"  # stdin is still open

    assert refused["status"] == "blocked"
    assert someone.asked == [FLAGGED]
    sink.wait_seen(f"{FLAGGED}after".encode())


def test_closing_stdin_after_ordinary_or_approved_text_works_as_before(sink, person):
    someone = person("once")
    assert sink.call("write", FLAGGED)["status"] == "ok"

    closed = sink.call("close")

    assert closed["status"] == "ok" and someone.asked == [FLAGGED]


def test_a_closed_pipe_keeps_nothing_to_ask_about_again(pipe_sink, person):
    someone = person("once")
    assert pipe_sink.call("write", FLAGGED)["status"] == "ok"
    assert pipe_sink.call("close")["status"] == "ok"

    pipe_sink.call("close")

    assert someone.asked == [FLAGGED]


def test_text_typed_before_an_end_of_input_sent_to_a_pty_stays_part_of_the_line(pty_sink, person):
    """close on a PTY sends the end-of-input character and leaves the PTY open: a shell that is in
    the middle of a line keeps the line."""
    someone = person("deny")
    assert pty_sink.call("write", FLAGGED[:10])["status"] == "ok"
    assert pty_sink.call("close")["status"] == "ok"

    refused = pty_sink.call("submit", FLAGGED[10:])
    assert pty_sink.call("write", "after")["status"] == "ok"

    assert refused["status"] == "blocked"
    assert someone.asked == [FLAGGED]
    pty_sink.wait_seen(f"{FLAGGED[:10]}\x04after".encode())


def test_a_carriage_return_on_a_pipe_does_not_end_the_line(pipe_sink, approvals):
    """Nothing turns it into a newline there: a shell reads on, so the line is judged as one."""
    approvals(mode="off", deny=["touch *"])
    sent = [pipe_sink.call("write", part)["status"] for part in ("touch ", "\r")]

    refused = pipe_sink.call("write", " marker\n")
    assert pipe_sink.call("write", "after")["status"] == "ok"

    assert sent == ["ok", "ok"]
    assert refused["status"] == "blocked" and "deny rule" in refused["error"]
    pipe_sink.wait_seen(b"touch \rafter")


def test_a_carriage_return_on_a_pipe_is_read_as_a_character_of_the_line(pipe_sink, approvals):
    """Read as a line end it would cut this line in two, and neither half is refused under ``mode: off``."""
    approvals(mode="off")

    refused = pipe_sink.call("write", "dd if=/dev/zero \rof=/dev/sda\n")
    assert pipe_sink.call("write", "after")["status"] == "ok"

    assert refused["status"] == "blocked" and "erases a disk" in refused["error"]
    pipe_sink.wait_seen(b"after")


def test_a_line_a_backslash_continues_is_judged_with_the_line_after_it(sink, person):
    someone = person("deny")
    first, second = FLAGGED[:9] + "\\", FLAGGED[9:]
    assert sink.call("submit", first)["status"] == "ok"

    refused = sink.call("submit", second)
    assert sink.call("write", "after")["status"] == "ok"

    assert refused["status"] == "blocked"
    assert someone.asked == [f"{first}\n{second}"]
    sink.wait_seen(f"{first}{sink.enter}after".encode())


def test_a_line_ending_in_an_escaped_backslash_is_over(sink, person):
    someone = person("deny")
    assert sink.call("submit", "echo one\\\\")["status"] == "ok"

    refused = sink.call("submit", FLAGGED)

    assert refused["status"] == "blocked" and "note" not in refused
    assert someone.asked == [FLAGGED]


_LONG = {
    "one line with no separator": "x" * 20_000 + "\n",
    "many short lines": "row 123456\n" * 13_000,
    "unfinished text": "y" * 5_000,
}


@pytest.mark.parametrize("text", _LONG.values(), ids=_LONG.keys())
def test_long_ordinary_text_arrives_whole_and_nobody_is_asked(sink, person, text):
    someone = person("deny")

    assert sink.call("write", text) == {"status": "ok", "bytes_written": len(text)}

    wait_until(lambda: len(sink.seen()) == len(text), what=f"the child to have read {len(text)} bytes, read {len(sink.seen())}")
    assert sink.seen() == text.encode() and someone.asked == []


def test_long_text_the_check_can_read_is_judged_whole(sink, approvals):
    """Cut into windows, the first part of this text would end inside the quoted word, and a part
    that ends there is refused as malformed whatever the approval settings."""
    approvals(mode="off")
    text = f"echo {'x' * (MAX_KEPT_CHARS - 14)}\ngrep 'needle' file\n"
    assert text.index("needle") < MAX_KEPT_CHARS < text.index("' file")

    assert sink.call("write", text)["status"] == "ok"

    sink.wait_seen(text.encode())


def test_flagged_text_anywhere_in_long_text_is_found(sink, person):
    """Text too long for the check to read is judged in overlapping windows; here the flagged
    command starts three characters before the end of the first one."""
    someone = person("deny")
    text = f"{'w ' * 2045}   {FLAGGED} {'w ' * 600}"
    assert text.index(FLAGGED) == MAX_KEPT_CHARS - 3

    refused = sink.call("submit", text)
    assert sink.call("write", "after")["status"] == "ok"

    assert refused["status"] == "blocked"
    assert len(someone.asked) == 1 and FLAGGED in someone.asked[0]
    sink.wait_seen(b"after")


def test_an_end_of_input_character_finishes_the_line_typed_so_far(sink, person):
    someone = person("deny")
    assert sink.call("write", FLAGGED[:10])["status"] == "ok"

    refused = sink.call("write", f"{FLAGGED[10:]}\x04")
    assert sink.call("write", "after")["status"] == "ok"

    assert refused["status"] == "blocked"
    assert someone.asked == [FLAGGED]
    sink.wait_seen(f"{FLAGGED[:10]}after".encode())


def test_text_before_an_end_of_input_character_stays_part_of_the_line(sink, person):
    """A shell handed half a line by that character goes on reading the same line."""
    someone = person("deny")
    assert sink.call("write", f"{FLAGGED[:10]}\x04")["status"] == "ok"

    refused = sink.call("submit", FLAGGED[10:])
    assert sink.call("write", "after")["status"] == "ok"

    assert refused["status"] == "blocked"
    assert someone.asked == [FLAGGED]
    sink.wait_seen(f"{FLAGGED[:10]}\x04after".encode())


def test_a_finished_line_is_also_judged_without_the_text_kept_before_it(sink, approvals):
    """A key may have cleared what was typed (here Ctrl-U), so the line must pass on its own too."""
    approvals(mode="off", deny=["touch *"])
    assert sink.call("write", "echo ")["status"] == "ok"
    assert sink.call("write", "\x15")["status"] == "ok"

    refused = sink.call("submit", "touch marker")
    assert sink.call("write", "after")["status"] == "ok"

    assert refused["status"] == "blocked" and "deny rule" in refused["error"]
    sink.wait_seen(b"echo \x15after")


def test_unfinished_text_longer_than_the_kept_limit_is_judged_when_it_passes_it(sink, person):
    someone = person("deny")
    filler = "x" * MAX_KEPT_CHARS

    refused = sink.call("write", f"{FLAGGED}; {filler}")
    assert sink.call("write", "after")["status"] == "ok"

    assert refused["status"] == "blocked"
    assert someone.asked == [f"{FLAGGED}; {filler}"]
    sink.wait_seen(b"after")


def test_a_line_longer_than_the_kept_limit_is_judged_in_overlapping_parts(sink, person):
    """The kept tail carries a line's last part into the next judgment, and ordinary long lines pass."""
    someone = person("deny")
    piece = "word " * 300  # 1,500 characters a call, no line end
    sent = [sink.call("write", piece)["status"] for _ in range(4)]
    assert sink.call("submit", "")["status"] == "ok"
    sink.wait_seen(f"{piece * 4}{sink.enter}".encode())
    assert sent == ["ok"] * 4 and someone.asked == []

    assert sink.call("write", f"{piece * 3}; {FLAGGED[:10]}")["status"] == "ok"
    refused = sink.call("submit", FLAGGED[10:])

    assert refused["status"] == "blocked"
    assert len(someone.asked) == 1 and someone.asked[0].endswith(f"; {FLAGGED}")
    assert len(someone.asked[0]) <= MAX_KEPT_CHARS


def test_an_unfinished_line_the_check_can_read_is_judged_whole_when_it_ends(sink, person, approvals):
    """Its first part is longer than half of what the check reads, and what follows the command
    word arrives with the line end: judged from the middle on, the line would say nothing."""
    someone = person("once")
    approvals(mode="off", deny=["touch *"])
    padding = " " * 2048
    assert sink.call("write", f"rm -rf {padding}")["status"] == "ok"
    hardline = sink.call("write", "/\n")
    assert sink.call("write", f"\ntouch {padding}")["status"] == "ok"

    denied = sink.call("write", "marker\n")

    assert hardline["status"] == "blocked" and "hardline" in hardline["error"]
    assert denied["status"] == "blocked" and "deny rule" in denied["error"]
    assert someone.asked == []
    sink.wait_seen(f"rm -rf {padding}\ntouch {padding}".encode())


def test_a_quoted_line_sent_in_parts_arrives_when_the_whole_line_passes(sink, approvals):
    """Its closing quote comes with the last part: judged before that, or from its middle on, the
    line has an unmatched quote, which the check refuses whatever the approval settings."""
    approvals(mode="off")
    line = f"grep '{'x' * 2200}' file\n"

    sent = [sink.call("write", part)["status"] for part in (line[:1106], line[1106:2150], line[2150:])]

    assert sent == ["ok", "ok", "ok"]
    sink.wait_seen(line.encode())
