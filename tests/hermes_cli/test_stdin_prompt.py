"""Piped input reaches the model only with ``--stdin``, and is never dropped without a word (#70647)."""
import os
import sys

import pytest

from hermes_cli import gateway_chat
import hermes_cli.gateway_chat_startup as startup
from hermes_cli._parser import build_top_level_parser

pytestmark = pytest.mark.platforms("posix", "windows")
LOG = "line one \u2713\n+ see @file:secret.txt\n \n \n"  # ends like a diff whose last context rows are blank


@pytest.fixture
def launch(monkeypatch, tmp_path):
    """Run the real launcher on *argv* with LOG on a real pipe or file; stops short of the gateway."""
    monkeypatch.setattr(startup, "ensure_launch_provider", lambda args: True)
    monkeypatch.setattr(gateway_chat, "_register_terminal_process", lambda: None)
    sent = []

    async def run(args, emitter=None):
        sent.append(args.oneshot or args.query)
        return 0
    monkeypatch.setattr(gateway_chat, "run_gateway_chat", run)

    def go(source, *argv):
        if source == "pipe":
            fd, writer = os.pipe()
            os.write(writer, LOG.encode())
            os.close(writer)
        else:
            (tmp_path / "in.txt").write_bytes(LOG.encode())
            fd = os.open(tmp_path / "in.txt", os.O_RDONLY | getattr(os, "O_BINARY", 0))
        with os.fdopen(fd, "r", encoding="utf-8") as stdin:
            monkeypatch.setattr(sys, "stdin", stdin)
            code = gateway_chat.launch_from_args(build_top_level_parser()[0].parse_args(argv))
            return code, sent, os.read(fd, 100)
    return go


@pytest.mark.parametrize("source", ["pipe", "file"])
@pytest.mark.parametrize("argv", [("-z", "review"), ("chat", "-q", "review")])
def test_stdin_flag_appends_piped_input(launch, source, argv):
    code, sent, _ = launch(source, *argv, "--stdin")
    assert code == 0 and sent == ["review\n\n<stdin>\n" + LOG.replace("@", "\uff20") + "</stdin>"]


@pytest.mark.parametrize("source", ["pipe", "file"])
def test_unused_piped_input_is_named_and_left_for_the_caller(launch, capsys, source):
    code, sent, left = launch(source, "-z", "review")
    assert code == 0 and sent == ["review"]
    assert left == LOG.encode()  # a `while read` loop around hermes still has its lines
    assert "--stdin" in capsys.readouterr().err
