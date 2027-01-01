"""Secret-taking CLI flags accept ``-`` so the secret stays out of argv and shell history."""

import io
import sys
from types import SimpleNamespace

import pytest

from hermes_cli import secret_prompt
from hermes_cli.subcommands import peer as peer_cmd


def test_dash_reads_first_stdin_line_and_literal_and_empty_pass_through(monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("s3cret-from-pipe\nignored\n"))
    assert secret_prompt.resolve_secret_arg("-", "Key: ") == "s3cret-from-pipe"
    # Not a terminal: no prompt, the caller reports the missing secret.
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert secret_prompt.resolve_secret_arg("", "Key: ") == ""
    assert secret_prompt.resolve_secret_arg(" literal ", "Key: ") == "literal"
    # "-" with nothing piped in is not "omitted": that would prompt, or rotate a webhook secret.
    with pytest.raises(SystemExit):
        secret_prompt.resolve_secret_arg("-", "Key: ")


def test_peer_add_dash_stores_stdin_key(monkeypatch):
    saved = {}
    monkeypatch.setattr(peer_cmd, "_load_peers", dict)
    monkeypatch.setattr(peer_cmd, "_save_peers", lambda peers: None)
    monkeypatch.setattr("hermes_cli.config.save_env_value", lambda k, v: saved.__setitem__(k, v))
    monkeypatch.setattr("sys.stdin", io.StringIO("peer-key-123456\n"))
    args = SimpleNamespace(peer_action="add", name="spark", url="http://spark.lan:8377", key="-", note="")
    assert peer_cmd.cmd_peer(args) == 0
    assert list(saved.values()) == ["peer-key-123456"]


def test_console_command_never_reads_the_servers_stdin(monkeypatch):
    """The dashboard runs console commands in its own process: ``--secret -`` stored whatever came on
    the terminal the server was started from, or waited for it forever."""
    from hermes_cli.console_engine import ConsoleCommandError, _capture_output

    server_stdin = io.StringIO("typed-into-the-server-terminal\n")
    monkeypatch.setattr("sys.stdin", server_stdin)
    with pytest.raises(ConsoleCommandError, match="Nothing to read on stdin"):
        _capture_output(lambda: secret_prompt.resolve_secret_arg("-"))
    assert sys.stdin is server_stdin and server_stdin.read() == "typed-into-the-server-terminal\n"
