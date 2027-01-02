"""``cli.exec`` output leaves the process without the credentials its child can print."""

import subprocess

import pytest

from agent import redact
from tui_gateway import server

BODY = "Q7wE9rT2" * 5
KEY = f"sk-proj-{BODY}"


@pytest.fixture
def cli_exec(monkeypatch):
    monkeypatch.setattr(redact, "_REDACT_ENABLED", False)  # the user's opt-out does not cover the wire

    def run(stdout, stderr=""):
        monkeypatch.setattr(server.subprocess, "run",
                            lambda cmd, **_k: subprocess.CompletedProcess(cmd, 3, stdout=stdout, stderr=stderr))
        reply = server.handle_request({"id": "1", "method": "cli.exec", "params": {"argv": ["version"]}})
        assert reply["result"]["code"] == 3
        return reply["result"]["output"]
    return run


def test_credentials_are_hidden_in_stdout_and_stderr(cli_exec):
    output = cli_exec(f"visible line\n{KEY}\n", f"GET https://api.test/v1?token={BODY} failed")
    assert "visible line" in output and "failed" in output
    assert BODY not in output


def test_a_key_crossing_the_size_limit_leaves_no_part(cli_exec):
    output = cli_exec("x " * 23_997 + KEY)  # the limit falls behind the key's sixth character
    assert len(output) <= 48_000 and output.startswith("x x ")
    assert "sk" not in output


def test_output_is_withheld_when_masking_fails(cli_exec, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("no patterns")

    monkeypatch.setattr(redact, "redact_sensitive_text", broken)
    assert cli_exec(f"visible line\n{KEY}") == redact.REDACTION_UNAVAILABLE


@pytest.mark.parametrize("text, expected", [("Hermes 1.2.3\nchat +14155550123", None), ("", "(no output)")])
def test_ordinary_output_is_unchanged(cli_exec, text, expected):
    assert cli_exec(text) == (expected or text)
