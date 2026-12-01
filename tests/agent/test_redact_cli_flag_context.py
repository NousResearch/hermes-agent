"""#153484: a dash-prefixed credential word in source or prose is not a CLI flag."""

import pytest

from agent.redact import (
    redact_for_egress,
    redact_sensitive_text,
    redact_terminal_output,
)


@pytest.fixture(autouse=True)
def _ensure_redaction_enabled(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)


@pytest.mark.parametrize(
    "text",
    [
        'X}-token context.", +',
        'print("a)-token bcd")',
        '{"msg": "done)-token abc"}',
        r"const re = /^x within the (\\d+)-token context/u;",
        "template `${n}-token budget`",
        'arg("--token", "Service-account token to store in .env")',
        '("python", ["--token", "-c", "print(1)"])',
        '@click.option("--token", "token")',
        'SENSITIVE_FLAGS = ["--password", "passwd", "--token", "secret"]',
        # hermes_cli/main_tui_launch.py's flag table, keyed so only the argv rule could fire
        '_FLAG_FOR = {"api": "--api-key", "base_url": "--base-url", "reasoning": "--reasoning"}',
    ],
)
def test_a_dash_prefixed_credential_word_in_source_or_prose_is_not_a_flag(text):
    """A looser lookbehind also fired after "}", ")", and similar, so the
    following word (and any trailing quote or punctuation) was masked.
    A bare ``X}-token context.`` already survived via the placeholder
    vocabulary; these cases carry punctuation that vocabulary does not allow."""
    assert redact_sensitive_text(text, force=True) == text
    assert redact_sensitive_text(text, force=True, file_read=True) == text
    assert redact_terminal_output(text, "cat src.ts", force=True) == text
    assert redact_for_egress(text) == text


@pytest.mark.parametrize(
    "text,secret",
    [
        ("--token abc123", "abc123"),
        ("docker run --token abc123", "abc123"),
        ('tool --password "S3cretPassw0rd!x"', "S3cretPassw0rd!x"),
        ('" -token abc123"', "abc123"),
        ("EXTRA_ARGS=--password=hunter2Secret9", "hunter2Secret9"),
        ("args=(--password hunter2Secret9)", "hunter2Secret9"),
        ("2|--password hunter2Secret9", "hunter2Secret9"),
        ("run.sh:3:--password hunter2Secret9", "hunter2Secret9"),
        ("tool \\--password hunter2Secret9", "hunter2Secret9"),
        ("tool\n--api-key abc123def456", "abc123def456"),
        ("gcloud x --args=a,--password hunter2Secret9", "hunter2Secret9"),
        ("run(a)--token=hunter2Secret9", "hunter2Secret9"),
        ("args=a,-token hunter2Secret9", "hunter2Secret9"),
        ("x;-password=hunter2Secret9", "hunter2Secret9"),
        ("./bin/-token hunter2Secret9", "hunter2Secret9"),
        ("subprocess.run(['cmd','-token','hunter2Secret9'])", "hunter2Secret9"),
        ('["--password", "hunter2Secret9"]', "hunter2Secret9"),
        ('["docker", "login", "-u", "me", "-p", "hunter2Secret9"]', "hunter2Secret9"),
    ],
)
def test_a_command_line_secret_flag_is_still_masked(text, secret):
    for out in (
        redact_sensitive_text(text, force=True),
        redact_sensitive_text(text, force=True, file_read=True),
        redact_terminal_output(text, "ps aux", force=True),
        redact_for_egress(text),
    ):
        assert secret not in out, out
        assert any(flag in out for flag in ("-token", "-password", "--api-key", '"-p"'))
