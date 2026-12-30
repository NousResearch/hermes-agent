"""#176912: quoted control-only and multiline secret-flag values keep a marker and line breaks."""

import shlex

import pytest

from agent.redact import (
    _mask_token,
    mask_secret,
    redact_approval_display,
    redact_sensitive_text,
)


@pytest.fixture(autouse=True)
def _ensure_redaction_enabled(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)


def test_mask_token_never_returns_empty_for_control_only_input():
    for raw in ("\n", "\r", "\t", "\u200b", "\n\x85\u200b"):
        assert _mask_token(raw) == "***"
    # Direct mask_secret() default stays empty unless empty= is supplied (#55321).
    assert mask_secret("\n\x85\u200b") == ""


def test_quoted_newline_after_secret_flag_keeps_quotes_marker_and_line_break():
    command = "echo 'note: --token '\n'/bin/echo' second"
    expected = "echo 'note: --token '***\n'/bin/echo' second"

    shown = redact_approval_display(command, force=True)
    assert shown == expected
    # Second redaction pass (as on gateway surfaces) must be idempotent.
    assert redact_approval_display(shown, force=True) == expected


def test_quoted_newline_in_double_quotes_and_docker_login_is_idempotent():
    cmd = 'mytool --password "\n" ; echo second'
    shown = redact_approval_display(cmd, force=True)
    assert shown == 'mytool --password "***\n" ; echo second'
    # Second pass must not swallow the following semicolon.
    assert redact_approval_display(shown, force=True) == shown

    docker_cmd = 'docker login -p "\n" ; echo second'
    docker_shown = redact_approval_display(docker_cmd, force=True)
    assert docker_shown == 'docker login -p "***\n" ; echo second'
    assert redact_approval_display(docker_shown, force=True) == docker_shown


def test_multiple_line_breaks_and_crlf_preserve_line_separation():
    two_breaks = "echo 'note: --token '\n\n'/bin/echo' second"
    assert (
        redact_approval_display(two_breaks, force=True)
        == "echo 'note: --token '***\n\n'/bin/echo' second"
    )

    crlf = "echo 'note: --token '\r\n'/bin/echo' second"
    assert (
        redact_approval_display(crlf, force=True)
        == "echo 'note: --token '***\n'/bin/echo' second"
    )


@pytest.mark.parametrize("char", ["\t", "\r", "\u200b"])
def test_quoted_single_line_control_only_flag_value_shows_marker(char):
    cmd = f'mytool --password "{char}" ; echo second'
    shown = redact_approval_display(cmd, force=True)
    assert shown == "mytool --password *** ; echo second"
    assert redact_approval_display(shown, force=True) == shown


@pytest.mark.parametrize("empty_q", ['""', "''"])
def test_empty_quoted_flag_value_does_not_swallow_following_command(empty_q):
    cmd = f"mytool --password {empty_q} ; echo second"
    shown = redact_approval_display(cmd, force=True)
    assert shown == cmd
    assert redact_approval_display(shown, force=True) == cmd


@pytest.mark.parametrize("prefix", ["tool --password ", "tool --token=", "docker login -p "])
@pytest.mark.parametrize("word", [shlex.quote("'Demo1234"), '""Demo1234', "''\"Demo1234\""])
def test_empty_quoted_prefix_is_part_of_the_secret_word(prefix, word):
    cmd = f"{prefix}{word} ; echo second"
    shown = redact_approval_display(cmd, force=True)
    assert shown == f"{prefix}*** ; echo second"
    assert redact_approval_display(shown, force=True) == shown
    assert redact_sensitive_text(cmd, force=True, file_read=True) == f"{prefix}«redacted-secret» ; echo second"


def test_multiline_secret_value_is_masked_without_leaking_body():
    cmd = 'mytool --password "first_secret_line\nsecond_secret_line" ; echo second'
    shown = redact_approval_display(cmd, force=True)
    assert "first_secret_line" not in shown
    assert "second_secret_line" not in shown
    assert "\n" in shown
    assert "; echo second" in shown


def test_file_read_sentinel_keeps_quotes_and_line_break_idempotently():
    command = "echo 'note: --token '\n'/bin/echo' second"
    shown = redact_sensitive_text(command, force=True, file_read=True)
    assert shown == "echo 'note: --token '«redacted-secret»\n'/bin/echo' second"
    assert redact_sensitive_text(shown, force=True, file_read=True) == shown


def test_control_non_secret_flag_and_normal_secret_are_unchanged():
    control = "echo 'note: --colour '\n'/bin/echo' second"
    assert redact_approval_display(control, force=True) == control

    normal = 'mytool --password "hunter2pass" ; echo second'
    assert redact_approval_display(normal, force=True) == "mytool --password *** ; echo second"


@pytest.mark.parametrize("quote", ["'", '"'])
def test_second_command_and_its_own_secret_flag_are_processed_separately(quote):
    first = f"echo {quote}note: --token {quote}"
    cmd = f"{first}\nprintf {quote}second{quote} --password 'hidden987'"
    expected = f"{first}***\nprintf {quote}second{quote} --password ***"
    assert redact_approval_display(cmd, force=True) == expected
    assert redact_approval_display(expected, force=True) == expected


@pytest.mark.parametrize(("cmd", "expected"), [
    ('tool --password "first_secret_line\nsecond_secret_line"', 'tool --password "***\n"'),
    ('tool --password "first\nsecond"suffix ; echo next', 'tool --password "***\n" ; echo next'),
    ('docker login -p "\n\n\n\n"', 'docker login -p "***\n⟨+3 blank lines⟩\n"'),
    ("echo 'note' --token '\nactual secret'", "echo 'note' --token '***\n'"),
])
def test_gateway_preserves_the_approval_mask(cmd, expected):
    from gateway.run import _redact_approval_command

    shown = redact_approval_display(cmd, force=True)
    assert shown == expected
    assert _redact_approval_command(shown) == shown


@pytest.mark.parametrize("prefix", [
    "tool --name=arg' with spaces '",
    "tool --name='two\n'",
    'tool --name="two\n"',
    "echo 'note: --token '\ntool --name='two\n'",
])
def test_earlier_quoted_argument_cannot_expose_a_multiline_secret(prefix):
    for quote in ("'", '"'):
        command = f"{prefix} --token {quote}\nprivate value{quote}"
        shown = redact_approval_display(command, force=True)
        assert shown.endswith(f"--token {quote}***\n{quote}")
        assert redact_approval_display(shown, force=True) == shown
        assert "private value" not in redact_sensitive_text(command, force=True, file_read=True)
