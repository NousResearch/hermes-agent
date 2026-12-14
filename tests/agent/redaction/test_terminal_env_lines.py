"""Whole-line secret assignments mask in terminal output. Regression for #163227."""

import pytest

from agent.redact import redact_terminal_output

FAKE = "Zq9xFAKEfakeFAKE1234abcd"


@pytest.mark.parametrize(
    "command",
    [
        "cat /proc/1234/environ",
        "tr '\\0' '\\n' < /proc/1234/environ",
        "docker inspect web",
        "systemctl show -p Environment web.service",
        "echo MY_DB_PASSWORD=" + FAKE,
    ],
)
def test_whole_line_secret_masks_for_non_env_dump_commands(command):
    red = redact_terminal_output(f"MY_DB_PASSWORD={FAKE}", command, force=True)
    assert FAKE not in red
    assert red.startswith("MY_DB_PASSWORD=")


@pytest.mark.parametrize(
    "line",
    [
        "export MY_DB_PASSWORD=" + FAKE,
        'MY_DB_PASSWORD="' + FAKE + '"',
        "MY_DB_PASSWORD='" + FAKE + "'",
        "DB_PASS=" + FAKE,
        "CLIENT_SECRET=" + FAKE,
    ],
)
def test_whole_line_secret_forms_mask(line):
    assert FAKE not in redact_terminal_output(line, "echo x", force=True)


@pytest.mark.parametrize(
    "line",
    [
        "MAX_TOKENS=100000",
        "HOME=/home/user",
        "EDITOR=vim",
        "MAX_TOKENS = 100000",
        "    MAX_TOKENS=100000",
        "    retries = 3",
    ],
)
def test_whole_line_pass_preserves_non_secret_and_code(line):
    assert redact_terminal_output(line, "cat config.py", force=True) == line
