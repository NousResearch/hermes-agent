"""Only the wrapper's absolute pwd line is control data, not echoes in command output."""

import pytest

from terminal_backends.environment_output import _BoundedOutputCollector
from terminal_backends.environment_session_env import _cwd_fallback_marker, _split_cwd_fallback


MARKER = _cwd_fallback_marker("test")


@pytest.mark.parametrize("line", [
    "ps: printf {m}%s{m} wrapper", "{m}%s{m}", "{m}/path{m} suffix", "prefix {m}/path{m}",
    "{m}/partial\nrest{m}",
])
def test_echoed_fallback_marker_is_command_output(line):
    output = line.format(m=MARKER) + "\nafter\n"
    collector = _BoundedOutputCollector(4096, control_marker=MARKER)
    collector.append("\n" + output)
    assert collector.render() == "\n" + output
    assert collector.control_value is None
    assert _split_cwd_fallback("before\n" + output, MARKER) is None


def test_leading_fallback_survives_chunk_boundaries():
    collector = _BoundedOutputCollector(4096, control_marker=MARKER)
    for char in f"\n{MARKER}/parent {MARKER}\nhello":
        collector.append(char)
    assert collector.render() == "hello"
    assert collector.control_value == "/parent "


def test_login_noise_and_later_echo_do_not_hide_a_real_fallback():
    echo = f"ps: {MARKER}%s{MARKER}\n"
    output = f"login\n\n{MARKER}/parent {MARKER}\n{echo}"
    assert _split_cwd_fallback(output, MARKER) == ("/parent ", "login\n" + echo)
