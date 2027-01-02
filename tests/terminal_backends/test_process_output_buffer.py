"""Tests for ProcessSession's chunked RollingOutputBuffer."""

import random

from terminal_backends.process_registry import (
    CONTEXT_CHARS,
    LONG_RUN_CHARS,
    ProcessSession,
)


def test_rolling_buffer_matches_naive_slicing_across_chunk_sizes():
    rng = random.Random(42)
    max_chars = 500
    dropped_limit = CONTEXT_CHARS + LONG_RUN_CHARS
    session = ProcessSession(id="proc_test", command="echo", max_output_chars=max_chars)
    naive_buf = ""
    naive_dropped = ""
    total = 0

    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789\n"
    for _ in range(250):
        size = rng.choice([0, 1, 7, 64, 250, 600])
        chunk = "".join(rng.choice(alphabet) for _ in range(size))
        session.append_output(chunk)

        naive_buf += chunk
        total += len(chunk)
        if len(naive_buf) > max_chars:
            cut = len(naive_buf) - max_chars
            naive_dropped = (naive_dropped + naive_buf[:cut])[-dropped_limit:]
            naive_buf = naive_buf[cut:]

    assert session.total_output_chars == total
    assert session.output_buffer == naive_buf
    assert session.output_dropped == naive_dropped


def test_rolling_buffer_supports_init_and_assignment():
    s = ProcessSession(id="proc_init", command="echo", output_buffer="hello\n", max_output_chars=20)
    assert s.output_buffer == "hello\n"
    s.append_output("world\n")
    assert s.output_buffer == "hello\nworld\n"
    s.output_buffer = "reset"
    assert s.output_buffer == "reset"
    s.append_output("!")
    assert s.output_buffer == "reset!"
    s.output_buffer = ""
    assert s.output_buffer == ""
