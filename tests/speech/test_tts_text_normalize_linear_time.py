"""Spoken-text cleanup stays linear on long punctuation runs.

TTS cleanup runs on the gateway event loop with no input cap, and the text can
be relayed content (a web page, an email, tool output). A lazy token tail with a
punctuation lookahead rescans the run at every step, so one 20k-char run used
to block the loop for seconds.
"""

import time

import pytest

from speech.synthesis.text_normalize import prepare_spoken_text

RUN = 50_000


@pytest.mark.parametrize(("prefix", "unit", "suffix"), [
    ("http://a/", ".", "x"),                 # bare URL: host spoken, path dropped
    ("https://user@a.example/", ".,;:!?)]", "x"),
    ("MEDIA:/a", ".", "x"),                  # local file link
    ("a", ";", "x"),                         # final-colon closing rule
    ("a", ":", "x"),
])
def test_punctuation_runs_are_cleaned_in_linear_time(prefix, unit, suffix):
    # Compare CPU time at a quarter of the input with the full input: linear
    # growth is ~4x, a quadratic scan is ~16x. The absolute cap only catches a
    # catastrophic regression; 50k chars take a few ms on a laptop.
    def cpu_seconds(length: int) -> float:
        text = prefix + unit * (length // len(unit)) + suffix
        start = time.process_time()
        prepare_spoken_text(text, max_chars=None)
        return time.process_time() - start

    small = cpu_seconds(RUN // 4)
    large = cpu_seconds(RUN)
    assert large < 2.0, (prefix, unit, large)
    assert large < 8 * max(small, 0.05), (prefix, unit, small, large)


@pytest.mark.parametrize(("raw", "spoken"), [
    # Sentence punctuation after a URL or file link stays; the token does not.
    ("(see https://example.com/x).", "(see example.com)."),
    ("Go to https://user:pw@www.Example.com:8443/a?b=1#c!", "Go to Example.com!"),
    ("See MEDIA:/tmp/a.py;; then", "See;; then"),
    # Only the closing run is rewritten; a digit-led colon is a ratio.
    ("Here is the list:;", "Here is the list."),
    ("Final score 3:2", "Final score 3:2"),
])
def test_token_trailing_punctuation_is_kept(raw, spoken):
    assert prepare_spoken_text(raw) == spoken
