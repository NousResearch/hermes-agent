"""Unit tests for repetition-dominated model output detection."""

from __future__ import annotations

import json
import random

import pytest

from agent.repetition_guard import (
    MIN_FRAGMENT_LENGTH,
    STOP_PATH_MIN_CHARS,
    RunawayStreamWatch,
    is_repetition_dominated,
    is_runaway_repetition,
)

# The exact sentence from the #86581 incident (echoed hundreds of times by
# the model before the provider cut it off at finish_reason=length).
_INCIDENT_ECHO = "好，你幫我更改成 Google Gemini 4 31B。"


class TestRepetitionGuard:
    def test_incident_shape_flags_repetition(self):
        # Narration + the echoed sentence on its own line, repeated (line path).
        text = ("We need to verify the model setting.\n" + _INCIDENT_ECHO + "\n") * 800
        assert is_repetition_dominated(text) is True

    def test_repeated_sentence_without_line_breaks_flags(self):
        # Repetition loop with no line breaks — exercises the window path.
        text = _INCIDENT_ECHO * 2000
        assert len(text) >= MIN_FRAGMENT_LENGTH
        assert is_repetition_dominated(text) is True

    def test_multiline_paragraph_run_uses_true_period_coverage(self):
        rng = random.Random(11)
        paragraph = "\n".join(
            "".join(rng.choice("abcdefghijklmnopqrstuvwxyz ") for _ in range(151))
            for _ in range(5)
        ) + "\n"

        # The incident unit was approximately 764 characters. Detection must
        # remain scale-free as the number of exact repeats grows.
        for repeat_count in (100, 1_000, 10_000):
            assert is_repetition_dominated(paragraph * repeat_count) is True

    @pytest.mark.parametrize("shape", ["unique_prefix_suffix", "counter_loop"])
    def test_dominant_run_with_unique_prefix_and_suffix_flags(self, shape):
        if shape == "counter_loop":
            # A changing counter breaks exact periodicity; main's window scan (#86581) must
            # still flag it.
            text = "".join(
                f"Step {i}: I will now carefully re-check the configuration file for the error again.\n"
                for i in range(200)
            )
            assert is_repetition_dominated(text) is True
            return
        paragraph = (
            "A deliberately long repeated paragraph has enough distinct text "
            "to make its period exceed the guard's minimum anchor length.\n"
            "It also spans multiple lines, matching the real incident shape.\n"
        )
        repeated = paragraph * 20
        text = ("unique introduction " * 20) + repeated + (" unique ending" * 20)

        assert len(repeated) > len(text) * 0.5
        assert is_repetition_dominated(text) is True

    def test_long_legitimate_text_not_flagged(self):
        # Long, unique prose — no 60-char window ever repeats.
        text = " ".join(
            f"Sentence number {i} describes a distinct topic with unique words "
            f"such as quasar-{i} and nebula-{i} to keep every window distinct."
            for i in range(1200)
        )
        assert len(text) >= MIN_FRAGMENT_LENGTH
        assert is_repetition_dominated(text) is False

    def test_short_fragment_never_flagged(self):
        # Below MIN_FRAGMENT_LENGTH the guard fails open — short truncations
        # are legitimately continued even if they look repetitive.
        assert is_repetition_dominated("A. " * 50) is False
        assert is_repetition_dominated("hello ") is False

    def test_repeat_not_dominant_not_flagged(self):
        # A repeated sentence scattered through a long unique text: repeated
        # windows exist but cover far less than half of the fragment.
        filler = " ".join(f"unique filler token {i}" for i in range(3000))
        text = filler + ("\n" + _INCIDENT_ECHO + "\n") * 30
        assert is_repetition_dominated(text) is False

    def test_non_string_inputs(self):
        assert is_repetition_dominated("") is False
        assert is_repetition_dominated(None) is False
        assert is_repetition_dominated(12345) is False


# A real gateway turn (Discord, deepseek-v4.1-flash on an OpenAI-compatible relay) leaked its
# reasoning into visible content and then cycled these six lines in a varying order: 19,692 of
# the reply's 32,125 characters, 2,966 lines drawn from 187 distinct values. No 60-char window
# repeated and no single line held half the fragment, so both periodicity paths and the line
# fast path missed it, the turn ended `finish_reason=stop`, and the reply reached the channel as
# a 33 KB attachment while the turn reported success.
_CYCLE_LINES = ("OK.", "Output.", "Go.", "Emit.", "Write.", "Produce.")


def _short_line_cycle(lines: int = 2800, prefix_lines: int = 110, seed: int = 5) -> str:
    rng = random.Random(seed)
    head = "\n".join(
        f"I checked item {i} and noted a distinct thought about it." for i in range(prefix_lines)
    )
    loop = "\n".join(rng.choice(_CYCLE_LINES) for _ in range(lines))
    return head + "\n" + loop


class TestShortLineCycle:
    def test_incident_shape_is_repetition_dominated(self):
        text = _short_line_cycle()
        assert is_repetition_dominated(text) is True
        # Delivered as-is, not merely cut in the length path: the stop path uses this one.
        assert is_runaway_repetition(text) is True

    def test_cycle_after_a_long_line_preamble_is_flagged(self):
        # The preamble outweighs the loop in characters and is only 20 lines, so a character
        # share would fail here; the loop still holds nearly every line of the fragment.
        head = "\n".join("a" * 400 + f" {i}" for i in range(20))
        text = head + "\n" + _short_line_cycle(lines=300, prefix_lines=0)
        assert len(head) > len(text) * 0.4
        assert is_repetition_dominated(text) is True

    def test_cycle_below_the_line_floor_is_not_flagged(self):
        rng = random.Random(7)
        text = "\n".join(rng.choice(_CYCLE_LINES) for _ in range(150))
        assert is_repetition_dominated(text) is False

    def test_cycle_in_the_tail_of_a_distinct_reply_is_not_flagged(self):
        rng = random.Random(13)
        words = ("quasar", "nebula", "harbor", "lantern", "meadow", "cobalt", "thistle", "orchard")
        body = "\n".join(
            f"{' '.join(rng.choice(words) for _ in range(9))} note {i} end"
            for i in range(600)
        )
        text = body + "\n" + _short_line_cycle(lines=300, prefix_lines=0, seed=9)
        assert len(set(text.splitlines())) > len(text.splitlines()) * 0.5
        assert is_repetition_dominated(text) is False

    def test_structured_data_with_short_lines_is_not_flagged(self):
        # Braces, commas and one constant field repeat, but the lines carrying them are not a
        # closed vocabulary and the reply is data the user asked for.
        objects = json.dumps([{"id": i, "s": "ok"} for i in range(400)], indent=0)
        table = "\n".join(f"| {i} | ok | 3 |" for i in range(400))
        rows = "\n".join(f"{i},ok,3,pending" for i in range(500))
        flags = "\n".join(f"k{i}: {'true' if i % 2 else 'false'}" for i in range(400))
        for text in (objects, table, rows, flags):
            assert is_repetition_dominated(text) is False

    def test_stream_watch_cuts_a_short_line_cycle(self):
        watch = RunawayStreamWatch()
        text = _short_line_cycle(prefix_lines=0)
        cut_at = None
        for end in range(700, len(text) + 1, 700):
            if watch.feed(text[end - 700 : end]):
                cut_at = end
                break
        assert cut_at is not None
        # The watch never checks before the stop path's scale floor.
        assert cut_at >= STOP_PATH_MIN_CHARS
