"""Unit tests for repetition-dominated model output detection."""

from __future__ import annotations

import random

import pytest

from agent.repetition_guard import MIN_FRAGMENT_LENGTH, is_repetition_dominated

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

    def test_distinct_compact_and_spaced_json_records_allowed(self):
        import json
        from agent.repetition_guard import RunawayStreamWatch, is_runaway_repetition

        prefix = "/api/v1/catalog/collections/synthetic-example/items/records/"
        rows = [{"path": prefix + str(i)} for i in range(1000, 1211)]

        compact = json.dumps(rows, separators=(",", ":"))
        spaced = json.dumps(rows, separators=(", ", ":"))
        lines = json.dumps(rows, separators=(",\n", ":"))
        loop = json.dumps(rows[:1] * len(rows), separators=(",", ":"))

        def first_cut(text: str, chunk_size: int) -> int | None:
            watch = RunawayStreamWatch()
            pos = 0
            for i in range(0, len(text), chunk_size):
                chunk = text[i : i + chunk_size]
                pos += len(chunk)
                if watch.feed(chunk):
                    return pos
            return None

        for chunk_size in (1, 64):
            assert first_cut(lines, chunk_size) is None
            assert first_cut(compact, chunk_size) is None
            assert first_cut(spaced, chunk_size) is None
            assert first_cut(loop, chunk_size) is not None

        assert is_runaway_repetition(lines) is False
        assert is_runaway_repetition(compact) is False
        assert is_runaway_repetition(spaced) is False
        assert is_runaway_repetition(loop) is True

    def test_json_record_exemption_is_limited_to_record_text(self):
        import json
        from agent.repetition_guard import is_runaway_repetition

        rows = [{"path": f"/api/v1/catalog/collections/synthetic-example/items/records/{i}"} for i in range(1000, 1211)]
        compact = json.dumps(rows, separators=(",", ":"))

        # A stream tail can start mid-string; the complete records after it are still distinct.
        assert is_runaway_repetition(compact[20:]) is False
        # A few distinct records must not excuse a loop inside the next, unfinished one.
        stuck = json.dumps(rows[:6], separators=(",", ":"))[:-1] + ',{"path":"' + "again and again " * 2000
        assert is_runaway_repetition(stuck) is True
