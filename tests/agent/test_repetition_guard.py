"""Unit tests for repetition-dominated model output detection."""

from __future__ import annotations

import json
import random

import pytest

from agent.repetition_guard import (
    MIN_FRAGMENT_LENGTH,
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

    @pytest.mark.parametrize("separators", [(",", ":"), (", ", ":"), (",\n", ":")], ids=["compact", "spaced", "lines"])
    @pytest.mark.parametrize("chunk_size", [1, 64], ids=["char", "chunk64"])
    def test_distinct_json_records_allowed_across_serializations(self, separators, chunk_size):
        prefix = "/api/v1/catalog/collections/synthetic-example/items/records/"
        rows = [{"path": prefix + str(i)} for i in range(1000, 1211)]
        text = json.dumps(rows, separators=separators)

        watch = RunawayStreamWatch()
        cut = any(watch.feed(text[i : i + chunk_size]) for i in range(0, len(text), chunk_size))
        assert cut is False
        assert is_runaway_repetition(text) is False

    @pytest.mark.parametrize("chunk_size", [1, 64], ids=["char", "chunk64"])
    def test_repeated_json_record_loop_still_flagged(self, chunk_size):
        prefix = "/api/v1/catalog/collections/synthetic-example/items/records/"
        rows = [{"path": prefix + "1000"}] * 211
        text = json.dumps(rows, separators=(",", ":"))

        watch = RunawayStreamWatch()
        cut_at = next(
            (min(i + chunk_size, len(text)) for i in range(0, len(text), chunk_size) if watch.feed(text[i : i + chunk_size])),
            None,
        )
        assert cut_at is not None and cut_at < len(text)
        assert is_runaway_repetition(text) is True


def test_imports_without_httpx_in_fresh_interpreter():
    """Bootstrap installs lack httpx; importing the guard must not require it."""
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys; sys.modules['httpx'] = None\n"
        "from agent.repetition_guard import DegenerateToolArgumentsError, ToolArgsWhitespaceWatch\n"
        "assert issubclass(DegenerateToolArgumentsError, ConnectionError)\n"
        "w = ToolArgsWhitespaceWatch()\n"
        "try:\n"
        "    w.feed(' ' * 5000)\n"
        "except DegenerateToolArgumentsError:\n"
        "    print('ok')\n"
    )
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-c", code], cwd=repo_root, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_degenerate_tool_args_error_is_httpx_transport_error_when_available():
    httpx = pytest.importorskip("httpx")
    from agent.repetition_guard import DegenerateToolArgumentsError

    assert issubclass(DegenerateToolArgumentsError, httpx.RemoteProtocolError)
