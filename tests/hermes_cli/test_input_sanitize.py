"""Tests for shared user prompt input sanitization."""

from hermes_cli.input_sanitize import (
    collapse_repeated_input_artifacts,
    sanitize_user_prompt_text,
    strip_leaked_bracketed_paste_wrappers,
)


class TestStripLeakedBracketedPasteWrappers:
    def test_does_not_strip_non_wrapper_bracket_forms_in_normal_text(self):
        text = "literal[200~tag and literal[201~tag should stay"
        assert strip_leaked_bracketed_paste_wrappers(text) == text

    def test_preserves_hh_mm_tilde_hh_mm_time_ranges(self):
        # ':00~' inside "15:00~17:00" is not a leaked wrapper.
        for text in (
            "15:00~17:00",
            "11/24(二) 15:00~17:00",
            "會議 09:30~12:00 討論",
        ):
            assert strip_leaked_bracketed_paste_wrappers(text) == text

    def test_still_strips_degraded_wrapper_at_boundaries(self):
        assert strip_leaked_bracketed_paste_wrappers("00~hello") == "hello"
        assert strip_leaked_bracketed_paste_wrappers("a 00~b") == "a b"
        assert strip_leaked_bracketed_paste_wrappers("x\n00~y") == "x\ny"


class TestCollapseRepeatedInputArtifacts:
    def test_issue_62557_corruption_tail(self):
        prefix = "需要时随时叫我。"
        tail = "[e~[[e" + "~[[e" * 20
        assert collapse_repeated_input_artifacts(prefix + tail) == prefix


    def test_trailing_punctuation_preserved(self):
        assert collapse_repeated_input_artifacts("wait....") == "wait...."


class TestSanitizeUserPromptText:
    def test_combines_wrapper_strip_and_tail_collapse(self):
        prefix = "hello["
        corrupted = prefix + "~[[e" * 8
        assert sanitize_user_prompt_text(corrupted) == "hello"
