"""Behaviour-contract tests for _join_truncated_parts (issues #169181 and #78577).

A ``finish_reason=length`` truncation can split the model response anywhere —
including inside a JSON string value.  Joining the fragments with a literal
newline corrupts such values and breaks JSON parsing before schema validation
can even run.

The flag on each fragment (``seam_loose``) distinguishes two cases:

- ``seam_loose=False`` — exact output-limit cut: the model resumes exactly at
  the cut point, so no separator is inserted.  Inserting one would corrupt
  mid-token text such as a JSON string value (#169181).
- ``seam_loose=True`` — loose seam: a stream-interrupt stub, or an Ollama GLM
  ``stop`` re-read as ``length`` (#78577).  The model re-enters at a natural
  word boundary after the KMP overlap is removed, so a newline separator is
  still appropriate when both sides are non-whitespace.

Regression for #169181.
"""

from __future__ import annotations

import json
import string

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st


# ---------------------------------------------------------------------------
# import under test
# ---------------------------------------------------------------------------

def _join(parts):
    """Thin wrapper so the import stays local to this module."""
    from agent.conversation_loop import _join_truncated_parts
    return _join_truncated_parts(parts)


# ---------------------------------------------------------------------------
# Concrete cases: issue reporter's exact repro
# ---------------------------------------------------------------------------

class TestLengthCutDoesNotInsertNewline:
    """For is_partial_stub=False pairs the separator must never be inserted."""

    def test_reporter_exact_repro(self):
        """The issue reporter's self-contained example must round-trip through JSON."""
        left = '{"value":"abc'
        right = 'def"}'
        result = _join([(left, False), (right, False)])
        assert result == left + right, (
            f"Expected direct concat {left + right!r}, got {result!r}"
        )
        assert json.loads(result) == {"value": "abcdef"}

    def test_no_separator_between_two_non_stub_fragments(self):
        """Two non-stub fragments are stitched without any added character."""
        left = "hello"
        right = "world"
        result = _join([(left, False), (right, False)])
        assert result == "helloworld"

    def test_json_array_split_mid_value(self):
        """JSON array string value split at a non-whitespace boundary survives."""
        left = '["foo","bar","ba'
        right = 'z"]'
        result = _join([(left, False), (right, False)])
        assert json.loads(result) == ["foo", "bar", "baz"]

    def test_three_non_stub_fragments_no_separator(self):
        """Three consecutive non-stub fragments are concatenated verbatim."""
        a, b, c = '{"k":"ab', 'cd', 'ef"}'
        result = _join([(a, False), (b, False), (c, False)])
        assert result == a + b + c
        assert json.loads(result) == {"k": "abcdef"}

    def test_single_fragment_returned_verbatim(self):
        """A single fragment is returned as-is regardless of stub flag."""
        assert _join([("hello", False)]) == "hello"
        assert _join([("hello", True)]) == "hello"

    def test_empty_parts_list(self):
        """An empty parts list yields an empty string."""
        assert _join([]) == ""


# ---------------------------------------------------------------------------
# Stub path: separator is still inserted after a stub fragment
# ---------------------------------------------------------------------------

class TestStubFragmentKeepsSeparator:
    """For is_partial_stub=True the existing word-boundary newline is preserved."""

    def test_separator_inserted_after_stub(self):
        """A stub followed by a non-whitespace continuation gets a newline."""
        result = _join([("hello", True), ("world", False)])
        assert result == "hello\nworld"

    def test_no_separator_when_stub_ends_with_whitespace(self):
        """If the stub already ends with whitespace, no extra newline is added."""
        result = _join([("hello ", True), ("world", False)])
        assert result == "hello world"

    def test_no_separator_when_continuation_starts_with_whitespace(self):
        """If the continuation starts with whitespace, no extra newline is added."""
        result = _join([("hello", True), (" world", False)])
        assert result == "hello world"

    def test_stub_then_non_stub_then_non_stub(self):
        """Stub → non-stub gets separator; non-stub → non-stub does not."""
        # First seam: stub→non-stub ⇒ newline
        # Second seam: non-stub→non-stub ⇒ no newline
        result = _join([("hello", True), ("world", False), ("!", False)])
        assert result == "hello\nworld!"

    def test_glm_misreported_stop_seam_separates_glued_text(self):
        """#78577: an Ollama GLM stop re-read as length is marked as a loose seam
        (seam_loose=True) and must keep the newline so two separate sentences
        are not concatenated into one."""
        result = _join([
            ("Done, I edited index.html", True),
            ("Review the 5 changes.", False),
        ])
        assert result == "Done, I edited index.html\nReview the 5 changes."


# ---------------------------------------------------------------------------
# Mixed: stub and non-stub interleaved
# ---------------------------------------------------------------------------

class TestMixedFragments:
    """Interleaved stub and non-stub fragments follow the per-seam rule."""

    def test_non_stub_then_stub_then_non_stub(self):
        """non-stub→stub seam: no separator; stub→non-stub seam: separator."""
        # Fragment 0 (non-stub) stitched to fragment 1 (stub): no separator
        # Fragment 1 (stub) stitched to fragment 2 (non-stub): separator
        result = _join([("ab", False), ("cd", True), ("ef", False)])
        # seam 0→1: "ab"+"cd" (no sep, previous was non-stub)
        # seam 1→2: "abcd"+"\n"+"ef" (sep, previous was stub)
        assert result == "abcd\nef"

    def test_json_body_with_trailing_stub_separator(self):
        """A JSON length-cut followed by a stub re-entry produces a valid JSON prefix
        then a stub separator before the stub continuation."""
        # Length-cut of a JSON value, then a stub fragment that starts a new thought.
        json_frag = '{"result":"done"}'
        stub_frag = "Here is a summary"
        result = _join([(json_frag, False), (stub_frag, True), (".", False)])
        # seam 0→1: non-stub→stub ⇒ no separator
        # seam 1→2: stub→non-stub ⇒ separator (both sides non-whitespace)
        assert result == json_frag + stub_frag + "\n."


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------

_ascii_text = st.text(
    alphabet=string.ascii_letters + string.digits + " \t_-",
    min_size=0,
    max_size=120,
)

_non_empty_ascii = st.text(
    alphabet=string.ascii_letters + string.digits + "_-",
    min_size=1,
    max_size=80,
)


@settings(max_examples=400)
@given(fragments=st.lists(_non_empty_ascii, min_size=1, max_size=8))
def test_non_stub_concatenation_is_always_verbatim(fragments):
    """For any sequence of non-stub fragments the result is their direct concatenation."""
    parts = [(f, False) for f in fragments]
    result = _join(parts)
    assert result == "".join(fragments), (
        f"Expected {(''.join(fragments))!r}, got {result!r}"
    )


@settings(max_examples=400)
@given(
    left=_non_empty_ascii,
    right=_non_empty_ascii,
)
def test_non_stub_pair_no_newline_injected(left, right):
    """Two non-stub fragments never produce a result longer than their sum."""
    result = _join([(left, False), (right, False)])
    assert result == left + right
    assert "\n" not in result


@settings(max_examples=400)
@given(
    left=_non_empty_ascii,
    right=_non_empty_ascii,
)
def test_stub_pair_adds_at_most_one_newline(left, right):
    """A stub followed by a non-stub adds at most one newline.

    Three valid outcomes:
    - ``left + right`` — whitespace boundary or overlap fully consumed ``right``
    - ``left + "\\n" + right`` — word-boundary separator added
    - ``left + "\\n" + right[k:]`` — overlap removed a prefix then separator added
    - ``left + right[k:]`` — overlap removed a prefix, no separator needed

    The contract we enforce: the result starts with ``left`` and ends with the
    un-overlapped suffix of ``right``, and contains at most one injected newline.
    """
    result = _join([(left, True), (right, False)])
    # The result must start with the left fragment verbatim.
    assert result.startswith(left), (
        f"result {result!r} does not start with left={left!r}"
    )
    # The tail after ``left`` is either empty (full overlap), ``right`` (no overlap),
    # a suffix of ``right`` (partial overlap), possibly preceded by a single "\n".
    tail = result[len(left):]
    tail_stripped = tail.lstrip("\n")
    assert tail.count("\n") <= 1, (
        f"More than one newline injected: result={result!r}"
    )
    # tail_stripped must be a suffix of right (or empty when fully overlapped).
    assert right.endswith(tail_stripped) or tail_stripped == "", (
        f"tail {tail_stripped!r} is not a suffix of right={right!r}"
    )


@settings(max_examples=200)
@given(
    value=st.text(
        alphabet=string.ascii_letters + string.digits + "!@#$%^&*()-+=[]{}|;:,.<>?",
        min_size=4,
        max_size=60,
    ),
    split_at=st.integers(min_value=1, max_value=59),
)
def test_json_string_survives_length_cut(value, split_at):
    """Any split of a JSON string value at a non-stub seam must round-trip through JSON."""
    # Clamp split_at to the actual value length
    split_at = min(split_at, len(value) - 1)
    if split_at < 1:
        return
    encoded = json.dumps({"v": value})  # e.g. '{"v": "hello"}'
    if split_at >= len(encoded) - 1:
        return
    left = encoded[:split_at]
    right = encoded[split_at:]
    result = _join([(left, False), (right, False)])
    assert result == encoded
    parsed = json.loads(result)
    assert parsed == {"v": value}
