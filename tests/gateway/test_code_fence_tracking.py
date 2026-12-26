"""
Tests for code fence tracking across message split / truncation / streaming paths.

The central problem: when a message contains triple-backtick code blocks (```)
and gets split (1/2)(2/2) or truncated mid-stream, Discord renders the entire
remaining output as a single code block unless the fences are properly closed
and reopened.

Three code paths matter:
  1. BasePlatformAdapter.truncate_message()    — non-streaming split (HAS fence tracking)
  2. GatewayStreamConsumer._send_or_edit()     — streaming send (NO fence tracking)
  3. GatewayStreamConsumer._split_text_chunks()— fallback final send (NO fence tracking)

Known gap: truncate_message closes orphaned fences on INTERMEDIATE chunks but
NOT on the FINAL chunk (line 4853-4854: ``if _len(prefix) + _len(remaining)
<= max_length - INDICATOR_RESERVE: chunks.append(prefix + remaining); break``
skips the fence-closing check that intermediate chunks get at line 4904-4922).

Test categories:
  B. truncate_message — unclosed fence (content ≤ max_length → passes through)
  C. truncate_message — multiple alternating ``` blocks
  D. truncate_message — last chunk gap (intermediate closes, final may not)
  E. _filter_and_accumulate — preserves ``` outside think blocks
  F. _split_text_chunks — NO fence tracking (GAP)
  G. Reasoning truncation — short content (passes through unfixed)
  H. Reasoning truncation — long content (intermediate closed, last may not)
  I. Integration: what a fix would look like
"""

import re
from unittest.mock import MagicMock

import pytest

from gateway.platforms.base import BasePlatformAdapter
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig, ensure_closed_code_fences


# ── helpers ───────────────────────────────────────────────────────────────

def _count_fences(text: str) -> int:
    """Count triple-backtick code fence markers in text."""
    return text.count("```")


def _odd_fences(text: str) -> bool:
    """Return True if text has an odd number of ``` markers."""
    return _count_fences(text) % 2 == 1


def _assert_balanced(chunks, label="chunk"):
    """Assert every chunk in a list has an even number of ``` markers."""
    for i, chunk in enumerate(chunks):
        assert not _odd_fences(chunk), (
            f"{label} {i+1}/{len(chunks)} has odd ``` count "
            f"(unbalanced fence)\n  preview: {chunk[:120]}..."
        )


# ═══════════════════════════════════════════════════════════════════════════
#  B. truncate_message — split forces fence close on INTERMEDIATE chunks
# ═══════════════════════════════════════════════════════════════════════════

class TestTruncateMessageIntermediateCloses:
    """When splitting, intermediate chunks that end inside a code block get
    an auto-closing fence appended."""

    def test_split_inside_fence_closes_first_chunk(self):
        """First split lands inside ``` → first chunk gets closing fence."""
        body = "\n".join(f"line{i}" for i in range(50))
        content = f"💭 **Reasoning:**\n```\n{body}\n```\nDone."
        max_len = 150
        chunks = BasePlatformAdapter.truncate_message(content, max_len)
        assert len(chunks) >= 2

        # Intermediate chunks (all except possibly the last) should be
        # balanced.  The last chunk may or may not be balanced depending
        # on whether its content includes the closing ```.
        for i, chunk in enumerate(chunks[:-1]):
            assert not _odd_fences(chunk), (
                f"Intermediate chunk {i+1}/{len(chunks)} has odd ```"
            )


# ═══════════════════════════════════════════════════════════════════════════
#  C. truncate_message — carry_lang reopens on next chunk
# ═══════════════════════════════════════════════════════════════════════════

class TestTruncateMessageCarryLang:
    """When a chunk ends mid-code-block, the language tag is carried to
    the next chunk for reopening."""

    def test_carry_lang_reopens_with_tag(self):
        """Second chunk reopens with same language tag as first."""
        body = "\n".join(f"// line{i}" for i in range(50))
        content = f"```python\n{body}\n```\nend"
        chunks = BasePlatformAdapter.truncate_message(content, 120)
        assert len(chunks) >= 2

        first = chunks[0]
        # First chunk: content ends in code block → gets closing fence
        # Strip the (1/N) indicator before checking
        first_clean = first.rsplit(" (", 1)[0]
        assert first_clean.endswith("```"), f"First chunk end: {first_clean[-30:]}"

        second = chunks[1]
        # Second chunk reopens with ```python (from carry_lang)
        # The prefix is "```python\n" prepended by truncate_message
        second_stripped = second.lstrip()
        assert second_stripped.startswith("```python"), (
            f"Second chunk should reopen with ```python, "
            f"got start: {second[:60]}..."
        )


# ═══════════════════════════════════════════════════════════════════════════
#  D. truncate_message — THE GAP: last chunk does not auto-close
# ═══════════════════════════════════════════════════════════════════════════



# ═══════════════════════════════════════════════════════════════════════════
#  E. _filter_and_accumulate — think-tag state machine: fence impact
# ═══════════════════════════════════════════════════════════════════════════

class TestFilterAndAccumulate:
    """GatewayStreamConsumer._filter_and_accumulate strips <think> tags
    but must not corrupt ``` outside them."""

    @staticmethod
    def _consumer():
        cfg = StreamConsumerConfig(buffer_only=True)
        return GatewayStreamConsumer(
            adapter=MagicMock(), chat_id="12345", config=cfg,
        )

    def test_fence_inside_think_is_stripped(self):
        c = self._consumer()
        c._filter_and_accumulate(
            "before\n<think>\n```python\nx = 1\n```\n</think>\nafter"
        )
        assert "```" not in c._accumulated
        assert "before" in c._accumulated
        assert "after" in c._accumulated


# ═══════════════════════════════════════════════════════════════════════════
#  F. _split_text_chunks — NO fence tracking (fallback final path)
# ═══════════════════════════════════════════════════════════════════════════



# ═══════════════════════════════════════════════════════════════════════════
#  G. Reasoning truncation — model cut off mid-reasoning-block
# ═══════════════════════════════════════════════════════════════════════════



# ═══════════════════════════════════════════════════════════════════════════
#  H. Stream consumer — unclosed fence in final send (GAP)
# ═══════════════════════════════════════════════════════════════════════════



# ═══════════════════════════════════════════════════════════════════════════
#  I. ensure_closed_code_fences — triple-backtick fence balancing
# ═══════════════════════════════════════════════════════════════════════════

class TestEnsureClosedCodeFences:
    """Unit tests for the standalone ensure_closed_code_fences helper."""

    # ── triple backtick ──────────────────────────────────────────────


    def test_noop_balanced_triple(self):
        """Already-balanced ``` blocks are unchanged."""
        t = "```\nblock\n```\ncontent"
        assert ensure_closed_code_fences(t) == t


    def test_closes_unclosed_mid_message(self):
        """``` in the middle (not at end) still gets closed when odd."""
        t = "before\n```\nunclosed block\nmore text here"
        result = ensure_closed_code_fences(t)
        assert not _odd_fences(result)
        assert result.endswith("\n```")

    # ── single backtick ──────────────────────────────────────────────


    def test_both_triple_and_single_unclosed(self):
        """Both ``` and ` unclosed → both get closed."""
        result = ensure_closed_code_fences("```\ncode\nstill open `inline")
        assert result.endswith("`")
        assert "```\ncode\nstill open `inline`\n```" in result or result.count("```") % 2 == 0


    def test_single_inline_code_in_prose(self):
        """Realistic prose with `handle: \"...\"` inline code."""
        # `handle: "abc"` is open – unbalanced single backtick
        t = (
            'LLM 看到 `_headroom.retrieval.handle` 的值，就是它要傳給'
            ' `headroom_retrieve(hash="125f4ae286e24ad8c0816907"` 的那個字串。'
        )
        result = ensure_closed_code_fences(t)
        # After fix: the last unclosed ` gets closed at the end
        assert result.count("`") % 2 == 0

    def test_multiple_single_backtick_pairs(self):
        """Multiple correctly-paired single backtick spans are unchanged."""
        t = "Use `cmd1` for X and `cmd2` for Y."
        assert ensure_closed_code_fences(t) == t


# ═══════════════════════════════════════════════════════════════════════════
#  J. Missing: edit path bypasses truncate_message (GAP G2/G3)
# ═══════════════════════════════════════════════════════════════════════════



# ═══════════════════════════════════════════════════════════════════════════
#  K. Missing: overflow split first chunk (GAP G3)
# ═══════════════════════════════════════════════════════════════════════════



# ═══════════════════════════════════════════════════════════════════════════
#  L. Missing: fallback final with unclosed fence (GAP G4)
# ═══════════════════════════════════════════════════════════════════════════

        # Just document: _split_text_chunks doesn't guarantee balanced fences


# ═══════════════════════════════════════════════════════════════════════════
#  M. Widened: every chunk boundary is fence-balanced (C11 salvage)
# ═══════════════════════════════════════════════════════════════════════════

class TestSplitTextChunksFenceBalanced:
    """_split_text_chunks now closes orphaned fences at each boundary and
    reopens them on the next chunk (mirrors truncate_message's contract),
    so the fallback-final path can never leave a chunk rendering the rest
    of the message as one giant code block."""


    def test_every_chunk_balanced_lang_fence_reopens_with_tag(self):
        long = "\n".join(f"print({i})" for i in range(40))
        text = f"```python\n{long}\n```"
        chunks = GatewayStreamConsumer._split_text_chunks(text, 90)
        assert len(chunks) >= 2
        _assert_balanced(chunks, "fallback chunk")
        # Continuation chunks reopen with the original language tag
        for chunk in chunks[1:]:
            assert chunk.startswith("```python"), (
                f"continuation should reopen with ```python: {chunk[:40]!r}"
            )


    def test_multiple_blocks_alternating(self):
        text = (
            "intro\n```\n" + "\n".join("a" * 10 for _ in range(10)) + "\n```\n"
            "middle prose\n```js\n" + "\n".join("b" * 10 for _ in range(10)) + "\n```\nend"
        )
        chunks = GatewayStreamConsumer._split_text_chunks(text, 70)
        assert len(chunks) >= 2
        _assert_balanced(chunks, "fallback chunk")


# ═══════════════════════════════════════════════════════════════════════════
#  N. A chunk boundary next to a fence line never yields an empty code block
# ═══════════════════════════════════════════════════════════════════════════

_SPLITTERS = [
    pytest.param(lambda t, n: BasePlatformAdapter.truncate_message(t, n), id="truncate_message"),
    pytest.param(GatewayStreamConsumer._split_text_chunks, id="stream_fallback"),
]
_EMPTY_BLOCK = re.compile(r"(?m)^```[^\n]*\n```[ \t]*(?:\(\d+/\d+\))?$")


@pytest.mark.parametrize("split", _SPLITTERS)
@pytest.mark.parametrize("tail", ["\nExplanation.", "\n", "\n" + "y" * 30])
def test_no_empty_block_when_boundary_meets_a_fence(split, tail):
    """The original closing fence right after a boundary must be consumed,
    not reopened as an empty block before trailing prose; same for an opener on a chunk's last line."""
    for limit in (60, 100, 2000):
        for body in range(10, limit + 20):
            closing = f"```ts\n{'x' * body}\n```{tail}"
            opening = f"{'p' * body}\n```ts\n{'x' * 20}\n```"
            # Closer and next opener in one chunk: their backticks pair up, so no other guard moves the cut.
            back_to_back = f"```\n{'x' * limit}\n{'z' * (body // 2)}\n```\n```ts\n{'x' * 40}\n```"
            for text in (closing, opening, back_to_back):
                chunks = split(text, limit)
                assert not any(_EMPTY_BLOCK.search(c) for c in chunks), (limit, body, chunks)
                _assert_balanced(chunks, "chunk")
                kept = re.sub(r"```\w*|\s|\(\d+/\d+\)", "", "\n".join(chunks))
                assert kept == re.sub(r"```\w*|\s", "", text)


@pytest.mark.parametrize("line", ["```python title=KEEPME", "```npm install KEEPME``` then restart"])
@pytest.mark.parametrize("split", _SPLITTERS)
def test_text_on_a_fence_line_survives_a_boundary_right_after_it(split, line):
    """The reopened fence repeats only the language, so the rest of such a line must be sent."""
    for body in range(10, 130):
        text = f"{'p' * body}\n{line}\n{'x' * 150}\n```"
        for limit in (60, 100):
            out = " ".join(split(text, limit)).replace("\n", " ")
            assert [out.count(ch) for ch in "KEPM"] == [1, 3, 1, 1], (body, limit, out)


@pytest.mark.parametrize("split", _SPLITTERS)
def test_bare_fence_inside_a_wider_fence_is_kept(split):
    for body in range(20, 70):
        text = f"````markdown\n{'x' * body}\n```\nafter bare\n````\n{'y' * 60}"
        assert re.search(r"(?m)^```\nafter bare", "\n".join(split(text, 60))), body


@pytest.mark.parametrize("literal", ["```", "```KEEP"])
@pytest.mark.parametrize("split", _SPLITTERS)
def test_backticks_after_a_mid_line_cut_are_not_a_closing_fence(split, literal):
    """A cut inside a long code line can land right before backticks that are code: they stay."""
    for body in range(60, 100):
        text = f"```py\n{'x' * body}{literal}\n{'y' * 100}\n```"
        out = "".join(split(text, 100))
        # 3 runs in the source plus the close/reopen pair of at least one cut.
        assert out.count("```") >= 5, (body, out)
        assert [out.count(c) for c in "KEP"] == [literal.count(c) for c in "KEP"], (body, out)
