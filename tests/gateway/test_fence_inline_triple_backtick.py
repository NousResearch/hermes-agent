"""A ```code``` span alone on a line is inline code, never a fence opener (CommonMark
forbids a backtick in a backtick fence's info string)."""

from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.helpers import split_text_fence_aware
from gateway.stream_consumer import ensure_closed_code_fences

TEXT = "Install it with:\n\n```pip install foo```\n\n" + (
    "Then configure the thing and run it. " * 4 + "\n\n") * 8


def test_truncate_message_does_not_wrap_prose_after_inline_triple_backticks():
    chunks = BasePlatformAdapter.truncate_message(TEXT, 300)
    assert len(chunks) > 1
    for chunk in chunks[1:]:
        assert not chunk.startswith("```"), chunk[:40]
    assert all("```pip\n" not in c for c in chunks)


def test_paragraph_chunker_splits_prose_after_inline_triple_backticks():
    text = "```literal```\nParagraph outside code with ordinary words."
    chunks = split_text_fence_aware(text, 32)
    assert all(len(c) <= 32 for c in chunks), chunks
    # A real fence still stays indivisible.
    fenced = "```python\n" + "x = 1\n" * 20 + "```"
    assert split_text_fence_aware(fenced, 32) == [fenced]


def test_longer_outer_fence_is_closed_only_by_a_run_as_long():
    """A ```python block inside a ````markdown block is content: its ``` close must not end the
    outer fence, and a split inside it reopens and closes with the outer run (CommonMark)."""
    inner = "\n".join(f"print({i})" for i in range(60))
    text = f"Save as README.md:\n\n````markdown\n# Tool\n\n```python\n{inner}\n```\n\nDone.\n````\n\nAfter **prose**."
    chunks = BasePlatformAdapter.truncate_message(text, 300)
    assert len(chunks) > 2
    for chunk in chunks[:-1]:
        assert chunk.rsplit("\n", 1)[-1].startswith("```` ("), chunk[-30:]
    for chunk in chunks[1:]:
        assert chunk.startswith("````markdown\n"), chunk[:30]
    assert chunks[-1].count("````") == 2 and "After **prose**." in chunks[-1]
    # The stream consumer's display close leaves each already balanced chunk alone.
    assert [ensure_closed_code_fences(chunk) for chunk in chunks] == chunks


def test_long_fence_chunks_stay_within_the_limit():
    """The split budget reserves the block's own closing run, not three backticks."""
    for run in ("```", "`" * 12):
        for tail in (f"\n{run}", ""):  # a reply cut off inside the block is closed by the splitter
            for size in range(560, 860, 7):
                text = f"{run}\n{'x' * size}{tail}"
                for chunks in (BasePlatformAdapter.truncate_message(text, 300),
                               split_text_fence_aware(text, 300, prefer_paragraphs=False, balance_fences=True)):
                    assert max(map(len, chunks)) <= 300, (len(run), size, [len(c) for c in chunks])


def test_text_after_a_closing_fence_does_not_turn_later_prose_into_code():
    """Models write "``` done", and the gateway itself appends a cursor or an "(N/M)" marker."""
    text = "```python\nx = 1\n``` done\n\n" + ("Ordinary words follow the block here. " * 5 + "\n\n") * 8
    chunks = BasePlatformAdapter.truncate_message(text, 300)
    assert len(chunks) > 2 and not any(chunk.startswith("```") for chunk in chunks[1:])
    for closed in ("````md\n```py\nx\n```\n```` \u2589", "```py\nx\n``` (1/2)"):
        assert ensure_closed_code_fences(closed) == closed
