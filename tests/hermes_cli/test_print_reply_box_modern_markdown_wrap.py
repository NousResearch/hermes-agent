"""Regression test for the modern-layout reply box cropping Markdown list items.

``print_reply_box`` used to print Markdown replies with ``soft_wrap=True``. Rich only
soft-wraps *paragraphs* that way; ``ListItem``/``BlockQuote`` go through ``render_lines()``,
which crops them to the console width instead of wrapping, with no ellipsis -- so a long
bullet or blockquote silently lost its tail. See issue #166720.
"""
import re

import pytest


def _plain(s: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def _render_modern_reply(monkeypatch, response: str, *, mode: str, width: int) -> str:
    from cli import HermesCLI
    import cli as climod

    cli = HermesCLI.__new__(HermesCLI)
    cli._modern_layout = True
    cli.final_response_markdown = mode
    emitted: list[str] = []
    monkeypatch.setattr(climod, "_cprint", lambda s: emitted.append(_plain(s)))
    monkeypatch.setattr(HermesCLI, "_scrollback_box_width", lambda self: width)

    from hermes_cli.cli_chat_turn_mixin import print_reply_box
    print_reply_box(cli, response)
    return "\n".join(emitted)


def test_long_markdown_list_item_wraps_without_losing_words(monkeypatch):
    """Every word of a long bullet must survive, even when it can't fit on one line."""
    words = [f"word{i:02d}" for i in range(30)]
    long_item = " ".join(words)
    response = f"- {long_item}\n- short item\n"

    output = _render_modern_reply(monkeypatch, response, mode="render", width=40)

    for word in words:
        assert word in output, f"{word!r} missing from wrapped output -- list item was cropped"
    assert "short item" in output


def test_long_blockquote_wraps_without_losing_words(monkeypatch):
    words = [f"token{i:02d}" for i in range(25)]
    response = "> " + " ".join(words) + "\n"

    output = _render_modern_reply(monkeypatch, response, mode="render", width=40)

    for word in words:
        assert word in output, f"{word!r} missing from wrapped blockquote -- cropped"


def test_raw_mode_list_like_text_still_soft_wraps(monkeypatch):
    """Plain Text bodies (strip/raw modes) are untouched by the Markdown hard-wrap change."""
    from cli import HermesCLI
    import cli as climod

    cli = HermesCLI.__new__(HermesCLI)
    cli._modern_layout = True
    cli.final_response_markdown = "raw"
    captured_kwargs = {}

    class _RecordingConsole:
        def print(self, *args, **kwargs):
            captured_kwargs.update(kwargs)

    monkeypatch.setattr(climod, "_cprint", lambda s: None)
    monkeypatch.setattr(climod, "ChatConsole", lambda: _RecordingConsole())
    monkeypatch.setattr(HermesCLI, "_scrollback_box_width", lambda self: 40)

    from hermes_cli.cli_chat_turn_mixin import print_reply_box
    print_reply_box(cli, "- some raw text\n")

    assert captured_kwargs.get("soft_wrap") is True
