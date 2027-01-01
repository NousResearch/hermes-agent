"""Fallback paste collapse for terminals without bracketed paste.

Without bracketed paste, pasted text arrives as a stream of key presses, so the paste itself
is not available as one event. Judging the whole buffer instead swallowed drafts: any
multi-character change (Tab completing a path, accepting a ghost suggestion) on a long draft
replaced every line the user had typed, plus earlier paste placeholders, with one paste file
(#2404). The span a single change inserted is the reliable signal: when that span alone is
over the paste thresholds it is replaced by a placeholder where it landed, leaving the rest
of the draft in the composer.
"""

from __future__ import annotations


def inserted_span(prev: str, new: str) -> tuple[str, int]:
    """Return the contiguous text one buffer change inserted and its start offset.

    ``prev`` and ``new`` are the buffer text before and after the change. A deletion or a
    replacement that inserts nothing returns an empty span.
    """
    if new.startswith(prev):
        return new[len(prev):], len(prev)
    limit = min(len(prev), len(new))
    prefix = 0
    while prefix < limit and prev[prefix] == new[prefix]:
        prefix += 1
    # The suffix cannot overlap the prefix: a full replacement has none.
    max_suffix = min(len(prev) - prefix, len(new) - prefix)
    suffix = 0
    while suffix < max_suffix and prev[len(prev) - 1 - suffix] == new[len(new) - 1 - suffix]:
        suffix += 1
    return new[prefix:len(new) - suffix], prefix


def _remember_text(cli, text: str) -> None:
    """Record the buffer text a change produced so the next change can be diffed against it."""
    cli._tui_prev_text = text
    cli._tui_prev_text_len = len(text)
    cli._tui_prev_newline_count = text.count("\n")


def on_text_changed(cli, buf) -> None:
    """Fallback paste collapse: collapse only the span this change inserted, when it is big."""
    from cli import (
        _strip_leaked_bracketed_paste_wrappers,
        _strip_leaked_terminal_responses_with_meta,
    )
    from hermes_cli import cli_enter_burst

    cli._tui_last_text_change = cli_enter_burst.note_text_change(cli)
    text = _strip_leaked_bracketed_paste_wrappers(buf.text)
    text, _had_mouse_reports = _strip_leaked_terminal_responses_with_meta(text)
    if _had_mouse_reports:
        cli._recover_terminal_input_modes(reason="mouse reports leaked into prompt buffer")
    if text != buf.text:
        cursor = min(buf.cursor_position, len(text))
        cli._tui_paste_just_collapsed = True
        buf.text = text
        buf.cursor_position = cursor
        _remember_text(cli, text)
        return
    if cli._tui_paste_just_collapsed or cli._skip_paste_collapse:
        cli._tui_paste_just_collapsed = False
        cli._skip_paste_collapse = False
        _remember_text(cli, text)
        return
    inserted, start = inserted_span(getattr(cli, "_tui_prev_text", ""), text)
    _remember_text(cli, text)
    line_count = inserted.count("\n")
    if (
        inserted
        and not text.startswith("/")
        and cli._tui_paste_over_threshold(
            inserted, line_count, "paste_collapse_threshold_fallback"
        )
    ):
        placeholder = cli._tui_collapse_paste(inserted, line_count, fallback=True)
        prefix = "\n" if start > 0 and text[start - 1] != "\n" else ""
        buf.text = text[:start] + prefix + placeholder + text[start + len(inserted):]
        buf.cursor_position = start + len(prefix) + len(placeholder)
