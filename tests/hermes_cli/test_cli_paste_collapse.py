"""Fallback paste collapse without bracketed paste must collapse only the span one change
inserted, never the whole draft (#2404). Typing, Tab completion and ghost-suggestion accepts
each land as a multi-character change on a long draft and used to turn every typed line plus
earlier placeholders into one paste file.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from prompt_toolkit.buffer import Buffer

import cli
from hermes_cli.cli_paste_collapse import inserted_span


def _shell(tmp_path, monkeypatch):
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    monkeypatch.setattr(cli, "_hermes_home", tmp_path)
    shell = object.__new__(cli.HermesCLI)
    shell.config = DEFAULT_CONFIG
    shell._tui_paste_counter = 0
    shell._tui_prev_text = ""
    shell._tui_prev_text_len = 0
    shell._tui_prev_newline_count = 0
    shell._tui_paste_just_collapsed = False
    shell._skip_paste_collapse = False
    shell._attached_images = []
    return shell


def _buf(shell):
    buf = Buffer(multiline=True)
    buf.on_text_changed += shell._tui_on_text_changed
    return buf


def _type(buf, text):
    for char in text:
        buf.insert_text(char)


def _draft(lines):
    return "\n".join(f"draft line {i}" for i in range(lines))


def _paste_files(tmp_path):
    return sorted((tmp_path / "pastes").glob("paste_*.txt"))


@pytest.mark.parametrize("prev, new, expected", [
    ("", "abc", ("abc", 0)),
    ("abc", "abcXY", ("XY", 3)),
    ("abc", "abXYc", ("XY", 2)),
    ("abc", "aXYbc", ("XY", 1)),
    ("abc", "aXc", ("X", 1)),
    ("abc", "ac", ("", 1)),
    ("abc", "abc", ("", 3)),
], ids=["empty", "append", "insert-middle", "insert-after-first", "replace", "delete", "no-change"])
def test_inserted_span_is_the_text_one_change_added(prev, new, expected):
    assert inserted_span(prev, new) == expected


def test_typing_a_draft_longer_than_the_limit_stays_text(tmp_path, monkeypatch):
    shell = _shell(tmp_path, monkeypatch)
    buf = _buf(shell)
    text = _draft(60)

    _type(buf, text)

    assert buf.text == text
    assert _paste_files(tmp_path) == []


def test_completion_on_a_long_draft_keeps_every_typed_line(tmp_path, monkeypatch):
    """Tab completing a path or accepting a ghost suggestion inserts text in one event."""
    shell = _shell(tmp_path, monkeypatch)
    buf = _buf(shell)
    text = _draft(60)

    _type(buf, text)
    buf.insert_text(" /completed/path")

    assert buf.text == text + " /completed/path"
    assert "[Pasted text" not in buf.text
    assert _paste_files(tmp_path) == []


def test_small_paste_into_a_long_draft_stays_text(tmp_path, monkeypatch):
    shell = _shell(tmp_path, monkeypatch)
    buf = _buf(shell)
    text = _draft(60)
    pasted = "pasted one\npasted two\npasted three"

    _type(buf, text + "\n")
    buf.insert_text(pasted)

    assert buf.text == text + "\n" + pasted
    assert _paste_files(tmp_path) == []


def test_big_paste_collapses_only_the_pasted_block(tmp_path, monkeypatch):
    shell = _shell(tmp_path, monkeypatch)
    buf = _buf(shell)
    block = _draft(60)

    _type(buf, "intro line\n")
    buf.insert_text(block)
    _type(buf, "\ntail line")

    assert buf.text.startswith("intro line\n")
    assert buf.text.endswith("\ntail line")
    assert "[Pasted text #1: 60 lines" in buf.text
    assert "draft line 0" not in buf.text
    files = _paste_files(tmp_path)
    assert len(files) == 1
    assert files[0].read_text(encoding="utf-8") == block


def test_stash_restore_does_not_collapse(tmp_path, monkeypatch):
    shell = _shell(tmp_path, monkeypatch)
    buf = _buf(shell)
    text = _draft(60)
    event = SimpleNamespace(app=SimpleNamespace(current_buffer=buf))

    shell._tui_restore_stash_payload(event, (text, []))

    assert buf.text == text
    assert "[Pasted text" not in buf.text
    assert _paste_files(tmp_path) == []


def test_prefill_does_not_collapse(tmp_path, monkeypatch):
    shell = _shell(tmp_path, monkeypatch)
    buf = _buf(shell)
    text = _draft(60)
    shell._app = SimpleNamespace(current_buffer=buf, invalidate=lambda: None)

    shell._prefill_input_buffer(text)

    assert buf.text == text
    assert "[Pasted text" not in buf.text
    assert _paste_files(tmp_path) == []


def test_modal_snapshot_restore_does_not_collapse(tmp_path, monkeypatch):
    shell = _shell(tmp_path, monkeypatch)
    buf = _buf(shell)
    text = _draft(60)
    shell._app = SimpleNamespace(current_buffer=buf, invalidate=lambda: None)
    _type(buf, text)

    shell._capture_modal_input_snapshot()  # a modal prompt opens: the draft is parked
    assert buf.text == ""
    shell._restore_modal_input_snapshot()  # draft returns, must not read as a paste

    assert buf.text == text
    assert "[Pasted text" not in buf.text
    assert _paste_files(tmp_path) == []
