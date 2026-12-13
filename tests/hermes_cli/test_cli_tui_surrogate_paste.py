"""Windows CLI composer: UTF-16 surrogate halves must merge before UTF-8 paste I/O (#169163)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hermes_cli.cli_tui_mixin import (
    CLITuiMixin,
    _map_cursor_through_surrogate_merge,
    _merge_surrogate_pairs,
    _utf8_safe_paste,
)


# 🐙 U+1F419 as the two UTF-16 halves Windows can leave in a Python str.
_OCTOPUS_HALVES = "\ud83d\udc19"
_OCTOPUS = "🐙"


def test_merge_surrogate_pairs_rejoins_emoji_halves():
    assert _merge_surrogate_pairs(f"hi {_OCTOPUS_HALVES}") == f"hi {_OCTOPUS}"


def test_merge_surrogate_pairs_leaves_lone_high_half_for_later_event():
    lone_high = "\ud83d"
    assert _merge_surrogate_pairs(f"x{lone_high}") == f"x{lone_high}"


def test_merge_surrogate_pairs_ascii_fast_path_is_identity():
    text = "plain ascii paste"
    assert _merge_surrogate_pairs(text) is text


def test_utf8_safe_paste_preserves_emoji_and_is_utf8_encodable(tmp_path: Path):
    safe = _utf8_safe_paste(f"hi {_OCTOPUS_HALVES}")
    assert safe == f"hi {_OCTOPUS}"
    out = tmp_path / "paste.txt"
    out.write_text(safe, encoding="utf-8")
    assert out.read_text(encoding="utf-8-sig") == f"hi {_OCTOPUS}"


def test_utf8_safe_paste_scrubs_remaining_lone_surrogate():
    assert _utf8_safe_paste("bad \ud800 end") == "bad \ufffd end"


def test_map_cursor_through_surrogate_merge_lands_after_joined_char():
    text = f"ab{_OCTOPUS_HALVES}cd"
    # Cursor on the low half (index 3) should land after the merged emoji.
    assert _map_cursor_through_surrogate_merge(text, 3) == 3
    assert _map_cursor_through_surrogate_merge(text, len(text)) == len(_merge_surrogate_pairs(text))


def test_collapse_paste_writes_merged_emoji_without_unicode_encode_error(tmp_path: Path):
    mixin = CLITuiMixin.__new__(CLITuiMixin)
    mixin._tui_paste_counter = 0
    mixin._tui_paste_just_collapsed = False
    pastes = tmp_path / "pastes"
    pastes.mkdir()

    with (
        patch("cli._hermes_home", tmp_path),
        patch("cli.datetime") as mock_dt,
        patch("cli.logger"),
    ):
        mock_dt.now.return_value = SimpleNamespace(strftime=lambda _fmt: "120000")
        placeholder = mixin._tui_collapse_paste(
            f"line1\n{_OCTOPUS_HALVES}\nline3", line_count=2, fallback=False)

    written = (tmp_path / "pastes" / "paste_1_120000.txt").read_text(encoding="utf-8-sig")
    assert _OCTOPUS in written
    assert "\ud83d" not in written
    assert "paste_1_120000.txt" in placeholder
    assert mixin._tui_paste_just_collapsed is True
