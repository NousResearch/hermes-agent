"""Comprehensive tests for ANSI escape sequence stripping (ECMA-48).

The strip_ansi function in utils/text.py is the source-level fix for
ANSI codes leaking into the model's context via terminal/execute_code output.
It must strip ALL terminal escape sequences while preserving legitimate text.
"""

import time

import pytest

from utils.text import sanitize_display_text, strip_ansi


@pytest.mark.parametrize("clean", [strip_ansi, sanitize_display_text])
@pytest.mark.parametrize("introducer", ["\x1bP", "\x90", "\x1bX", "\x98", "\x1b^", "\x9e", "\x1b_", "\x9f"])
@pytest.mark.parametrize("terminator", ["\x1b\\", "\x9c"])
def test_control_strings_remove_payload_with_either_st_encoding(clean, introducer, terminator):
    assert clean(f"before{introducer}control payload\nmore payload{terminator}after") == "beforeafter"


@pytest.mark.parametrize("clean", [strip_ansi, sanitize_display_text])
@pytest.mark.parametrize("introducer", ["\x1b]", "\x9d"])
@pytest.mark.parametrize("terminator", ["\x07", "\x1b\\", "\x9c"])
def test_osc_preserves_visible_text_with_either_control_encoding(clean, introducer, terminator):
    assert clean(f"before{introducer}0;window title{terminator}after") == "beforeafter"


@pytest.mark.parametrize("clean", [strip_ansi, sanitize_display_text])
@pytest.mark.parametrize(
    ("truncated_start", "next_start"),
    [
        ("\x90", "\x1bP"),
        ("\x1bP", "\x90"),
        ("\x9d", "\x1b]"),
        ("\x1b]", "\x9d"),
        ("\x90", "\x9d"),
        ("\x1b]", "\x1bP"),
        ("\x98", "\x1bX"),
        ("\x1bX", "\x98"),
    ],
)
def test_truncated_string_stops_before_next_control_string(clean, truncated_start, next_start):
    raw = f"before{truncated_start}unfinished\nvisible{next_start}data\x9cafter"
    assert clean(raw) == "beforeunfinished\nvisibleafter"


@pytest.mark.parametrize("clean", [strip_ansi, sanitize_display_text])
@pytest.mark.parametrize("start", ["\x1bX", "\x98"])
def test_sos_consumes_embedded_command_introducers(clean, start):
    assert clean(f"before{start}data\x1bPmore data\x9cafter") == "beforeafter"


@pytest.mark.parametrize("introducer", ["\x1b]", "\x9d"])
def test_unterminated_osc_keeps_the_lines_after_it(introducer):
    # `printf '\\033]0;build'` with no BEL: the next hyperlink's terminator must not close it.
    raw = f"{introducer}0;build\nerror: keep me\nand me\n\x1b]8;;http://u\x1b\\docs\x1b]8;;\x1b\\"
    assert strip_ansi(raw).splitlines()[1:] == ["error: keep me", "and me", "docs"]
    # Clipboard and inline-image payloads span lines (wrapped base64, a truncation notice): still hidden.
    assert strip_ansi(f"a{introducer}52;c;QUJD\nREVG\n\x07b") == "ab"
    assert strip_ansi(f"a{introducer}1337;File=inline=1:QUJD\n\n... [OUTPUT TRUNCATED] ...\n\nREVG\x07b") == "ab"


@pytest.mark.parametrize("clean", [strip_ansi, sanitize_display_text])
@pytest.mark.parametrize("inner_end", ["\x07", "\x1b\x1b\\"])
def test_tmux_passthrough_is_removed_whole(clean, inner_end):
    # tmux wraps a sequence in `ESC P tmux; ... ESC \` and doubles each inner ESC. A doubled ESC is
    # an escaped byte, not the start of a new control string, so the wrapper must not fall apart.
    assert clean(f"a\x1bPtmux;\x1b\x1b]52;c;QUJD{inner_end}\x1b\\b") == "ab"


@pytest.mark.parametrize(
    "raw",
    [
        "".join(f"\x1b]0;t{i}\nline {i}\n" for i in range(20_000)) + "\x07",
        "".join(f"\x1b]52;c;{i}\nline {i}\n" for i in range(20_000)) + "\x07",
        "\x1bP" + "\x1b\x1b" * 50_000 + "\nline 0",
        "\x1b]52;" + "\x1b\x1b" * 50_000 + "\x1b\nline 0",
    ],
    ids=["unclosed-titles", "unclosed-clipboard", "unclosed-tmux-even", "unclosed-tmux-odd"],
)
def test_unclosed_control_strings_stay_linear(raw):
    started = time.perf_counter()
    cleaned = strip_ansi(raw)
    assert time.perf_counter() - started < 2.0
    assert "line 0" in cleaned


class TestStripAnsiBasicSGR:
    """Select Graphic Rendition — the most common ANSI sequences."""

    def test_reset(self):
        assert strip_ansi("\x1b[0m") == ""


    def test_truecolor_colon_separated(self):
        """Modern terminals use colon-separated SGR params."""
        assert strip_ansi("\x1b[38:2:255:0:0m") == ""
        assert strip_ansi("\x1b[48:2:0:255:0m") == ""


class TestStripAnsiCSIPrivateMode:
    """CSI sequences with ? prefix (DEC private modes)."""

    def test_cursor_show_hide(self):
        assert strip_ansi("\x1b[?25h") == ""
        assert strip_ansi("\x1b[?25l") == ""




class TestStripAnsiCSIIntermediate:
    """CSI sequences with intermediate bytes (space, etc.)."""

    def test_cursor_shape(self):
        assert strip_ansi("\x1b[0 q") == ""
        assert strip_ansi("\x1b[2 q") == ""
        assert strip_ansi("\x1b[6 q") == ""


class TestStripAnsiOSC:
    """Operating System Command sequences."""

    def test_bel_terminator(self):
        assert strip_ansi("\x1b]0;title\x07") == ""


    def test_hyperlink_preserves_text(self):
        assert strip_ansi(
            "\x1b]8;;https://example.com\x1b\\click\x1b]8;;\x1b\\"
        ) == "click"


class TestStripAnsiDECPrivate:
    """DEC private / Fp escape sequences."""

    def test_save_restore_cursor(self):
        assert strip_ansi("\x1b7") == ""
        assert strip_ansi("\x1b8") == ""

    def test_keypad_modes(self):
        assert strip_ansi("\x1b=") == ""
        assert strip_ansi("\x1b>") == ""


class TestStripAnsiFe:
    """Fe (C1 as 7-bit) escape sequences."""



    def test_index_and_newline(self):
        assert strip_ansi("\x1bD") == ""
        assert strip_ansi("\x1bE") == ""


class TestStripAnsiNF:
    """nF (character set selection) sequences."""

    def test_charset_selection(self):
        assert strip_ansi("\x1b(A") == ""
        assert strip_ansi("\x1b(B") == ""
        assert strip_ansi("\x1b(0") == ""


class TestStripAnsiDCS:
    """Device Control String sequences."""

    def test_dcs(self):
        assert strip_ansi("\x1bP+q\x1b\\") == ""


class TestStripAnsi8BitC1:
    """8-bit C1 control characters."""

    def test_8bit_csi(self):
        assert strip_ansi("\x9b31m") == ""
        assert strip_ansi("\x9b38;2;255;0;0m") == ""

    def test_8bit_standalone(self):
        assert strip_ansi("\x9c") == ""
        assert strip_ansi("\x9d") == ""
        assert strip_ansi("\x90") == ""


class TestStripAnsiRealWorld:
    """Real-world contamination scenarios from bug reports."""

    def test_colored_shebang(self):
        """The original reported bug: shebang corrupted by color codes."""
        assert strip_ansi(
            "\x1b[32m#!/usr/bin/env python3\x1b[0m\nprint('hello')"
        ) == "#!/usr/bin/env python3\nprint('hello')"


    def test_ansi_mid_code(self):
        assert strip_ansi(
            "def foo(\x1b[33m):\x1b[0m\n    return 42"
        ) == "def foo():\n    return 42"


class TestStripAnsiPassthrough:
    """Clean content must pass through unmodified."""

    def test_plain_text(self):
        assert strip_ansi("normal text") == "normal text"

    def test_empty(self):
        assert strip_ansi("") == ""


    def test_square_brackets_in_code(self):
        """Array indexing must not be confused with CSI."""
        code = "arr[0] = arr[31]"
        assert strip_ansi(code) == code


class TestSanitizeDisplayText:
    """sanitize_display_text — escape sequences AND bare control chars.

    Port of the openai/codex#31494 bug class: stored/untrusted text
    replayed into a terminal UI (e.g. the /resume recap) must not be able
    to clear the screen, retitle the window, or corrupt adjacent output.
    """




    def test_empty(self):
        assert sanitize_display_text("") == ""

    def test_codex_31494_fixture(self):
        """The exact input shape from openai/codex#31494's test."""
        raw = "_count_r\x1b[13;2:3uows\tindent\n\x00two\x7f"
        assert sanitize_display_text(raw) == "_count_rows\tindent\ntwo"

    def test_mixed_escape_and_controls(self):
        raw = "hello \x1b[2J\x1b]0;pwned\x07 world \x9b31m red\x07"
        assert sanitize_display_text(raw) == "hello  world  red"
