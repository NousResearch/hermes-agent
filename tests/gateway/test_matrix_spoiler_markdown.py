"""``||text||`` spoilers become spec ``<span data-mx-spoiler>`` markup."""

from gateway.config import PlatformConfig
from plugins.platforms.matrix.adapter import MatrixAdapter, _standalone_payloads
from plugins.platforms.matrix.adapter_html import _sanitize_matrix_html


def _adapter() -> MatrixAdapter:
    return MatrixAdapter(PlatformConfig(
        enabled=True, token="syt_test_token",
        extra={"homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"}))


def test_spoiler_renders_span_with_attribute():
    html = _adapter()._markdown_to_html("the ending is ||Rosebud||")
    assert "<span data-mx-spoiler>Rosebud</span>" in html
    assert "||" not in html


def test_spoiler_content_is_html_escaped():
    html = _adapter()._markdown_to_html("||a < b & <img src=x>||")
    assert '<span data-mx-spoiler>a &lt; b &amp; &lt;img src=x&gt;</span>' in html
    assert "<img" not in html


def test_multiple_spoilers_and_text_between_them():
    html = _adapter()._markdown_to_html("||one|| mid ||two||")
    assert "<span data-mx-spoiler>one</span>" in html
    assert "<span data-mx-spoiler>two</span>" in html
    assert " mid " in html


def test_code_spans_and_fences_keep_literal_pipes():
    html = _adapter()._markdown_to_html("`||inline||`\n\n```\n||fenced||\n```")
    assert "<code>||inline||</code>" in html
    assert "<pre><code>||fenced||" in html
    assert "data-mx-spoiler" not in html


def test_unpaired_pipes_stay_literal():
    text = "a || b without a closer"
    assert _adapter()._markdown_to_html(text) == text


def test_spoiler_wrapping_does_not_produce_markup_in_link_targets():
    html = _adapter()._markdown_to_html("[text](https://example.org/||x||)")
    assert "data-mx-spoiler" not in html
    assert "||x||" in html


def test_tex_inside_spoiler_still_renders():
    html = _adapter()._markdown_to_html("||$a^2$||")
    assert '<span data-mx-spoiler><span data-mx-maths="a^2">a^2</span></span>' in html


def test_direct_sanitizer_call_accepts_token_store():
    # server-side guard: a token in text expands, a token in an attribute value does not.
    store = ["secret"]
    assert _sanitize_matrix_html("<p>HERMESSPOILER0HERMESSPOILEREND</p>", None, store) == (
        "<p><span data-mx-spoiler>secret</span></p>")
    out = _sanitize_matrix_html('<a href="https://x/&#124;&#124;secret&#124;&#124;">t</a>', None, store)
    assert "data-mx-spoiler" not in out


def test_standalone_sender_renders_spoilers():
    payloads = _standalone_payloads("the ending is ||Rosebud||")
    assert payloads[0]["format"] == "org.matrix.custom.html"
    assert "<span data-mx-spoiler>Rosebud</span>" in payloads[0]["formatted_body"]
