"""Matrix HTML sanitizer accepts the full spec-recommended tag set, safely.

Spec reference: https://spec.matrix.org/latest/client-server-api/#mroommessage-msgtypes
("The strongly suggested set of HTML tags to permit").
"""

from gateway.config import PlatformConfig
from plugins.platforms.matrix.adapter import MatrixAdapter
from plugins.platforms.matrix.adapter_html import _sanitize_matrix_html


def _adapter() -> MatrixAdapter:
    return MatrixAdapter(PlatformConfig(
        enabled=True, token="syt_test_token",
        extra={"homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"}))


def test_details_and_summary_pass_through():
    out = _sanitize_matrix_html(
        "<details><summary>More</summary><p>hidden <strong>text</strong></p></details>")
    assert out == "<details><summary>More</summary><p>hidden <strong>text</strong></p></details>"


def test_inline_spec_tags_pass_through():
    html = "<p><u>u</u> H<sub>2</sub>O x<sup>2</sup> <div>d</div> <span>s</span></p>"
    assert _sanitize_matrix_html(html) == html


def test_caption_passes_through():
    assert _sanitize_matrix_html("<caption>caption</caption>") == "<caption>caption</caption>"


def test_span_spoiler_attribute_is_kept_and_unknown_attributes_dropped():
    out = _sanitize_matrix_html(
        '<span onclick="evil()" data-mx-spoiler="reason">secret</span>')
    assert out == '<span data-mx-spoiler="reason">secret</span>'


def test_img_with_mxc_source_keeps_safe_attributes():
    out = _sanitize_matrix_html(
        '<img src="mxc://example.org/abc" alt="cat" title="t" onerror="evil()">')
    assert out == '<img src="mxc://example.org/abc" alt="cat" title="t">'


def test_img_without_mxc_source_is_dropped():
    assert _sanitize_matrix_html('<img src="https://evil.example/x.png" alt="x">') == ""
    assert _sanitize_matrix_html("<img>") == ""
    assert _sanitize_matrix_html('<img src="data:image/png;base64,AAA">') == ""
    # An alt/title containing " src=" must not satisfy the drop guard.
    assert _sanitize_matrix_html('<img alt="x src=y">') == ""
    assert _sanitize_matrix_html('<img title=" src=">') == ""
    assert _sanitize_matrix_html('<img data-mx-emoticon alt=" src=">') == ""


def test_img_emoticon_flag_is_kept_without_value():
    out = _sanitize_matrix_html('<img src="mxc://example.org/e" data-mx-emoticon>')
    assert out == '<img src="mxc://example.org/e" data-mx-emoticon>'


def test_img_keeps_small_plain_dimensions():
    out = _sanitize_matrix_html(
        '<img src="mxc://example.org/e" width="32" height="32" data-mx-emoticon>')
    assert out == '<img src="mxc://example.org/e" width="32" height="32" data-mx-emoticon>'
    out = _sanitize_matrix_html(
        '<img src="mxc://example.org/e" width="512" height="512">')
    assert out == '<img src="mxc://example.org/e" width="512" height="512">'


def test_img_rejects_non_plain_or_oversized_dimensions():
    for value in ["0", "-32", "32px", "abc", "513", "9999", "1.5"]:
        out = _sanitize_matrix_html(
            f'<img src="mxc://example.org/e" width="{value}" height="32">')
        assert out == '<img src="mxc://example.org/e" height="32">', value


def test_scripts_are_still_dropped():
    assert _sanitize_matrix_html("<script>alert(1)</script>") == ""
    out = _sanitize_matrix_html('<details><summary>x</summary><script>evil()</script>ok</details>')
    assert out == "<details><summary>x</summary>ok</details>"


def test_markdown_path_renders_new_inline_tags():
    html = _adapter()._markdown_to_html("<u>under</u> and H<sub>2</sub>O")
    assert "<u>under</u>" in html
    assert "H<sub>2</sub>O" in html
