"""GFM strikethrough and task lists render in outbound Matrix HTML."""

from gateway.config import PlatformConfig
from plugins.platforms.matrix.adapter import MatrixAdapter, _standalone_payloads
from plugins.platforms.matrix.adapter_html import apply_task_list_checkboxes


def _adapter() -> MatrixAdapter:
    return MatrixAdapter(PlatformConfig(
        enabled=True, token="syt_test_token",
        extra={"homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"}))


def test_strikethrough_renders_del():
    assert "<del>gone</del>" in _adapter()._markdown_to_html("~~gone~~")


def test_strikethrough_combines_with_nested_emphasis():
    html = _adapter()._markdown_to_html("~~**bold** inside~~")
    assert "<del><strong>bold</strong> inside</del>" in html


def test_strikethrough_leaves_code_untouched():
    html = _adapter()._markdown_to_html("`~~inline~~`\n\n```\n~~fenced~~\n```")
    assert "<code>~~inline~~</code>" in html
    assert "<pre><code>~~fenced~~\n</code></pre>" in html
    assert "<del>" not in html


def test_task_list_checkboxes_render():
    html = _adapter()._markdown_to_html("- [ ] todo\n- [x] done\n- [X] also done")
    assert "<li>\u2610 todo</li>" in html
    assert "<li>\u2611 done</li>" in html
    assert "<li>\u2611 also done</li>" in html
    assert "[" not in html


def test_fallback_path_reaches_the_same_markup():
    html = _adapter()._markdown_to_html_fallback("- [ ] todo\n- [x] done")
    html = apply_task_list_checkboxes(html)
    assert "<li>\u2610 todo</li>" in html
    assert "<li>\u2611 done</li>" in html


def test_plain_text_with_brackets_is_untouched():
    text = "No formatting here \u2014 [ ] and [x] are not list markers"
    assert _adapter()._markdown_to_html(text) == text


def test_strikethrough_does_not_touch_urls():
    html = _adapter()._markdown_to_html("[x](https://e.com/~~a~~)")
    assert 'href="https://e.com/~~a~~"' in html
    assert "<del>" not in html


def test_strikethrough_does_not_touch_autolinks():
    html = _adapter()._markdown_to_html("<https://e.com/~~a~~>")
    assert "https://e.com/~~a~~" in html
    assert "<del>" not in html


def test_loose_task_lists_render_checkboxes():
    html = _adapter()._markdown_to_html("- [ ] a\n\n- [x] b")
    assert "\u2610 a" in html
    assert "\u2611 b" in html
    assert "[ ]" not in html and "[x]" not in html


def test_standalone_payloads_include_gfm_markup():
    payloads = _standalone_payloads("~~gone~~\n\n- [ ] todo")
    assert payloads[0]["format"] == "org.matrix.custom.html"
    body = payloads[0]["formatted_body"]
    assert "<del>gone</del>" in body
    assert "\u2610 todo" in body
