"""Markdown link handling: ``strip_markdown`` drops a link target by default (SMS and IRC rely on it) and
``keep_link_targets=True`` leaves a bare http(s) URL for platforms whose data detection re-links it; every
chat formatter reads the same link labels."""
import re

import pytest

from gateway.platforms.helpers import strip_markdown
from gateway.platforms.whatsapp_common import WhatsAppBehaviorMixin
from plugins.platforms.google_chat.cards import format_message as google_chat_format
from plugins.platforms.irc.adapter import _MARKDOWN_RULES
from plugins.platforms.line.adapter import strip_markdown_preserving_urls
from plugins.platforms.matrix.adapter import MatrixAdapter
from plugins.platforms.slack.adapter import SlackAdapter
from plugins.platforms.sms.adapter import SmsAdapter


def test_keep_link_targets_keeps_http_urls_only() -> None:
    text = "see [Open it](https://example.com/i?x=1) or [mail](mailto:a@example.com)"
    assert strip_markdown(text) == "see Open it or mail"
    assert strip_markdown(text, keep_link_targets=True) == "see Open it\nhttps://example.com/i?x=1 or mail"


def test_bracketed_and_escaped_labels_are_links() -> None:
    """A label may hold one balanced ``[...]`` or escaped brackets (CommonMark); both used to stay raw."""
    text = "PR [[Fix] Harden tokens](https://e.com/1) cites [\\[16\\]](https://e.com/2)"
    assert strip_markdown(text) == "PR [Fix] Harden tokens cites [16]"
    assert strip_markdown(text, keep_link_targets=True) == (
        "PR [Fix] Harden tokens\nhttps://e.com/1 cites [16]\nhttps://e.com/2"
    )


def _irc(text: str) -> str:
    for pattern, repl in _MARKDOWN_RULES:
        text = re.sub(pattern, repl, text)
    return text


_FORMATTERS = {
    "slack": (lambda t: object.__new__(SlackAdapter).format_message(t), "<{url}|{label}>"),
    "whatsapp": (lambda t: object.__new__(WhatsAppBehaviorMixin).format_message(t), "{label} ({url})"),
    "google_chat": (google_chat_format, "<{url}|{label}>"),
    "line": (strip_markdown_preserving_urls, "{label} ({url})"),
    "irc": (_irc, "{label} ({url})"),
    "sms": (lambda t: object.__new__(SmsAdapter).format_message(t), "{label}"),
    "matrix": (MatrixAdapter._markdown_to_html_fallback, '<a href="{url}">{label}</a>'),
}


@pytest.mark.parametrize("platform", _FORMATTERS)
@pytest.mark.parametrize(("raw", "label"), [
    ("[Fix] Harden tokens", "[Fix] Harden tokens"), ("\\[16\\]", "[16]"), ("a" * 1500, "a" * 1500)])
def test_every_formatter_reads_bracketed_and_long_labels(platform, raw, label):
    fmt, shape = _FORMATTERS[platform]
    assert fmt(f"[{raw}](https://e.com/1)") == shape.format(label=label, url="https://e.com/1")


def test_matrix_does_not_ping_a_user_named_in_a_bracketed_label():
    text = "[[Fix] cc @bob:hs.org](https://e.com/1)"
    assert object.__new__(MatrixAdapter)._inject_outbound_mention_links(text) == text


def test_link_label_keeps_its_code_and_bold():
    """Code is stashed before the link around it, so restoring in stash order lost the code's text."""
    text = "[[Fix] `foo` fails](https://e.com/1)"
    assert google_chat_format("[[Fix] `foo` is **slow**](https://e.com/1)") == "<https://e.com/1|[Fix] `foo` is *slow*>"
    assert object.__new__(MatrixAdapter)._inject_outbound_mention_links(text) == text
    assert MatrixAdapter._markdown_to_html_fallback(text) == '<a href="https://e.com/1">[Fix] <code>foo</code> fails</a>'
