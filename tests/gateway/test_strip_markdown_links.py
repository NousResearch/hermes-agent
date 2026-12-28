"""Markdown link handling: ``strip_markdown`` drops a link target by default (the SMS plugin relies on it) and
``keep_link_targets=True`` leaves a bare http(s) URL for platforms whose data detection re-links it; every
chat formatter reads the same link labels. Whatever a surface does with Markdown, the address of a link
reaches the reader unchanged."""
import re

import pytest

from gateway.platforms.helpers import strip_markdown
from gateway.platforms.whatsapp_common import WhatsAppBehaviorMixin
from hermes_cli.cli_render import _strip_markdown_syntax
from plugins.platforms.google_chat.cards import format_message as google_chat_format
from plugins.platforms.line.adapter import strip_markdown_preserving_urls
from plugins.platforms.matrix.adapter import MatrixAdapter
from plugins.platforms.signal.signal_format import markdown_to_signal
from plugins.platforms.slack.adapter import SlackAdapter
from plugins.platforms.telegram.telegram_split import _strip_mdv2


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


_FORMATTERS = {
    "slack": (lambda t: object.__new__(SlackAdapter).format_message(t), "<{url}|{label}>"),
    "whatsapp": (lambda t: object.__new__(WhatsAppBehaviorMixin).format_message(t), "{label} ({url})"),
    "google_chat": (google_chat_format, "<{url}|{label}>"),
    "line": (strip_markdown_preserving_urls, "{label} ({url})"),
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


def _whatsapp(text: str) -> str:
    return WhatsAppBehaviorMixin().format_message(text)


SURFACES = [strip_markdown, _whatsapp, _strip_markdown_syntax]


@pytest.mark.parametrize("convert", SURFACES)
@pytest.mark.parametrize("url", [
    "https://github.com/psf/requests/blob/main/src/requests/__init__.py",
    "https://example.com/_next_/static/app.js?v=~~2~~&x=1",
    "HTTPS://example.com/s/_a-_b_-c_/end",
])
def test_an_address_keeps_every_character(convert, url) -> None:
    assert convert(f"See {url} and {url}, then reply.") == f"See {url} and {url}, then reply."
    code = "`" if convert is _whatsapp else ""
    assert convert(f"Open `{url}`.") == f"Open {code}{url}{code}."
    assert convert(f"A stray fence ```{url} here").replace("```", "") == f"A stray fence {url} here"
    # An underscore in one address never pairs with one in the next.
    doc = "https://docs.python.org/3/reference/datamodel.html#object."
    assert convert(f"{doc}__init__ and {doc}__repr__ ok") == f"{doc}__init__ and {doc}__repr__ ok"
    assert convert("https://e.com/_a then https://e.com/b_c_ ok") == "https://e.com/_a then https://e.com/b_c_ ok"


@pytest.mark.parametrize("convert", SURFACES)
def test_markdown_around_an_address_is_still_converted(convert) -> None:
    url = "https://e.com/__init__.py"
    bold, italic = ("*{}*", "_{}_") if convert is _whatsapp else ("{}", "{}")
    assert convert(f"**{url}** and __Docs: {url}__.") == f"{bold.format(url)} and {bold.format('Docs: ' + url)}."
    assert convert(f"|{url}|**x**|\n**{url}**はこちら") == f"|{url}|{bold.format('x')}|\n{bold.format(url)}はこちら"
    dunder = "https://docs.python.org/3/reference/datamodel.html#object.__init__"
    assert convert(f"__See {dunder} now__ and *{dunder}*") == f"{bold.format(f'See {dunder} now')} and {italic.format(dunder)}"
    assert convert(f"_see {url}_, *or {url}*") == f"{italic.format('see ' + url)}, {italic.format('or ' + url)}"


def test_a_labelled_link_keeps_its_address() -> None:
    url = "https://e.com/__init__.py"
    assert strip_markdown(f"[src]({url})", keep_link_targets=True) == f"src\n{url}"
    assert _whatsapp(f"[src]({url})") == f"src ({url})"


def test_signal_keeps_addresses_and_styles_the_text_around_them() -> None:
    url = "https://e.com/_next_/__init__.py?v=~~2~~&x=1"
    assert markdown_to_signal(f"See {url} and {url} ok") == (f"See {url} and {url} ok", [])
    text, styles = markdown_to_signal(f"{url} **bold** and __{url}__ `a_b`")
    assert text == f"{url} bold and {url} a_b"
    n = len(url)
    assert styles == [f"{n + 1}:4:BOLD", f"{n + 10}:{n}:BOLD", f"{2 * n + 11}:3:MONOSPACE"]


def test_telegram_plain_text_fallback_keeps_addresses() -> None:
    url = "https://e.com/_next_/__init__.py"
    escaped = url.replace("_", "\\_").replace(".", "\\.")
    assert _strip_mdv2(f"*bold* _it_ {escaped} ~old~") == f"bold it {url} old"
