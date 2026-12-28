"""``strip_markdown`` link handling: the default drops a link target (SMS, IRC, Feishu, QQ rely on it);
``keep_link_targets=True`` leaves a bare http(s) URL for platforms whose data detection re-links it.
Whatever a surface does with Markdown, the address of a link reaches the reader unchanged."""
import pytest

from gateway.platforms.helpers import strip_markdown
from gateway.platforms.whatsapp_common import WhatsAppBehaviorMixin
from hermes_cli.cli_render import _strip_markdown_syntax
from plugins.platforms.irc.adapter import IRCAdapter


def test_keep_link_targets_keeps_http_urls_only() -> None:
    text = "see [Open it](https://example.com/i?x=1) or [mail](mailto:a@example.com)"
    assert strip_markdown(text) == "see Open it or mail"
    assert strip_markdown(text, keep_link_targets=True) == "see Open it\nhttps://example.com/i?x=1 or mail"


def _whatsapp(text: str) -> str:
    return WhatsAppBehaviorMixin().format_message(text)


SURFACES = [strip_markdown, IRCAdapter._strip_markdown, _whatsapp, _strip_markdown_syntax]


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
    assert IRCAdapter._strip_markdown(f"[src]({url})") == f"src ({url})"
    assert _whatsapp(f"[src]({url})") == f"src ({url})"
