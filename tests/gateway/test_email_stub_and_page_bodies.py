"""A newsletter, bank or shop mail reaches the agent as its text; what a person typed is never touched."""
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import pytest

from plugins.platforms.email.adapter import _extract_text_body

NEWS = "<p>The new office opens on 4 January at 12 Dock Street.</p><p>Parking is free for the first month, and the canteen is open.</p>"
NEWS_TEXT = "The new office opens on 4 January at 12 Dock Street.\n\nParking is free for the first month, and the canteen is open."
URL = "https://news.example/1"


def _alternative(plain, html):
    msg = MIMEMultipart("alternative")
    msg.attach(MIMEText(plain, "plain", "utf-8"))
    msg.attach(MIMEText(html, "html", "utf-8"))
    return msg


@pytest.mark.parametrize(("stub", "shown", "typed"), [
    (f"View this email in your browser: {URL}", "", "yes"),
    (f"Ver en el navegador {URL}", f'<a href="{URL}">Ver en el navegador</a>', f"Open {URL} in my browser"),
    ("Your mail program does not support HTML.", "", "/stop"),
    (f"在浏览器中查看此邮件: {URL}", "", f"2\n\n[cid:logo.png]<{URL}>"),
])
def test_stub_gains_the_html_text_and_a_typed_reply_does_not(stub, shown, typed):
    body = _extract_text_body(_alternative(stub, shown + NEWS))
    assert body.startswith(stub) and body.endswith(NEWS_TEXT)

    # The quoted mail is another person's: its text must never follow the reply as if the sender had written it.
    words = typed.partition("\n")[0]
    history = f'{NEWS}<a href="{URL}">View online</a>'
    for quoted in (f"<blockquote>{history}</blockquote>", f'<div id="divRplyFwdMsg"><hr>From: Pat</div>{history}',
                   f'<div style="border:none;border-top:solid #E1E1E1 1.0pt">Von: Pat</div>{history}',
                   f"<div>Am 28.12.2026 um 10:00 schrieb Pat:</div><div>{history}</div>"):
        for plain in (typed, f"{typed}\n\n> {NEWS_TEXT[:54]}\n> View online <{URL}>", stub):
            assert _extract_text_body(_alternative(plain, f"<p>{words}</p>{quoted}")) == plain


@pytest.mark.parametrize("subtype", ["plain", "html"])
def test_html_page_arrives_without_its_code(subtype):
    page = ("<!DOCTYPE html><html><head><title>News</title><style>p > a{color:red}</style><script>if (a > 1) b()</script></head>"
            f"<body><!-- note > --><!--[if !mso]><!-->{NEWS}<!--<![endif]--></body></html>\n")
    assert _extract_text_body(MIMEText(page, subtype)) == NEWS_TEXT
    question = page + "\nWhy is the title not centred?"
    assert _extract_text_body(MIMEText(question, "plain")) == question
