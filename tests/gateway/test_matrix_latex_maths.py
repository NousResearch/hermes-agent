"""Outbound ``$$...$$`` becomes Element ``data-mx-maths`` markup (#106458), and no other dollars do."""

import re
from html.parser import HTMLParser

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.matrix.adapter import MatrixAdapter, _standalone_payloads


def _adapter() -> MatrixAdapter:
    return MatrixAdapter(PlatformConfig(
        enabled=True, token="syt_test_token",
        extra={"homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"}))


class _Shown(HTMLParser):
    """What a client shows of ``formatted_body``: all of its text, and each code element's."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.text, self.code, self._in_code = "", [], False
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "code":
            self._in_code = True
            self.code.append("")

    def handle_endtag(self, tag):
        self._in_code = self._in_code and tag != "code"

    def handle_data(self, data):
        self.text += data
        if self._in_code:
            self.code[-1] += data


def test_display_math_survives_sanitizer_with_escaped_tex():
    content = _adapter()._build_text_message_content("Wave: $$a<b$$ and $$ \\hat{H}\\Psi = E\\Psi $$")
    html = content["formatted_body"]
    assert '<div data-mx-maths="a&lt;b">a&lt;b</div>' in html
    assert '<div data-mx-maths="\\hat{H}\\Psi = E\\Psi">\\hat{H}\\Psi = E\\Psi</div>' in html
    assert "$" not in html
    # Plain-text fallback keeps the raw TeX for clients without the Labs feature.
    assert content["body"] == "Wave: $$a<b$$ and $$ \\hat{H}\\Psi = E\\Psi $$"


@pytest.mark.parametrize("text", [
    "Costs $5 or $10 today; HERMESTEX,7,HERMESTEXEND is not ours",
    "either $5, $10 or 20$, whichever",
    "it's in $HOME/$(id -u), or $(pwd) if unset",
])
def test_single_dollars_and_sentinel_collisions_pass_through_unchanged(text):
    html = _adapter()._markdown_to_html(text)
    assert _Shown(html).text == text
    assert "data-mx-maths" not in html


@pytest.mark.parametrize("text, code", [
    ("run `echo $$` then `kill $$` and `$A/$(b)`", ["echo $$", "kill $$", "$A/$(b)"]),
    ("~~~sh\necho $$ <b> $$\n~~~", ["echo $$ <b> $$\n"]),
    ("indented:\n\n    echo $$ & kill $$", ["echo $$ & kill $$\n"]),
    ("`$$ a $$` is code, $$a^2$$ is math", ["$$ a $$"]),
    ("<code>echo $$</code> then <code>kill $$</code>", ["echo $$", "kill $$"]),
    ("```$$ a $$\nb\n```", ["$$ a $$\nb"]),
])
def test_code_is_never_math(text, code):
    html = _adapter()._markdown_to_html(text)
    assert _Shown(html).code == code
    assert html.count("<div data-mx-maths=") == text.count("$$a^2$$")


@pytest.mark.asyncio
@pytest.mark.parametrize("command, max_length", [
    ('cp $(cat $D/src) "$(cat $D/dst)"', None),
    ('for f in "$SRC"/*; do\n  cp "$f" "$DST/$(basename "$f")"\ndone\necho $$ > pid; kill -0 $$', None),
    ("\n\n".join(f'cp "$A/$(cat $D/{i})" $$ *{i}* $$' for i in range(30)), 700),
], ids=["one-line", "multi-line", "split-over-messages"])
async def test_approval_prompt_shows_the_exact_command(command, max_length):
    sent = []

    class _Client:
        async def send_message_event(self, _room, _kind, content):
            sent.append(content)
            return f"$event{len(sent)}"

    adapter = _adapter()
    adapter._client = _Client()
    if max_length:
        adapter.max_message_length = max_length
    assert (await adapter.send_exec_approval("!room:example.org", command, "session")).success
    messages = [_Shown(content["formatted_body"]) for content in sent if "formatted_body" in content]
    assert len(messages) > 1 if max_length else len(messages) == 1
    # The prompt's own code spans (`/approve`) come after the command.
    shown = "\n".join(message.code[0] for message in messages if message.code)
    # Splitting can drop the blank lines at a cut.
    assert re.sub(r"\n+", "\n", shown).startswith(re.sub(r"\n+", "\n", command))


def test_code_split_over_messages_stays_code_in_the_standalone_sender():
    lines = [f'cp "$A/$(cat $D/{i})" $$ *{i}* $$ {"数学" * 9}' for i in range(300)] + ["(1/2)"]
    text = "```\n" + "\n\n".join(lines) + "\n```"
    # Its caller splits on characters first, so the sender can split a chunk that has a counter again.
    chunks = MatrixAdapter.truncate_message(text, 15000)
    payloads = [payload for chunk in chunks for payload in _standalone_payloads(chunk)]
    assert payloads[1]["body"].endswith("``` (1/2) (2/2)")
    code = "\n".join(code for payload in payloads for code in _Shown(payload["formatted_body"]).code)
    assert [line for line in code.split("\n") if line] == lines
