import asyncio

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import SendResult
from plugins.platforms.whatsapp.adapter import WhatsAppAdapter


_EXACT = [
    "Run `rm -rf build/*` and `ls *`?",
    "echo `date` && echo `whoami`",
    "Run: x=`cat f`; rm $x",
    "Run ``echo `date` ``?",
    "Run:\n# rm -rf /\necho hi",
    "find . -name **foo** -o -name '**.pyc'",
    'ls **"a"** **b**',
    "rm **tmp**-old src/** *.py __init__.py",
    'python -c "x = f(**kwargs, a=b**)"',
    'echo "see [x](http://a.b)" > f',
    "Call handlers[cmd](arg)?",
    "Run:\n```rm\n**Range:** `x`\n```\nOK?",
    "Run:\n~~~\n**Range:** `x`\n~~~",
    "Run:\n```bash\n**Range:** `x`",
    "cat > f <<EOF\n**Range:** `x`\nEOF",
    "**a:**b",
    "echo **x:** y",
    'x=**"a"**.',
    "x\x00CODE0\x00 `real`",
]


@pytest.mark.parametrize(("question", "title"), [
    (
        'Append to **"Example"**.\n\n**Range:** `Sheet1!A1:N1`\n\nAllow? (required)',
        'Append to "Example".\n\nRange: Sheet1!A1:N1\n\nAllow? (required)',
    ),
    ("**Command:** `rm -rf build/*`", "Command: rm -rf build/*"),
    ("**Command:** echo `date`", "Command: echo `date`"),
    ("**Command:** `date` && `whoami`", "Command: `date` && `whoami`"),
    *((text, text) for text in _EXACT),
])
def test_clarify_poll_title_is_plain_text_that_keeps_commands_exact(tmp_path, monkeypatch, question, title):
    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={"session_path": str(tmp_path / "wa")}))
    posted = []

    async def bridge_ready():
        return None

    async def post(path, payload, **_kwargs):
        posted.append((path, payload))
        return SendResult(success=True, message_id="p1")

    monkeypatch.setattr(adapter, "_bridge_unavailable", bridge_ready)
    monkeypatch.setattr(adapter, "_post_bridge_message", post)

    result = asyncio.run(adapter.send_clarify("15551230000", question, ["Yes", "No"], "c1", "sk1"))

    assert result.success
    [(path, payload)] = posted
    assert path == "send-poll"
    assert payload["question"] == title
    assert payload["options"] == ["Yes", "No"]
