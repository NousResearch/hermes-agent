import asyncio

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import SendResult
from plugins.platforms.whatsapp.adapter import WhatsAppAdapter


@pytest.mark.parametrize(("question", "title"), [
    ('Append to **"Example"**?\n\n**Range:** `Sheet1!A1:N1`', 'Append to "Example"?\n\nRange: Sheet1!A1:N1'),
    ("## Open [Sheet](https://example.com/s)?", "Open Sheet (https://example.com/s)?"),
    ("Run `rm -rf build/*` and `ls *`?", "Run rm -rf build/* and ls *?"),
    ("Run:\n```rm\n-rf **/*.py\n```\nOK?", "Run:\n```rm\n-rf **/*.py\n```\nOK?"),
    ("Run ``echo `date` ``?", "Run ``echo `date` ``?"),
    ("find -name '**.pyc' -o -name '**.pyo'?", "find -name '**.pyc' -o -name '**.pyo'?"),
    ("Set exclude=**.git,dist** or (**) and (**)?", "Set exclude=**.git,dist** or (**) and (**)?"),
    ("Call handlers[cmd](arg)?", "Call handlers[cmd](arg)?"),
    ("Delete src/** and lib/**, *.py and *.txt, __init__.py?", "Delete src/** and lib/**, *.py and *.txt, __init__.py?"),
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
