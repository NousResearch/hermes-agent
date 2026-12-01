"""A hosted artifact upload's approval card in a chat: headed by the upload's own question, not "wants to
run a command", and its note labelled as how to answer rather than why a command was flagged. Every other
approval card keeps the command wording."""

import pytest

from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.base_exec_approval import (
    approval_card_copy,
    card_copy_for,
    ea_header_text,
    ea_reason_label_text,
)
from gateway.run_turn_runner import _with_card_copy
from gateway.run_turn_runner_approval_text import approval_text_prompt
from tools.hosted_artifacts import UPLOAD_KIND_CREATE, UPLOAD_KIND_UPDATE

SAVE = "Save this as a page you can share?"
NOTE = "Approve once, for this session, or always, or deny to stop it. Nothing is sent until you approve."
HEADLINE = "Hermes made a page you can open from anywhere and share when you're ready. (1 file, 2 KB)"


class _Chat(BasePlatformAdapter):
    """Concrete adapter that records the rendered approval card."""

    def __init__(self) -> None:
        self.prompts = []

    async def connect(self):  # pragma: no cover - unused
        pass

    async def disconnect(self):  # pragma: no cover - unused
        pass

    async def get_chat_info(self, chat_id):  # pragma: no cover - unused
        return {}

    async def send(self, chat_id, content, reply_to=None, metadata=None):  # pragma: no cover - unused
        return SendResult(success=True, message_id="m1")

    async def _send_exec_approval_prompt(self, prompt):
        self.prompts.append(prompt)
        return SendResult(success=True, message_id="card")


@pytest.mark.parametrize("kind", [UPLOAD_KIND_CREATE, UPLOAD_KIND_UPDATE])
def test_an_upload_is_headed_by_its_own_question(kind):
    assert card_copy_for({"kind": kind, "title": f"  {SAVE} "}) == (SAVE, "How to answer")


@pytest.mark.parametrize("data", [
    {"command": "rm -rf /tmp/x"},
    {"kind": "access", "title": "Allow this folder?"},
    {"kind": UPLOAD_KIND_CREATE},
    {"kind": UPLOAD_KIND_CREATE, "title": "   "},
    {"kind": UPLOAD_KIND_CREATE, "title": 3},
])
def test_everything_else_keeps_the_command_wording(data):
    assert card_copy_for(data) is None


@pytest.mark.asyncio
async def test_the_button_card_reads_as_an_upload_and_the_next_command_card_does_not():
    adapter = _Chat()
    copy = card_copy_for({"kind": UPLOAD_KIND_CREATE, "title": SAVE})

    await _with_card_copy(copy, lambda: adapter.send_exec_approval("c1", HEADLINE, "sk", description=NOTE,
                                                                   request_id="r1"))
    text = adapter.prompts[-1].text
    assert text.startswith(f"⚠️ {SAVE}") and f"How to answer: {NOTE}" in text and HEADLINE in text
    assert "run a command" not in text and "Why it was flagged" not in text

    await _with_card_copy(None, lambda: adapter.send_exec_approval("c1", "rm -rf /tmp/x", "sk",
                                                                   description="flagged", request_id="r2"))
    text = adapter.prompts[-1].text
    assert "run a command" in text and "Why it was flagged: flagged" in text and SAVE not in text


def test_the_plain_text_prompt_reads_as_an_upload_too():
    adapter = _Chat()
    with approval_card_copy((SAVE, "How to answer")):
        text = approval_text_prompt(adapter, "c1", "sk", "r1", HEADLINE, NOTE, "/")
    assert SAVE in text and f"How to answer: {NOTE}" in text and "run a command" not in text
    # Outside the block the accessors are back to the command wording.
    assert ea_header_text() == "Hermes wants to run a command that needs your OK"
    assert ea_reason_label_text() == "Why it was flagged"


def test_telegram_draws_the_upload_heading_in_its_own_markup():
    module = pytest.importorskip("plugins.platforms.telegram.adapter")
    adapter = object.__new__(module.TelegramAdapter)
    with approval_card_copy((SAVE, "How to answer")):
        assert adapter._EA_HEADER == f"⚠️ <b>{SAVE}</b>\n\n" and adapter._EA_REASON_LABEL == "How to answer: "
    assert "run a command" in adapter._EA_HEADER
