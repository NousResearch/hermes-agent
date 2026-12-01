"""A hosted artifact upload's approval card in a chat: headed by the upload's own question, not "wants to
run a command", and its note labelled as how to answer rather than why a command was flagged. Every other
approval card keeps the command wording."""

from types import SimpleNamespace

import pytest

from gateway import run_turn_runner_approval_settle as settle_mod
from gateway.platforms import base_exec_approval
from gateway.platforms.base import BasePlatformAdapter, ExecApprovalPrompt, SendResult
from gateway.platforms.base_exec_approval import (
    approval_card_copy,
    card_copy_for,
    current_card_copy,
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


UPLOAD_DATA = {"kind": UPLOAD_KIND_CREATE, "title": SAVE, "request_id": "r1", "description": NOTE}


def test_the_card_wording_knows_the_tools_upload_kinds():
    # Literals in the gateway (no import on every approval's path), pinned to the tool's constants.
    assert base_exec_approval._UPLOAD_KINDS == {UPLOAD_KIND_CREATE, UPLOAD_KIND_UPDATE}


@pytest.mark.parametrize("data", [None, "a string", ["a", "list"], {"kind": UPLOAD_KIND_CREATE, "title": None}])
def test_odd_approval_data_keeps_the_command_wording(data):
    assert card_copy_for(data) is None


def test_a_failing_catalog_keeps_the_command_wording_and_the_card_still_goes_out(monkeypatch):
    # The wording is cosmetic: a broken lookup must never stop the card (this runs for every approval).
    def broken(key, **_):
        raise RuntimeError("catalog unavailable")
    monkeypatch.setattr(base_exec_approval, "t", broken)
    assert card_copy_for(UPLOAD_DATA) is None


def test_a_long_title_is_capped():
    heading, _ = card_copy_for({"kind": UPLOAD_KIND_UPDATE, "title": "x" * 500})
    assert len(heading) == 120


@pytest.mark.asyncio
async def test_a_send_that_fails_leaves_no_upload_wording_behind():
    adapter = _Chat()

    async def failing():
        assert current_card_copy() == (SAVE, "How to answer")
        raise RuntimeError("platform down")

    with pytest.raises(RuntimeError):
        await _with_card_copy((SAVE, "How to answer"), failing)
    assert current_card_copy() is None
    await adapter.send_exec_approval("c1", "rm -rf /tmp/x", "sk", description="flagged", request_id="r2")
    assert "run a command" in adapter.prompts[-1].text and SAVE not in adapter.prompts[-1].text


def test_discord_drops_its_command_question_and_bash_fence_for_an_upload():
    module = pytest.importorskip("plugins.platforms.discord.adapter")
    adapter = object.__new__(module.DiscordAdapter)
    with approval_card_copy((SAVE, "How to answer")):
        assert adapter._EA_HEADER == f"⚠️ **{SAVE}**\n\n" and adapter._EA_CODE_OPEN == "```\n"
    assert "Requested command" in adapter._EA_HEADER and adapter._EA_CODE_OPEN == "```bash\n"


@pytest.mark.asyncio
async def test_slack_notification_line_names_the_upload():
    module = pytest.importorskip("plugins.platforms.slack.adapter")
    adapter = object.__new__(module.SlackAdapter)
    adapter._approval_resolved = {}
    built = []

    async def interactive(chat_id, metadata, build, label, **_):
        built.append(build())
        return SendResult(success=True, message_id="m1")

    adapter._send_interactive_prompt = interactive
    prompt = ExecApprovalPrompt(chat_id="c1", session_key="sk", text="card", actions=[("Deny", "deny", "danger")],
                                command=HEADLINE, description=NOTE, smart_denied=False)
    await _with_card_copy((SAVE, "How to answer"), lambda: adapter._send_exec_approval_prompt(prompt))
    assert built[-1][0] == f"⚠️ {SAVE}"
    await adapter._send_exec_approval_prompt(prompt)
    assert built[-1][0].startswith("⚠️ Command approval required")


class _Runner:
    def __init__(self):
        self.coros = []
        self._ctx = SimpleNamespace(session_key="telegram:1", _run_still_current=lambda: True)

    def _schedule(self, coro, label):
        self.coros.append(coro)


class _NoticeAdapter:
    def __init__(self):
        self.sent = []

    def max_message_length_for_chat(self, chat_id):
        return 4096

    def message_len_fn_for_chat(self, chat_id):
        return len

    async def edit_message(self, chat_id, message_id, content):
        self.sent.append(content)
        return SimpleNamespace(success=True)

    async def send(self, chat_id, content, metadata=None):
        self.sent.append(content)
        return SimpleNamespace(success=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("data, says, never", [
    (UPLOAD_DATA, "nothing was uploaded", ("command was NOT run", "How to answer", "Why it was flagged")),
    ({"request_id": "r1", "description": "flagged"}, "the command was NOT run", ("nothing was uploaded",)),
])
async def test_the_timed_out_notice_says_what_did_not_happen(monkeypatch, data, says, never):
    hooks = {}
    monkeypatch.setattr("tools.approval.register_gateway_settle", lambda sk, rid, fn: hooks.__setitem__(rid, fn))
    runner = _Runner()
    settle_mod.register_timeout_notice(runner, data, command=HEADLINE, card_message_id="card-1")
    hooks["r1"]("timeout")
    adapter = _NoticeAdapter()
    runner._ctx.__dict__.update(_status_adapter=adapter, _status_chat_id="c", _status_thread_metadata=None)
    await runner.coros[-1]
    text = adapter.sent[-1]
    assert says in text and HEADLINE in text and not any(n in text for n in never)


# ── The whole delivery path (TurnRunner._approval_notify_sync), driven like the runner's own tests ──

class _DeliveryAdapter:
    """A chat whose button card answers with *card*: a SendResult, or an exception to raise."""
    typed_command_prefix = "/"

    def __init__(self, card, *, text_fails: bool = False) -> None:
        self._card, self._text_fails = card, text_fails
        self.copies, self.text_sends = [], []

    def pause_typing_for_chat(self, chat_id):
        return None

    def resume_typing_for_chat(self, chat_id):
        return None

    async def send_exec_approval(self, **_):
        self.copies.append(current_card_copy())
        if isinstance(self._card, Exception):
            raise self._card
        return self._card

    async def send(self, chat_id, message, **_):
        if self._text_fails:
            raise RuntimeError("chat down")
        self.text_sends.append(message)
        return SendResult(success=True, message_id="m1")


def _deliver(adapter, data):
    import asyncio

    from gateway.run_turn_runner import TurnRunner

    ctx = SimpleNamespace(_status_adapter=adapter, _status_chat_id="C1", _status_thread_metadata={},
                          _session_key="sk1", session_key="sk1",
                          source=SimpleNamespace(chat_id="C1", platform="telegram", session_key="sk1"))
    runner = TurnRunner(SimpleNamespace(), ctx)
    runner._schedule = lambda coro, _label: SimpleNamespace(result=lambda timeout=None, r=asyncio.run(coro): r)
    runner._close_native_stream_boundary = lambda _why: None
    runner._approval_notify_sync(dict(data))


UPLOAD_REQUEST = {"command": HEADLINE, "description": NOTE, "title": SAVE, "kind": UPLOAD_KIND_CREATE}
COMMAND_REQUEST = {"command": "rm -rf /tmp/x", "description": "flagged"}


def test_a_delivered_upload_card_is_drawn_with_its_wording_and_nothing_leaks():
    adapter = _DeliveryAdapter(SendResult(success=True, message_id="card"))
    _deliver(adapter, UPLOAD_REQUEST)
    _deliver(adapter, COMMAND_REQUEST)
    assert adapter.copies == [(SAVE, "How to answer"), None] and adapter.text_sends == []
    assert current_card_copy() is None


@pytest.mark.parametrize("card", [SendResult(success=False, error="slack 500"), RuntimeError("adapter bug")])
def test_a_card_that_fails_still_reaches_the_user_as_text(card):
    adapter = _DeliveryAdapter(card)
    _deliver(adapter, UPLOAD_REQUEST)
    [text] = adapter.text_sends
    assert SAVE in text and f"How to answer: {NOTE}" in text and "/approve" in text and HEADLINE in text
    assert current_card_copy() is None


def test_when_nothing_can_be_delivered_an_upload_fails_exactly_like_a_command():
    # Card and text both fail: the notify raises, which _await_gateway_decision turns into "not
    # delivered" (fail-closed: nothing is uploaded) instead of leaving the agent waiting. Same as a command.
    outcomes = []
    for data in (UPLOAD_REQUEST, COMMAND_REQUEST):
        try:
            _deliver(_DeliveryAdapter(RuntimeError("adapter bug"), text_fails=True), data)
            outcomes.append(None)
        except Exception as exc:  # comparing the two paths' outcome, whatever it is
            outcomes.append(type(exc))
    assert outcomes[0] == outcomes[1]
    assert current_card_copy() is None
