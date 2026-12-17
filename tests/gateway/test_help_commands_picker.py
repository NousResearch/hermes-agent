"""Tests for the gateway /help inline command picker card (Telegram).

A bare Telegram /help opens a picker card whose entries are derived STRUCTURALLY from the
command registry / plugin table / skill table (never by parsing help text). Every other form
of /help, any non-Telegram platform, an adapter without the picker method, or a failed send
falls back to the text command list. Tapping a command re-dispatches it through the normal
gateway path with the ORIGINAL source preserved.
"""

import pytest

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


def _make_event(text="/help", platform=Platform.TELEGRAM, user_id="12345", chat_id="67890"):
    source = SessionSource(
        platform=platform, user_id=user_id, chat_id=chat_id, user_name="testuser", chat_type="dm",
    )
    return MessageEvent(text=text, source=source)


class _PickerAdapter:
    """Adapter whose *type* exposes ``send_commands_picker`` (the gate the handler checks via
    ``getattr(type(adapter), 'send_commands_picker', None)``)."""

    def __init__(self, success=True):
        self.calls = []
        self._success = success

    async def send_commands_picker(self, **kwargs):
        self.calls.append(kwargs)
        return SendResult(success=self._success, message_id="m1")


class _NoPickerAdapter:
    """Adapter with no commands-picker capability."""


def _make_runner(adapter=None):
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {}
    runner._delivery_adapter_for = lambda source: adapter
    runner._thread_metadata_for_source = lambda source, anchor=None: {}
    runner._reply_anchor_for_event = lambda event: None
    return runner


def _stub_catalog(monkeypatch):
    """Pin the structural catalog sources so the test asserts structure, not live environment."""
    monkeypatch.setattr("agent.skill_commands.get_skill_commands", lambda: {"/myskill": {"description": "A skill"}})
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_commands", dict)


@pytest.mark.asyncio
async def test_bare_help_telegram_sends_picker_and_suppresses_text(monkeypatch):
    _stub_catalog(monkeypatch)
    adapter = _PickerAdapter()
    runner = _make_runner(adapter)

    result = await runner._handle_help_command(_make_event("/help"))

    assert result is None  # the picker card is the reply; no text send
    assert len(adapter.calls) == 1
    call = adapter.calls[0]
    assert call["chat_id"] == "67890"
    commands = [c["command"] for c in call["commands"]]
    # Structural derivation: the core registry + skills, no leading slash, no help-text parsing.
    assert "help" in commands
    assert "myskill" in commands
    assert all("/" not in c for c in commands)
    assert all("description" in c for c in call["commands"])


@pytest.mark.asyncio
async def test_help_picker_callback_carries_prompt_authority(monkeypatch):
    _stub_catalog(monkeypatch)
    adapter = _PickerAdapter()
    runner = _make_runner(adapter)

    await runner._handle_help_command(_make_event("/help", user_id="12345"))

    callback = adapter.calls[0]["on_command_selected"]
    authority = getattr(callback, "prompt_authority", None)
    assert authority is not None
    assert authority["requester_id"] == "12345"


@pytest.mark.asyncio
async def test_help_picker_run_redispatches_with_original_source(monkeypatch):
    _stub_catalog(monkeypatch)
    adapter = _PickerAdapter()
    runner = _make_runner(adapter)
    event = _make_event("/help")

    await runner._handle_help_command(event)
    callback = adapter.calls[0]["on_command_selected"]

    seen = {}

    async def _fake_handle_message(turn):
        seen["turn"] = turn
        return "done"

    runner._handle_message = _fake_handle_message
    reply = await callback("67890", "status")

    assert reply == "done"
    turn = seen["turn"]
    assert turn.text == "/status"
    # The ORIGINAL source object is preserved (chat_type / thread / provenance intact).
    assert turn.source is event.source


@pytest.mark.asyncio
async def test_help_with_args_never_sends_picker(monkeypatch):
    _stub_catalog(monkeypatch)
    adapter = _PickerAdapter()
    runner = _make_runner(adapter)

    result = await runner._handle_help_command(_make_event("/help 3"))

    assert adapter.calls == []  # a page is the text listing
    assert result  # text fallback returned


@pytest.mark.asyncio
async def test_non_telegram_help_never_sends_picker(monkeypatch):
    _stub_catalog(monkeypatch)
    adapter = _PickerAdapter()
    runner = _make_runner(adapter)

    result = await runner._handle_help_command(_make_event("/help", platform=Platform.DISCORD))

    assert adapter.calls == []
    assert result  # text fallback returned


@pytest.mark.asyncio
async def test_adapter_without_picker_method_falls_back_to_text(monkeypatch):
    _stub_catalog(monkeypatch)
    runner = _make_runner(_NoPickerAdapter())

    result = await runner._handle_help_command(_make_event("/help"))

    assert result  # text fallback returned


@pytest.mark.asyncio
async def test_failed_picker_send_falls_back_to_text(monkeypatch):
    _stub_catalog(monkeypatch)
    runner = _make_runner(_PickerAdapter(success=False))

    result = await runner._handle_help_command(_make_event("/help"))

    assert result  # a failed send is not the reply; text is


@pytest.mark.asyncio
async def test_allowed_commands_restricts_catalog(monkeypatch):
    _stub_catalog(monkeypatch)
    adapter = _PickerAdapter()
    runner = _make_runner(adapter)
    runner._catalog_options = lambda event: {"allowed_commands": {"help"}}

    await runner._handle_help_command(_make_event("/help"))

    commands = [c["command"] for c in adapter.calls[0]["commands"]]
    assert commands == ["help"]  # a gated non-admin sees only what they may run
