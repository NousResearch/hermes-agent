"""Paging tests for the Matrix model picker.

A reaction picker holds one keycap row (10 slots). Catalogs run far longer (ollama-cloud lists
32+ models), so the model picker pages: the arrows edit the card's message and rebind the same
keycap annotations to the next slice. Covers the page build, the arrow walk, and the rebound
selection committing the right model id.
"""

import asyncio
import sys
import types
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


# ---------------------------------------------------------------------------
# Stub mautrix so plugins.platforms.matrix.adapter imports without the SDK
# (mirrors tests/gateway/test_matrix_approval_reaction_fail_closed.py).
# ---------------------------------------------------------------------------

def _stub_mautrix():
    stub = types.ModuleType("mautrix")
    for sub in ("mautrix.types", "mautrix.client", "mautrix.client.api",
                "mautrix.errors", "mautrix.crypto", "mautrix.util",
                "mautrix.util.config"):
        sys.modules.setdefault(sub, types.ModuleType(sub))
    sys.modules.setdefault("mautrix", stub)
    m = sys.modules["mautrix.types"]

    class EventType:
        ROOM_MESSAGE = "m.room.message"
        REACTION = "m.reaction"
        ROOM_ENCRYPTED = "m.room.encrypted"
        ROOM_NAME = "m.room.name"

    class PaginationDirection:
        BACKWARD = "b"
        FORWARD = "f"

    class PresenceState:
        ONLINE = "online"
        OFFLINE = "offline"
        UNAVAILABLE = "unavailable"

    class RoomCreatePreset:
        PRIVATE = "private_chat"
        PUBLIC = "public_chat"
        TRUSTED_PRIVATE = "trusted_private_chat"

    class TrustState:
        UNVERIFIED = 0
        VERIFIED = 1

    for attr in ("ContentURI", "EventID", "RoomID", "SyncToken", "UserID"):
        setattr(m, attr, str)
    m.EventType = EventType
    m.PaginationDirection = PaginationDirection
    m.PresenceState = PresenceState
    m.RoomCreatePreset = RoomCreatePreset
    m.TrustState = TrustState


_stub_mautrix()

from plugins.platforms.matrix.adapter import (
    MatrixAdapter,
    _MATRIX_MODEL_PICKER_REACTIONS,
    _MATRIX_PAGE_NEXT,
    _MATRIX_PAGE_PREV,
    _MATRIX_PICKER_NEXT_REACTION,
    _MATRIX_PICKER_PREV_REACTION,
    _MatrixPickerPrompt,
)

ROOM = "!testroom:matrix.org"
USER = "@barry:proset.ai"


def _providers(count=32):
    return [{
        "slug": "ollama-cloud", "name": "Ollama Cloud", "is_current": True,
        "models": [f"model-{i:02d}" for i in range(1, count + 1)],
        "total_models": count, "model_labels": {},
    }]


def _adapter():
    adapter = object.__new__(MatrixAdapter)
    adapter._client = object()
    adapter._user_id = "@bot:proset.ai"
    adapter._allowed_user_ids = {USER}
    adapter._approval_require_sender = True
    adapter._approval_timeout_seconds = 600.0
    adapter._approval_prompts_by_event = {}
    adapter._approval_prompt_by_session = {}
    adapter._model_picker_prompts_by_event = {}
    adapter._choice_picker_prompts_by_event = {}
    adapter._processed_events = deque(maxlen=512)
    adapter._processed_events_set = set()
    adapter._redact_bot_model_picker_reactions = AsyncMock()
    adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="$picker-1"))
    adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True))
    adapter._send_reaction = AsyncMock(return_value="$reaction")
    adapter.redact_message = AsyncMock(return_value=True)
    return adapter


class TestModelPickerPaging:
    def test_catalog_past_one_row_pages_and_keeps_every_model(self, monkeypatch):
        monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "false")
        adapter = _adapter()
        on_selected = AsyncMock(return_value="switched")
        asyncio.run(adapter.send_model_picker(
            ROOM, _providers(32), "model-01", "ollama-cloud", "sess-1", on_selected))

        prompt = adapter._model_picker_prompts_by_event["$picker-1"]
        assert prompt.pages and len(prompt.pages) == 4  # 32 models / 10 keycaps, last page 2 rows
        page_rows = [rows for rows, _ in prompt.pages]
        assert sum(len(rows) for rows in page_rows) == 32
        assert list(prompt.pages[-1][0].values())[-1] == ("model-32", "ollama-cloud")
        # page 1 text names its own rows and the page counter
        assert "model-01" in prompt.pages[0][1] and "model-10" in prompt.pages[0][1]
        assert "model-11" not in prompt.pages[0][1]
        assert "Page 1 of 4" in prompt.pages[0][1]
        # the arrows ride alongside the keycaps, not in a row slot
        assert prompt.choices[_MATRIX_PICKER_NEXT_REACTION] == (_MATRIX_PAGE_NEXT, "")
        assert prompt.choices[_MATRIX_PICKER_PREV_REACTION] == (_MATRIX_PAGE_PREV, "")
        assert len(_MATRIX_MODEL_PICKER_REACTIONS) == 10

    def test_short_catalog_stays_one_page_without_arrows(self, monkeypatch):
        monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "false")
        adapter = _adapter()
        asyncio.run(adapter.send_model_picker(
            ROOM, _providers(4), "model-01", "ollama-cloud", "sess-1", AsyncMock()))
        prompt = adapter._model_picker_prompts_by_event["$picker-1"]
        assert prompt.pages is not None and len(prompt.pages) == 1
        assert _MATRIX_PICKER_NEXT_REACTION not in prompt.choices
        assert "Page 1 of 1" not in prompt.pages[0][1]

    def test_next_arrow_edits_the_card_and_rebinds_the_keys(self, monkeypatch):
        monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "false")
        adapter = _adapter()
        asyncio.run(adapter.send_model_picker(
            ROOM, _providers(32), "model-01", "ollama-cloud", "sess-1", AsyncMock()))
        prompt = adapter._model_picker_prompts_by_event["$picker-1"]

        handled = asyncio.run(adapter._handle_model_picker_reaction(
            ROOM, "$picker-1", _MATRIX_PICKER_NEXT_REACTION, USER))

        assert handled is True
        assert prompt.page_index == 1
        assert not prompt.resolved  # a page turn never spends the picker
        adapter.edit_message.assert_awaited_once()
        edited = adapter.edit_message.await_args.args[2]
        assert "model-11" in edited and "model-20" in edited and "Page 2 of 4" in edited
        # keycap 1 now means row 1 of page 2
        assert prompt.choices[_MATRIX_MODEL_PICKER_REACTIONS[0]] == ("model-11", "ollama-cloud")

    def test_prev_arrow_wraps_back_to_the_last_page(self, monkeypatch):
        monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "false")
        adapter = _adapter()
        asyncio.run(adapter.send_model_picker(
            ROOM, _providers(32), "model-01", "ollama-cloud", "sess-1", AsyncMock()))
        prompt = adapter._model_picker_prompts_by_event["$picker-1"]

        asyncio.run(adapter._handle_model_picker_reaction(
            ROOM, "$picker-1", _MATRIX_PICKER_PREV_REACTION, USER))

        assert prompt.page_index == 3  # wraps: 0 - 1 -> last page
        assert list(prompt.pages[3][0].values()) == [("model-31", "ollama-cloud"),
                                                     ("model-32", "ollama-cloud")]

    def test_row_tapped_on_a_later_page_commits_that_page_model(self, monkeypatch):
        monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "false")
        adapter = _adapter()
        on_selected = AsyncMock(return_value="switched")
        asyncio.run(adapter.send_model_picker(
            ROOM, _providers(32), "model-01", "ollama-cloud", "sess-1", on_selected))
        prompt = adapter._model_picker_prompts_by_event["$picker-1"]

        # walk to page 2 (models 11-20), then tap its 9th row (model-19)
        asyncio.run(adapter._handle_model_picker_reaction(
            ROOM, "$picker-1", _MATRIX_PICKER_NEXT_REACTION, USER))
        asyncio.run(adapter._handle_model_picker_reaction(
            ROOM, "$picker-1", _MATRIX_MODEL_PICKER_REACTIONS[8], USER))

        on_selected.assert_awaited_once_with(ROOM, "model-19", "ollama-cloud")
        assert prompt.resolved is True
        assert "$picker-1" not in adapter._model_picker_prompts_by_event

    def test_page_turn_redacts_the_users_arrow_tap(self, monkeypatch):
        """The arrow is a one-tap control: the user's own annotation is cleared after the page
        lands, so the next tap is a fresh press (an un-redacted annotation toggles off instead,
        costing two taps per page, and the homeserver rejects the duplicate annotation)."""
        monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "false")
        adapter = _adapter()
        redact = AsyncMock(return_value=True)
        adapter.redact_message = redact
        adapter._approval_reaction_map = {}  # the reaction walk visits the approval handler first
        asyncio.run(adapter.send_model_picker(
            ROOM, _providers(32), "model-01", "ollama-cloud", "sess-1", AsyncMock()))
        prompt = adapter._model_picker_prompts_by_event["$picker-1"]

        asyncio.run(adapter._on_reaction(SimpleNamespace(
            sender=USER, event_id="$tap-next", room_id=ROOM,
            content={"m.relates_to": {"event_id": "$picker-1", "key": _MATRIX_PICKER_NEXT_REACTION}})))

        assert prompt.page_index == 1
        redact.assert_awaited_once_with(ROOM, "$tap-next", "model picker page turn")

    def test_failed_page_edit_keeps_the_old_page_and_its_keycaps(self, monkeypatch):
        """A failed edit (rate limit, network) must not rebind the keycaps: the card still
        shows page 1, so keycap 1 must still commit model-01."""
        monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "false")
        adapter = _adapter()
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=False))
        redact = AsyncMock(return_value=True)
        adapter.redact_message = redact
        on_selected = AsyncMock(return_value="switched")
        asyncio.run(adapter.send_model_picker(
            ROOM, _providers(32), "model-01", "ollama-cloud", "sess-1", on_selected))
        prompt = adapter._model_picker_prompts_by_event["$picker-1"]

        handled = asyncio.run(adapter._handle_model_picker_reaction(
            ROOM, "$picker-1", _MATRIX_PICKER_NEXT_REACTION, USER, "$tap-next"))

        assert handled is True
        assert prompt.page_index == 0
        assert prompt.choices[_MATRIX_MODEL_PICKER_REACTIONS[0]] == ("model-01", "ollama-cloud")
        # nothing changed, so the tap is left in place for the user to retry
        redact.assert_not_awaited()

        asyncio.run(adapter._handle_model_picker_reaction(
            ROOM, "$picker-1", _MATRIX_MODEL_PICKER_REACTIONS[0], USER))
        on_selected.assert_awaited_once_with(ROOM, "model-01", "ollama-cloud")
