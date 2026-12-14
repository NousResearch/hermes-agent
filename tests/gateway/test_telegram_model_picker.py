"""Tests for Telegram model picker thread fallback."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import ParseMode, TelegramAdapter


def _make_adapter():
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token"))
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    return adapter


class TestTelegramModelPicker:
    @pytest.mark.asyncio
    async def test_send_model_picker_escapes_dynamic_provider_label(self):
        adapter = _make_adapter()
        sent = {}

        async def mock_send_message(**kwargs):
            sent.update(kwargs)
            return SimpleNamespace(message_id=101)

        adapter._bot.send_message = AsyncMock(side_effect=mock_send_message)

        result = await adapter.send_model_picker(
            chat_id="12345",
            providers=[
                {
                    "slug": "provider_one",
                    "name": "Provider One",
                    "total_models": 1,
                    "is_current": True,
                }
            ],
            current_model="model_1",
            current_provider="provider_one",
            session_key="s",
            on_model_selected=AsyncMock(),
            metadata={"thread_id": "99999"},
        )

        assert result.success is True
        assert "MARKDOWN_V2" in repr(sent["parse_mode"])
        assert "provider\\_one" in sent["text"]
        assert "`model_1`" in sent["text"]

    @pytest.mark.asyncio
    async def test_back_button_escapes_dynamic_provider_label(self):
        adapter = _make_adapter()
        adapter._model_picker_state["12345:42"] = {
            "providers": [
                {
                    "slug": "provider_one",
                    "name": "Provider One",
                    "total_models": 1,
                    "is_current": True,
                }
            ],
            "current_model": "model_1",
            "current_provider": "provider_one",
            "session_key": "s",
            "on_model_selected": AsyncMock(),
            "msg_id": 42,
        }

        query = AsyncMock()
        query.data = "mb"
        query.message = SimpleNamespace(
            chat_id=12345, message_id=42, message_thread_id=None
        )
        query.from_user = MagicMock()
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        await adapter._handle_model_picker_callback(query, "mb", "12345")

        edit_kwargs = query.edit_message_text.call_args[1]
        assert "MARKDOWN_V2" in repr(edit_kwargs["parse_mode"])
        assert "provider\\_one" in edit_kwargs["text"]
        assert "`model_1`" in edit_kwargs["text"]

    @pytest.mark.asyncio
    async def test_model_selected_edits_message_on_success(self):
        """Regression: the mm: (model selected → switch) success path must
        edit the picker message to show the confirmation and remove the
        buttons.  An earlier revision of this PR over-indented the
        edit_message_text block so it lived inside the except branch and
        only fired when the callback raised."""
        adapter = _make_adapter()
        callback = AsyncMock(return_value="Switched to `gpt-5`")
        adapter._model_picker_state["12345:42"] = {
            "providers": [
                {
                    "slug": "openai",
                    "name": "OpenAI",
                    "total_models": 1,
                    "is_current": True,
                }
            ],
            "current_model": "model_1",
            "current_provider": "openai",
            "session_key": "s",
            "on_model_selected": callback,
            "selected_provider": "openai",
            "model_list": ["gpt-5"],
            "msg_id": 42,
        }

        query = AsyncMock()
        query.data = "mm:0"
        query.message = SimpleNamespace(
            chat_id=12345, message_id=42, message_thread_id=None
        )
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        await adapter._handle_model_picker_callback(query, "mm:0", "12345")

        callback.assert_awaited_once()
        query.edit_message_text.assert_awaited()
        edit_kwargs = query.edit_message_text.call_args[1]
        assert "MARKDOWN_V2" in repr(edit_kwargs["parse_mode"])
        assert "`gpt-5`" in edit_kwargs["text"]
        assert "12345:42" not in adapter._model_picker_state

    @pytest.mark.parametrize(
        ("callback_message_id", "callback_thread_id"),
        [
            (99, 111),
            (42, 222),
        ],
    )
    @pytest.mark.asyncio
    async def test_model_picker_rejects_stale_message_or_thread_callback(
        self,
        callback_message_id,
        callback_thread_id,
        monkeypatch,
    ):
        adapter = _make_adapter()
        callback = AsyncMock(return_value="Switched to `gemini-3.5-flash`")
        monkeypatch.setattr(
            "hermes_cli.model_cost_guard.expensive_model_warning",
            lambda *_args, **_kwargs: None,
        )

        async def mock_send_message(**kwargs):
            return SimpleNamespace(message_id=42)

        adapter._bot.send_message = AsyncMock(side_effect=mock_send_message)

        result = await adapter.send_model_picker(
            chat_id="12345",
            providers=[
                {
                    "slug": "gemini",
                    "name": "Google",
                    "models": ["gemini-3.5-flash"],
                    "total_models": 1,
                }
            ],
            current_model="gpt-5.5",
            current_provider="openai-codex",
            session_key="agent:main:telegram:dm:12345:111",
            on_model_selected=callback,
            metadata={"thread_id": "111"},
        )
        assert result.success is True

        state = next(iter(adapter._model_picker_state.values()))
        state["selected_provider"] = "gemini"
        state["model_list"] = ["gemini-3.5-flash"]

        query = AsyncMock()
        query.data = "mm:0"
        query.message = SimpleNamespace(
            chat_id=12345,
            message_id=callback_message_id,
            message_thread_id=callback_thread_id,
        )
        query.from_user = SimpleNamespace(first_name="Sam")
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        await adapter._handle_model_picker_callback(query, "mm:0", "12345")

        callback.assert_not_awaited()
        query.edit_message_text.assert_not_awaited()
        query.answer.assert_awaited()

    @pytest.mark.asyncio
    async def test_provider_group_folds_and_drills_down(self, monkeypatch):
        """A provider family (e.g. MiniMax) collapses to one mpg: button at
        the top level; tapping it expands to its authenticated members as
        mp: buttons. A group reduced to a single authenticated member shows
        no submenu (direct mp: button).

        Inspects callback_data by recording every InlineKeyboardButton built,
        which is robust to whether `telegram` is the real SDK or the module
        mock (the SDK markup objects don't expose a plain iterable under the
        mock)."""
        import plugins.platforms.telegram.adapter as tg

        built: list = []

        class _RecordingButton:
            def __init__(self, text, callback_data=None, **kw):
                self.text = text
                self.callback_data = callback_data
                built.append(callback_data)

        class _RecordingMarkup:
            def __init__(self, rows):
                self.inline_keyboard = rows

        monkeypatch.setattr(tg, "InlineKeyboardButton", _RecordingButton)
        monkeypatch.setattr(tg, "InlineKeyboardMarkup", _RecordingMarkup)

        adapter = _make_adapter()

        async def mock_send_message(**kwargs):
            return SimpleNamespace(message_id=101)

        adapter._bot.send_message = AsyncMock(side_effect=mock_send_message)

        providers = [
            {"slug": "minimax", "name": "MiniMax", "total_models": 2},
            {"slug": "minimax-cn", "name": "MiniMax (China)", "total_models": 3},
            {"slug": "xai", "name": "xAI", "total_models": 1},
        ]

        await adapter.send_model_picker(
            chat_id="12345",
            providers=providers,
            current_model="m",
            current_provider="minimax",
            session_key="s",
            on_model_selected=AsyncMock(),
            metadata=None,
        )

        assert "mpg:minimax" in built
        assert "mp:xai" in built
        assert "mp:minimax" not in built
        assert "mp:minimax-cn" not in built

        built.clear()
        query = AsyncMock()
        query.message = SimpleNamespace(
            chat_id=12345, message_id=101, message_thread_id=None
        )
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        await adapter._handle_model_picker_callback(query, "mpg:minimax", "12345")

        assert "mp:minimax" in built
        assert "mp:minimax-cn" in built
        assert "mb" in built

    @pytest.mark.asyncio
    async def test_provider_picker_paginates_past_first_ten(self, monkeypatch):
        import plugins.platforms.telegram.adapter as tg

        class _RecordingButton:
            def __init__(self, text, callback_data=None, **kw):
                self.text = text
                self.callback_data = callback_data

        class _RecordingMarkup:
            def __init__(self, rows):
                self.inline_keyboard = rows

        monkeypatch.setattr(tg, "InlineKeyboardButton", _RecordingButton)
        monkeypatch.setattr(tg, "InlineKeyboardMarkup", _RecordingMarkup)

        adapter = _make_adapter()
        sent = {}

        async def mock_send_message(**kwargs):
            sent.update(kwargs)
            return SimpleNamespace(message_id=101)

        adapter._bot.send_message = AsyncMock(side_effect=mock_send_message)

        providers = [
            {"slug": f"provider-{i}", "name": f"Provider {i}", "total_models": 1}
            for i in range(10)
        ]
        providers.append(
            {
                "slug": "zai",
                "name": "Z.AI / GLM",
                "models": ["glm-5.2"],
                "total_models": 1,
            }
        )

        await adapter.send_model_picker(
            chat_id="12345",
            providers=providers,
            current_model="model_1",
            current_provider="provider-0",
            session_key="s",
            on_model_selected=AsyncMock(),
            metadata=None,
        )

        def _callbacks(markup):
            return [
                button.callback_data for row in markup.inline_keyboard for button in row
            ]

        first_page = _callbacks(sent["reply_markup"])
        assert "mp:zai" not in first_page
        assert "mpv:1" in first_page

        query = AsyncMock()
        query.message = SimpleNamespace(
            chat_id=12345, message_id=101, message_thread_id=None
        )
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        await adapter._handle_model_picker_callback(query, "mpv:1", "12345")

        second_page = _callbacks(query.edit_message_text.call_args[1]["reply_markup"])
        assert "mp:zai" in second_page
        assert "mpv:0" in second_page

        await adapter._handle_model_picker_callback(query, "mp:zai", "12345")
        assert adapter._model_picker_state["12345:101"]["selected_provider"] == "zai"

        await adapter._handle_model_picker_callback(query, "mb", "12345")
        back_page = _callbacks(query.edit_message_text.call_args[1]["reply_markup"])
        assert "mp:zai" in back_page

    @pytest.mark.asyncio
    async def test_expensive_model_requires_confirmation(self, monkeypatch):
        adapter = _make_adapter()
        callback = AsyncMock(return_value="Switched to `openai/gpt-5.5-pro`")
        adapter._model_picker_state["12345:42"] = {
            "providers": [
                {
                    "slug": "openrouter",
                    "name": "OpenRouter",
                    "total_models": 1,
                    "is_current": True,
                }
            ],
            "current_model": "model_1",
            "current_provider": "openrouter",
            "session_key": "s",
            "on_model_selected": callback,
            "selected_provider": "openrouter",
            "model_list": ["openai/gpt-5.5-pro"],
            "msg_id": 42,
        }
        monkeypatch.setattr(
            "hermes_cli.model_selection_guards.combined_selection_warning",
            lambda *_args, **_kwargs: SimpleNamespace(
                title="EXPENSIVE MODEL WARNING",
                message="Did you mean to select openai/gpt-5.5?",
            ),
        )

        query = AsyncMock()
        query.message = SimpleNamespace(
            chat_id=12345, message_id=42, message_thread_id=None
        )
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        await adapter._handle_model_picker_callback(query, "mm:0", "12345")

        callback.assert_not_awaited()
        assert "12345:42" in adapter._model_picker_state
        first_edit = query.edit_message_text.call_args[1]
        assert "EXPENSIVE MODEL WARNING" in first_edit["text"]
        assert first_edit["reply_markup"] is not None

        await adapter._handle_model_picker_callback(query, "mc:0", "12345")

        callback.assert_awaited_once_with("12345", "openai/gpt-5.5-pro", "openrouter")
        assert "12345:42" not in adapter._model_picker_state

    @pytest.mark.asyncio
    async def test_retries_without_thread_when_thread_not_found(self):
        adapter = _make_adapter()
        providers = [
            {"slug": "openai", "name": "OpenAI", "total_models": 2, "is_current": True}
        ]
        call_log = []

        class FakeBadRequest(Exception):
            pass

        async def mock_send_message(**kwargs):
            call_log.append(dict(kwargs))
            if kwargs.get("message_thread_id") is not None:
                raise FakeBadRequest("Message thread not found")
            return SimpleNamespace(message_id=99, message_thread_id=None)

        adapter._bot.send_message = AsyncMock(side_effect=mock_send_message)

        result = await adapter.send_model_picker(
            chat_id="12345",
            providers=providers,
            current_model="gpt-5",
            current_provider="openai",
            session_key="s",
            on_model_selected=AsyncMock(),
            metadata={"thread_id": "99999"},
        )

        assert result.success is True
        assert len(call_log) == 2
        assert call_log[0]["message_thread_id"] == 99999
        assert (
            "message_thread_id" not in call_log[1]
            or call_log[1]["message_thread_id"] is None
        )

        query = AsyncMock()
        query.message = SimpleNamespace(
            chat_id=12345,
            message_id=99,
            message_thread_id=None,
        )
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        await adapter._handle_model_picker_callback(query, "mx", "12345")

        # Cancelling now goes through _edit_result_text: MarkdownV2-formatted, keyboard removed.
        query.edit_message_text.assert_awaited_once_with(
            text=adapter.format_message("Model selection cancelled."),
            parse_mode=ParseMode.MARKDOWN_V2,
            reply_markup=None,
        )
        assert "12345:99" not in adapter._model_picker_state

    @pytest.mark.asyncio
    async def test_matching_message_and_thread_callback_switches_model(
        self, monkeypatch
    ):
        """A callback on the sent message in topic 222 switches that picker only."""
        adapter = _make_adapter()
        callback = AsyncMock(return_value="Switched to `gemini-3.5-flash`")
        monkeypatch.setattr(
            "hermes_cli.model_cost_guard.expensive_model_warning",
            lambda *_args, **_kwargs: None,
        )

        async def mock_send_message(**kwargs):
            return SimpleNamespace(message_id=42)

        adapter._bot.send_message = AsyncMock(side_effect=mock_send_message)

        result = await adapter.send_model_picker(
            chat_id="12345",
            providers=[
                {
                    "slug": "gemini",
                    "name": "Google",
                    "models": ["gemini-3.5-flash"],
                    "total_models": 1,
                }
            ],
            current_model="gpt-5.5",
            current_provider="openai-codex",
            session_key="agent:main:telegram:group:12345:222",
            on_model_selected=callback,
            metadata={"thread_id": "222"},
        )
        assert result.success is True

        # The message-keyed entry carries the real thread; confirm the guard
        # is actually exercised against a truthy thread (not General -> None).
        state = adapter._model_picker_state["12345:42"]
        assert state["thread_id"] == "222"
        state["selected_provider"] = "gemini"
        state["model_list"] = ["gemini-3.5-flash"]

        query = AsyncMock()
        query.data = "mm:0"
        query.message = SimpleNamespace(
            chat_id=12345,
            message_id=42,
            message_thread_id=222,
        )
        query.from_user = SimpleNamespace(first_name="Sam")
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        await adapter._handle_model_picker_callback(query, "mm:0", "12345")

        callback.assert_awaited_once_with("12345", "gemini-3.5-flash", "gemini")
        query.edit_message_text.assert_awaited()
        edit_kwargs = query.edit_message_text.call_args[1]
        assert "`gemini-3.5-flash`" in edit_kwargs["text"]
        assert "12345:42" not in adapter._model_picker_state

    @pytest.mark.asyncio
    async def test_two_concurrent_pickers_resolve_by_message_key(self, monkeypatch):
        """Selecting an older live picker must leave the newer picker untouched."""
        adapter = _make_adapter()
        callback_a = AsyncMock(return_value="Switched to `model-a`")
        callback_b = AsyncMock(return_value="Switched to `model-b`")
        monkeypatch.setattr(
            "hermes_cli.model_cost_guard.expensive_model_warning",
            lambda *_args, **_kwargs: None,
        )

        message_ids = iter([10, 20])

        async def mock_send_message(**kwargs):
            return SimpleNamespace(message_id=next(message_ids))

        adapter._bot.send_message = AsyncMock(side_effect=mock_send_message)

        # Picker A (msg 10).
        result_a = await adapter.send_model_picker(
            chat_id="12345",
            providers=[
                {
                    "slug": "prov_a",
                    "name": "ProvA",
                    "models": ["model-a"],
                    "total_models": 1,
                }
            ],
            current_model="cur",
            current_provider="prov_a",
            session_key="s-a",
            on_model_selected=callback_a,
            metadata=None,
        )
        assert result_a.success is True

        # Picker B has independent message-scoped state.
        result_b = await adapter.send_model_picker(
            chat_id="12345",
            providers=[
                {
                    "slug": "prov_b",
                    "name": "ProvB",
                    "models": ["model-b"],
                    "total_models": 1,
                }
            ],
            current_model="cur",
            current_provider="prov_b",
            session_key="s-b",
            on_model_selected=callback_b,
            metadata=None,
        )
        assert result_b.success is True

        # Both message-keyed entries coexist without a chat-wide fallback.
        assert "12345:10" in adapter._model_picker_state
        assert "12345:20" in adapter._model_picker_state

        state_a = adapter._model_picker_state["12345:10"]
        state_a["selected_provider"] = "prov_a"
        state_a["model_list"] = ["model-a"]

        # Callback fired on the OLD picker (msg 10).
        query = AsyncMock()
        query.data = "mm:0"
        query.message = SimpleNamespace(
            chat_id=12345,
            message_id=10,
            message_thread_id=None,
        )
        query.from_user = SimpleNamespace(first_name="Sam")
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        await adapter._handle_model_picker_callback(query, "mm:0", "12345")

        # A resolves via its own message key and switches; B is never invoked.
        callback_a.assert_awaited_once_with("12345", "model-a", "prov_a")
        callback_b.assert_not_awaited()
        edit_kwargs = query.edit_message_text.call_args[1]
        assert "`model-a`" in edit_kwargs["text"]

        # A's message-keyed entry is cleared; B's picker remains live and intact.
        assert "12345:10" not in adapter._model_picker_state
        assert "12345:20" in adapter._model_picker_state

    @pytest.mark.asyncio
    async def test_abandoned_picker_state_is_bounded(self):
        adapter = _make_adapter()
        adapter._MODEL_PICKER_STATE_MAX = 2
        message_ids = iter([10, 20, 30])

        async def mock_send_message(**kwargs):
            return SimpleNamespace(message_id=next(message_ids))

        adapter._bot.send_message = AsyncMock(side_effect=mock_send_message)
        providers = [{"slug": "openai", "name": "OpenAI", "total_models": 1}]

        for index in range(3):
            result = await adapter.send_model_picker(
                chat_id="12345",
                providers=providers,
                current_model="gpt-5",
                current_provider="openai",
                session_key=f"session-{index}",
                on_model_selected=AsyncMock(),
                metadata=None,
            )
            assert result.success is True

        assert "12345:10" not in adapter._model_picker_state
        assert "12345:20" in adapter._model_picker_state
        assert "12345:30" in adapter._model_picker_state
        expired = AsyncMock()
        expired.message = SimpleNamespace(message_id=10, message_thread_id=None)
        await adapter._handle_model_picker_callback(expired, "mx", "12345")
        expired.edit_message_text.assert_not_awaited()
        assert "expired" in expired.answer.call_args.kwargs["text"].lower()

    def test_non_scalar_message_ids_never_resolve_a_picker(self):
        """A callback whose message id is not a scalar (mock objects, floats, bools) cannot name a
        picker: the lookup answers with no state instead of stringifying junk into a key."""
        adapter = _make_adapter()
        adapter._model_picker_state["12345:42"] = {"msg_id": 42, "thread_id": None}
        for bad in (True, 1.5, object()):
            message = SimpleNamespace(chat_id=12345, message_id=bad, message_thread_id=None)
            assert adapter._lookup_model_picker_state(
                "12345", SimpleNamespace(message=message)
            ) == ("", None)


def _picker_providers(*slugs):
    return [{"slug": s, "name": s, "models": ["m"], "total_models": 1} for s in slugs]


def _keyboard_buttons(keyboard):
    return [b for row in keyboard.inline_keyboard for b in row]


@pytest.fixture
def plain_keyboards(monkeypatch):
    """Inspectable stand-ins for PTB's keyboard types (the module mock records nothing)."""
    import plugins.platforms.telegram.adapter as tg

    monkeypatch.setattr(tg, "InlineKeyboardButton",
                        lambda text, callback_data=None, **_: SimpleNamespace(text=text, callback_data=callback_data))
    monkeypatch.setattr(tg, "InlineKeyboardMarkup", lambda rows: SimpleNamespace(inline_keyboard=rows))


def test_provider_keyboard_keeps_a_provider_whose_config_key_has_uppercase(plain_keyboards):
    """#149672: ``group_providers`` lowercases slugs, so a raw-cased lookup dropped ``Axonhub``."""
    keyboard, _ = _make_adapter()._build_provider_keyboard(_picker_providers("Axonhub", "cnb2api"), 0)
    callbacks = [b.callback_data for b in _keyboard_buttons(keyboard)]
    assert "mp:Axonhub" in callbacks
    assert "mp:cnb2api" in callbacks


def test_provider_keyboard_folds_a_group_member_written_with_uppercase(plain_keyboards):
    keyboard, _ = _make_adapter()._build_provider_keyboard(_picker_providers("Kimi-Coding", "kimi-coding-cn"), 0)
    buttons = _keyboard_buttons(keyboard)
    assert [b.callback_data for b in buttons if b.callback_data.startswith("mp")] == ["mpg:kimi"]
    assert "(2)" in buttons[0].text


@pytest.mark.asyncio
async def test_group_callback_lists_a_member_written_with_uppercase(plain_keyboards):
    adapter = _make_adapter()
    adapter._model_picker_state["12345:42"] = {
        "providers": _picker_providers("Kimi-Coding", "kimi-coding-cn"),
        "current_model": "m",
        "current_provider": "kimi-coding-cn",
        "session_key": "s",
        "on_model_selected": AsyncMock(),
        "msg_id": 42,
    }
    query = AsyncMock()
    query.data = "mpg:kimi"
    query.message = MagicMock()
    query.message.chat_id = 12345
    query.message.message_id = 42
    query.from_user = MagicMock()

    await adapter._handle_model_picker_callback(query, "mpg:kimi", "12345")

    markup = query.edit_message_text.call_args[1]["reply_markup"]
    callbacks = [b.callback_data for b in _keyboard_buttons(markup)]
    assert "mp:Kimi-Coding" in callbacks
    assert "mp:kimi-coding-cn" in callbacks


_BEDROCK_IDS = [
    "global.anthropic.claude-opus-4-5-20251101-v1:0", "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "global.anthropic.claude-haiku-4-5-20251001-v1:0", "global.anthropic.claude-opus-4-1-20250805-v1:0",
]


@pytest.mark.asyncio
async def test_tapping_a_provider_shows_distinguishable_model_buttons(plain_keyboards):
    """Ids sharing a long namespace (Bedrock ``global.anthropic.``) were right-truncated into identical
    buttons; each must stay readable and distinct while the tap still selects the full id."""
    adapter = _make_adapter()
    provider = {"slug": "bedrock", "name": "AWS Bedrock", "models": _BEDROCK_IDS, "total_models": 50}
    adapter._model_picker_state["12345:42"] = {
        "providers": [provider], "current_model": "m", "current_provider": "bedrock",
        "session_key": "s", "on_model_selected": AsyncMock(), "msg_id": 42,
    }
    query = AsyncMock()
    query.message = MagicMock()
    query.message.chat_id = 12345
    query.message.message_id = 42
    query.from_user = MagicMock()

    await adapter._handle_model_picker_callback(query, "mp:bedrock", "12345")

    edit = query.edit_message_text.call_args[1]
    model_rows = [row for row in edit["reply_markup"].inline_keyboard if row[0].callback_data.startswith("mm:")]
    labels = [row[0].text for row in model_rows]
    assert all(len(row) == 1 for row in model_rows)
    assert labels == [m.removeprefix("global.anthropic.") for m in _BEDROCK_IDS]
    assert [adapter._model_picker_state["12345:42"]["model_list"][int(r[0].callback_data[3:])] for r in model_rows] == _BEDROCK_IDS
    # The "N more available" note renders italic, not as literal underscores.
    assert "\n_46 more available" in edit["text"]


async def _model_labels_for(provider: dict) -> list[str]:
    adapter = _make_adapter()
    adapter._model_picker_state["12345:42"] = {
        "providers": [provider], "current_model": "m", "current_provider": provider["slug"],
        "session_key": "s", "on_model_selected": AsyncMock(), "msg_id": 42,
    }
    query = AsyncMock()
    query.message = MagicMock()
    query.message.chat_id = 12345
    query.message.message_id = 42
    query.from_user = MagicMock()
    await adapter._handle_model_picker_callback(query, f"mp:{provider['slug']}", "12345")
    rows = query.edit_message_text.call_args[1]["reply_markup"].inline_keyboard
    return [row[0].text for row in rows if row[0].callback_data.startswith("mm:")]


@pytest.mark.asyncio
async def test_model_buttons_still_over_budget_keep_head_and_tail_with_plan_word(plain_keyboards):
    """Ids still too long after the shared namespace goes lose their MIDDLE, so the family head and the
    distinguishing tail stay visible next to the ``Large`` plan word; a short catalog keeps full names."""
    from plugins.platforms.telegram.telegram_picker_labels import MODEL_LABEL_BUDGET

    ns = "ri.language-model-service..language-model."
    ids = [ns + "claude-4-5-sonnet-extended-thinking-20250929", ns + "claude-4-5-opus-extended-thinking-20251101"]
    labels = await _model_labels_for({"slug": "palantir", "name": "P", "models": ids, "total_models": 2,
                                      "model_labels": {ids[0]: "Large"}})
    assert len(labels) == 2 and len(set(labels)) == 2
    assert all(len(lbl) <= MODEL_LABEL_BUDGET for lbl in labels)
    assert labels[0].startswith("claude-4-5-s") and labels[0].endswith("-20250929 · Large")
    assert labels[1].startswith("claude-4-5-o") and labels[1].endswith("-20251101")
    assert "…" in labels[0] and ns not in labels[0]

    short = await _model_labels_for({"slug": "openai", "name": "O", "models": ["gpt-5.1", "gpt-5.2"], "total_models": 2})
    assert short == ["gpt-5.1", "gpt-5.2"]


def _gateway_wired_adapter():
    """Real adapter with the real gateway auth callback, as ``GatewayRunner`` wires it."""
    from gateway.config import GatewayConfig, Platform
    from gateway.pairing import PairingStore
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner.config.platforms = {
        Platform.TELEGRAM: PlatformConfig(enabled=True, extra={})
    }
    runner.pairing_store = PairingStore(profile="default")
    runner.pairing_stores = {"default": runner.pairing_store}
    runner._primary_profile_name = "default"
    adapter = _make_adapter()
    runner.adapters = {Platform.TELEGRAM: adapter}
    adapter.set_authorization_check(runner._make_adapter_auth_check(Platform.TELEGRAM))
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("tapper_id, switches", [("222", False), ("111", True)])
async def test_group_model_picker_switch_follows_callback_allowlist(
    monkeypatch, tapper_id, switches
):
    """Only an allowlisted tapper can switch the model from a group /model picker."""
    for key in (
        "GATEWAY_ALLOW_ALL_USERS",
        "GATEWAY_ALLOWED_USERS",
        "TELEGRAM_ALLOW_ALL_USERS",
        "TELEGRAM_GROUP_ALLOWED_USERS",
        "TELEGRAM_GROUP_ALLOWED_CHATS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111")
    import hermes_cli.model_selection_guards as guards

    monkeypatch.setattr(guards, "combined_selection_warning", lambda *a, **k: None)

    adapter = _gateway_wired_adapter()
    on_model_selected = AsyncMock(return_value="Switched to `other-model`")
    adapter._model_picker_state["-100777:42"] = {
        "providers": [{"slug": "openai", "name": "OpenAI", "total_models": 1}],
        "current_model": "owner-model",
        "current_provider": "openai",
        "session_key": "s",
        "on_model_selected": on_model_selected,
        "selected_provider": "openai",
        "model_list": ["other-model"],
        "msg_id": 42,
    }
    query = SimpleNamespace(
        data="mm:0",
        message=SimpleNamespace(
            chat_id=-100777,
            message_id=42,
            chat=SimpleNamespace(type="supergroup"),
            message_thread_id=None,
        ),
        from_user=SimpleNamespace(id=int(tapper_id), first_name="Tapper"),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )

    await adapter._handle_callback_query(
        SimpleNamespace(callback_query=query), MagicMock()
    )

    assert on_model_selected.await_count == (1 if switches else 0)
    assert ("-100777:42" in adapter._model_picker_state) is not switches


@pytest.mark.asyncio
@pytest.mark.parametrize("tapper_id, switches", [("111", True), ("222", False)])
async def test_group_model_picker_card_binds_to_its_opener(monkeypatch, tapper_id, switches):
    """Per-message picker state still resolves for the opener gate: another allowlisted member's tap
    on the opener's card is refused, not applied."""
    for key in (
        "GATEWAY_ALLOW_ALL_USERS",
        "GATEWAY_ALLOWED_USERS",
        "TELEGRAM_ALLOW_ALL_USERS",
        "TELEGRAM_GROUP_ALLOWED_USERS",
        "TELEGRAM_GROUP_ALLOWED_CHATS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111,222")
    import hermes_cli.model_selection_guards as guards

    monkeypatch.setattr(guards, "combined_selection_warning", lambda *a, **k: None)

    adapter = _gateway_wired_adapter()
    on_model_selected = AsyncMock(return_value="Switched to `other-model`")
    on_model_selected.prompt_authority = {
        "requester_id": "111",
        "requester_name": "Owner",
        "chat_type": "supergroup",
        "approvers": [],
    }
    adapter._model_picker_state["-100777:42"] = {
        "providers": [{"slug": "openai", "name": "OpenAI", "total_models": 1}],
        "current_model": "owner-model",
        "current_provider": "openai",
        "session_key": "s",
        "on_model_selected": on_model_selected,
        "selected_provider": "openai",
        "model_list": ["other-model"],
        "msg_id": 42,
    }
    query = SimpleNamespace(
        data="mm:0",
        message=SimpleNamespace(
            chat_id=-100777,
            message_id=42,
            chat=SimpleNamespace(type="supergroup"),
            message_thread_id=None,
        ),
        from_user=SimpleNamespace(id=int(tapper_id), first_name="Tapper"),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )

    await adapter._handle_callback_query(
        SimpleNamespace(callback_query=query), MagicMock()
    )

    assert on_model_selected.await_count == (1 if switches else 0)
    if not switches:
        assert query.answer.await_args.kwargs.get("show_alert") is True




@pytest.mark.asyncio
async def test_long_model_ids_differing_mid_name_render_distinct_labels(plain_keyboards):
    """Head/tail shortening dropped the middle, so ids that differ only there (``3-1`` vs ``3-2``,
    or a variant word) rendered identical buttons that select different models."""
    from plugins.platforms.telegram.telegram_picker_labels import MODEL_LABEL_BUDGET

    tail = "-70b-instruct-awq-quantized-production-20261101"
    ids = [f"custom-llama-3-{v}{tail}" for v in (1, 2)] + [f"custom-llama-3-1-70b-{w}-awq-quantized-production-20261101"
                                                          for w in ("chat-distilled-reasoning", "chat-distilled-reasoner")]
    labels = await _model_labels_for({"slug": "custom", "name": "C", "models": ids, "total_models": 4,
                                      "model_labels": {ids[0]: "Large"}})
    assert len(set(labels)) == len(ids), labels
    assert all(len(lbl) <= MODEL_LABEL_BUDGET for lbl in labels), labels
    assert "3-1" in labels[0] and "3-2" in labels[1] and labels[0].endswith(" · Large")


@pytest.mark.asyncio
async def test_model_ids_differing_only_in_their_org_keep_it_in_the_labels(plain_keyboards):
    """``org/`` can be all that differs (OpenRouter ``meta-llama/`` vs ``nousresearch/``, Ollama ``hf.co/<org>/``);
    the label must show it rather than an ordinal, with or without a plan word."""
    ids = ["meta-llama/llama-3.1-8b-instruct", "nousresearch/llama-3.1-8b-instruct", "openai/gpt-5"]
    for model_labels in ({}, {ids[0]: "Large"}):
        labels = await _model_labels_for({"slug": "openrouter", "name": "O", "models": ids, "total_models": 3,
                                          "model_labels": model_labels})
        assert labels[0].startswith("meta-llama/") and labels[1].startswith("nousresearch/"), labels
        assert labels[2] == "gpt-5"


@pytest.mark.asyncio
async def test_long_look_alike_ids_never_share_a_label(plain_keyboards):
    """Two clash groups whose names share a long beginning must not fall back to the same ordinal label."""
    x = "x" * 60
    ids = [f"{x}{v}{x}-{t}" for t in ("one", "two") for v in (1, 2)]
    labels = await _model_labels_for({"slug": "custom", "name": "C", "models": ids, "total_models": 4})
    assert len(set(labels)) == len(ids), labels
