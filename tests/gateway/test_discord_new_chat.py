from __future__ import annotations

import asyncio
import json
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
import importlib.util

_new_chat_path = Path(__file__).resolve().parents[2] / "plugins/platforms/discord/new_chat.py"
_spec = importlib.util.spec_from_file_location("discord_new_chat_under_test", _new_chat_path)
new_chat = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = new_chat
_spec.loader.exec_module(new_chat)


class FakeView:
    def __init__(self, *, timeout=None):
        self.timeout = timeout


class FakeUI:
    View = FakeView

    @staticmethod
    def button(**kwargs):
        def decorate(callback):
            callback.button_kwargs = kwargs
            return callback
        return decorate


class FakeTextChannel:
    def __init__(self, channel_id: int):
        self.id = channel_id
        self.guild = object()
        self.create_thread = AsyncMock()
        self.fetch_message = AsyncMock()
        self.send = AsyncMock()


class FakeThread:
    def __init__(self, thread_id: int):
        self.id = thread_id
        self.add_user = AsyncMock()
        self.send = AsyncMock()
        self.delete = AsyncMock()


class FakeMessage:
    def __init__(self, message_id: int):
        self.id = message_id
        self.edit = AsyncMock()


def fake_discord():
    return types.SimpleNamespace(
        ui=FakeUI(),
        ButtonStyle=types.SimpleNamespace(primary="primary"),
        ChannelType=types.SimpleNamespace(private_thread="private_thread"),
        TextChannel=FakeTextChannel,
    )


class DiscordNewChatTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.discord_patch = patch.dict(sys.modules, {"discord": fake_discord()})
        self.discord_patch.start()
        self.home = tempfile.TemporaryDirectory()
        self.home_patch = patch.dict(
            sys.modules,
            {"hermes_constants": types.SimpleNamespace(get_hermes_home=lambda: Path(self.home.name))},
        )
        self.home_patch.start()

    def tearDown(self):
        self.home_patch.stop()
        self.home.cleanup()
        self.discord_patch.stop()

    def make_adapter(self, channel, thread=None):
        tracker = types.SimpleNamespace(mark_async=AsyncMock())
        adapter = types.SimpleNamespace(
            config=types.SimpleNamespace(home_channel=types.SimpleNamespace(chat_id=str(channel.id))),
            _client=object(),
            _new_chat_view=object(),
            _new_chat_panel_lock=asyncio.Lock(),
            _check_slash_authorization=AsyncMock(return_value=True),
            _defer_unless_expired=AsyncMock(return_value=True),
            _resolve_interaction_channel=AsyncMock(return_value=channel),
            _resolve_channel=AsyncMock(return_value=channel),
            _threads=tracker,
        )
        return adapter

    def make_interaction(self):
        user = types.SimpleNamespace(id=42, display_name="Dwayne")
        return types.SimpleNamespace(
            user=user,
            followup=types.SimpleNamespace(send=AsyncMock()),
            response=types.SimpleNamespace(defer=AsyncMock()),
        )

    def test_builds_persistent_button_with_stable_custom_id(self):
        adapter = types.SimpleNamespace()
        view = new_chat.build_new_chat_view(adapter)
        self.assertIsNone(view.timeout)
        metadata = type(view).new_chat.button_kwargs
        self.assertEqual(metadata["custom_id"], "hermes:new-chat:v1")
        self.assertEqual(metadata["label"], "New chat")

    async def test_button_creates_private_thread_and_marks_unique_hermes_session(self):
        channel = FakeTextChannel(100)
        thread = FakeThread(777)
        channel.create_thread.return_value = thread
        adapter = self.make_adapter(channel)
        interaction = self.make_interaction()

        await new_chat.handle_new_chat_button(adapter, interaction)

        kwargs = channel.create_thread.await_args.kwargs
        self.assertEqual(kwargs["type"], "private_thread")
        self.assertFalse(kwargs["invitable"])
        self.assertEqual(kwargs["auto_archive_duration"], 1440)
        self.assertIn("dwayne-", kwargs["name"])
        self.assertEqual(new_chat.managed_thread_initial_name("777"), kwargs["name"])
        state_path = Path(self.home.name) / new_chat._MANAGED_THREADS_STATE_FILENAME
        state = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(state["threads"]["777"], kwargs["name"])
        self.assertEqual(stat.S_IMODE(state_path.stat().st_mode), 0o600)
        new_chat._managed_threads_cache.pop(Path(self.home.name), None)
        self.assertEqual(new_chat.managed_thread_initial_name("777"), kwargs["name"])
        thread.add_user.assert_awaited_once_with(interaction.user)
        thread.send.assert_awaited_once_with(new_chat._THREAD_WELCOME)
        adapter._threads.mark_async.assert_awaited_once_with("777")
        interaction.followup.send.assert_awaited_once()
        self.assertIn("<#777>", interaction.followup.send.await_args.args[0])
        self.assertTrue(interaction.followup.send.await_args.kwargs["ephemeral"])

    async def test_unauthorized_user_cannot_create_thread(self):
        channel = FakeTextChannel(100)
        adapter = self.make_adapter(channel)
        adapter._check_slash_authorization.return_value = False
        interaction = self.make_interaction()

        await new_chat.handle_new_chat_button(adapter, interaction)

        channel.create_thread.assert_not_awaited()
        adapter._defer_unless_expired.assert_not_awaited()
        adapter._threads.mark_async.assert_not_awaited()

    async def test_button_rejects_channel_other_than_configured_home(self):
        channel = FakeTextChannel(200)
        adapter = self.make_adapter(channel)
        adapter.config.home_channel.chat_id = "100"
        interaction = self.make_interaction()

        await new_chat.handle_new_chat_button(adapter, interaction)

        channel.create_thread.assert_not_awaited()
        interaction.followup.send.assert_awaited_once()
        self.assertIn("configured Hermes home channel", interaction.followup.send.await_args.args[0])

    async def test_expired_interaction_still_creates_session_without_followup(self):
        channel = FakeTextChannel(100)
        thread = FakeThread(778)
        channel.create_thread.return_value = thread
        adapter = self.make_adapter(channel)
        adapter._defer_unless_expired.return_value = False
        interaction = self.make_interaction()

        await new_chat.handle_new_chat_button(adapter, interaction)

        adapter._threads.mark_async.assert_awaited_once_with("778")
        interaction.followup.send.assert_not_awaited()

    async def test_failed_private_thread_initialization_cleans_up_orphan(self):
        channel = FakeTextChannel(100)
        thread = FakeThread(779)
        thread.add_user.side_effect = RuntimeError("permission denied")
        channel.create_thread.return_value = thread
        adapter = self.make_adapter(channel)
        interaction = self.make_interaction()

        await new_chat.handle_new_chat_button(adapter, interaction)

        thread.delete.assert_awaited_once()
        adapter._threads.mark_async.assert_awaited_once_with("779")
        self.assertIsNone(new_chat.managed_thread_initial_name("779"))
        self.assertIn("Create Private Threads", interaction.followup.send.await_args.args[0])

    async def test_panel_is_persisted_and_reused_across_reconnects(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            constants = types.SimpleNamespace(get_hermes_home=lambda: temp_dir)
            with patch.dict(sys.modules, {"hermes_constants": constants}):
                channel = FakeTextChannel(100)
                message = FakeMessage(500)
                channel.send.return_value = message
                adapter = self.make_adapter(channel)

                await new_chat.ensure_new_chat_panel(adapter)

                state_path = Path(temp_dir) / "discord_new_chat_panel.json"
                state = json.loads(state_path.read_text())
                self.assertEqual(state["channel_id"], "100")
                self.assertEqual(state["message_id"], "500")
                self.assertEqual(stat.S_IMODE(state_path.stat().st_mode), 0o600)
                channel.send.assert_awaited_once()

                channel.fetch_message.return_value = message
                await new_chat.ensure_new_chat_panel(adapter)

                channel.fetch_message.assert_awaited_once_with(500)
                message.edit.assert_awaited_once_with(
                    content=new_chat._PANEL_CONTENT,
                    view=adapter._new_chat_view,
                )
                channel.send.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
