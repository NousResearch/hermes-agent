"""Persistent Discord New Chat button backed by isolated native private threads."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import re
import threading
from contextlib import suppress
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

NEW_CHAT_BUTTON_CUSTOM_ID = "hermes:new-chat:v1"
_PANEL_STATE_FILENAME = "discord_new_chat_panel.json"
_MANAGED_THREADS_STATE_FILENAME = "discord_managed_threads.json"
_MAX_MANAGED_THREADS = 500
_PANEL_CONTENT = (
    "**Hermes**\n"
    "Press **New chat** to create a private Discord thread with its own isolated Hermes session. "
    "Each thread is a separate conversation."
)
_THREAD_WELCOME = "Your private Hermes conversation is ready. Send a message here to begin."
_managed_threads_lock = threading.Lock()
_managed_threads_io_lock = threading.Lock()
_managed_threads_cache: dict[Path, dict[str, str]] = {}


def _home_channel_id(adapter: Any) -> str | None:
    home = getattr(getattr(adapter, "config", None), "home_channel", None)
    value = getattr(home, "chat_id", None)
    value = str(value).strip() if value is not None else ""
    return value or None


def _panel_state_path() -> Path:
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / _PANEL_STATE_FILENAME


def _managed_threads_state_path() -> Path:
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / _MANAGED_THREADS_STATE_FILENAME


def _load_managed_threads_locked(path: Path) -> dict[str, str]:
    cached = _managed_threads_cache.get(path)
    if cached is not None:
        return cached
    try:
        state = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        state = {}
    except (OSError, ValueError) as exc:
        logger.warning("[Discord] Ignoring unreadable managed-thread state: %s", exc)
        state = {}
    raw_threads = state.get("threads") if isinstance(state, dict) and state.get("version") == 1 else None
    threads = {
        str(thread_id): name.strip()
        for thread_id, name in raw_threads.items()
        if str(thread_id).strip() and isinstance(name, str) and name.strip()
    } if isinstance(raw_threads, dict) else {}
    _managed_threads_cache[path] = threads
    return threads


def _save_managed_threads(path: Path) -> None:
    """Persist the latest bounded snapshot without blocking the Discord event loop."""
    with _managed_threads_io_lock:
        with _managed_threads_lock:
            threads = dict(_load_managed_threads_locked(path))
        temporary_path = path.with_name(
            f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                json.dumps({"version": 1, "threads": threads}, ensure_ascii=False),
                encoding="utf-8",
            )
            os.chmod(temporary_path, 0o600)
            os.replace(temporary_path, path)
        except OSError:
            with suppress(OSError):
                temporary_path.unlink()
            raise


def managed_thread_initial_name(thread_id: str) -> str | None:
    """Return the original name only for a private thread created by Hermes's New Chat button."""
    key = str(thread_id).strip()
    if not key:
        return None
    path = _managed_threads_state_path()
    with _managed_threads_lock:
        return _load_managed_threads_locked(path).get(key)


async def remember_managed_thread(thread_id: str, initial_name: str) -> None:
    """Persist the no-clobber marker before the invited user can post in the new thread."""
    key, name = str(thread_id).strip(), str(initial_name).strip()
    if not key or not name:
        raise ValueError("managed Discord threads require an id and initial name")
    path = _managed_threads_state_path()
    with _managed_threads_lock:
        threads = dict(_load_managed_threads_locked(path))
        threads.pop(key, None)
        threads[key] = name
        while len(threads) > _MAX_MANAGED_THREADS:
            threads.pop(next(iter(threads)))
        _managed_threads_cache[path] = threads
    await asyncio.to_thread(_save_managed_threads, path)


async def forget_managed_thread(thread_id: str) -> None:
    """Remove a marker when Discord thread initialization fails and the orphan is deleted."""
    key = str(thread_id).strip()
    if not key:
        return
    path = _managed_threads_state_path()
    with _managed_threads_lock:
        threads = dict(_load_managed_threads_locked(path))
        if key not in threads:
            return
        del threads[key]
        _managed_threads_cache[path] = threads
    await asyncio.to_thread(_save_managed_threads, path)


def _is_missing_message_error(exc: BaseException) -> bool:
    return getattr(exc, "status", None) == 404 or getattr(exc, "code", None) == 10008


def _thread_name(user: Any) -> str:
    display_name = str(
        getattr(user, "display_name", None) or getattr(user, "name", None) or "chat"
    )
    slug = re.sub(r"[^a-z0-9]+", "-", display_name.lower()).strip("-") or "chat"
    timestamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d-%H%M%S")
    return f"{slug[:48]}-{timestamp}"[:100]


def build_new_chat_view(adapter: Any):
    """Build a restart-persistent view; imported only after discord.py is installed."""
    import discord

    class NewChatView(discord.ui.View):
        def __init__(self) -> None:
            super().__init__(timeout=None)

        @discord.ui.button(
            label="New chat",
            style=discord.ButtonStyle.primary,
            custom_id=NEW_CHAT_BUTTON_CUSTOM_ID,
        )
        async def new_chat(self, interaction, button) -> None:
            await handle_new_chat_button(adapter, interaction)

    return NewChatView()


async def ensure_new_chat_panel(adapter: Any) -> None:
    """Create or refresh the persistent panel in the configured Discord home channel."""
    import discord

    client = getattr(adapter, "_client", None)
    view = getattr(adapter, "_new_chat_view", None)
    channel_id = _home_channel_id(adapter)
    if client is None or view is None or channel_id is None:
        return

    lock = getattr(adapter, "_new_chat_panel_lock", None)
    if lock is None:
        lock = asyncio.Lock()
    async with lock:
        try:
            channel = await adapter._resolve_channel(channel_id)
        except Exception as exc:
            logger.warning("[Discord] Could not resolve the New Chat home channel: %s", exc, exc_info=True)
            return

        text_channel_type = getattr(discord, "TextChannel", None)
        if not isinstance(text_channel_type, type) or not isinstance(channel, text_channel_type):
            logger.warning("[Discord] New Chat home channel %s is not a guild text channel", channel_id)
            return

        state_path = _panel_state_path()
        message = None
        state: dict[str, Any] = {}
        try:
            if state_path.exists():
                loaded = json.loads(state_path.read_text(encoding="utf-8-sig"))
                state = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError) as exc:
            logger.warning("[Discord] Ignoring unreadable New Chat panel state: %s", exc)

        if str(state.get("channel_id") or "") == channel_id and state.get("message_id"):
            try:
                message = await channel.fetch_message(int(state["message_id"]))
            except (TypeError, ValueError):
                message = None
            except Exception as exc:
                if not _is_missing_message_error(exc):
                    logger.warning("[Discord] Could not fetch the existing New Chat panel: %s", exc, exc_info=True)
                    return

        if message is not None:
            try:
                await message.edit(content=_PANEL_CONTENT, view=view)
                return
            except Exception as exc:
                if not _is_missing_message_error(exc):
                    logger.warning("[Discord] Could not refresh the existing New Chat panel: %s", exc, exc_info=True)
                    return

        try:
            message = await channel.send(content=_PANEL_CONTENT, view=view)
        except Exception as exc:
            logger.warning("[Discord] Could not post the New Chat panel: %s", exc, exc_info=True)
            return

        temporary_path = state_path.with_name(f".{state_path.name}.{os.getpid()}.tmp")
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                json.dumps({"version": 1, "channel_id": channel_id, "message_id": str(message.id)}),
                encoding="utf-8",
            )
            os.chmod(temporary_path, 0o600)
            os.replace(temporary_path, state_path)
        except OSError as exc:
            logger.warning("[Discord] Could not persist New Chat panel identity: %s", exc)
            with suppress(OSError):
                temporary_path.unlink()


async def handle_new_chat_button(adapter: Any, interaction: Any) -> None:
    """Create one private Discord thread and mark its ID as a distinct Hermes session."""
    import discord

    if not await adapter._check_slash_authorization(interaction, "/new-chat"):
        return

    deferred_response = await adapter._defer_unless_expired(
        interaction,
        "[Discord] New Chat button interaction expired before defer; creating the thread without a followup.",
    )
    channel = await adapter._resolve_interaction_channel(interaction)
    channel_id = _home_channel_id(adapter)
    text_channel_type = getattr(discord, "TextChannel", None)
    if (
        channel is None
        or channel_id is None
        or str(getattr(channel, "id", "")) != channel_id
        or not isinstance(text_channel_type, type)
        or not isinstance(channel, text_channel_type)
        or getattr(channel, "guild", None) is None
    ):
        if deferred_response:
            await interaction.followup.send(
                "Use the New Chat button in the configured Hermes home channel.", ephemeral=True,
            )
        return

    user = getattr(interaction, "user", None)
    if user is None:
        if deferred_response:
            await interaction.followup.send("Discord did not provide the requesting user.", ephemeral=True)
        return

    thread = None
    thread_id = None
    try:
        initial_name = _thread_name(user)
        thread = await channel.create_thread(
            name=initial_name,
            type=discord.ChannelType.private_thread,
            invitable=False,
            auto_archive_duration=1440,
            reason=f"New isolated Hermes conversation requested by {str(getattr(user, 'display_name', 'user'))[:64]}",
        )
        thread_id = str(thread.id)
        await remember_managed_thread(thread_id, initial_name)
        # Set the in-memory participation gate before the user is invited, so their first message
        # cannot race the persistent marker and get rejected by require_mention.
        await adapter._threads.mark_async(thread_id)
        await thread.add_user(user)
        await thread.send(_THREAD_WELCOME)
    except Exception as exc:
        if thread_id is not None:
            with suppress(Exception):
                await forget_managed_thread(thread_id)
        if thread is not None:
            with suppress(Exception):
                await thread.delete(reason="Hermes private chat initialization failed")
        logger.warning("[Discord] Failed to create a private Hermes chat thread: %s", exc, exc_info=True)
        if deferred_response:
            await interaction.followup.send(
                "I couldn't create a private thread. Check that the bot has View Channel, "
                "Create Private Threads, Manage Threads, and Send Messages in Threads permissions.",
                ephemeral=True,
            )
        return

    if deferred_response:
        await interaction.followup.send(
            f"Your new private Hermes chat is ready: <#{thread_id}>", ephemeral=True,
        )
