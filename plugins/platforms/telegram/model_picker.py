"""Telegram model-picker provider drill-down."""

import asyncio
from collections.abc import Callable
from contextlib import suppress

from plugins.platforms.telegram.callback_answer import answer_callback


async def show_provider_models(
    adapter, query, chat_id: str, state: dict, slug: str, *, toast: Callable[[str], str],
) -> None:
    provider = next((row for row in state["providers"] if row["slug"] == slug), None)
    if provider is None:
        await answer_callback(query, toast("platform.telegram.picker.provider_not_found"))
        return

    # A Codex refresh can reveal new account models. Read it before publishing the
    # buttons so their indices refer to the same catalog the user sees.
    reload_provider = state.get("reload_provider")
    if slug == "openai-codex" and reload_provider is not None:
        refreshed = None
        with suppress(Exception):
            refreshed = await asyncio.to_thread(reload_provider, slug)
        if adapter._model_picker_state.get(chat_id) is not state:
            await answer_callback(query, toast("platform.telegram.picker.expired_rerun"))
            return
        if refreshed is not None:
            provider.update(refreshed)

    state["selected_provider"] = slug
    state["selected_provider_name"] = provider.get("name", slug)
    state["model_list"] = provider.get("models", [])
    await adapter._picker_show_models(query, state, 0)
