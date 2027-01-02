"""Capability-gated platform action facade for plugins (#64176, action half).

Every verb returns a structured result dict — ``{"ok": True, ...}`` on success, ``{"ok": False,
"error": <code>, "detail": <str>}`` on failure — and never raises into hook dispatch.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

ACTIONS_CONTRACT_VERSION = 1

CAPABILITY_ID = "gateway.platform_actions"


def _err(code: str, detail: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {"ok": False, "error": code}
    if detail:
        result["detail"] = detail
    return result


def _ok(**fields: Any) -> dict[str, Any]:
    return {"ok": True, **fields}


def _turn_message_thread(platform: str, required: dict[str, Any]) -> str:
    """The bound turn's thread when *required* names that turn's own message. A reaction carries no
    thread, so without this a topic-pinned satellite could not react to the message it is answering:
    the thread-less chat is the chat's top level, which its route does not cover (#147602)."""
    from gateway.session_context import get_session_env

    if (required.get("message_id") != get_session_env("HERMES_SESSION_MESSAGE_ID")
            or required.get("chat_id") != get_session_env("HERMES_SESSION_CHAT_ID")
            or str(platform).strip().lower() != get_session_env("HERMES_SESSION_PLATFORM")):
        return ""
    return get_session_env("HERMES_SESSION_THREAD_ID")


# -- per-platform verb implementations (adapter, *args) -> result ------------


async def _telegram_add_reaction(adapter, chat_id, message_id, emoji):
    if await adapter._set_reaction(chat_id, message_id, emoji):
        return _ok(action="add_reaction")
    return _err("action_failed", "telegram set_message_reaction failed")


async def _discord_add_reaction(adapter: Any, chat_id: str, message_id: str, emoji: str) -> dict[str, Any]:
    client = getattr(adapter, "_client", None)
    if client is None:
        return _err("adapter_disconnected", "discord client unavailable")
    try:
        channel_id = int(str(chat_id))
        msg_id = int(str(message_id))
    except (TypeError, ValueError):
        return _err("invalid_argument", "discord ids must be numeric")
    channel = client.get_channel(channel_id)
    if channel is None:
        channel = await client.fetch_channel(channel_id)
    message = await channel.fetch_message(msg_id)
    await message.add_reaction(emoji)
    return _ok(action="add_reaction")


async def _telegram_set_thread_title(adapter, chat_id, thread_id, title):
    await adapter.rename_dm_topic(chat_id, int(thread_id), title)
    return _ok(action="set_thread_title")


MAX_MESSAGE_BUTTONS = 8
MAX_BUTTON_LABEL_CHARS = 64
MAX_BUTTON_DATA_BYTES = 64  # Telegram's callback_data limit


def _normalize_buttons(buttons: Any) -> tuple[list[dict[str, str]] | None, dict[str, Any] | None]:
    """Validate ``[{"label": str, "data": str}, ...]`` → ``(normalized, None)`` or ``(None, error)``.

    ``data`` is the opaque payload the platform returns on click. The selected adapter's reserved
    callback policy is checked before editing the message. ``[]`` is valid and removes the buttons.
    """
    if not isinstance(buttons, (list, tuple)):
        return None, _err("invalid_argument", "buttons must be a list of {label, data} dicts")
    if len(buttons) > MAX_MESSAGE_BUTTONS:
        return None, _err("invalid_argument", f"at most {MAX_MESSAGE_BUTTONS} buttons")
    normalized: list[dict[str, str]] = []
    for index, button in enumerate(buttons):
        if not isinstance(button, dict):
            return None, _err("invalid_argument", f"buttons[{index}] must be a dict")
        label, data = button.get("label"), button.get("data")
        if not isinstance(label, str) or not label.strip() or len(label) > MAX_BUTTON_LABEL_CHARS:
            return None, _err("invalid_argument", f"buttons[{index}].label must be 1-{MAX_BUTTON_LABEL_CHARS} chars")
        if not isinstance(data, str) or not data or len(data.encode("utf-8")) > MAX_BUTTON_DATA_BYTES:
            return None, _err("invalid_argument", f"buttons[{index}].data must be 1-{MAX_BUTTON_DATA_BYTES} UTF-8 bytes")
        normalized.append({"label": label.strip(), "data": data})
    return normalized, None


async def _telegram_set_message_buttons(adapter, chat_id, message_id, buttons):
    # The registry snapshots the creating platform's policy onto this exact transport. A routed
    # caller's registry may be absent or replaced while the original adapter remains live.
    prefixes = getattr(adapter, "reserved_callback_prefixes", None)
    if not isinstance(prefixes, tuple) or not all(isinstance(prefix, str) for prefix in prefixes):
        return _err("action_failed", "reserved callback prefixes unavailable")
    for index, button in enumerate(buttons):
        if button["data"].startswith(prefixes):
            return _err("invalid_argument", f"buttons[{index}].data uses a reserved core callback prefix")
    if await adapter.set_message_buttons(chat_id, message_id, buttons):
        return _ok(action="set_message_buttons", count=len(buttons))
    return _err("action_failed", "telegram edit_message_reply_markup failed")


async def _discord_set_thread_title(adapter, chat_id, thread_id, title):
    if await adapter.rename_thread(thread_id, title):
        return _ok(action="set_thread_title")
    return _err("action_failed", "discord thread rename failed")


_VERBS = {
    "add_reaction": {"telegram": _telegram_add_reaction, "discord": _discord_add_reaction},
    "set_thread_title": {"telegram": _telegram_set_thread_title, "discord": _discord_set_thread_title},
    "set_message_buttons": {"telegram": _telegram_set_message_buttons},
}


class PlatformActions:
    """Per-plugin facade over the live gateway adapter registry.

    Instances are cheap and hold only the owning plugin id; the gateway runner and adapters are
    resolved at call time so a facade created before the gateway starts (plugin ``register()`` runs
    first) still works once adapters connect.
    """

    def __init__(self, plugin_id: str):
        self._plugin_id = plugin_id

    # -- shared plumbing ----------------------------------------------------

    def _capability_granted(self) -> bool:
        try:
            from hermes_cli.plugin_capabilities import plugin_capability_granted

            return plugin_capability_granted(self._plugin_id, CAPABILITY_ID)
        except Exception:
            # Ground rule: failure to read consent state = not granted.
            logger.debug("platform_actions capability check failed for %s", self._plugin_id, exc_info=True)
            return False

    def _resolve_adapter(self, platform: str, chat_id: str = "", thread_id: str | None = ""):
        """Return ``(adapter, error_dict)``; exactly one is non-None."""
        try:
            from gateway.run import _gateway_runner_ref

            runner = _gateway_runner_ref()
        except Exception:
            runner = None
        if runner is None:
            return None, _err("gateway_unavailable", "no gateway runner is active in this process")
        try:
            from gateway.config import Platform

            platform_enum = Platform(str(platform).strip().lower())
        except Exception:
            return None, _err("unknown_platform", f"unknown platform {platform!r}")
        # Multiplex/Team-Gateway: a secondary profile's adapters live in runner._profile_adapters,
        # not runner.adapters. Every adapter-resolution path goes through the same profile-aware,
        # fail-closed lookup so a plugin scoped to one profile can never act through another
        # profile's bot identity. The bare default-profile lookup is only for a runner predating
        # _authorization_adapter (defensive, not expected).
        resolve_fn = getattr(runner, "_authorization_adapter", None)
        if callable(resolve_fn):
            try:
                from hermes_cli.profiles import get_active_profile_name

                profile_name = get_active_profile_name()
            except Exception:
                # Fail closed: an unresolvable profile must not degrade to the default profile's bot.
                logger.debug(
                    "platform_actions: profile resolution failed for %s",
                    self._plugin_id, exc_info=True,
                )
                return None, _err(
                    "adapter_not_registered",
                    f"no {platform_enum.value} adapter is registered "
                    "(active profile could not be resolved)",
                )
            adapter = resolve_fn(platform_enum, profile_name)
            # A shared-bot satellite's map is the primary's bots; the caller-chosen chat must be
            # routed to it (#147602).
            if adapter is not None:
                try:
                    allowed = runner._shared_bot_target_allowed(
                        platform_enum, profile_name, chat_id, thread_id or "",
                        **({"unknown_message": True} if thread_id is None else {}))
                except Exception:
                    logger.debug("platform_actions target authorization failed", exc_info=True)
                    allowed = False
                if not allowed:
                    return None, _err("adapter_not_registered",
                                      f"{platform_enum.value}:{chat_id} is not routed to profile {profile_name}")
        else:
            adapter = getattr(runner, "adapters", {}).get(platform_enum)
        if adapter is None:
            from gateway.early_attach import still_connecting
            if waiting := still_connecting(platform_enum):
                return None, _err("adapter_disconnected", waiting)
            return None, _err("adapter_not_registered", f"no {platform_enum.value} adapter is registered")
        try:
            connected = bool(adapter.is_connected)
        except Exception:
            connected = False
        if not connected:
            return None, _err("adapter_disconnected", f"the {platform_enum.value} adapter is not connected")
        return adapter, None

    def _gate(self, platform: str, *, outbound_message: bool = False, **required: Any):
        """Run the shared gate chain. Returns ``(adapter, error_dict)``."""
        if not self._capability_granted():
            return None, _err(
                "capability_not_granted",
                f"plugin {self._plugin_id!r} lacks the {CAPABILITY_ID!r} "
                "capability (grant via consent flow or "
                f"plugins.entries.{self._plugin_id}.allow_platform_actions)",
            )
        for name, value in required.items():
            if not isinstance(value, str) or not value.strip():
                return None, _err("invalid_argument", f"{name} must be a non-empty string")
        if outbound_message:
            from gateway.delivery_hooks import verified_message_thread

            # A claimed thread (including the inbound turn's topic) proves nothing about a bot
            # message. Use only this profile's confirmed delivery, then retain the shared-bot gate.
            thread = verified_message_thread(platform, required.get("chat_id", ""), required.get("message_id", ""))
        else:
            thread = required.get("thread_id") or _turn_message_thread(platform, required)
        return self._resolve_adapter(platform, required.get("chat_id", ""), thread)

    async def _run(self, verb: str, platform: str, *args: Any, **required: Any) -> dict[str, Any]:
        """Gate, dispatch *verb* to the adapter's platform implementation, audit, return."""
        adapter, error = self._gate(platform, outbound_message=verb == "set_message_buttons", **required)
        if error is None and adapter is not None:
            try:
                impl = _VERBS[verb].get(getattr(adapter.platform, "value", None))
                if impl is None:
                    result = _err("unsupported_platform_action", f"{verb} is not implemented for {platform}")
                else:
                    result = await impl(adapter, *args)
            except Exception as exc:
                result = _err("action_failed", str(exc)[:512])
        else:
            result = error or _err("gateway_unavailable")
        self._audit(verb, platform, result)
        return result

    # -- v1 verbs -----------------------------------------------------------

    async def add_reaction(self, platform: str, chat_id: str, message_id: str, emoji: str) -> dict[str, Any]:
        """Add/set an emoji reaction on a platform message."""
        return await self._run(
            "add_reaction", platform, chat_id, message_id, emoji,
            chat_id=chat_id, message_id=message_id, emoji=emoji,
        )

    async def set_thread_title(self, platform: str, chat_id: str, thread_id: str, title: str) -> dict[str, Any]:
        """Rename a thread / forum topic."""
        return await self._run(
            "set_thread_title", platform, chat_id, thread_id, title,
            chat_id=chat_id, thread_id=thread_id, title=title,
        )

    async def set_message_buttons(
        self, platform: str, chat_id: str, message_id: str, buttons: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Replace the inline buttons under a message the bot sent (``[]`` removes them).

        ``buttons`` is ``[{"label": str, "data": str}, ...]`` (one button per row, at most
        ``MAX_MESSAGE_BUTTONS``). Clicks are NOT routed back through this facade: handle them with a
        pattern-scoped ``ctx.register_telegram_handler`` on the plugin's own ``data`` prefix.
        """
        normalized: list[dict[str, str]] = []
        if self._capability_granted():  # an ungranted call falls through to the gate's structured denial
            normalized, error = _normalize_buttons(buttons)
            if error is not None:
                self._audit("set_message_buttons", platform, error)
                return error
        return await self._run(
            "set_message_buttons", platform, chat_id, message_id, normalized,
            chat_id=chat_id, message_id=message_id,
        )

    def _audit(self, verb: str, platform: str, result: dict[str, Any]) -> None:
        """Every platform action is logged (the #64176 'all actions logged' rule)."""
        logger.info(
            "platform_action plugin=%s verb=%s platform=%s ok=%s%s",
            self._plugin_id,
            verb,
            platform,
            result.get("ok"),
            "" if result.get("ok") else f" error={result.get('error')}",
        )
