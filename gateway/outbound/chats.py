"""Messages a trusted plugin addresses to a chat of its own profile, instead of answering the current one.

Two callers share the target and result rules here. A connected transport sends through the gateway's live
adapters (``chat_routing``). A command the user runs has no gateway in its process and uses the ``hermes send``
path (``send_from_command``); the gateway serving the profile, if any, then copies the message into the target
chat's transcript. A live delivery is not copied. The caller checks who may use this before each call.
"""

import asyncio
import contextlib
import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent.provider_media import MEDIA_CACHE_MAX_AGE_HOURS
from gateway.config import GatewayConfig, HomeChannel, Platform, load_gateway_config
from gateway.dead_targets import refused_for_good
from gateway.delivery import DeliveryTransport, resolve_delivery_transport
from gateway.outbound import send as outbound_send
from gateway.outbound.mirror_verb import mirror_through_gateway
from gateway.outbound.senders import _sanitize_error_text
from gateway.platform_adapter import ChatRouting, HomeChat, Receipt
from hermes_constants import get_hermes_home

if TYPE_CHECKING:
    from gateway.platforms.base import BasePlatformAdapter, SendResult

logger = logging.getLogger(__name__)

SEND_TIMEOUT_SECS = 120.0


@dataclass(frozen=True)
class _Route:
    """One platform as the owning profile reaches it right now."""

    runner: Any
    platform: Platform
    profile: str | None
    config: GatewayConfig
    transport: DeliveryTransport

    @property
    def home(self) -> HomeChannel | None:
        return self.config.get_home_channel(self.platform)

    def allows(self, chat_id: str, thread_id: str | None) -> bool:
        """A profile that borrows the default profile's bot reaches only the chats routed to it."""
        return self.runner._shared_bot_target_allowed(self.platform, self.profile, chat_id, thread_id)


def _route(owner: "BasePlatformAdapter", platform_name: str) -> _Route | None:
    """``None`` unless *owner*'s profile has a live connection for the platform. Reads config: call off the loop."""
    runner = owner.gateway_runner
    try:
        platform = Platform(platform_name)
    except ValueError:
        return None
    if runner is None or platform in (Platform.LOCAL, Platform.RELAY):
        return None
    profile = owner._owner_profile
    config = load_gateway_config() if profile else runner.config
    adapters = runner._adapters_for_profile(profile)
    transport = resolve_delivery_transport(platform, config, adapters)
    if transport is None and (native := adapters.get(platform)) is not None:
        transport = DeliveryTransport(native, None, platform)  # a borrowed bot this profile does not configure
    if transport is None and profile and runner._is_shared_bot_satellite(profile, platform):
        # The asking transport is itself a bot of the profile, so its adapter map borrows nothing. ``allows``
        # keeps the default bot to the chats routed here.
        transport = resolve_delivery_transport(platform, runner.config, runner._primary_adapters())
    return None if transport is None else _Route(runner, platform, profile, config, transport)


def _target(route: _Route, chat_id: str | None, thread_id: str | None) -> HomeChat | None:
    home = route.home
    if chat_id and (home is None or home.chat_id != chat_id):
        found = HomeChat(chat_id, chat_id, thread_id or None)
    elif home is None or not home.chat_id:
        return None
    else:  # naming the home chat without a thread means the chat itself, not its configured topic
        found = HomeChat(home.chat_id, home.name, thread_id or (None if chat_id else home.thread_id or None))
    return found if route.allows(found.chat_id, found.thread_id) else None


def _refused(error: str) -> Receipt:
    return Receipt(False, error=error, never_sent=True)


def _receipt(result: "SendResult", earlier: Sequence[str]) -> Receipt:
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    # Native split sends can name the first message as message_id and list the rest only in the raw result.
    ids = (*earlier, *(raw.get("delivered_message_ids") or ()), *(raw.get("message_ids") or ()),
           *result.continuation_message_ids, result.message_id, *(raw.get("continuation_message_ids") or ()),
           raw.get("last_message_id"))
    delivered = tuple(dict.fromkeys(str(item) for item in ids if item))
    error = None if result.success else _sanitize_error_text(result.error or "The message was not sent")
    return Receipt(
        result.success, message_id=result.message_id, error=error, retry_after=result.retry_after,
        delivered_ids=delivered, permanent=refused_for_good(result),
        uncertain=bool(raw.get("ambiguous") or raw.get("delivery_uncertain")
                       or (raw.get("partial_overflow") and not raw.get("delivered_message_ids"))))


def _metadata(route: _Route, target: HomeChat) -> dict[str, str | bool]:
    # Never the turn's answer: a relay stream open for the reply must not be sealed with it.
    found: dict[str, str | bool] = {"_interim_send": True}
    if target.thread_id:
        found["thread_id"] = target.thread_id
    if route.platform.value == "ntfy":
        found["publish_topic"] = target.chat_id
    home = route.home if route.transport.is_relay else None
    if home is not None and home.chat_id == target.chat_id:
        found.update({key: value for key, value in (("user_id", home.user_id), ("scope_id", home.scope_id)) if value})
    return found


async def _send_live(route: _Route, target: HomeChat, text: str) -> Receipt:
    adapter, chat_id = route.transport.adapter, target.chat_id
    parts = [text] if adapter.splits_long_messages else adapter.truncate_message(
        text, adapter.max_message_length_for_chat(chat_id), adapter.message_len_fn_for_chat(chat_id))
    receipt, metadata = _refused("Nothing to send"), _metadata(route, target)
    try:
        async with asyncio.timeout(SEND_TIMEOUT_SECS):
            for part in parts:
                result = await route.transport.send(route.platform, chat_id, part, metadata)
                receipt = _receipt(result, receipt.delivered_ids)
                if not receipt.success:
                    break
    except Exception as exc:  # health: allow BLE001 -- another platform's client; the caller falls back on a receipt
        logger.warning("Delivery to %s for another platform failed: %s", route.platform.value, type(exc).__name__)
        reason = "The platform did not answer in time" if isinstance(exc, TimeoutError) else str(exc)
        return Receipt(False, error=_sanitize_error_text(reason or type(exc).__name__), uncertain=True,
                       delivered_ids=receipt.delivered_ids)
    return receipt


def chat_routing(
    owner: "BasePlatformAdapter", *, check: Callable[[], None], is_open: Callable[[], bool],
    scope: Callable[[], AbstractContextManager[object]],
) -> ChatRouting:
    """What *owner*'s transport gets as ``chats``. ``check`` raises for a plugin that may not use it, ``scope``
    binds the owning profile and ``is_open`` ends the handle with its connection."""

    async def resolve(platform: str, chat_id: str | None, thread_id: str | None) -> HomeChat | None:
        def find() -> HomeChat | None:
            check()
            route = _route(owner, platform.strip().lower())
            return None if route is None else _target(route, chat_id, thread_id)

        if not is_open():
            return None
        with scope():
            return await asyncio.to_thread(find)

    async def deliver(platform: str, target: HomeChat, text: str) -> Receipt:
        name = platform.strip().lower()

        def prepare() -> _Route | Receipt:
            check()
            if not text.strip() or not target.chat_id:
                raise ValueError("deliver needs a chat and a message")
            route = _route(owner, name)
            if route is None:
                return _refused(f"{name} is not connected for this profile")
            if not route.allows(target.chat_id, target.thread_id):
                return _refused(f"This profile may not send to that {name} chat")
            config = route.config.platforms.get(route.platform)
            denied = outbound_send._authorize_relay_target(
                name, target.chat_id, target.thread_id, native_token=config.token if config is not None else None)
            return _refused(denied) if denied else route

        if not is_open():
            return _refused("This platform connection has closed")
        with scope():
            route = await asyncio.to_thread(prepare)
            if isinstance(route, Receipt):
                return route
            answer = await outbound_send._dispatch_on_gateway_loop(
                route.runner, lambda: _send_live(route, target, text), "Could not schedule a cross-chat delivery")
        return answer if isinstance(answer, Receipt) else _refused(str(answer["error"]))

    return ChatRouting(resolve, deliver)


def list_channels(platform: str | None) -> list[dict[str, str]]:
    """Every known send target of the bound profile: the channel directory, then the home chat of a connected
    platform the directory does not cover yet."""
    from gateway.channel_directory import load_directory

    wanted = platform.strip().lower() if platform else None
    known = load_directory().get("platforms", {})
    found = [
        {"target": f"{name}:{entry['id']}", "platform": name, "name": str(entry.get("name") or ""),
         "chat_type": str(entry.get("type") or "")}
        for name, entries in known.items() for entry in entries if entry.get("id")
    ]
    config = load_gateway_config()
    for connected in config.get_connected_platforms():
        home = config.get_home_channel(connected)
        if home is not None and not known.get(connected.value):
            found.append({"target": connected.value, "platform": connected.value, "name": home.name, "chat_type": ""})
    return [row for row in found if wanted in (None, row["platform"])]


def _stage(folder: Path, attachments: Sequence[Sequence[Any]]) -> str:
    """Write each file below *folder* and return the ``MEDIA:`` lines that name them. The sender's own media
    policy still decides what goes out."""
    from gateway.platforms.base import BasePlatformAdapter

    tags, paths = [], []
    for index, (name, data) in enumerate(attachments):
        if not name or name in (".", "..") or any(char in '/\\"' or not char.isprintable() for char in name):
            raise ValueError(f"Not a plain file name: {name!r}")
        place = folder / str(index)
        place.mkdir(mode=0o700)
        path = place / name
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600),
                       "wb") as handle:
            handle.write(data)
        paths.append(str(path))
        tags.append(f'MEDIA:"{path}"')
    text = "\n".join(tags)
    if [path for path, _ in BasePlatformAdapter.extract_media(text)[0]] != paths:
        raise ValueError("An attachment's file name or type cannot be sent")  # its path would go out as text
    return text


def _sweep_taken_over(cache: Path) -> None:
    """Delete folders kept for a transport once they are as old as the media caches allow: the caches' own prune
    does not enter folders."""
    cutoff = time.time() - MEDIA_CACHE_MAX_AGE_HOURS * 3600
    for folder in cache.glob("outbound-send-*"):
        with contextlib.suppress(OSError):
            if folder.stat().st_mtime < cutoff:
                shutil.rmtree(folder, ignore_errors=True)


def send_from_command(target: str, text: str, attachments: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """``hermes send`` for the bound profile. Only its gateway writes the transcript copy."""
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal

    if refusal := run_elsewhere_refusal():
        return {"ok": False, "error": refusal}
    folder: Path | None = None
    taken_over = False
    try:
        message = text
        if attachments:
            cache = get_hermes_home() / "cache" / "documents"  # a root ``gateway.strict`` delivers from
            cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            _sweep_taken_over(cache)
            folder = Path(tempfile.mkdtemp(prefix="outbound-send-", dir=cache))
            message = "\n\n".join(part for part in (_stage(folder, attachments), text) if part)
        answer = json.loads(outbound_send._handle_send(
            {"target": target, "message": message}, mirror=mirror_through_gateway))
        taken_over = answer.get("final") is False  # the transport still reads the files after this returns
    finally:
        if folder is not None and not taken_over:
            shutil.rmtree(folder, ignore_errors=True)
    error = answer.get("note") or answer.get("reason") if answer.get("skipped") else answer.get("error")
    message_id = answer.get("message_id")
    return {"ok": answer.get("success") is True and not error, "message_id": None if message_id is None else str(message_id),
            "error": error, "mirrored": answer.get("mirrored") is True,
            "warnings": [str(item) for item in answer.get("warnings") or ()]}
