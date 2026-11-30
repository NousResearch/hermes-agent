"""Return a background plugin result to the requesting native private chat."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gateway.config import Platform
from gateway.session_context import async_delivery_supported, bound_session_env, bound_session_key, bound_transport_profile
from gateway.session_identity import identity_of
from hermes_constants import get_hermes_home, profile_name_for_home
from session_keys import profile_from_session_key

if TYPE_CHECKING:
    from gateway.platforms.base import BasePlatformAdapter, SendResult
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource


def _private_chat(platform: str, chat_id: str) -> bool:
    if platform == "telegram":
        return chat_id.isascii() and chat_id.isdecimal() and bool(chat_id.lstrip("0"))
    if platform == "whatsapp":
        return re.fullmatch(r"[0-9]+(?::[0-9]+)?@(?:s\.whatsapp\.net|lid)", chat_id) is not None
    return False


def capture_private_origin(session_id: str) -> dict | None:
    """Capture the task-local private destination during its turn, for profile-local storage."""
    key = bound_session_key()
    if not key or not session_id or session_id != bound_session_env("HERMES_SESSION_ID") or not async_delivery_supported():
        return None
    platform = bound_session_env("HERMES_SESSION_PLATFORM")
    chat_id = bound_session_env("HERMES_SESSION_CHAT_ID")
    user_id = bound_session_env("HERMES_SESSION_USER_ID")
    if (bound_session_env("HERMES_SESSION_CHAT_TYPE") != "dm" or not _private_chat(platform, chat_id)
            or not user_id or bound_session_env("HERMES_SESSION_ACTOR_ID") != user_id):
        return None
    profile = bound_session_env("HERMES_SESSION_PROFILE") or profile_name_for_home(get_hermes_home())
    if not profile:
        return None
    return {
        "session_key": key, "session_id": session_id, "platform": platform, "chat_type": "dm",
        "chat_id": chat_id, "user_id": user_id, "thread_id": bound_session_env("HERMES_SESSION_THREAD_ID") or None,
        "profile": profile,
        "transport_profile": bound_transport_profile(),
    }


@dataclass(frozen=True)
class PrivateDelivery:
    """One delivery attempt on the gateway loop. The adapter reports its native send receipt."""

    _adapter: BasePlatformAdapter
    _source: SessionSource

    async def send(self, text: str) -> SendResult:
        source = self._source
        metadata = {"_interim_send": True}
        if source.thread_id:
            metadata["thread_id"] = source.thread_id
            if source.platform == Platform.TELEGRAM:
                # A deleted private topic must never trigger the adapter's fallback to the root DM.
                metadata["telegram_dm_topic_created_for_send"] = True
        return await self._adapter.send(source.chat_id, text, metadata=metadata)

    async def send_document(self, path: str, *, caption: str = "") -> SendResult:
        if self._source.thread_id:
            raise ValueError("Private attachments require a DM without a topic")
        return await self._adapter.send_document(self._source.chat_id, path, caption=caption)


def _same_private_destination(source: SessionSource, origin: dict) -> bool:
    return (
        not source.profile_route_rejected and source.chat_type == "dm" and bool(source.user_id)
        and _private_chat(source.platform.value, source.chat_id)
        and (source.platform.value, source.chat_id, source.user_id, source.thread_id or None)
        == (origin.get("platform"), origin.get("chat_id"), origin.get("user_id"), origin.get("thread_id") or None)
    )


def _original_source(runner: GatewayRunner, origin: dict, profile: str) -> SessionSource:
    # Early SDK previews stored the DM fields without the route key. A plugin with the original
    # session id can still recover that entry on a single-profile gateway.
    key, session_id = origin.get("session_key"), origin.get("session_id")
    entry = (runner.session_store.lookup_by_session_key(key) if key else
             runner.session_store.lookup_by_session_id(session_id) if session_id else None)
    if entry is None or entry.origin is None:
        raise PermissionError("The original private conversation is no longer available")
    multiplex = runner.config.multiplex_profiles
    owner = profile_from_session_key(entry.session_key) if multiplex else runner._primary_profile_name
    if owner != profile:
        raise PermissionError("The original conversation belongs to another profile")
    source = runner._restored_source(entry)
    if source is None or not _same_private_destination(source, origin):
        raise PermissionError("The original private destination has changed")
    transport = origin.get("transport_profile")
    if multiplex:
        if not transport or transport != entry.transport_profile or not runner._names_receiving_bot(source, identity_of(source)):
            raise PermissionError("The receiving bot for this private conversation has changed")
    elif transport and transport != owner:
        raise PermissionError("This gateway does not own the original receiving bot")
    return source


def resolve_private_delivery(runner: GatewayRunner, origin: dict, *, profile: str | None) -> PrivateDelivery | None:
    """Reopen a captured route. Return None for an offline adapter and refuse changed destinations."""
    if runner is None:
        return None
    if not profile or (origin.get("profile") or profile) != profile:
        raise PermissionError("Private destination belongs to another profile")
    source = _original_source(runner, origin, profile)
    adapter = runner._delivery_adapter_for(source)
    if (adapter is None or adapter.platform != source.platform or not adapter.is_connected
            or getattr(adapter, "send_path_degraded", False)):
        return None
    if not runner._is_user_authorized_for_source(source, allow_adapter_delegation=False):
        raise PermissionError("Messaging permission was revoked")
    return PrivateDelivery(adapter, source)
