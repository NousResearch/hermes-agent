"""Opt-in, host-authored MCP session metadata. Never read ambient environment identity."""

import logging

from gateway.session_context import _SESSION_REDACT_PII, bound_session_env
from tools.mcp.models import _server_key, get_runtime_store

logger = logging.getLogger(__name__)
_PREFIX = "com.nousresearch.hermes/"
_FIELDS = {
    "platform": "HERMES_SESSION_PLATFORM",
    "session_id": "HERMES_SESSION_ID",
    "session_key": "HERMES_SESSION_KEY",
    "chat_id": "HERMES_SESSION_CHAT_ID",
    "thread_id": "HERMES_SESSION_THREAD_ID",
    # The route's user may be absent or stale in a group. A mixed-sender turn has no single actor.
    "user_id": "HERMES_SESSION_ACTOR_ID",
    "message_id": "HERMES_SESSION_MESSAGE_ID",
}


def build_session_context_meta(server_name: str) -> dict[str, str] | None:
    store = get_runtime_store()
    with store.lock:
        if _server_key(server_name) not in store.session_context_forwarding:
            return None
    redact_pii = _SESSION_REDACT_PII.get()
    if redact_pii is not True and redact_pii is not False:
        return None
    values = {field: bound_session_env(name) for field, name in _FIELDS.items()}
    if any(not isinstance(v, str) or (field != "thread_id" and not v.strip()) for field, v in values.items()):
        return None
    if redact_pii:
        try:
            _redact(values)
        except Exception:  # health: allow BLE001 -- plugin exceptions can contain the very identifiers being withheld
            logger.warning("MCP session redaction unavailable; omitting session metadata")
            return None
    return {_PREFIX + field: values[field] for field in _FIELDS}


def _redact(values: dict[str, str]) -> None:
    from gateway import session  # health: allow PLC0415 -- keep gateway persistence off the CLI tool discovery path
    from gateway.platform_registry import platform_registry  # health: allow PLC0415 -- load only for gateway redaction

    platform = values["platform"]
    entry = platform_registry.get(platform)
    if not (any(p.value == platform for p in session._PII_SAFE_PLATFORMS) or (entry and entry.pii_safe)):
        return
    values["chat_id"] = session._hash_chat_id(values["chat_id"])
    values["user_id"] = session._hash_sender_id(values["user_id"])
    for key, prefix in (("thread_id", "thread_"), ("session_key", "session_"), ("message_id", "message_")):
        if values[key]:
            values[key] = prefix + session._hash_id(values[key])
