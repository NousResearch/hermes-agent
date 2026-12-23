"""Local DM route and stored authority proof. No authenticated live request is needed."""

import hashlib
import json
from datetime import datetime
from sqlite3 import Connection

from hermes_upgrade.passes.owner_boot_memory import State


# gateway/session_authorities.py:58-62; gateway/session_recovery.py:36-52,91-98 (v0.22.3).
# Copied from hermes-agent v0.22.3 gateway/session_local_recovery.py:30-39; changes: placement from Boot.
def source_profile(state: State) -> str | None:
    """Empty for launch (standalone key), name for secondary; None means unknown."""
    boot = state.invocation
    if boot.owner == "default" or (boot.owner and boot.launch):
        return ""
    return boot.owner or None


# Copied from hermes-agent v0.22.3 hermes_state_keys.py:71-74; changes: receipt argument.
def local_id(receipt: dict) -> str:
    identity = [receipt["profile_id"], receipt["principal_id"], receipt["request_id"]]
    return "local-" + hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()


# Copied from hermes-agent v0.22.3 gateway/session.py:47-61; changes: combined checks.
def _unsafe(value: object, *, strict: bool) -> bool:
    text = str(value or "")
    return (
        ".." in text or (strict and ("/" in text or "\\" in text))
        or (not strict and text.startswith(("/", "\\")))
        or (len(text) >= 2 and text[0].isalpha() and text[1] == ":")
    )


# v0.22.3 gateway/config.py:245-251; v0.23.1 gateway/session.py:157-173 adds shared_session.
# Copied from hermes-agent v0.22.3 gateway/session.py:128-163; changes: compare directly with LOCAL dm.
def _origin(data: dict, sid: str, user: str, profile: str, *, shared: bool) -> bool:
    if (data["platform"].strip().lower() != "local" or str(data["chat_id"]) != sid
            or data.get("chat_type", "dm") != "dm" or data.get("user_id") != user):
        return False
    if (data.get("profile", profile) or "") != profile:
        return False
    if any(data.get(k) is not None for k in ("chat_name", "user_name", "thread_id", "chat_topic")):
        return False
    if data.get("scope_id", data.get("guild_id")) or (shared and data.get("shared_session")):
        return False
    return not any(data.get(k) for k in (
        "user_id_alt", "chat_id_alt", "parent_chat_id", "message_id", "auto_thread_created",
        "auto_thread_initial_name", "prospective_thread_id",
    ))


# v0.22.3 gateway/session.py:589-630,665-674,686-727; v0.23.1 gateway/session_local_recovery.py:112-126.
# v1.0.2 gateway/session_local_recovery.py:109-175: in-memory promotion cannot pass raw binding CAS.
# Copied from hermes-agent v0.22.3 gateway/session_local_recovery.py:82-112; changes: inline entry guards.
def owned(db: Connection, receipt: dict, sid: str, home: str, profile: str, *, moved: bool) -> bool:
    if not moved and receipt["profile_id"] != home:
        return False
    chat = receipt["legacy_session_id"] if "legacy_session_id" in receipt else local_id(receipt)
    if sid != receipt["session_id"] or sid != chat:
        return False
    user = receipt["principal_id"]
    namespace = "main~" if profile == "main" else profile or "main"
    route = f"agent:{namespace}:local:dm" + (f":{sid or user}" if sid or user else "")
    entry = receipt["entry"]
    tip = entry["session_id"]
    if receipt["route"] != route or entry["session_key"] != route:
        return False
    if _unsafe(tip, strict=True) or _unsafe(route, strict=False):
        return False
    datetime.fromisoformat(entry["created_at"])
    datetime.fromisoformat(entry["updated_at"])
    dict(entry.get("metadata") or {})
    if not _origin(entry["origin"], sid, user, profile, shared=moved):
        return False
    row = db.execute("SELECT session_key,chat_id,user_id FROM sessions WHERE id=?", (tip,)).fetchone()
    return row == (route, sid, user)
