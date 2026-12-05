"""Gateway session key primitives shared with the storage backend."""

from persistence.core.keys import profile_from_session_key_namespace

__all__ = ["profile_from_session_key", "profile_from_session_key_namespace", "shared_discord_thread_key"]


def profile_from_session_key(session_key):
    """Profile namespace encoded in an ``agent:<ns>:...`` gateway session key, else None."""
    if not session_key:
        return None
    parts = str(session_key).split(":")
    if len(parts) < 2 or parts[0] != "agent":
        return None
    return profile_from_session_key_namespace(parts[1] or "main")


def shared_discord_thread_key(namespace_prefix: str, thread_id: str) -> str:
    """Canonical Discord thread key when both chat and thread identify the same shared lane."""
    return f"{namespace_prefix}:discord:thread:{thread_id}:{thread_id}"
