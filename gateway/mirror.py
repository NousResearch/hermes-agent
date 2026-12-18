"""Session mirroring for cross-platform message delivery.

When a message is sent to a platform (send_message or cron delivery), append a
"delivery-mirror" record to the target session's transcript so the receiving-side
agent knows what was sent.  Standalone: works from CLI, cron and gateway contexts.
"""

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from hermes_cli.config import get_hermes_home

logger = logging.getLogger(__name__)

_SESSIONS_DIR = get_hermes_home() / "sessions"
_SESSIONS_INDEX = _SESSIONS_DIR / "sessions.json"
_SESSIONS_INDEX_AT_IMPORT = _SESSIONS_INDEX


def _resolve_sessions_index() -> Path:
    """Active profile's ``sessions.json`` at call time: the patched ``_SESSIONS_INDEX`` when a test
    changed it, else live profile-scoped HERMES_HOME — under the multiplexed gateway one process
    serves every profile, so the import-time constant would resolve every profile's pre-migration
    session lookup against the launch profile's index."""
    return (_SESSIONS_INDEX if _SESSIONS_INDEX != _SESSIONS_INDEX_AT_IMPORT
            else get_hermes_home() / "sessions" / "sessions.json")


def _origin_user_id(entry: dict) -> str:
    return str((entry.get("origin") or {}).get("user_id") or "")


def mirror_to_session(
    platform: str, chat_id: str, message_text: str, source_label: str = "cli", thread_id: Optional[str] = None,
    user_id: Optional[str] = None, role: str = "assistant", session_id: Optional[str] = None,
) -> bool:
    """Append a delivery-mirror message to the target session's SQLite transcript.

    Pass ``session_id`` when the caller already holds the exact session (e.g. the
    cron in_channel seed) to skip the origin scan, which drops the mirror when a bare
    target's room can't be told apart (no General/thread-1 and no flat session).
    Text that is NOT the agent speaking (e.g. a cron brief) must pass
    ``role="user"``: ``mirror`` metadata is dropped at the SQLite boundary, so an
    assistant-role mirror replays as a real turn and yields assistant→assistant
    pairs that break strict-alternation providers, while a user-role mirror
    collapses safely via the consecutive-user merge.
    Returns True if mirrored, False if no matching session or error. Never raises.

    ``role`` defaults to ``"assistant"`` — correct for the interactive ``send_message`` mirror, where the
    mirrored text is the agent's own outgoing reply (a genuine assistant turn). See #2221.
    """
    try:
        if not session_id:
            session_id = _find_session_id(platform, str(chat_id), thread_id=thread_id, user_id=user_id)
        if not session_id:
            logger.warning(
                "Mirror: no session found for %s:%s thread=%s user=%s (explicit_id=none, origin-scan bailed)",
                platform, chat_id, thread_id, user_id,
            )
            return False
        _append_to_sqlite(session_id, {
            "role": role, "content": message_text, "timestamp": datetime.now().isoformat(),
            "mirror": True, "mirror_source": source_label,
        })
        logger.debug("Mirror: wrote to session %s (from %s)", session_id, source_label)
        return True
    except Exception as e:
        # WARNING, not debug: a silent mirror drop is the cron continuation-amnesia bug.
        logger.warning("Mirror failed for %s:%s thread=%s user=%s session=%s: %s", platform, chat_id, thread_id, user_id, session_id, e)
        return False


def _find_session_id(platform: str, chat_id: str, thread_id: Optional[str] = None, user_id: Optional[str] = None) -> Optional[str]:
    """Active session_id for a platform + chat_id pair.

    state.db is primary; sessions.json is the pre-migration fallback.  DM keys
    don't embed the chat_id ("agent:main:telegram:dm"), so match on the persisted
    origin.  With *user_id*, exact sender matches win; several same-chat candidates
    with no user match → None rather than contaminate another participant's session.

    A bare (thread-less) target names the chat itself, never "any room in it": probe the
    General room (thread "1"), the flat session, then a thread keyed on its own id (Discord
    thread channels store ``chat_id == thread_id``); none → None. An unfiltered scan returned
    the newest-started room of a threaded chat instead. Every probe runs against state.db
    before the sessions.json fallback, so a stale JSON entry never beats a live row.
    """
    probes = (str(thread_id),) if thread_id is not None else ("1", "", str(chat_id))
    try:
        from persistence_assembly import open_persistence, profile_scope
        with open_persistence(profile_scope()) as store:
            for probe in probes:
                session_id = store.routing.session_for_origin(platform=platform, chat_id=chat_id, thread_id=probe, user_id=user_id)
                if session_id:
                    return str(session_id)
    except Exception as e:
        logger.debug("Mirror state.db session lookup failed: %s", e)

    sessions_index = _resolve_sessions_index()
    if not sessions_index.exists():
        return None
    try:
        data = json.loads(sessions_index.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    own_ns = _active_key_namespace()
    for probe in probes:
        session_id = _find_in_sessions_index(
            data, platform, chat_id, probe, user_id,
            own_ns=own_ns, session_in_store=_session_exists_in_active_store,
        )
        if session_id:
            return session_id
    return None


def _active_key_namespace() -> str:
    """``<ns>`` of the active profile's ``agent:<ns>:...`` session keys."""
    from gateway.session import _session_key_namespace
    from persistence_assembly import profile_scope
    return _session_key_namespace(profile_scope().name).split(":", 1)[1]


def _key_namespace(key: object) -> Optional[str]:
    """Return ``<ns>`` from an ``agent:<ns>:...`` session key, or None if unprefixed."""
    parts = str(key or "").split(":", 2)
    return parts[1] if len(parts) >= 3 and parts[0] == "agent" and parts[1] else None


def _session_exists_in_active_store(session_id: str) -> bool:
    """True when *session_id* is a real session row in the active profile's state.db."""
    from persistence.core.errors import PersistenceError
    try:
        from persistence_assembly import open_persistence, profile_scope
        with open_persistence(profile_scope()) as store:
            return store.sessions.get(session_id) is not None
    except (OSError, RuntimeError, ValueError, sqlite3.Error, PersistenceError):
        return False


def _entry_owned_by_other_profile(
    key: str,
    entry: dict,
    own_ns: Optional[str],
    session_in_store: Optional[Callable[[str], bool]] = None,
) -> bool:
    """True when a ``sessions.json`` entry belongs to a different profile (#170246).

    The multiplexed gateway writes every profile's keys into the launch profile's index, but a
    session id lives only in its owner's state.db, so mirroring a foreign id into this store
    fails the messages FOREIGN KEY. Standalone and pre-multiplex named profiles also write
    ``agent:main:`` into their own index, so an ``agent:main:`` entry seen by a named profile
    is kept only when its session_id exists in the active profile's state.db.
    """
    ns = _key_namespace(key) or _key_namespace(entry.get("session_key"))
    if own_ns is None or ns is None or ns == own_ns:
        return False
    if ns != "main":
        return True
    sid = entry.get("session_id")
    return not (sid and session_in_store is not None and session_in_store(str(sid)))


def _find_in_sessions_index(
    data: dict,
    platform: str,
    chat_id: str,
    thread_id: str,
    user_id: Optional[str],
    own_ns: Optional[str] = None,
    session_in_store: Optional[Callable[[str], bool]] = None,
) -> Optional[str]:
    """One exact-thread lookup in the pre-migration ``sessions.json`` index.

    With *own_ns* (the active profile's key namespace), entries owned by another profile are skipped.
    """
    def _matches(entry: dict) -> bool:
        origin = entry.get("origin") or {}
        return ((origin.get("platform") or entry.get("platform", "")).lower() == platform.lower()
                and str(origin.get("chat_id", "")) == str(chat_id)
                and str(origin.get("thread_id") or "") == thread_id)

    # Keys starting with "_" (e.g. the gateway's "_README") are metadata sentinels.
    # Match origin before ownership so unrelated entries never trigger a state.db probe.
    candidates = [e for k, e in data.items() if not str(k).startswith("_") and isinstance(e, dict)
                  and _matches(e) and not _entry_owned_by_other_profile(k, e, own_ns, session_in_store)]
    if not candidates:
        return None
    if user_id:
        exact_user_matches = [e for e in candidates if _origin_user_id(e) == str(user_id)]
        if exact_user_matches:
            candidates = exact_user_matches
        elif len(candidates) > 1:
            return None
    elif len(candidates) > 1 and len({u.strip() for u in map(_origin_user_id, candidates) if u.strip()}) > 1:
        return None
    return max(candidates, key=lambda entry: entry.get("updated_at", "")).get("session_id")


def _append_to_sqlite(session_id: str, message: dict) -> None:
    """Append a message to the SQLite session database.

    Raises on failure: ``mirror_to_session`` reports ``False`` (and warns) only when the
    exception reaches it — swallowing it here made every failed write look mirrored (#10130).
    """
    from persistence.conversation.messages import NewMessage
    from persistence_assembly import open_persistence, profile_scope

    with open_persistence(profile_scope()) as store:
        store.messages.append(session_id, NewMessage(role=message.get("role", "assistant"), content=message.get("content")))
