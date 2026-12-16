"""Mark a session as meeting-derived before meeting content reaches it (WORK-043 ingestion).

``tools.calls.handle_function_call`` asks :func:`meeting_mark_refusal` after the pre-tool guards
approve a call and before its handler runs. A call that serves meeting content (a meeting plugin's
transcript, notes or recall tool, or the ``meeting-action-items`` skill) marks the calling session
through ``agent.meeting_recall`` first, so recall policy can later tell meeting sessions apart.
Identification uses only the tool name and the skill name the call resolves to, never user text.

The marker is the session's own: the meeting identity defaults to the opaque session id and the
workspace to ``"session"``, because a model-supplied ``meeting_id``/URL argument is not a
trustworthy identifier. An existing marker is kept. Any failure to read or write the marker refuses
the call (fail closed), so content never enters a session that could not be marked.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from persistence.conversation.sessions import SESSION_MEETING_WORKSPACE

logger = logging.getLogger(__name__)

# Tools that return meeting transcripts, notes or recall, by the plugin that ships them (catalog
# ``provides_tools``). Keyed on the tool name, so the plugin's old and new keys (google_meet /
# google-meet) and per-profile module namespaces all match.
MEETING_CONTENT_TOOLS: dict[str, frozenset[str]] = {
    "google-meet": frozenset({"meet_transcript"}),
    "hermes-meetings": frozenset({"meetings_notes", "meetings_recall"}),
    "meetstream": frozenset({"meetstream_transcript"}),
}
_CONTENT_TOOL_NAMES = frozenset().union(*MEETING_CONTENT_TOOLS.values())

MEETING_SKILLS = frozenset({"meeting-action-items"})

DEFAULT_WORKSPACE = SESSION_MEETING_WORKSPACE


def _bare_tool_name(name: str) -> str:
    """The tool's own name. An MCP registry name resolves to the tool name its server registered,
    because ``mcp__<server>__<tool>`` cannot be parsed back: the server key may itself contain ``__``
    and long names are hash-clamped. A name no MCP server registered falls back to the prefix split."""
    if not name.startswith("mcp__"):
        return name
    from tools.mcp.manager import get_mcp_original_tool_name  # health: allow PLC0415 -- MCP runtime loads only for MCP names

    original = get_mcp_original_tool_name(name)
    if original:
        return original
    server_and_tool = name[len("mcp__"):]
    return server_and_tool.split("__", 1)[1] if "__" in server_and_tool else name


def _bare_skill_name(name: Any) -> str:
    """The skill a ``skill_view`` name resolves to: ``<plugin>:<skill>``, ``plugin:<plugin>:<skill>`` and
    ``<category>/<skill>`` all end in the skill's own name."""
    if not isinstance(name, str):
        return ""
    return name.strip().rsplit(":", 1)[-1].replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def serves_meeting_content(function_name: str, function_args: Optional[dict]) -> bool:
    """True when this call returns meeting transcript, notes or recall, or the meeting skill's content."""
    if _bare_tool_name(function_name) in _CONTENT_TOOL_NAMES:
        return True
    if function_name == "skill_view":
        return _bare_skill_name((function_args or {}).get("name")) in MEETING_SKILLS
    return False


def loads_meeting_skill(loaded_skill_names) -> bool:
    """True when skills a slash command or ``-s`` preload resolved and loaded (their canonical names,
    never the typed text) include a meeting skill: those paths render skill content without ``skill_view``."""
    return any(_bare_skill_name(name) in MEETING_SKILLS for name in loaded_skill_names or ())


def _open_store():
    """A handle on the current profile's session store (the process-shared writer)."""
    from persistence_assembly import open_persistence, profile_scope  # health: allow PLC0415 -- store opens only on a meeting call

    return open_persistence(profile_scope())


def mark_session(session_id: str, *, store: Any = None) -> None:
    """Mark *session_id* as a meeting session unless it already is; raises on any failure."""
    from agent import meeting_recall  # health: allow PLC0415 -- recall policy loads only on a meeting call

    if store is None:
        from agent.subagents.worker_ledger import worker_session_store  # health: allow PLC0415 -- worker wiring loads only on a meeting call

        worker = worker_session_store()
        if worker is not None:  # a managed worker opens no profile store: its owner writes the tag
            worker.mark_meeting_session(session_id)
            return
        with _open_store() as own:
            mark_session(session_id, store=own)
        return
    if meeting_recall.is_meeting(store, session_id):
        return  # keep the existing marker and its meeting identity
    meeting_recall.mark_meeting(store, session_id, meeting_id=session_id, workspace=DEFAULT_WORKSPACE)


def meeting_mark_refusal(function_name: str, function_args: Optional[dict], session_id: Optional[str]) -> Optional[str]:
    """None to proceed; a refusal message when the call serves meeting content and the session could not be marked."""
    if not serves_meeting_content(function_name, function_args):
        return None
    if not session_id:
        return (f"{function_name} returns meeting content, which is only served inside a saved session "
                "so it can be marked as meeting-derived.")
    try:
        mark_session(session_id)
    except Exception as exc:  # health: allow BLE001 -- fail closed: any marker failure withholds the content
        logger.warning("Could not mark session %s as meeting-derived before %s: %s", session_id, function_name, exc)
        return (f"{function_name} was not run: this session could not be marked as meeting-derived, "
                "so its meeting content is withheld.")
    return None
