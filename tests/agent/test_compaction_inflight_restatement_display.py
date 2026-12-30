"""Shared transcript-surface reader kept for importers outside this file.

The tests that lived here are replaced by ``tests/agent/compaction/test_compaction_d6a_properties.py`` (section
g1). ``_surface_texts`` stays because other test modules import it; rehome it and delete this module once they
no longer do.
"""

from __future__ import annotations


def _surface_texts(db, sid):
    """Every user-visible transcript read of *sid*, as ``{surface: [text of each shown row]}``."""
    from tui_gateway import server
    from hermes_cli.cli_agent_setup_mixin import _collect_resume_entries
    from hermes_cli.web_routers.sessions import _project_for_display
    from persistence.conversation.messages import ConversationRequest, TranscriptRead, TranscriptView

    def page(view):
        rows = db.messages.read_transcript(sid, TranscriptRead(view=view, limit=500, latest=True, include_lineage=True))
        return _project_for_display([row.as_wire_row() for row in rows], inline_images=False)

    display = [m.as_openai_message() for m in db.messages.read_resume_conversations(sid).display]
    history = [m.as_openai_message() for m in db.messages.read_conversation(
        sid, ConversationRequest(include_lineage=True, include_row_ids=True))]
    reads = {
        "desktop /messages include_compacted": page(TranscriptView.DISPLAY),
        "desktop /messages active": page(TranscriptView.ACTIVE),
        "session.history": server._history_to_messages(history),
        "session.resume display": server._history_to_messages(display),
        "cli --resume recap": [{"content": text} for role, text in _collect_resume_entries(display, {}, str)[0]
                               if role == "user"],
        "timeline": [{"content": e.preview} for e in db.messages.read_session_timeline(sid, limit=500).entries],
    }
    def text(m):
        shown = m.get("display_content") if m.get("display_content") is not None else m.get("content", m.get("text"))
        return str(shown)

    return {name: [text(m) for m in rows if m.get("display_kind") != "hidden"] for name, rows in reads.items()}
