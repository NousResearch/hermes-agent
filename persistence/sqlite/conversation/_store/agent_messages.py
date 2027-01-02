"""Whether a chat's stored history holds another agent's message (``session_rules.agent_message_view``)."""
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sql_common import _id_chunks, _in_one_read, _placeholders
from session_rules.agent_message_view import carries_agent_message, label_marks


def has_agent_message(holder: StoreHolder, session_ids: list[str], message_id: str) -> bool:
    def _find(conn):
        for chunk in _id_chunks(session_ids):
            rows = conn.execute(
                f"SELECT role, content, display_kind, tool_name FROM messages WHERE session_id IN ({_placeholders(chunk)}) "
                "AND (active = 1 OR compacted = 1) AND role IN ('user', 'tool') AND instr(content, ?) AND instr(content, ?)",
                (*chunk, *label_marks(message_id)))
            if any(carries_agent_message(*row, message_id) for row in rows):
                return True
        return False
    return _in_one_read(holder, _find)
