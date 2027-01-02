"""Which stored prompts (``system_prompts``: prompt texts and tools pins) a session still names, checked for the few one
write touched. Its own module: callers load late, and a process left open across an update holds the older ``core``."""

from __future__ import annotations

PROMPT_UNREFERENCED_SQL = (
    "NOT EXISTS (SELECT 1 FROM sessions WHERE sessions.system_prompt_hash = p.hash) "
    "AND NOT EXISTS (SELECT 1 FROM sessions WHERE sessions.tool_names = p.hash)")


def drop_prompts_if_unreferenced(conn, *hashes: str | None) -> None:
    """Drop those of the few *hashes* one session write stored or replaced that no session names: no other row can have lost its last
    reference in it, so a new chat or a saved prompt does not walk every stored prompt while it holds the writer."""
    for prompt_hash in {value for value in hashes if value}:
        conn.execute(f"DELETE FROM system_prompts AS p WHERE p.hash = ? AND {PROMPT_UNREFERENCED_SQL}", (prompt_hash,))


_STORED_TEXT_SET = {"system_prompt_hash": "system_prompt_hash = ?, system_prompt = NULL", "tool_names": "tool_names = ?"}


def point_session_at_stored_text(conn, session_id: str, column: str, prompt_hash: str | None) -> None:
    """Point *column* (``system_prompt_hash`` or ``tool_names``) at an already stored text and drop the one it replaces
    when no other session names it."""
    previous = conn.execute(f"SELECT {column} FROM sessions WHERE id = ?", (session_id,)).fetchone()
    conn.execute(f"UPDATE sessions SET {_STORED_TEXT_SET[column]} WHERE id = ?", (prompt_hash, session_id))
    drop_prompts_if_unreferenced(conn, prompt_hash, previous[0] if previous else None)
