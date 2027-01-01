"""The function name of a ``tool_call`` entry, read one way for dict and object shapes.

A module of its own, not part of ``session_rules.turns``: a CLI or gateway still running when
``hermes update`` replaces the files keeps its old ``turns`` in memory, then loads
``agent.tool_executor`` from the new files on its first tool call. A name added to ``turns`` is
missing there and the ImportError kills the turn; a module that release never had is read fresh
from disk. Standard library only.
"""

from typing import Any


def tool_call_name(tc: Any) -> str:
    """Function name of a tool_call entry (dict or object); ``""`` when none. Gemini requires it on
    every ``role: tool`` message."""
    if isinstance(tc, dict):
        fn = tc.get("function")
        return (fn.get("name", "") or "") if isinstance(fn, dict) else ""
    return getattr(getattr(tc, "function", None), "name", "") or ""
