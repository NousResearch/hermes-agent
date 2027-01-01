"""The plain messages that mean ``/restart`` when they are the whole message.

The only list: messaging reads it in ``gateway/platforms/base.py``, Desktop from the copy
``scripts/dump_desktop_slash_registry.py`` writes to ``apps/desktop/src/lib/restart-phrases.json``.
Each entry must mean the same to Python's ``re`` and to JavaScript, both ignoring case.
"""

RESTART_PHRASES: tuple[str, ...] = (
    r"^(?:please\s+)?restart\s+(?:the\s+)?gateway[.!?\s]*$",
    r"^(?:please\s+)?restart\s+(?:the\s+)?hermes\s+gateway[.!?\s]*$",
    r"^(?:please\s+)?restart\s+hermes[.!?\s]*$",
)
