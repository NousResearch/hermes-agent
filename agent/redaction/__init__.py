"""Redaction topic modules that outgrew ``agent/redact.py``.

``agent/redact.py`` stays the public entry point (``redact_sensitive_text`` and friends); its
older flat ``agent/redact_*.py`` siblings stay until touched. New redaction topics live here:

- ``cdp_path``: masks the session token a Chrome DevTools URL carries in its path.
- ``field_dumps``: masks ``field password = "…"`` style labelled dumps and YAML config fields.

Import the topic module directly; this package re-exports nothing.
"""

__all__: list[str] = []
