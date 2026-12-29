"""Redaction topic modules that outgrew ``agent/redact.py``.

``agent/redact.py`` stays the public entry point (``redact_sensitive_text`` and friends); its
older flat ``agent/redact_*.py`` siblings stay until touched. New redaction topics live here:

- ``array_params``: masks ``token[]=v`` query parameters in the strict URL pass.
- ``cdp_path``: masks the session token a Chrome DevTools URL carries in its path.
- ``field_dumps``: masks ``field password = "…"`` style labelled dumps and YAML config fields.
- ``flag_values``: tells a literal flag value from a reference (``--token $TOKEN``).
- ``exact_stream``: masks registered exact secret values (vault, secret sources, the sudo
  password) in output as it streams, before any output cap can cut a value in two.
- ``argv``: masks the item after a credential flag in an argument list.
- ``json_text``: redacts the strings of a JSON document one by one, as the text they stand for.
- ``prefix_matcher``: compiles the key-prefix patterns.
- ``gates``: the exact pre-gates that skip a pattern which cannot match a text.
- ``url``: decides whether a URL a tool is about to open (web_extract, browser_exec) carries a key.

Import the topic module directly; this package re-exports nothing.
"""

__all__: list[str] = []
