"""Redaction topic modules that outgrew ``agent/redact.py``.

``agent/redact.py`` stays the public entry point (``redact_sensitive_text`` and friends); its
older flat ``agent/redact_*.py`` siblings stay until touched. New redaction topics live here:

- ``array_params``: masks ``token[]=v`` query parameters in the strict URL pass.
- ``cdp_path``: masks the session token a Chrome DevTools URL carries in its path.
- ``field_dumps``: masks ``field password = "…"`` style labelled dumps and YAML config fields.
- ``file_reads``: finds the files a shell command's readers (``cat``, ``grep``, ...) print.
- ``process_env``: tells commands that print a running process's environment (``ps e``, ``/proc/<pid>/environ``).
- ``exact_stream``: masks registered exact secret values (vault, secret sources, the sudo
  password) in output as it streams, before any output cap can cut a value in two.
- ``login_files``: names the credential files of a Hermes home and masks a field in them that has no end.
- ``store_values``: masks the values of Hermes' own stores that have no telling key name (``proxy_token``).
- ``prefix_matcher``: compiles the key-prefix patterns.
- ``gates``: the exact pre-gates that skip a pattern which cannot match a text.
- ``tool_results``: masks known key formats in the result of an MCP, web, browser or plugin tool,
  string by string when the result is JSON.
- ``url``: decides whether a URL a tool is about to open (web_extract, browser_exec) carries a key.
- ``review_copy``: the flagged command as the smart-approval reviewer reads it.

Import the topic module directly; this package re-exports nothing.
"""

__all__: list[str] = []
