"""``python -m hermes_delegate`` — process bootstrap + the MCP stdio server.

Like every Hermes entry point, ``hermes_bootstrap`` is imported first (stdio/UTF-8 and import-path
fixes). It is optional here: a partial ``hermes update`` can leave it unregistered, and this
server is also importable from an install that never ran the bootstrap.
"""

from __future__ import annotations

try:
    import hermes_bootstrap
except ModuleNotFoundError:
    pass

from hermes_delegate.server import main

if __name__ == "__main__":
    raise SystemExit(main())
