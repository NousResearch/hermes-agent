"""Context-window checks split out of ``agent/agent_init.py``.

- ``minimum``: rejects a runtime whose window is below the 64K floor tool-calling needs.

Import the topic module directly; this package re-exports nothing.
"""

__all__: list[str] = []
