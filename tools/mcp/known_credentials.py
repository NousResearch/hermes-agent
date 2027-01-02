"""The credentials the caller of a connect knows, hidden while the connect's error text is still whole.

A mask that runs on the finished error misses a token that a length limit or a pattern already cut.

A module of its own: a process that outlives ``hermes update`` keeps ``errors`` and ``models`` in memory
and loads newer modules beside them, so a name added to those would fail there.
"""

import contextvars
from typing import Callable

# The connect's tasks inherit it. ``str`` changes nothing: only ``hermes doctor --live`` sets a mask.
mask_known: contextvars.ContextVar[Callable[[str], str]] = contextvars.ContextVar("mcp_mask_known", default=str)
