"""Which llama-server child said what, read from the router's log.

The router multiplexes every child into one log. It announces each child as ``spawning server
instance with name=<model> on port <port>`` and prefixes that child's own lines with ``[<port>]``,
so a line is attributable to one model and one *instance* of it. A model's **generation** is the
ordinal of its latest spawn: it moves on every new child, whoever asked for it (autoload, idle
unload, manual eject, router restart, recycle).
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

# ggml's verdict once a Metal command buffer has failed (an OOM, typically): every later decode on
# that child answers HTTP 500 "Compute error" until the backend is recreated, i.e. the child is
# replaced. The router does not do that on its own (#132778).
BACKEND_ERROR_STATE_MARKER = "backend is in error state"

_SPAWN_RE = re.compile(r"spawning server instance with name=(?P<model>.+) on port (?P<port>\d+)\s*$")
_CHILD_RE = re.compile(r"^\[\s*(?P<port>\d+)\]")


class RouterLog:
    """Incremental, attributing reader of one router log."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._offset = 0
        self._generations: dict[str, int] = {}
        self._ports: dict[str, tuple[str, int]] = {}
        self._verdicts: dict[str, dict[int, str]] = {}

    def restart(self, offset: int) -> None:
        """A new router writes from ``offset``: the old one's children are gone. Generations keep
        counting, so an instance number is never reused."""
        with self._lock:
            self._offset = offset
            self._ports.clear()

    def generation(self, model_id: str) -> int:
        """Ordinal of the model's newest child instance; 0 = none seen."""
        with self._lock:
            self._read_new_lines()
            return self._generations.get(model_id, 0)

    def verdict(self, model_id: str, generation: int) -> str | None:
        """The error-state line logged by exactly this instance, else None."""
        with self._lock:
            self._read_new_lines()
            return self._verdicts.get(model_id, {}).get(generation)

    def _read_new_lines(self) -> None:
        try:
            size = self.path.stat().st_size
            if size < self._offset:  # truncated or rotated
                self._offset = 0
                self._ports.clear()
            if size == self._offset:
                return
            with open(self.path, "rb") as fh:
                fh.seek(self._offset)
                chunk = fh.read()
        except OSError:
            return
        complete = chunk.rfind(b"\n") + 1  # a half-written line waits for its end
        self._offset += complete
        for line in chunk[:complete].decode("utf-8", errors="replace").splitlines():
            self._observe(line)

    def _observe(self, line: str) -> None:
        child = _CHILD_RE.match(line)
        if child is None:
            spawn = _SPAWN_RE.search(line)
            if spawn is not None:
                model = spawn["model"]
                self._generations[model] = self._generations.get(model, 0) + 1
                self._ports[spawn["port"]] = (model, self._generations[model])
            return
        owner = self._ports.get(child["port"])
        # An unattributable line condemns nobody: killing the wrong model is worse than not acting.
        if owner is not None and BACKEND_ERROR_STATE_MARKER in line:
            model, generation = owner
            self._verdicts.setdefault(model, {})[generation] = line.strip()
