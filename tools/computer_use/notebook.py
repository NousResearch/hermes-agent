"""Transient JS data owned by a single desktop backend, not the Python process."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Notebook:
    owner: tuple[str, int | None] | None = None
    state: dict[str, Any] = field(default_factory=dict)
    target: dict[str, int] | None = None
    elements: list[dict[str, Any]] = field(default_factory=list)

    def invalidate(self) -> None:
        self.target = None
        self.elements = []

    def scope(self, session: str, epoch: int | None) -> None:
        if not session or self.owner != (session, epoch):
            self.invalidate()
            self.state = {}
            self.owner = (session, epoch)
