"""Window observation and JavaScript lifetime owned by one desktop backend."""
import contextlib
from dataclasses import dataclass, field
from typing import Any

from tools.computer_use import program
from tools.computer_use.atspi_page import Page


@dataclass(frozen=True)
class Dialog:
    """An observed direct transient, never an input destination or an implicit bind."""
    child: dict[str, int]
    parent: dict[str, Any]

    def dismissed(self, target, windows) -> bool:
        return (target == self.child and not lookup(windows, self.child)
                and lookup(windows, self.parent) == self.parent)


@dataclass
class Notebook:
    owner: tuple[str, int | None] | None = None
    state: dict[str, Any] = field(default_factory=dict)
    target: dict[str, int] | None = None
    elements: list[dict[str, Any]] = field(default_factory=list)
    windows: list[dict[str, Any]] = field(default_factory=list)
    observed: bool = False  # shot() or a live read filled ``windows``; any other capture did not
    hidden: dict[str, Any] | None = None  # the bound window's row when ``windows`` lacks it (minimized, say)
    page: Page | None = None  # what the captured browser window showed, where that can be told
    dialog: Dialog | None = None
    _runtime: program.Runtime | None = None

    @property
    def runtime(self) -> program.Runtime:
        if self._runtime is None:
            self._runtime = program.Runtime()
        return self._runtime

    def reset_worker(self) -> None:
        worker, self._runtime = self._runtime, None
        if worker is not None:
            worker.close()

    def invalidate(self) -> None:
        self.dialog = None
        self.target = None
        self.elements = []
        self.windows = []
        self.observed = False
        self.hidden = None
        self.page = None

    def close(self) -> None:
        self.reset_worker()
        self.invalidate()
        self.state = {}
        self.owner = None

    def scope(self, session: str, epoch: int | None) -> None:
        if not session or self.owner != (session, epoch):
            self.close()
            self.owner = (session, epoch)


def lookup(windows, target):
    """Compare the pair, never an application name or a free-floating window number."""
    if not target:
        return None
    return next((w for w in windows if (w["pid"], w["window_id"]) == (target["pid"], target["window_id"])), None)


def established(book, target):
    """The bound window's row where code may read it anew before its input. Such a read takes in whatever page is there,
    so after a capture outside ``shot()`` it needs a known page: an equal title does not prove it is the same one."""
    return lookup(book.windows, target) if book.observed or book.page else None


def binding(backend):
    book = getattr(backend, "notebook", None)
    if book is None or not book.target:
        return None
    app = getattr(backend, "_last_app", None)
    if app is None:
        with contextlib.suppress(Exception):
            app = (backend.input_target() or {}).get("app")
    return lookup(book.windows, book.target) or {**book.target, "app": app or ""}