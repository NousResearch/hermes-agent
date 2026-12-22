"""Who asked for an extension install: the closed ``origin`` on ``hermes.extension.install.count``.

An install path is shared by deliberate and automatic callers (a user's ``hermes plugins install``,
the default-plugins pass and the left-core migration all reach ``dashboard_install_plugin``), so the
emitter cannot tell them apart. Each entry point names its origin around the call instead; the
OUTERMOST name wins, because the outermost caller is the one who asked (an agent tool driving the
user-facing install path stays ``agent``, a default-plugin pass going through the migrator's
installer stays ``default``). Nothing named reads ``unknown``. Stdlib only: entry points import it
before any metrics gate.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_ORIGIN: ContextVar[str | None] = ContextVar("hermes_extension_install_origin", default=None)


@contextmanager
def install_origin(origin: str) -> Iterator[None]:
    """Attribute extension installs inside the block to *origin*, unless an outer block named one."""
    token = _ORIGIN.set(origin) if _ORIGIN.get() is None else None
    try:
        yield
    finally:
        if token is not None:
            _ORIGIN.reset(token)


def current_install_origin() -> str | None:
    """The origin the outermost enclosing :func:`install_origin` named, else None."""
    return _ORIGIN.get()
