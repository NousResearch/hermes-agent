from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Generator, Optional

__all__ = [
    "CARD",
    "LINK",
    "SIDE",
    "SIDE_AGENT_TOOL_DROPS",
    "agent_connection_surface",
    "card_callback",
    "connection_surface",
    "scoped_connection_surface",
    "side_agent_tool_drops",
]

CARD = "card"
SIDE = "side"
LINK = "link"

_SURFACE: ContextVar[str] = ContextVar("hermes_connection_surface", default=LINK)


def connection_surface() -> str:
    return _SURFACE.get()


def card_callback(agent: Any) -> Optional[Callable[..., Any]]:
    """The agent's Connect card, or None while nobody looking at the chat can see one: the user then gets a link."""
    can_show = getattr(agent, "can_show_connect", None)
    return None if can_show is not None and not can_show() else getattr(agent, "connection_callback", None)


def agent_connection_surface(agent: Any) -> str:
    if card_callback(agent) is not None:
        return CARD
    return SIDE if getattr(agent, "side_agent", False) else LINK


SIDE_AGENT_TOOL_DROPS = frozenset({"manage_connections"})


def side_agent_tool_drops(agent: Any) -> frozenset:
    return SIDE_AGENT_TOOL_DROPS if getattr(agent, "side_agent", False) else frozenset()


@contextmanager
def scoped_connection_surface(surface: str) -> Generator[None, None, None]:
    token = _SURFACE.set(surface)
    try:
        yield
    finally:
        _SURFACE.reset(token)
