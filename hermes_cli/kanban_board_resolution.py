"""Session scoped Kanban board resolution.

Project boards are a local session fallback. Explicit board pins and worker
fences remain authoritative.
"""
from __future__ import annotations

import contextlib
import os
import sqlite3
from contextvars import ContextVar, Token

_CURRENT_BOARD_OVERRIDE: ContextVar[str | None] = ContextVar("hermes_kanban_current_board_override", default=None)
_SESSION_PROJECT_BOARD: ContextVar[str | None] = ContextVar("hermes_kanban_session_project_board", default=None)
_PIN_FIRST_BOARD_RESOLUTION: ContextVar[bool] = ContextVar("hermes_kanban_pin_first_board_resolution", default=False)


@contextlib.contextmanager
def pin_first_board_resolution():
    """Resolve board paths env-pin-first for machine flows that enumerate boards."""
    token = _PIN_FIRST_BOARD_RESOLUTION.set(True)
    try:
        yield
    finally:
        _PIN_FIRST_BOARD_RESOLUTION.reset(token)


@contextlib.contextmanager
def scoped_current_board(slug: str):
    """Pin the active board for the current context only."""
    token: Token[str | None] = _CURRENT_BOARD_OVERRIDE.set(slug)
    try:
        yield
    finally:
        _CURRENT_BOARD_OVERRIDE.reset(token)


@contextlib.contextmanager
def session_project_board(slug: str | None):
    """Bind a Project board as this local session's non-explicit fallback."""
    token = _SESSION_PROJECT_BOARD.set(slug)
    try:
        yield
    finally:
        _SESSION_PROJECT_BOARD.reset(token)


def project_board_for_path(path: str, *, home=None, profile: str | None = None) -> str | None:
    """Read the owning profile's Project board without creating or migrating a DB."""
    try:
        from hermes_cli.kanban_db import _normalize_board_slug, board_exists, read_board_metadata
        from hermes_cli.projects_db import project_for_path, projects_db_path
        db_path = projects_db_path(home)
        if not db_path.is_file():
            return None
        conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1.0)
        conn.row_factory = sqlite3.Row
        try:
            project = project_for_path(conn, path, profile=profile)
        finally:
            conn.close()
        if project is None or not project.board_slug:
            return None
        slug = _normalize_board_slug(project.board_slug)
        if not slug or not board_exists(slug) or read_board_metadata(slug).get("archived"):
            return None
        return slug
    except (ImportError, OSError, sqlite3.Error, ValueError, TypeError, AttributeError):
        return None


def session_project_board_slug() -> str | None:
    """The current local session's valid Project board, unless a stronger pin/fence applies."""
    if _PIN_FIRST_BOARD_RESOLUTION.get() or os.environ.get("HERMES_KANBAN_DB", "").strip():
        return None
    try:
        from agent.delegation_context import explicit_board_intent_is_pinned
        if explicit_board_intent_is_pinned():
            return None
    except (ImportError, AttributeError, RuntimeError):
        return None
    slug = _SESSION_PROJECT_BOARD.get()
    if not slug:
        return None
    try:
        from hermes_cli.kanban_db import _normalize_board_slug, board_exists, read_board_metadata
        if not board_exists(slug) or read_board_metadata(slug).get("archived"):
            return None
        return _normalize_board_slug(slug)
    except (OSError, sqlite3.Error, ValueError, TypeError, AttributeError):
        return None
