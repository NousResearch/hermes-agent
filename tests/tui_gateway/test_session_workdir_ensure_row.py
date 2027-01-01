"""Regression tests for `_ensure_session_db_row()` when `session_key` is absent or empty."""

from __future__ import annotations

import pytest

from tui_gateway import session_workdir


@pytest.mark.parametrize("session", [{}, {"session_key": ""}, {"session_key": None}])
def test_ensure_session_db_row_returns_true_without_opening_store_when_key_missing(
    monkeypatch: pytest.MonkeyPatch, session: dict,
) -> None:
    """Missing/empty session_key returns True (not None) and never opens the session store."""
    monkeypatch.setattr(
        session_workdir,
        "_session_db",
        lambda *_a, **_kw: pytest.fail("store must not be opened when session_key is absent"),
    )
    assert session_workdir._ensure_session_db_row(session) is True
