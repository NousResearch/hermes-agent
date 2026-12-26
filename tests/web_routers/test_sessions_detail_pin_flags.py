"""GET /api/sessions/{id} returns the same JSON types as the list route.

Storage hands the row builders SQLite integers — ``_row_cells`` emits ``int(self.archived)`` and
``int(self.pinned)`` — and the list route normalises both before serialising (archived/pinned at
``list_sessions``). The detail route returned whatever the builder produced, so the same session
came back as ``archived: 0, pinned: 1`` from one endpoint and ``archived: false, pinned: true``
from the other: clients that branch on truthiness of a *bool* (pin toggles, archive filters) read
``0`` and ``1`` differently from ``false``/``true`` in typed clients, and the two endpoints
disagreed about the same row.

The contract is the list route's: booleans leave the API. Pinned here rather than in the e2e
dashboard suite because the defect is in the handler, not in SQLite locking.

The store is doubled at the ``sessions.get`` seam rather than at ``_with_db``: stub ``_with_db``
and it hands back a row instead of running the handler, so nothing under test executes — the first
draft did exactly that and "failed" against both the fixed and the unfixed code. ``summary`` is
absent from the double on purpose, which takes the record branch: that is the one that reaches
``as_session_row()`` and therefore the uncast integers.
"""

from __future__ import annotations

import asyncio
import types

from hermes_cli.web_routers import sessions as sessions_router


class _Record:
    def __init__(self, row: dict) -> None:
        self._row = row

    def as_session_row(self) -> dict:
        return dict(self._row)


class _Sessions:
    """``get`` only — no ``summary``, so the handler takes the record branch."""

    def __init__(self, row: dict) -> None:
        self._row = row

    def get(self, session_id: str) -> _Record:
        return _Record(self._row)


def _detail_with_row(monkeypatch, row: dict) -> dict:
    store = types.SimpleNamespace(sessions=_Sessions(row))

    monkeypatch.setattr(sessions_router, "_resolve_session_id", lambda store, sid: sid)
    monkeypatch.setattr(
        sessions_router, "_with_db", lambda profile, fn, *, read_only: fn(store)
    )

    return asyncio.run(sessions_router.get_session_detail("sess-1", None, None))


def test_detail_casts_pin_flags_to_booleans(monkeypatch):
    detail = _detail_with_row(
        monkeypatch, {"id": "sess-1", "archived": 0, "pinned": 1, "source": "local"}
    )

    assert detail["archived"] is False, "detail must not leak the SQLite integer"
    assert detail["pinned"] is True


def test_detail_keeps_false_pin_flags(monkeypatch):
    detail = _detail_with_row(
        monkeypatch, {"id": "sess-1", "archived": 1, "pinned": 0, "source": "local"}
    )

    assert detail["archived"] is True
    assert detail["pinned"] is False
