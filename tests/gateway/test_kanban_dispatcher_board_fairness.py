"""A busy board cannot repeatedly take the only free worker slot (#144104)."""

from types import SimpleNamespace

from gateway import kanban_watchers_dispatcher as kwd
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_dispatch import DispatchResult


def test_board_order_advances_on_launch_not_on_full_ticks(monkeypatch):
    settings = kwd._resolve_dispatcher_settings({"max_in_progress": 1}, kb)
    dispatcher = kwd._KanbanDispatcher(kb, settings)
    monkeypatch.setattr(dispatcher, "_board_slugs", lambda: ["busy", "quiet"])

    # Both boards have work; dispatch_once's global cap allows at most
    # one winner until the current worker frees its slot.
    slot = SimpleNamespace(available=True)

    def dispatch(slug):
        if not slot.available:
            return DispatchResult()
        slot.available = False
        return DispatchResult(spawned=[(f"{slug}-task", "coder", "/workspace")])

    monkeypatch.setattr(dispatcher, "tick_once_for_board", dispatch)

    def winners():
        return [slug for slug, result in dispatcher.tick_once() if result.spawned]

    assert winners() == ["busy"]
    assert winners() == []
    slot.available = True
    assert winners() == ["quiet"]
    slot.available = True
    assert winners() == ["busy"]
