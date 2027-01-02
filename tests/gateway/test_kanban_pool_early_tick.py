"""A freed pool agent takes its next card without waiting for the dispatch interval."""

import asyncio
from types import SimpleNamespace

from gateway import kanban_watchers as kw
from gateway import kanban_watchers_dispatcher as kwd
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_boards as kbb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_self_claim as sc


def _dispatcher(ticked):
    dispatcher = kwd._KanbanDispatcher(kb, kwd._resolve_dispatcher_settings({}, kb))
    dispatcher.tick_once_for_board = lambda slug: ticked.append(slug)
    return dispatcher


def test_only_a_pool_board_ticks_and_once_per_ended_run(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    for slug in ("team", "plain"):
        kbb.create_board(slug)
    sc.set_pool_member("team", "default")
    ticked: list = []
    dispatcher = _dispatcher(ticked)
    assert dispatcher.pool_boards() == ["team"]

    dispatcher.tick_freed_pools(["team"])
    dispatcher.tick_freed_pools(["team"])
    assert ticked == [], "nothing ended, nothing to hand out"
    with kbc.connect_closing(board="team") as conn:
        task = kb.create_task(conn, title="c", board="team")
        kb.claim_task(conn, task)
        kb.complete_task(conn, task, summary="ok", force=True)
    dispatcher.tick_freed_pools(["team"])
    dispatcher.tick_freed_pools(["team"])
    assert ticked == ["team"]


def test_without_a_pool_the_wait_between_ticks_is_one_sleep(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    naps: list = []

    async def nap(seconds):
        naps.append(seconds)

    runner = SimpleNamespace(_running=True, _sleep_between_ticks=nap)
    asyncio.run(kw.GatewayKanbanWatchersMixin._rest_until_next_tick(runner, _dispatcher([]), 60.0))
    assert naps == [60.0]
