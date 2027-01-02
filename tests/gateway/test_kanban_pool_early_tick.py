"""A freed pool agent takes its next card without waiting for the dispatch interval."""

import asyncio
from types import SimpleNamespace

from gateway import kanban_watchers as kw
from gateway import kanban_watchers_dispatcher as kwd
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_boards as kbb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_self_claim as sc
from hermes_cli.config import load_config


def _dispatcher(ticked):
    dispatcher = kwd._KanbanDispatcher(kb, kwd._resolve_dispatcher_settings({}, kb))
    dispatcher.tick_once_for_board = lambda slug, pool_only: ticked.append((slug, pool_only))
    return dispatcher


def test_only_a_pool_board_ticks_and_once_per_ended_run(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    for slug in ("team", "plain"):
        kbb.create_board(slug)
    sc.set_pool_member("team", "default")
    ticked: list = []
    dispatcher = _dispatcher(ticked)
    assert dispatcher.pool_boards() == ["team"]

    dispatcher.tick_freed_pools(["team"], load_config)
    dispatcher.tick_freed_pools(["team"], load_config)
    assert ticked == [], "nothing ended, nothing to hand out"
    with kbc.connect_closing(board="team") as conn:
        task = kb.create_task(conn, title="c", board="team")
        kb.claim_task(conn, task)
        kb.complete_task(conn, task, summary="ok", force=True)
    dispatcher.tick_freed_pools(["team"], load_config)
    dispatcher.tick_freed_pools(["team"], load_config)
    assert ticked == [("team", True)]


def test_without_a_pool_the_wait_between_ticks_is_one_sleep(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    naps: list = []

    async def nap(seconds):
        naps.append(seconds)

    runner = SimpleNamespace(_running=True, _sleep_between_ticks=nap)
    asyncio.run(kw.GatewayKanbanWatchersMixin._rest_until_next_tick(runner, _dispatcher([]), 60.0, load_config))
    assert [round(nap) for nap in naps] == [60]


def test_a_pause_saved_while_a_run_works_holds_at_the_early_look(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    kbb.create_board("team")
    sc.set_pool_member("team", "default")
    dispatcher = kwd._KanbanDispatcher(kb, kwd._resolve_dispatcher_settings({}, kb))
    dispatcher.tick_freed_pools(["team"], load_config)
    with kbc.connect_closing(board="team") as conn:
        first = kb.create_task(conn, title="first", board="team")
        waiting = kb.create_task(conn, title="waiting", board="team")
        kb.claim_task(conn, first)
        (home / "config.yaml").write_text("kanban:\n  max_spawn: 0\n", encoding="utf-8")
        kb.complete_task(conn, first, summary="ok", force=True)
        [(_slug, result)] = dispatcher.tick_freed_pools(["team"], load_config)
        assert result is not None and not result.spawned
        assert kb.get_task(conn, waiting).status == "ready"


def test_a_failing_early_look_does_not_end_the_wait(tmp_path, monkeypatch):
    naps: list = []

    async def nap(seconds):
        naps.append(seconds)

    def broken():
        raise RuntimeError("board list unreadable")

    runner = SimpleNamespace(_running=True, _sleep_between_ticks=nap)
    dispatcher = SimpleNamespace(pool_boards=broken)
    asyncio.run(kw.GatewayKanbanWatchersMixin._rest_until_next_tick(runner, dispatcher, 60.0, load_config))
    assert [round(seconds) for seconds in naps] == [60]
