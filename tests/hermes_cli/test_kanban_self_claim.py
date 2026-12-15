"""Opt-in board-scoped self-claim: an approved profile takes the next free ready card."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_boards as kbb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_self_claim as sc


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("alice", "bob", "mallory"):  # real profiles; only alice and bob join the pool
        (home / "profiles" / name).mkdir(parents=True)
        (home / "profiles" / name / "config.yaml").write_text("{}\n")  # identity marker
    kbb.create_board("team")
    kbc.init_db(board="team")
    sc.set_pool_member("team", "alice", models=["m-fast"])
    sc.set_pool_member("team", "bob", models=["m-fast"])
    return "team"


def test_two_pool_profiles_race_one_card_exactly_one_owns_it(board):
    with kbc.connect_closing(board=board) as conn:
        tid = kb.create_task(conn, title="free card")
    gate = Barrier(2)

    def take(profile):
        with kbc.connect_closing(board=board) as c:
            gate.wait(timeout=5)
            return sc.claim_next(c, profile, board=board)

    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(take, ("alice", "bob")))
    winners = [o.task for o in outcomes if o.task is not None]
    assert len(winners) == 1 and winners[0].id == tid
    with kbc.connect_closing(board=board) as conn:
        row = kb.get_task(conn, tid)
        assert row.status == "running" and row.assignee == winners[0].assignee
        kinds = [r["kind"] for r in conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (tid,))]
    assert kinds.count("claimed") == 1 and kinds.count("self_claimed") == 1


def test_outsiders_blocked_cards_pins_and_ordinary_cards_stay_untouched(board):
    with kbc.connect_closing(board=board) as conn:
        assigned = kb.create_task(conn, title="ordinary", assignee="carol")
        pinned = kb.create_task(conn, title="pinned", model_override="m-big")
        blocker = kb.create_task(conn, title="blocker")
        child = kb.create_task(conn, title="child", parents=[blocker])
        kb.block_task(conn, blocker, reason="waiting on human")
        # Unrelated profile: refused before any write, even with a free card around.
        out = sc.claim_next(conn, "mallory", board=board)
        assert out.task is None and out.reason == "not_in_pool"
        # Pool member: pinned model it cannot run, blocked card and blocked child never enter.
        out = sc.claim_next(conn, "alice", board=board)
        assert out.task is None and out.reason == "no_eligible_card"
        for tid, assignee in ((assigned, "carol"), (pinned, None), (blocker, None), (child, None)):
            row = kb.get_task(conn, tid)
            assert row.assignee == assignee and row.claim_lock is None
    # A board without a pool keeps today's behaviour: nobody self-claims.
    kbb.create_board("plain")
    kbc.init_db(board="plain")
    with kbc.connect_closing(board="plain") as conn:
        kb.create_task(conn, title="free")
        assert sc.claim_next(conn, "alice", board="plain").reason == "not_in_pool"
