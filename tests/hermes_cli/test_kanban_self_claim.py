"""Opt-in board-scoped self-claim: an approved profile takes the next free ready card."""

import os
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
        (home / "profiles" / name / "config.yaml").write_text("{}\n", encoding="utf-8")  # identity marker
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


def _set_skills(conn, tid):
    conn.execute("UPDATE tasks SET skills = ? WHERE id = ?", ('["secret-skill"]', tid))
    conn.commit()


def _add_blocker(conn, tid):
    kb.link_tasks(conn, kb.create_task(conn, title="new blocker"), tid)


_CONCURRENT_CHANGES = {
    "set_model": lambda c, tid, board: kb.set_model_override(c, tid, "m-big"),
    "skills": lambda c, tid, board: _set_skills(c, tid),
    "assign": lambda c, tid, board: kb.assign_task(c, tid, "carol"),
    "block": lambda c, tid, board: kb.block_task(c, tid, reason="hold"),
    "new_parent": lambda c, tid, board: _add_blocker(c, tid),
    "pool_rm": lambda c, tid, board: sc.remove_pool_member(board, "alice"),
}


@pytest.mark.parametrize("change", sorted(_CONCURRENT_CHANGES))
def test_eligibility_change_between_selection_and_claim_is_rechecked_in_txn(board, monkeypatch, change):
    """A concurrent writer that lands after candidate selection but before the claim
    transaction (set-model, skill pin, assignment, block, new blocker, pool removal)
    must make the member skip the card, never own it."""
    with kbc.connect_closing(board=board) as conn:
        tid = kb.create_task(conn, title="free card")
    real_take = sc._try_take

    def racing_take(conn, task_id, *args, **kwargs):
        with kbc.connect_closing(board=board) as other:  # separate writer, own connection
            _CONCURRENT_CHANGES[change](other, task_id, board)
        return real_take(conn, task_id, *args, **kwargs)

    monkeypatch.setattr(sc, "_try_take", racing_take)
    with kbc.connect_closing(board=board) as conn:
        out = sc.claim_next(conn, "alice", board=board)
        assert out.task is None and out.reason == "no_eligible_card"
        row = kb.get_task(conn, tid)
        assert row.claim_lock is None and row.assignee != "alice"
        kinds = [r["kind"] for r in conn.execute("SELECT kind FROM task_events WHERE task_id = ?", (tid,))]
    assert "self_claimed" not in kinds and "claimed" not in kinds


def test_mixed_case_pool_add_claim_list_rm_use_canonical_profile(board):
    sc.set_pool_member(board, "Carol", models=["m-fast"])
    assert "carol" in sc.read_pool(board) and "Carol" not in sc.read_pool(board)
    with kbc.connect_closing(board=board) as conn:
        tid = kb.create_task(conn, title="free card")
    prof = Path(os.environ["HERMES_HOME"]) / "profiles" / "carol"
    prof.mkdir(parents=True)
    (prof / "config.yaml").write_text("{}\n", encoding="utf-8")
    with kbc.connect_closing(board=board) as conn:
        out = sc.claim_next(conn, "CAROL", board=board)
        assert out.reason == "claimed" and out.task.id == tid and out.task.assignee == "carol"
        assert [t.id for t in kb.list_tasks(conn, assignee="Carol")] == [tid]
    sc.remove_pool_member(board, "CaRoL")
    assert "carol" not in sc.read_pool(board)
