"""The respawn guard's ``blocker_auth`` evidence and its ``active_pr`` ownership
exemption (``hermes_cli.kanban_db_respawn_guard``).

A quota/auth ``tasks.last_failure_error`` stamp left by an older run must not park a card a newer
run superseded (#119070; live write-up shimpeiws/hermes-setup#545), and clearing the stamp stays
the operator's retry. Cooldown order, the ``crashed`` exclusion and the curated pattern live in
``test_kanban_db.py``.

``active_pr``: a card citing a PR that ANOTHER card published is only citing it —
gate, audit and merge lanes cite by contract, so re-spawning them cannot duplicate
that PR. Anything else (the cited PR is unowned, or the card's own) stays guarded.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _seed_ended_run(conn, tid, *, outcome, error=None, ended_at=5_000_000):
    """Claim ``tid`` and close its run with ``outcome``/``error``; the caller
    then resets the task row."""
    kb.claim_task(conn, tid)
    run_id = kb.get_task(conn, tid).current_run_id
    conn.execute(
        "UPDATE task_runs SET outcome=?, status='failed', ended_at=?, error=? WHERE id=?",
        (outcome, ended_at, error, run_id),
    )


def test_respawn_guard_ignores_stale_stamp_after_later_run(kanban_home):
    """A quota/auth ``last_failure_error`` left by an OLDER failure must not
    park the card once a later run ended without that diagnosis.

    The stamp is written only on failures and cleared only on success, an
    unblock, a manual reclaim, ``assign_task`` to another profile or a board transfer, so a run that ends
    ``blocked`` (observation timeout) or ``review_requested`` leaves the stale
    quota string behind.
    Judging the stamp instead of the latest run's own ``error`` parked ready
    cards forever — observed live in shimpeiws/hermes-setup#545 and the same
    wedge as upstream #119070 in the review lane.
    """
    with kbc.connect() as conn:
        stale_stamp = "pid 1 exited rate-limited (quota wall) — requeued"

        # Latest run ended ``blocked`` with no error text: the quota stamp is
        # stale and the card must be allowed to respawn.
        timed_out = kb.create_task(conn, title="timed out", assignee="a")
        _seed_ended_run(conn, timed_out, outcome="blocked")
        conn.execute(
            "UPDATE tasks SET status='ready', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=? WHERE id=?",
            (stale_stamp, timed_out),
        )

        # Same stale stamp on the review lane after a ``review_requested``
        # run — the #119070 wedge.
        handed_off = kb.create_task(conn, title="handed off", assignee="a")
        _seed_ended_run(conn, handed_off, outcome="review_requested")
        conn.execute(
            "UPDATE tasks SET status='review', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=? WHERE id=?",
            (stale_stamp, handed_off),
        )

        conn.commit()

        assert kbd.check_respawn_guard(conn, timed_out) is None
        assert kbd.check_respawn_guard(conn, handed_off, lane="review") is None


def test_respawn_guard_cleared_stamp_lets_operator_retry(kanban_home):
    """``unblock_task`` NULLs ``last_failure_error`` — the operator's "retry".

    A card blocked by a quota/auth ``gave_up`` run must respawn after a real
    unblock even though the run's recorded ``error`` still matches the blocker
    pattern: otherwise the cleared stamp buys nothing and the card re-parks on
    the next tick with no CLI escape left.
    """
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="auth gave up", assignee="a")
        _seed_ended_run(
            conn, tid, outcome="gave_up", error="provider authentication failed",
        )
        conn.execute(
            "UPDATE tasks SET status='blocked', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "consecutive_failures=2, last_failure_error=? WHERE id=?",
            ("provider authentication failed", tid),
        )
        conn.commit()

        # Guarded while still blocked-fresh: fresh auth evidence, stamp set.
        assert kbd.check_respawn_guard(conn, tid) == "blocker_auth"

        assert kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        assert kbd.check_respawn_guard(conn, tid) is None


# --- active_pr: the cited PR belongs to another card -------------------------


def _record_published_pr(conn, tid, url, *, profile="dev", ended_at=5_000_000):
    """Record the completed run that published ``url``.

    ``task_runs.metadata.published_pr`` is the guard's ownership evidence: a run
    that ends without it leaves the PR unowned (fail closed). ``ended_at`` sits
    outside the ``recent_success`` window so only ``active_pr`` can fire.
    """
    with kb.write_txn(conn):
        conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, outcome, started_at,"
            " ended_at, metadata) VALUES (?, ?, 'completed', 'completed', ?, ?, ?)",
            (tid, profile, ended_at, ended_at, json.dumps({"published_pr": url})),
        )


def test_active_pr_guard_exempts_a_card_citing_another_cards_pr(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gate/audit/merge card cites a PR **by contract**; when the PR was
    published by ANOTHER card, respawning the citing card cannot duplicate it.

    The 24h comment-wide window parked every such card on every verdict comment
    (measured: 52-70% of ``active_pr`` suppressions across five live boards).
    The publisher's own citation keeps the guard — that PR is its own.
    """
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)
    pr = "https://github.com/example/repo/pull/77"

    with kbc.connect() as conn:
        publisher = kb.create_task(conn, title="implement feature", assignee="engineer")
        _record_published_pr(conn, publisher, pr)
        gate = kb.create_task(conn, title="gate 2: verify", assignee="quality-engineer")
        kb.add_comment(conn, gate, author="quality-engineer",
                       body=f"Gate 2 verdict on {pr}: approved")
        kb.add_comment(conn, publisher, author="engineer", body=f"Opened {pr}")

        assert kbd.check_respawn_guard(conn, gate) is None
        assert kbd.check_respawn_guard(conn, publisher) == "active_pr"

        res = kbd.dispatch_once(conn, dry_run=True)
        assert gate in [s[0] for s in res.spawned]
        assert dict(res.respawn_guarded).get(publisher) == "active_pr"


def test_active_pr_guard_keeps_an_unowned_cited_pr_guarded(kanban_home: Path) -> None:
    """No card recorded publishing the cited PR → nothing proves it is not this
    card's own, so the guard fails closed (the duplicate-PR case #111910)."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="claims a PR", assignee="dev")
        kb.add_comment(conn, tid, author="dev",
                       body="Opened https://github.com/example/repo/pull/88")
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


def test_active_pr_guard_keeps_a_card_citing_its_own_and_another_cards_pr(
    kanban_home: Path,
) -> None:
    """One owned citation is enough to guard: a respawn could duplicate the
    card's own PR even though it also cites a sibling card's PR."""
    own = "https://github.com/example/repo/pull/44"
    other = "https://github.com/example/repo/pull/77"
    with kbc.connect() as conn:
        sibling = kb.create_task(conn, title="publisher", assignee="engineer")
        _record_published_pr(conn, sibling, other)
        tid = kb.create_task(conn, title="own pr plus review note", assignee="dev")
        _record_published_pr(conn, tid, own)
        kb.add_comment(conn, tid, author="dev",
                       body=f"Opened {own}; reviewed {other} as well")
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


def test_active_pr_guard_exempts_a_card_contracted_to_land_the_cited_pr(
    kanban_home: Path,
) -> None:
    """A merge card contracted to land an EXISTING PR cannot publish a new one;
    it cites that PR because landing it is its job."""
    pr = "https://github.com/example/repo/pull/99"
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="merge it", assignee="project-manager",
                             completion_contract=pr)
        kb.add_comment(conn, tid, author="project-manager",
                       body=f"Merged {pr} into integration")
        assert kbd.check_respawn_guard(conn, tid) is None
