"""Which card opened a PR — ``active_pr`` must not park a card over a sibling's PR it cites.

Regression for #147231 item 2 ("any comment on the task with a PR URL anchors the hold"),
in the guard step of :func:`hermes_cli.kanban_db_dispatch.check_respawn_guard` that treats
*any* GitHub PR URL in *any* comment on a card as "this card's prior worker already opened
a PR". Comments are also written about other cards, so a citation parked an unrelated ready
card for the whole 24 h window.

Seeded from a real board (not invented): a deploy/QA gate card — assignee ``code-monkey``,
all four parents ``done`` — was held for hours with zero workers spawned. The gateway
reported it every five minutes: ``kanban dispatcher stuck: ready queue non-empty for 256
consecutive ticks but 0 workers spawned. Last tick held back: active_pr=1, paused=10``.
The comment that held it (author ``code-monkey``, the card's OWN assignee, so comment
authorship cannot tell the two cards apart) read::

    Finding for this card's battery, from #C6 (`t_44f96ba3`, PR
    https://github.com/elight/hermes-agent/pull/14).

pull/14 belongs to ``#C6``: that card's own workers recorded it on their closing runs. The
measured run metadata (real bytes) keys the URL under ``pr`` / ``pr_head``, not under any
fixed name — the key is free-form worker prose, so the URL *value* is what identifies a
publication, and a reader that looks only for one key name sees nothing::

    {"branch": "c6/t_44f96ba3-resume-runtimes-on-reconnect", "commit": "d8b8e9e5c6",
     "pr": "https://github.com/elight/hermes-agent/pull/14",
     "pr_base": "reconnect-optimization", "pr_state": "OPEN, MERGEABLE, head == pushed sha"}

The gate card has no record of any PR at all. Nothing about it says "an implementer is
waiting on a review"; only the citation does.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

PUBLISHED_PR = "https://github.com/elight/hermes-agent/pull/14"
OTHER_PR = "https://github.com/elight/hermes-agent/pull/13"

# Verbatim shape of the comment that held the real card (comment ids differ only in the
# prose the QA worker wrapped around it).
SIBLING_CITATION = (
    f"Finding for this card's battery, from #C6 (`t_44f96ba3`, PR {PUBLISHED_PR}).\n\n"
    "`evals/liveness/ws_orphan_reconnect.py` is RED at the branch tip before #C6's diff."
)


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture(autouse=True)
def _spawnable_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)


def _publish_pr(conn, task_id: str, url: str, *, profile: str = "dev", age_seconds: int = 7200) -> None:
    """Record ``url`` as a PR ``task_id``'s own worker published.

    Byte-for-byte the shape the real board writes: ``kanban_db`` lands the worker's
    metadata dict on the closing run, and the worker names the PR under its own
    free-form key (measured: ``pr``). Asserted after the write so a fixture that
    silently stops matching the real schema fails here, not in a false green.

    The closing run is ``review_requested`` (the measured outcome on the real
    publisher's runs) and is backdated past the 1 h ``recent_success`` window, so what
    the assertions below measure is the ``active_pr`` step and nothing else.
    """
    now = int(time.time())
    metadata = {
        "branch": "c6/t_44f96ba3-resume-runtimes-on-reconnect",
        "commit": "d8b8e9e5c6",
        "pr": url,
        "pr_state": "OPEN, MERGEABLE, head == pushed sha",
        "worker_session_id": "local-fixture",
    }
    with kb.write_txn(conn):
        conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at,"
            " summary, metadata) VALUES (?, ?, 'completed', 'review_requested', ?, ?, ?, ?)",
            (task_id, profile, now - age_seconds - 60, now - age_seconds,
             f"Opened {url}", json.dumps(metadata)),
        )
    stored = conn.execute(
        "SELECT metadata FROM task_runs WHERE task_id = ? ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()["metadata"]
    assert url in json.loads(stored).values(), stored


def _record_url_on_closing_run(conn, task_id: str, key: str, url: str, *, ended_at: int,
                               profile: str = "reviewer") -> None:
    """Land a closing run on ``task_id`` whose metadata files ``url`` under ``key`` at ``ended_at``.

    NOT the same thing as publishing the PR. A QA, review, follow-up or ship card files the
    PR it worked on as a matter of course (measured: ``elight/catsdb/pull/14`` is recorded on
    two cards; ``elight/llmbox/pull/38`` on the card that opened it AND on an ADR-renumber
    card that worked on it afterwards). So a record answers "who handled this PR", and the
    only ordering the guard can read out of it is ``ended_at`` — metadata lands when the run
    closes, which is the instant the card started vouching for the URL.
    """
    with kb.write_txn(conn):
        conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at,"
            " summary, metadata) VALUES (?, ?, 'completed', 'completed', ?, ?, ?, ?)",
            (task_id, profile, ended_at - 60, ended_at, f"worked on {url}", json.dumps({key: url})),
        )


def _comment(conn, task_id: str, body: str, *, author: str = "dev") -> int:
    """Add a comment and return its stored epoch, so sibling records can be timed against it."""
    kb.add_comment(conn, task_id, author=author, body=body)
    row = conn.execute(
        "SELECT created_at FROM task_comments WHERE task_id = ? ORDER BY id DESC LIMIT 1", (task_id,),
    ).fetchone()
    stamp = kb._to_epoch(row["created_at"])
    assert stamp is not None, f"fixture comment has no parseable stamp: {row['created_at']!r}"
    return stamp


def _guard(conn, task_id: str) -> str | None:
    return kbd.check_respawn_guard(conn, task_id)


def test_cited_sibling_pr_does_not_park_the_citing_card(kanban_home: Path) -> None:
    """The measured incident: a citation of a sibling's published PR must not hold.

    Before the fix the gate card returns ``active_pr`` and is never spawned, while the
    sibling's PR — not this card's — is what the comment is about.
    """
    with kbc.connect() as conn:
        sibling = kb.create_task(conn, title="C6 sibling implementation", assignee="dev")
        _publish_pr(conn, sibling, PUBLISHED_PR)

        gate = kb.create_task(conn, title="deploy + QA gate", assignee="dev")
        kb.add_comment(conn, gate, author="dev", body=SIBLING_CITATION)

        assert _guard(conn, gate) is None
        spawned = [s[0] for s in kbd.dispatch_once(conn, dry_run=True).spawned]
        assert gate in spawned


def test_own_published_pr_still_parks_the_card(kanban_home: Path) -> None:
    """The protection stays: the card that published the PR is not re-spawned against it."""
    with kbc.connect() as conn:
        own = kb.create_task(conn, title="implementer own pr", assignee="dev")
        _publish_pr(conn, own, PUBLISHED_PR)
        kb.add_comment(conn, own, author="dev", body=f"Opened {PUBLISHED_PR} for review.")

        assert _guard(conn, own) == "active_pr"
        res = kbd.dispatch_once(conn, dry_run=True)
        assert own not in [s[0] for s in res.spawned]
        assert dict(res.respawn_guarded)[own] == "active_pr"


def test_pr_url_no_card_is_recorded_as_publishing_still_parks(kanban_home: Path) -> None:
    """Fail closed, as today: a worker that reported its PR only in prose stays protected."""
    with kbc.connect() as conn:
        fresh = kb.create_task(conn, title="reported in prose only", assignee="dev")
        kb.add_comment(conn, fresh, author="dev", body=f"Opened {PUBLISHED_PR} for review.")

        assert _guard(conn, fresh) == "active_pr"


def test_both_publisher_and_citer_are_recorded_parks_the_citer(kanban_home: Path) -> None:
    """Ambiguity never costs a duplicate PR: if the citing card also names the PR in its own
    run record, authorship is not decidable and the guard holds."""
    with kbc.connect() as conn:
        sibling = kb.create_task(conn, title="sibling", assignee="dev")
        _publish_pr(conn, sibling, PUBLISHED_PR)
        both = kb.create_task(conn, title="cites it AND names it in its own run", assignee="dev")
        _publish_pr(conn, both, PUBLISHED_PR)
        kb.add_comment(conn, both, author="dev", body=SIBLING_CITATION)

        assert _guard(conn, both) == "active_pr"


def test_comment_mixing_a_foreign_pr_with_an_unattributed_pr_parks_the_card(kanban_home: Path) -> None:
    """One unknown URL in the comment is enough: the fix can only narrow the guard."""
    with kbc.connect() as conn:
        sibling = kb.create_task(conn, title="sibling", assignee="dev")
        _publish_pr(conn, sibling, PUBLISHED_PR)
        mixed = kb.create_task(conn, title="two PRs, one unattributed", assignee="dev")
        kb.add_comment(
            conn, mixed, author="dev",
            body=f"Battery note, from the sibling (PR {PUBLISHED_PR}); my own run also "
                 f"touched {OTHER_PR} but recorded nothing.",
        )

        assert _guard(conn, mixed) == "active_pr"


def test_pr_number_is_matched_whole_not_as_a_prefix(kanban_home: Path) -> None:
    """``pull/1`` is not ``pull/14``: a sibling's low-numbered PR must not lend its
    attribution to a citation of a different PR that nobody published."""
    with kbc.connect() as conn:
        sibling = kb.create_task(conn, title="sibling owns pull/1", assignee="dev")
        _publish_pr(conn, sibling, "https://github.com/elight/hermes-agent/pull/1")
        gate = kb.create_task(conn, title="gate cites pull/14", assignee="dev")
        kb.add_comment(conn, gate, author="dev", body=SIBLING_CITATION)

        assert _guard(conn, gate) == "active_pr"


def test_pr_number_is_matched_whole_in_either_direction(kanban_home: Path) -> None:
    """The other prefix direction: a recorded ``pull/140`` must not vouch for a cited
    ``pull/14``. The SQL candidate filter matches on a substring by design; the whole-key
    comparison is what stops a bigger PR number laundering a citation of a smaller one."""
    with kbc.connect() as conn:
        sibling = kb.create_task(conn, title="sibling owns pull/140", assignee="dev")
        _publish_pr(conn, sibling, "https://github.com/elight/hermes-agent/pull/140")
        gate = kb.create_task(conn, title="gate cites pull/14", assignee="dev")
        kb.add_comment(conn, gate, author="dev", body=SIBLING_CITATION)

        assert _guard(conn, gate) == "active_pr"


def test_attribution_survives_a_differently_spelled_url(kanban_home: Path) -> None:
    """Detection stays as broad as the regex it replaces (``http``, any case) and the
    attribution still recognises the same PR: a spelling difference must neither skip the
    guard silently nor hide a sibling's publication."""
    with kbc.connect() as conn:
        sibling = kb.create_task(conn, title="sibling", assignee="dev")
        _publish_pr(conn, sibling, PUBLISHED_PR)
        gate = kb.create_task(conn, title="gate cites it sloppily", assignee="dev")
        kb.add_comment(
            conn, gate, author="dev",
            body="Battery finding, from the sibling: "
                 "HTTP://GitHub.COM/Elight/Hermes-Agent/pull/14 is red at its tip.",
        )

        assert _guard(conn, gate) is None


def test_an_unattributed_pr_url_parks_the_card_whatever_its_spelling(kanban_home: Path) -> None:
    """The counterpart to the case above, and the one that catches a narrowed matcher: an
    unattributed PR written as ``HTTP://`` in mixed case is still a PR this card may have
    opened, so it must still hold the lane. A detector that only read canonical ``https``
    would lift here — silently widening a fail-closed rule."""
    with kbc.connect() as conn:
        fresh = kb.create_task(conn, title="prose only, sloppy spelling", assignee="dev")
        kb.add_comment(
            conn, fresh, author="dev",
            body="Opened HTTP://GitHub.COM/Elight/Hermes-Agent/pull/14 for review.",
        )

        assert _guard(conn, fresh) == "active_pr"


def test_contract_binding_on_another_card_does_not_lift_the_hold(kanban_home: Path) -> None:
    """A sibling's ``completion_contract`` is a declaration, not a dated publication.

    Round-1 review: the acceptance store may bind an exact PR URL into
    ``tasks.completion_contract`` for ANY card that declares it — including a review or QA
    card whose acceptance *is* someone else's PR — and the binding carries no timestamp the
    guard can order against a comment. So it can identify this card's own PR, but it can
    never prove a sibling published it first. Measured: 0 cards on all 13 local boards bind
    a PR URL in a contract, so nothing real depended on the old lift.
    """
    with kbc.connect() as conn:
        sibling = kb.create_task(conn, title="sibling bound its contract", assignee="dev")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET completion_contract = ? WHERE id = ?", (PUBLISHED_PR, sibling))
        gate = kb.create_task(conn, title="gate cites it", assignee="dev")
        kb.add_comment(conn, gate, author="dev", body=SIBLING_CITATION)

        assert _guard(conn, gate) == "active_pr"
        assert _guard(conn, sibling) is None  # the owner has no PR comment; nothing to hold


def test_own_contract_anchors_even_though_a_sibling_recorded_first(kanban_home: Path) -> None:
    """This card's own record wins over an earlier sibling's: it still holds the lane.

    Otherwise a card that declared the PR as its contract could be de-protected by some other
    card that filed the same URL earlier, which is the fail-open this round is about.
    """
    with kbc.connect() as conn:
        earlier = kb.create_task(conn, title="recorded the URL long ago", assignee="reviewer")
        _record_url_on_closing_run(conn, earlier, "pr_reviewed", PUBLISHED_PR,
                                   ended_at=int(time.time()) - 86_400)
        own = kb.create_task(conn, title="declared the PR as its contract", assignee="dev")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET completion_contract = ? WHERE id = ?", (PUBLISHED_PR, own))
        kb.add_comment(conn, own, author="dev", body=f"Opened {PUBLISHED_PR} for review.")

        assert _guard(conn, own) == "active_pr"


# --------------------------------------------------------------------------- round 2: the opener keeps its protection
#
# Review round 1 found the fail-open in the round-1 rule: it treated ANY card whose run
# metadata contains the URL as that PR's publisher, and filing a handled PR on your own run
# is routine. The opener's protection — the #111910 case, a worker that reported its PR only
# in comment prose — was the first casualty, because a downstream card that recorded the PR
# afterwards lifted the hold on the very card that opened it.


def test_a_later_mention_on_another_card_keeps_the_openers_hold(kanban_home: Path) -> None:
    """The reviewer's repro, verbatim. The card that spoke first keeps its protection.

    1. Card P comments "Opened .../pull/14" and has NO closing-run metadata (worker crashed
       or reported only in prose) — the #111910 case the rule promises to protect.
    2. Unrelated card Q later closes a run whose metadata is ``{"pr_under_test": .../pull/14}``.
    3. P must still be held. If Q's record frees P, a second worker is spawned against the PR
       P already opened and a duplicate implementation follows.
    """
    with kbc.connect() as conn:
        opener = kb.create_task(conn, title="opened the PR, said so only in prose", assignee="dev")
        said_at = _comment(conn, opener, f"Opened {PUBLISHED_PR} for review.")

        handler = kb.create_task(conn, title="later QA card that filed the PR it tested", assignee="qa")
        _record_url_on_closing_run(conn, handler, "pr_under_test", PUBLISHED_PR, ended_at=said_at + 30)

        assert _guard(conn, opener) == "active_pr"
        res = kbd.dispatch_once(conn, dry_run=True)
        assert opener not in [s[0] for s in res.spawned]
        assert dict(res.respawn_guarded)[opener] == "active_pr"


def test_sibling_record_ending_before_the_comment_lifts_the_citation(kanban_home: Path) -> None:
    """The incident's own timing must keep working: the sibling published 3 s BEFORE the cite.

    Measured on the real board — publisher run 146 on ``t_44f96ba3`` ended at 1794635684,
    comment 44 on the stuck gate card ``t_d66742ba`` was written at 1794635687. A record that
    predates the comment cannot have been written about the comment's card, so the citation is
    coordination prose and the lane frees.
    """
    with kbc.connect() as conn:
        gate = kb.create_task(conn, title="deploy + QA gate", assignee="dev")
        said_at = _comment(conn, gate, SIBLING_CITATION)
        sibling = kb.create_task(conn, title="C6 sibling implementation", assignee="dev")
        _record_url_on_closing_run(conn, sibling, "pr", PUBLISHED_PR, ended_at=said_at - 3)

        assert _guard(conn, gate) is None
        assert gate in [s[0] for s in kbd.dispatch_once(conn, dry_run=True).spawned]


def test_sibling_record_ending_in_the_same_second_keeps_the_hold(kanban_home: Path) -> None:
    """Same-second tie: ordering is undecidable, so the guard holds — as it does for a
    same-second handoff event in the step that follows."""
    with kbc.connect() as conn:
        opener = kb.create_task(conn, title="opener", assignee="dev")
        said_at = _comment(conn, opener, f"Opened {PUBLISHED_PR} for review.")
        handler = kb.create_task(conn, title="handler", assignee="qa")
        _record_url_on_closing_run(conn, handler, "pr_under_test", PUBLISHED_PR, ended_at=said_at)

        assert _guard(conn, opener) == "active_pr"


def test_sibling_record_from_a_run_still_open_keeps_the_hold(kanban_home: Path) -> None:
    """An open run has no ``ended_at``: nothing vouched for that URL yet, so no lift.

    Real boards do have such rows (1 on ``hermes-agent``, 2 on ``island-of-misfit-cards``).
    """
    with kbc.connect() as conn:
        opener = kb.create_task(conn, title="opener", assignee="dev")
        _comment(conn, opener, f"Opened {PUBLISHED_PR} for review.")
        running = kb.create_task(conn, title="still running", assignee="qa")
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at,"
                " summary, metadata) VALUES (?, ?, 'running', NULL, ?, NULL, ?, ?)",
                (running, "qa", int(time.time()) - 60, "working", json.dumps({"pr": PUBLISHED_PR})),
            )

        assert _guard(conn, opener) == "active_pr"


def test_unreadable_comment_timestamp_keeps_the_hold(kanban_home: Path) -> None:
    """A comment whose own stamp cannot be parsed cannot be out-ordered, so nothing lifts.

    ``_rows_since`` substitutes ``now`` for an unreadable comment stamp on purpose, so that
    the comment still *anchors*; that substituted value must not double as a real timestamp
    for the attribution lookup, or garbage in ``created_at`` would become a way to lift the
    hold on any card that has a PR in flight.
    """
    with kbc.connect() as conn:
        opener = kb.create_task(conn, title="opener", assignee="dev")
        _comment(conn, opener, f"Opened {PUBLISHED_PR} for review.")
        with kb.write_txn(conn):
            conn.execute("UPDATE task_comments SET created_at = 'later' WHERE task_id = ?", (opener,))
        handler = kb.create_task(conn, title="handler", assignee="qa")
        _record_url_on_closing_run(conn, handler, "pr_under_test", PUBLISHED_PR,
                                   ended_at=int(time.time()) - 600)

        assert _guard(conn, opener) == "active_pr"


def test_comment_naming_the_sibling_lifts_when_its_record_lags(kanban_home: Path) -> None:
    """The incident's SECOND comment, which the ordering rule alone cannot free.

    Measured on the live board: gate card ``t_d66742ba`` had two PR cites, and the guard scans
    all of them, so fixing only the ``pull/14`` one still leaves the card parked. Comment 40
    cites ``pull/13`` and names its owner explicitly ("from ``t_de06ee1e``"), but that card's
    run closed AFTER the comment -- metadata lands when a run closes, which can be long after
    the PR was opened. Naming is the only attribution evidence that comment carries, so it is
    accepted, but only two-sided: the id must be a board task id AND that card must itself
    record this exact PR.
    """
    with kbc.connect() as conn:
        owner = kb.create_task(conn, title="C1 contract gate", assignee="dev")
        gate = kb.create_task(conn, title="deploy + QA gate", assignee="dev")
        # names the real id, as the live comment did ("from `t_de06ee1e`, PR ...")
        said_at = _comment(conn, gate, f"Head-up for this card's deploy leg, from `{owner}`"
                                       f" (the C1 contract gate). Contract implemented, PR {PUBLISHED_PR}.")
        _record_url_on_closing_run(conn, owner, "pr", PUBLISHED_PR, ended_at=said_at + 600)

        assert _guard(conn, gate) is None
        assert gate in [s[0] for s in kbd.dispatch_once(conn, dry_run=True).spawned]


def test_naming_a_card_that_did_not_record_the_pr_keeps_the_hold(kanban_home: Path) -> None:
    """One-sided naming proves nothing: the named card must vouch for the URL itself."""
    with kbc.connect() as conn:
        opener = kb.create_task(conn, title="opener", assignee="dev")
        said_at = _comment(conn, opener, f"Opened {PUBLISHED_PR}; follow-up tracked in `t_deadbeef`.")
        unrelated = kb.create_task(conn, title="named but records nothing", assignee="reviewer")
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at,"
                " summary, metadata) VALUES (?, ?, 'completed', 'completed', ?, ?, ?, ?)",
                (unrelated, "reviewer", said_at - 60, said_at + 60, "nothing about a PR",
                 json.dumps({"review_outcome": "approved"})),
            )

        assert _guard(conn, opener) == "active_pr"


def test_naming_your_own_card_does_not_lift_the_hold(kanban_home: Path) -> None:
    """A worker quoting its own card id (the common shape in a hand-off note) must not be able
    to talk itself out of its own protection."""
    with kbc.connect() as conn:
        opener = kb.create_task(conn, title="opener", assignee="dev")
        said_at = _comment(conn, opener, f"Opened {PUBLISHED_PR} for this card (`{{self}}`).")
        handler = kb.create_task(conn, title="handler", assignee="qa")
        _record_url_on_closing_run(conn, handler, "pr_under_test", PUBLISHED_PR, ended_at=said_at + 30)

        with kb.write_txn(conn):
            conn.execute("UPDATE task_comments SET body = REPLACE(body, ?, ?) WHERE task_id = ?",
                         ("{self}", opener, opener))
        assert _guard(conn, opener) == "active_pr"


def test_prose_attribution_without_a_task_id_keeps_the_hold(kanban_home: Path) -> None:
    """\"from the sibling card\" is not an id. Parsing free-form English to decide a
    fail-closed rule is the matcher class that produced #117009, so only the board's own
    task-id shape counts as a citation."""
    with kbc.connect() as conn:
        opener = kb.create_task(conn, title="opener", assignee="dev")
        said_at = _comment(conn, opener, f"Opened {PUBLISHED_PR} — finding from the sibling card above.")
        handler = kb.create_task(conn, title="handler", assignee="qa")
        _record_url_on_closing_run(conn, handler, "pr_under_test", PUBLISHED_PR, ended_at=said_at + 30)

        assert _guard(conn, opener) == "active_pr"


# --------------------------------------------------------------------------- round 3: naming DOWNSTREAM is not attribution
#
# Review round 2 found the naming signal's second hole with a live instance: catsdb comment 49
# on ``t_65da3813``. That worker opened ``elight/catsdb/pull/41``, reported it in prose only
# (run metadata: ``{worker_session_id}``; summary: "Placeholder" — the #111910 shape), and the
# same comment handed the PR to its child reviewer card ``t_b2d8b08d`` ("the principal-engineer's
# integration root t_b2d8b08d reviews the PR"). The child filed ``{prs: {41: {url: …/pull/41}}}``
# on run 102 fifty minutes AFTER the comment. Naming a downstream card is the normal hand-off,
# not a coincidence — and a child that later records the PR is handling the opener's PR, not
# disowning it. So the naming signal must be inert when a named owner sits in the commenting
# card's own subtree, while the incident's comment 40 (which names its PARENT gate
# ``t_de06ee1e``, record also filed after the comment) still frees. Census on this round's head
# (scratch r3_census.py): 13 live boards, 296 PR-URL comments, 12 naming hits, 6 of them freed
# by naming alone (no earlier record) — 1 names a child (now holds), 3 name ancestors, 2 name
# unlinked cards (all 5 keep freeing).


def test_naming_a_child_card_that_records_the_pr_later_keeps_the_hold(kanban_home: Path) -> None:
    """The catsdb-49 repro, verbatim shape. The opener names its own child reviewer.

    The opener reported the PR in comment prose only (no closing-run metadata), and the child
    reviewer filed the PR 50 min after the comment. Under the round-2 head this lifts — the
    opener is re-spawned against its own open PR, the exact duplicate-implementation failure
    the guard exists to prevent. The named child is downstream of the speaker by ``task_links``,
    so its late record is evidence about the child's work queue, not about who owns the PR.
    """
    with kbc.connect() as conn:
        opener = kb.create_task(conn, title="implementation card", assignee="dev")
        reviewer = kb.create_task(conn, title="integration root reviews the PR", assignee="reviewer")
        kb.link_tasks(conn, opener, reviewer)
        said_at = _comment(
            conn, opener,
            f"Implementation done — PR {PUBLISHED_PR}, open, MERGEABLE/CLEAN. Nothing merged, "
            f"nothing deployed. The principal-engineer's integration root `{reviewer}` reviews the PR.",
        )
        # the live child's metadata was nested: {"prs": {"41": {"url": …/pull/41}}} — the URL is
        # identified by value at any depth, exactly as measured.
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at,"
                " summary, metadata) VALUES (?, ?, 'completed', 'completed', ?, ?, ?, ?)",
                (reviewer, "reviewer", said_at + 3000 - 60, said_at + 3000, "review lane",
                 json.dumps({"prs": {"41": {"url": PUBLISHED_PR}}})),
            )

        assert _guard(conn, opener) == "active_pr"
        res = kbd.dispatch_once(conn, dry_run=True)
        assert opener not in [s[0] for s in res.spawned]
        assert dict(res.respawn_guarded)[opener] == "active_pr"


def test_naming_a_grandchild_that_records_the_pr_later_keeps_the_hold(kanban_home: Path) -> None:
    """Downstream is transitive. A card two levels down is working inside this card's subtree
    exactly as a direct child does, so its late record is equally inert as attribution."""
    with kbc.connect() as conn:
        opener = kb.create_task(conn, title="implementation card", assignee="dev")
        child = kb.create_task(conn, title="mid card", assignee="dev")
        leaf = kb.create_task(conn, title="leaf QA card", assignee="qa")
        kb.link_tasks(conn, opener, child)
        kb.link_tasks(conn, child, leaf)
        said_at = _comment(conn, opener, f"Opened {PUBLISHED_PR}; QA battery is `{leaf}`.")
        _record_url_on_closing_run(conn, leaf, "pr_under_test", PUBLISHED_PR,
                                   ended_at=said_at + 600, profile="qa")

        assert _guard(conn, opener) == "active_pr"


def test_naming_an_ancestor_that_records_the_pr_later_still_lifts(kanban_home: Path) -> None:
    """The incident's comment 40, now with the real link shape: the named card is the
    commenting card's PARENT (measured: ``t_de06ee1e -> t_d66742ba`` in ``task_links``).

    Upstream is not downstream — a parent gate that files this PR owns the lane above, and the
    cite is coordination prose from below. Descendant exclusion must not reach upward, or the
    incident card parks again.
    """
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="C1 contract gate", assignee="dev")
        gate = kb.create_task(conn, title="deploy + QA gate", assignee="dev")
        kb.link_tasks(conn, parent, gate)
        said_at = _comment(conn, gate, f"Head-up for this card's deploy leg, from `{parent}`"
                                       f" (the C1 contract gate above it). PR {PUBLISHED_PR} is in review.")
        _record_url_on_closing_run(conn, parent, "pr", PUBLISHED_PR, ended_at=said_at + 600)

        assert _guard(conn, gate) is None


def test_naming_a_child_and_a_parent_lifts_on_the_parent_alone(kanban_home: Path) -> None:
    """The exclusion is per named card, not per comment. A hand-off note that names both the
    child reviewer and the parent gate (both of which later file the PR) still frees on the
    parent's attribution — the inert child mention must not veto valid upstream evidence."""
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="release gate", assignee="dev")
        opener = kb.create_task(conn, title="implementation card", assignee="dev")
        reviewer = kb.create_task(conn, title="child reviewer", assignee="reviewer")
        kb.link_tasks(conn, parent, opener)
        kb.link_tasks(conn, opener, reviewer)
        said_at = _comment(conn, opener, f"Opened {PUBLISHED_PR} for `{reviewer}`; "
                                         f"tracked against `{parent}`.")
        _record_url_on_closing_run(conn, reviewer, "pr", PUBLISHED_PR, ended_at=said_at + 600,
                                   profile="reviewer")
        _record_url_on_closing_run(conn, parent, "pr", PUBLISHED_PR, ended_at=said_at + 900)

        assert _guard(conn, opener) is None


def test_review_lane_is_unaffected_by_the_attribution_rule(kanban_home: Path) -> None:
    """The lane exemption is untouched: a PR comment is a review handoff's INPUT, whether
    the PR is this card's or a sibling's."""
    with kbc.connect() as conn:
        sibling = kb.create_task(conn, title="sibling", assignee="dev")
        _publish_pr(conn, sibling, PUBLISHED_PR)
        review = kb.create_task(conn, title="review me", assignee="reviewer")
        claimed = kb.claim_task(conn, review)
        assert claimed is not None
        kb.add_comment(conn, review, author="dev", body=SIBLING_CITATION)
        assert kb.request_review(
            conn, review, summary="battery reviewed", expected_run_id=claimed.current_run_id,
        )
        assert kbd.check_respawn_guard(conn, review, lane="review") is None
