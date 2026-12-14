"""K-A5 — automatic, independence-preserving routing of the review lane.

Every test builds a temporary board (``board_db``/``write_dispatch_db`` under
cipc's tmp HERMES_HOME) and drives ``request_review`` the way a worker does:
claim, then hand off. The pure router itself is exercised with hand-built
signals, so each rule is proven on its own before the DB wiring is.

The implementation lives in ``hermes_cli/kanban_review_routing.py`` (decision)
and ``kanban_db.request_review`` (wiring, event, refusal).
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kbd
from hermes_cli import kanban_review_routing as routing
from hermes_cli.kanban_db_connect import connect
from hermes_cli.kanban_profile_availability import ProfileAvailability

# The pool the router walks by default (ROUTING rules 7/8).
XSTUDIO = "x-studio"
ORCHESTRATOR2 = "orchestrator-2"


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB and the review pool
    installed as real profiles (the router refuses a candidate this host
    cannot spawn; ``config.yaml`` is the on-disk profile marker)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    for name in ("libry", XSTUDIO, ORCHESTRATOR2, "reviewer"):
        (home / "profiles" / name).mkdir(parents=True)
        (home / "profiles" / name / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    kbd._INITIALIZED_PATHS.clear()
    kbd.init_db()
    return home


@pytest.fixture
def board_db(kanban_home: Path):
    """A connection on the isolated board, closed at teardown."""
    with connect() as conn:
        yield conn


def _proof_metadata(**extra) -> dict:
    """A handoff metadata that passes the K-A2 proof gate."""
    from hermes_cli.kanban_review_proof import review_proof_check

    payload = {"checks_run": ["scripts/run_tests.sh — 1/1 green"], **extra}
    assert review_proof_check(None, payload) is None
    return payload


def _claim(conn, tid: str, profile: str = "libry"):
    return kbd.claim_task(conn, tid, claimer=profile)


def _current_run_id(conn, tid: str):
    run_id = kbd.get_task(conn, tid).current_run_id
    assert run_id is not None
    return run_id


def _payloads(conn, tid: str, kind: str) -> list[dict]:
    return [
        e.payload
        for e in kbd.list_events(conn, tid)
        if e.kind == kind and isinstance(e.payload, dict)
    ]


@pytest.fixture
def router_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Free signals for the whole default pool, so the DB-wiring tests exercise
    the router decision rather than the host's real load."""
    signals = routing.ReviewerSignals(
        running={name: 0 for name in routing.DEFAULT_REVIEWER_POOL},
        capacity={name: 1 for name in routing.DEFAULT_REVIEWER_POOL},
        crashed={},
        cooldowns={},
        exists=lambda name: name in ("libry", *routing.DEFAULT_REVIEWER_POOL),
    )
    monkeypatch.setattr(routing, "reviewer_signals", lambda *_a, **_kw: signals)


@pytest.fixture
def zero_reviewers_free(router_pool, monkeypatch: pytest.MonkeyPatch) -> None:
    """No pool candidate is eligible: x-studio is missing on this host and
    orchestrator-2 is at its cap."""
    signals = routing.ReviewerSignals(
        running={XSTUDIO: 0, ORCHESTRATOR2: 1},
        capacity={XSTUDIO: 1, ORCHESTRATOR2: 1},
        crashed={},
        cooldowns={},
        exists=lambda name: name not in (XSTUDIO,),
    )
    monkeypatch.setattr(routing, "reviewer_signals", lambda *_a, **_kw: signals)


@pytest.fixture
def x_studio_on_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    """x-studio carries an active K-A4 hold; orchestrator-2 stays free."""
    signals = routing.ReviewerSignals(
        running={XSTUDIO: 0, ORCHESTRATOR2: 0},
        capacity={XSTUDIO: 1, ORCHESTRATOR2: 1},
        crashed={},
        cooldowns={
            XSTUDIO: ProfileAvailability(
                profile=XSTUDIO,
                unavailable_until=time.time() + 600,
                reason="stepfun DEGRADED, falling back",
            )
        },
        exists=lambda name: name in ("libry", *routing.DEFAULT_REVIEWER_POOL),
    )
    monkeypatch.setattr(routing, "reviewer_signals", lambda *_a, **_kw: signals)


@pytest.fixture
def isolated_dispatching_home(tmp_path: Path) -> Path:
    """A ``default`` profile home that parses as the dispatching home, so the
    K-A4 cooldown reads have somewhere realistic to come from."""
    home = tmp_path / "dispatch-home"
    home.mkdir()
    return home


def _free_signals(**running: int) -> routing.ReviewerSignals:
    """A free host: every named profile idle, nothing installed-blocked, no hold."""
    return routing.ReviewerSignals(
        running={name: 0 for name in running} or {},
        capacity={name: routing.REVIEWER_MAX_ACTIVE for name in running} or {},
        crashed={},
        cooldowns={},
        exists=lambda name: True,
    )


# --- The decision, as a pure function --------------------------------


def test_pool_order_prefers_x_studio_then_orchestrator_2():
    chosen = routing.route_reviewer(
        "libry", _free_signals(x_studio=0, orchestrator_2=0)
    )
    assert chosen.ok and chosen.reviewer == XSTUDIO
    assert chosen.code == routing.CODE_ACCEPTED_POOL


def test_falls_back_to_orchestrator_2_when_x_studio_is_busy():
    signals = routing.ReviewerSignals(
        running={XSTUDIO: 1, ORCHESTRATOR2: 0},
        capacity={XSTUDIO: 1, ORCHESTRATOR2: 1},
        crashed={},
        cooldowns={},
        exists=lambda name: True,
    )
    chosen = routing.route_reviewer("libry", signals)
    assert chosen.ok and chosen.reviewer == ORCHESTRATOR2
    # The refusal reason is documented, not swallowed.
    assert next(a for a in chosen.assessments if a.profile == XSTUDIO).codes == (
        routing.CODE_BUSY,
    )


def test_falls_back_to_orchestrator_2_when_x_studio_crashed_recently():
    signals = routing.ReviewerSignals(
        running={XSTUDIO: 0, ORCHESTRATOR2: 0},
        crashed={XSTUDIO: 1, ORCHESTRATOR2: 0},
        cooldowns={},
        exists=lambda name: True,
    )
    chosen = routing.route_reviewer("libry", signals)
    assert chosen.ok and chosen.reviewer == ORCHESTRATOR2
    assert next(a for a in chosen.assessments if a.profile == XSTUDIO).codes == (
        routing.CODE_RECENT_CRASH,
    )


def test_never_routes_to_the_implementer():
    """The implementer is excluded even when it is the only other free name."""
    signals = routing.ReviewerSignals(
        running={XSTUDIO: 0, ORCHESTRATOR2: 0},
        crashed={},
        cooldowns={},
        exists=lambda name: True,
    )
    chosen = routing.route_reviewer(XSTUDIO, signals)
    assert chosen.ok and chosen.reviewer == ORCHESTRATOR2
    assert next(a for a in chosen.assessments if a.profile == XSTUDIO).codes == (
        routing.CODE_IMPLEMENTER,
    )


def test_the_implementer_alone_in_the_pool_is_a_refusal():
    """x-studio is the implementer AND missing: every code is reported, and no
    candidate is invented to route the handoff to."""
    signals = routing.ReviewerSignals(
        running={XSTUDIO: 0, ORCHESTRATOR2: 0},
        crashed={},
        cooldowns={},
        exists=lambda name: name == ORCHESTRATOR2,
    )
    chosen = routing.route_reviewer(XSTUDIO, signals, pool=(XSTUDIO,))
    assert not chosen.ok
    assert next(a for a in chosen.assessments if a.profile == XSTUDIO).codes == (
        routing.CODE_IMPLEMENTER,
        routing.CODE_PROFILE_MISSING,
    )
    assert "x-studio" in chosen.detail


def test_no_eligible_reviewer_is_a_structured_refusal_not_the_implementer():
    now = time.time()
    signals = routing.ReviewerSignals(
        running={XSTUDIO: 1, ORCHESTRATOR2: 3},
        capacity={XSTUDIO: 1, ORCHESTRATOR2: 1},
        crashed={},
        cooldowns={
            ORCHESTRATOR2: ProfileAvailability(
                profile=ORCHESTRATOR2, unavailable_until=now + 600, reason="gemini wall"
            )
        },
    )
    chosen = routing.route_reviewer("libry", signals)
    assert not chosen.ok
    assert chosen.reviewer is None
    assert chosen.code == routing.CODE_NO_ELIGIBLE
    payload = chosen.as_payload()
    codes = {c["profile"]: c["codes"] for c in payload["candidates"]}
    assert codes[XSTUDIO] == [routing.CODE_BUSY]
    assert routing.CODE_COOLDOWN in codes[ORCHESTRATOR2]
    # The reason names the measurement and the way out, never a fallback.
    assert "orchestrator-2" in chosen.detail and "reviewer=" in chosen.detail
    assert "libry" not in chosen.detail  # no 'your card is stuck with you either'


def test_no_candidate_at_all_refuses_with_an_empty_pool_reason():
    chosen = routing.route_reviewer("libry", routing.ReviewerSignals(), pool=())
    assert not chosen.ok and chosen.code == routing.CODE_NO_ELIGIBLE
    assert "pool is empty" in chosen.detail


def test_explicit_reviewer_wins_while_independent():
    chosen = routing.route_reviewer(
        "libry", _free_signals(), explicit="  custom-reviewer  "
    )
    assert chosen.ok and chosen.reviewer == "custom-reviewer"
    assert chosen.code == routing.CODE_ACCEPTED_EXPLICIT


def test_explicit_reviewer_is_respected_even_when_busy():
    """An operator-named reviewer is authoritative; the dispatcher's own
    per-profile cap defers the spawn, the router does not second-guess it."""
    signals = routing.ReviewerSignals(
        running={XSTUDIO: 4}, crashed={XSTUDIO: 9}, cooldowns={}
    )
    chosen = routing.route_reviewer("libry", signals, explicit=XSTUDIO)
    assert chosen.ok and chosen.reviewer == XSTUDIO


def test_explicit_implementer_is_refused():
    chosen = routing.route_reviewer(XSTUDIO, _free_signals(), explicit=XSTUDIO)
    assert not chosen.ok
    assert chosen.code == routing.CODE_IMPLEMENTER
    assert "implemented it" in chosen.detail


def test_opencode_is_never_a_kanban_assignee():
    for name in ("opencode", "opencode-cli", "OpenCode", "workbuddy"):
        chosen = routing.route_reviewer("libry", _free_signals(), explicit=name)
        assert not chosen.ok, name
        assert chosen.code == routing.CODE_EXTERNAL_AUDITOR
        assert "never a Kanban assignee" in chosen.detail


def test_real_pool_never_contains_an_external_auditor():
    for name in routing.DEFAULT_REVIEWER_POOL:
        assert name not in {n.lower() for n in routing.EXTERNAL_AUDITORS}


def test_uninstalled_profile_is_not_auto_selected():
    """A missing profile would park the card in review forever."""
    signals = routing.ReviewerSignals(exists=lambda name: name == ORCHESTRATOR2)
    chosen = routing.route_reviewer("libry", signals)
    assert chosen.ok and chosen.reviewer == ORCHESTRATOR2
    assert next(a for a in chosen.assessments if a.profile == XSTUDIO).codes == (
        routing.CODE_PROFILE_MISSING,
    )


def test_unknown_signal_reads_as_no_hold_fail_open():
    """An unreadable capacity/cooldown must widen the pool, never gate it."""
    chosen = routing.route_reviewer("libry", routing.ReviewerSignals())
    assert chosen.ok and chosen.reviewer == XSTUDIO


# --- Signal readers (IO, each one failing open) -----------------------


def test_reviewer_signals_are_readable_on_a_real_board(board_db):
    conn = board_db
    task_id = kbd.create_task(conn, title="signals", assignee="libry")
    _claim(conn, task_id, "libry")
    signals = routing.reviewer_signals(conn, pool=("libry", XSTUDIO))
    # The claimed card counts as the running load of the profile that holds it.
    assert signals.running["libry"] == 1
    # Nothing else is running: the pool profiles read as free on this board.
    assert signals.running[XSTUDIO] == 0
    # A crashed run inside the window is counted for the profile that ran it.
    conn.execute(
        "INSERT INTO task_runs (task_id, profile, status, started_at, ended_at, outcome)"
        " VALUES (?, ?, 'done', ?, ?, 'crashed')",
        (task_id, XSTUDIO, int(time.time()) - 60, int(time.time()) - 30),
    )
    signals = routing.reviewer_signals(conn, pool=(XSTUDIO,))
    assert signals.crashed[XSTUDIO] == 1
    # An old crash falls outside the window.
    conn.execute(
        "UPDATE task_runs SET started_at = ?, ended_at = ?",
        (
            int(time.time()) - routing.REVIEWER_CRASH_WINDOW_SECONDS - 500,
            int(time.time()) - routing.REVIEWER_CRASH_WINDOW_SECONDS - 400,
        ),
    )
    signals = routing.reviewer_signals(conn, pool=(XSTUDIO,))
    assert signals.crashed[XSTUDIO] == 0


def test_reviewer_signals_read_the_dispatching_homes_cooldowns(
    board_db,
    isolated_dispatching_home,
    monkeypatch,
):
    """A K-A4 hold declared in the dispatching home (the ``default`` profile,
    whose tick spawns the reviewer) reaches the router even though the caller
    runs inside another profile's home."""
    import hermes_cli.profiles as profiles_mod

    (isolated_dispatching_home / "config.yaml").write_text(
        "kanban:\n"
        "  availability:\n"
        f"    {XSTUDIO}:\n"
        f'      unavailable_until: "{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 900))}"\n'
        "      reason: stepfun DEGRADED, falling back\n",
        encoding="utf-8",
    )

    # The dispatching home is a DIFFERENT home from the caller's: routing must
    # go and read it rather than settle for the caller's (hold-free) config.
    def _resolve(name: str) -> str:
        if str(name) == "default":
            return str(isolated_dispatching_home)
        return str(isolated_dispatching_home / "profiles" / str(name))

    monkeypatch.setattr(profiles_mod, "resolve_profile_env", _resolve)
    signals = routing.reviewer_signals(board_db, pool=(XSTUDIO, ORCHESTRATOR2))
    hold = signals.cooldowns.get(XSTUDIO)
    assert hold is not None and hold.reason == "stepfun DEGRADED, falling back"
    assert signals.cooldowns.get(ORCHESTRATOR2) is None


def test_reviewer_signals_survive_a_home_that_cannot_be_read(monkeypatch):
    """A broken config read degrades to 'no hold' (fail-open), never raises."""

    def _boom(*_a, **_kw):
        raise OSError("home unreadable")

    monkeypatch.setattr(routing, "_availability_mappings", _boom)
    signals = routing.reviewer_signals(None, pool=(XSTUDIO,))
    assert dict(signals.cooldowns) == {}


# --- ``request_review`` wiring ---------------------------------------


def test_auto_routes_a_first_review_to_x_studio(board_db, router_pool):
    conn = board_db
    task_id = kbd.create_task(conn, title="auto", assignee="libry")
    _claim(conn, task_id, "libry")
    ok, reason = kbd.request_review(
        conn,
        task_id,
        summary="work done",
        metadata=_proof_metadata(),
        expected_run_id=_current_run_id(conn, task_id),
        with_reason=True,
    )
    assert ok, reason
    row = kbd.get_task(conn, task_id)
    assert row.status == "review"
    assert row.assignee == XSTUDIO
    events = _payloads(conn, task_id, "review_requested")
    assert len(events) == 1
    assert events[0]["reviewer"] == XSTUDIO
    assert events[0]["implementer"] == "libry"


def test_auto_routing_falls_back_when_x_studio_is_on_cooldown(
    board_db,
    x_studio_on_cooldown,
):
    conn = board_db
    task_id = kbd.create_task(conn, title="busy x-studio", assignee="libry")
    _claim(conn, task_id, "libry")
    ok, reason = kbd.request_review(
        conn,
        task_id,
        summary="work done",
        metadata=_proof_metadata(),
        expected_run_id=_current_run_id(conn, task_id),
        with_reason=True,
    )
    assert ok, reason
    events = _payloads(conn, task_id, "review_requested")
    assert events[0]["reviewer"] == ORCHESTRATOR2


def test_no_eligible_reviewer_parks_the_card_unassigned_with_a_motif(
    board_db,
    zero_reviewers_free,
):
    """Nobody in the pool is eligible: the card still reaches review (the
    implementer is not stuck either), but UNASSIGNED — an unassigned review row
    is never claimable, so the implementer cannot review its own card — and the
    structured event records why."""
    conn = board_db
    task_id = kbd.create_task(conn, title="nobody home", assignee="libry")
    _claim(conn, task_id, "libry")
    ok, _ = kbd.request_review(
        conn,
        task_id,
        summary="work done",
        metadata=_proof_metadata(),
        expected_run_id=_current_run_id(conn, task_id),
        with_reason=True,
    )
    assert ok
    row = kbd.get_task(conn, task_id)
    assert row is not None
    assert row.status == "review"
    assert row.assignee is None  # not the implementer: nobody to self-review
    refusals = _payloads(conn, task_id, routing.REVIEW_ROUTING_REFUSED_EVENT)
    assert len(refusals) == 1
    assert refusals[0]["code"] == routing.CODE_NO_ELIGIBLE
    by_name = {c["profile"]: c["codes"] for c in refusals[0]["candidates"]}
    assert routing.CODE_PROFILE_MISSING in by_name[XSTUDIO]
    assert routing.CODE_BUSY in by_name[ORCHESTRATOR2]
    # The dispatcher has nothing to claim: the review lane enumerates only
    # assigned rows (has_spawnable_review in the dispatcher module).
    from hermes_cli import kanban_db_dispatch as _dispatch

    assert not _dispatch.has_spawnable_review(conn)


def test_explicit_reviewer_is_preserved(board_db, router_pool):
    conn = board_db
    task_id = kbd.create_task(conn, title="explicit", assignee="libry")
    _claim(conn, task_id, "libry")
    ok, reason = kbd.request_review(
        conn,
        task_id,
        summary="work done",
        metadata=_proof_metadata(),
        reviewer="orchestrator-2",
        expected_run_id=_current_run_id(conn, task_id),
        with_reason=True,
    )
    assert ok, reason
    row = kbd.get_task(conn, task_id)
    assert row.assignee == ORCHESTRATOR2
    assert row.status == "review"
    # The auto-reason payload records that the explicit handoff was honoured.
    events = _payloads(conn, task_id, "review_requested")
    assert events[0]["reviewer"] == ORCHESTRATOR2


def test_explicit_implementer_refuses_at_the_db_layer(board_db, router_pool):
    conn = board_db
    task_id = kbd.create_task(conn, title="self", assignee="libry")
    _claim(conn, task_id, "libry")
    ok, reason = kbd.request_review(
        conn,
        task_id,
        summary="work done",
        metadata=_proof_metadata(),
        reviewer="libry",
        expected_run_id=_current_run_id(conn, task_id),
        with_reason=True,
    )
    assert not ok
    assert "implemented it" in reason
    refusals = _payloads(conn, task_id, routing.REVIEW_ROUTING_REFUSED_EVENT)
    assert refusals[0]["code"] == routing.CODE_IMPLEMENTER
    assert kbd.get_task(conn, task_id).status == "running"


def test_explicit_external_auditor_is_refused(board_db, router_pool):
    conn = board_db
    task_id = kbd.create_task(conn, title="opencode", assignee="libry")
    _claim(conn, task_id, "libry")
    ok, reason = kbd.request_review(
        conn,
        task_id,
        summary="work done",
        metadata=_proof_metadata(),
        reviewer="opencode",
        expected_run_id=_current_run_id(conn, task_id),
        with_reason=True,
    )
    assert not ok
    assert "never a Kanban assignee" in reason
    assert kbd.get_task(conn, task_id).assignee == "libry"


def test_re_review_keeps_durable_reviewer_provenance(board_db, router_pool):
    conn = board_db
    task_id = kbd.create_task(conn, title="rereview", assignee="libry")
    _claim(conn, task_id, "libry")
    ok, _ = kbd.request_review(
        conn,
        task_id,
        summary="work done",
        metadata=_proof_metadata(),
        expected_run_id=_current_run_id(conn, task_id),
        with_reason=True,
    )
    assert ok  # auto-routed to x-studio
    reviewer = kbd.get_task(conn, task_id).assignee
    reviewed = kbd.claim_review_task(conn, task_id, claimer=reviewer)
    assert reviewed is not None
    assert kbd.request_changes(
        conn,
        task_id,
        reason="fix the proof",
        expected_run_id=reviewed.current_run_id,
    )[0]
    # Second handoff: provenance carries the SAME reviewer, no pool re-roll.
    _claim(conn, task_id, "libry")
    ok, _ = kbd.request_review(
        conn,
        task_id,
        summary="fixed",
        metadata=_proof_metadata(),
        expected_run_id=_current_run_id(conn, task_id),
        with_reason=True,
    )
    assert ok
    assert kbd.get_task(conn, task_id).assignee == reviewer
