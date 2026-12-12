"""Owner-fault recognition for the kanban healer (card t_6e91f690).

Failure family: an ASSIGNEE PROFILE that cannot serve workers — parked
(``gateway.parked`` marker) or drained by an ``hermes update`` pause
(``Gateway draining: update_paused``). Every worker spawned for it waits
out its owner budget and dies the same way. Dec 5-6 2026 live: 45 cards,
155 deaths in 48h; the crash ladder retried into the wall, the incident
card was auto-assigned to the parked profile itself, and members stayed
paused hours after the marker was gone.

Pinned here (the card's four requirements):
  1. the fingerprint + a LIVE parked marker parks the card as
     ``owner_fault`` and burns no ladder rungs;
  2. an owner-fault incident card is assigned to ``ops``, never to a
     profile the incident names;
  3. un-parking auto-closes the incident and releases the members with a
     ``heal_release ... cause=`` line, no human step;
  4. text alone never holds a card — without live evidence the same
     error stays a plain crash (the t_69607cbc prose-poison doctrine).

Error strings are copied from live ``last_failure_error`` rows and the
card's attempt metadata (Dec 5-6 2026), verbatim shapes, not invented.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_healer as heal
from hermes_cli import kanban_owner_fault as ofault

# Live Dec 6 row (t_24419604 attempt 6, board hermes-agent): parked
# code-monkey, worker dies after its owner budget against a `starting`
# gateway that will never come up.
ERR_PARKED = (
    "pid 119967 exited with code 1 Worker's last output: 'Session: local-"
    "46491672abad2122ffe203fab5850d3e46e501571a712367f07d4a55720c826a "
    "Kanban owner refused: Kanban owner silent for 184s: Gateway starting: "
    "deadline'"
)
# Live Dec 6 06:58+ family (PE comment on t_6e91f690): fleet drained by an
# update pause whose owner pid is dead.
ERR_DRAINING = (
    "pid 123435 exited with code 130 [owner admission settled interrupted] "
    "Worker's last output: 'Kanban owner refused: Kanban owner silent for "
    "187s: Gateway draining: update_paused'"
)

# Live Dec 9 18:20Z row (ops park cluster, board hermes-agent): the multiplexer
# RUNTIME-parked ops — no gateway.parked marker was ever written; the park lives
# only in the root gateway_state.json's parked_profiles map (t_8cc4d425).
ERR_FAST_PARKED = (
    "pid 4001221 exited with code 1 Worker's last output: 'Kanban owner refused: "
    "Gateway inaccessible: profile_parked (an earlier serve of "
    "/home/claude/.hermes/profiles/ops is still stopping); a turn outlived its "
    "Stop, ownership retained)'"
)

_BOARD = "test-board"


@pytest.fixture
def healer_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def conn(healer_home: Path):
    connection = kbc.connect()
    try:
        yield connection
    finally:
        connection.close()


def crash_park(conn, task_id: str, error: str) -> None:
    """Park exactly the way the real failure breaker does (see the main
    healer test file): tripped counter -> ``gave_up`` + ``blocked``."""
    tripped = False
    for _ in range(3):
        tripped = kbd._record_task_failure(conn, task_id, error, outcome="crashed")
        if tripped:
            break
    assert tripped, "breaker did not trip"


def new_task(conn, title="card", assignee="code-monkey", **kw):
    return kb.create_task(conn, title=title, assignee=assignee,
                          created_by="principal-engineer", **kw)


def park_profile(home: Path, name: str) -> Path:
    marker = home / "profiles" / name / "gateway.parked"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("parked by test\n", encoding="utf-8")
    return marker


def runtime_park_map(home: Path, **reasons: str) -> Path:
    """The multiplexer's runtime park (t_8cc4d425): the root gateway_state.json
    carries ``parked_profiles`` (name -> reason). This park class has NO
    gateway.parked marker — the Dec 9 ops park left only this map behind.
    Calling with no kwargs re-publishes an EMPTY map (a rescan served
    everyone again)."""
    state = home / "gateway_state.json"
    state.write_text(json.dumps({"parked_profiles": dict(reasons)}), encoding="utf-8")
    return state


def make_claim(home: Path, pid: int) -> Path:
    """A paused-gateway CLAIM file naming *pid* — the on-disk evidence the
    drain fingerprint gates on (shape of update_pause_record claims)."""
    claim = home / f".hermes-update-paused-gateways.0123456789ab.json.{pid}.cafe0000.claim"
    claim.write_text('{"token": {"pause_id": "p-test"}}', encoding="utf-8")
    return claim


def dead_pid() -> int:
    proc = subprocess.Popen(["/bin/true"])
    pid = proc.pid
    proc.wait()
    return pid


def cfg(window: float = 300.0) -> heal.HealerConfig:
    return heal.HealerConfig(owner_recovery_window_seconds=window)


def lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records]


# ---------------------------------------------------------------------------
# Requirement 1: parked assignee -> owner_fault, no ladder burn.
# ---------------------------------------------------------------------------

def test_parked_fingerprint_without_marker_is_still_a_plain_crash(conn, healer_home) -> None:
    """Anti-poison (t_69607cbc doctrine): the phrase inside a quoted tail
    with NO live evidence must not hold the card — crash ladder as usual."""
    tid = new_task(conn)
    crash_park(conn, tid, ERR_PARKED)
    assert heal.classify_blocked(conn, dict(
        conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()
    ))[0] == "crash"
    now = time.time()
    res = heal.heal_board(conn, board=_BOARD, now=now, config=cfg())
    assert [r["task_id"] for r in res.scheduled] == [tid]
    assert res.owner_hold == []


def test_parked_marker_parks_the_card_without_burning_the_ladder(conn, healer_home, caplog) -> None:
    tid = new_task(conn)
    crash_park(conn, tid, ERR_PARKED)
    park_profile(healer_home, "code-monkey")
    task = dict(conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone())
    assert heal.classify_blocked(conn, task)[0] == "owner_fault"

    now = time.time()
    res = heal.heal_board(conn, board=_BOARD, now=now, config=cfg())
    assert [r["task_id"] for r in res.owner_hold] == [tid]
    assert res.scheduled == [] and res.retried == [] and res.failed == []
    st = conn.execute("SELECT phase, attempts, next_retry_at FROM healer_task_state"
                      " WHERE task_id = ?", (tid,)).fetchone()
    assert (st["phase"], st["attempts"], st["next_retry_at"]) == ("owner_hold", 0, None)
    assert any("heal_owner_hold" in l and "cause=parked" in l for l in lines(caplog))

    # Rungs never advance while parked, however many ticks pass.
    for k in range(4):
        res = heal.heal_board(conn, board=_BOARD, now=now + 180 * (k + 1), config=cfg())
        assert res.retried == [] and res.scheduled == [] and res.failed == []
    st = conn.execute("SELECT phase, attempts, next_retry_at FROM healer_task_state"
                      " WHERE task_id = ?", (tid,)).fetchone()
    assert (st["phase"], st["attempts"], st["next_retry_at"]) == ("owner_hold", 0, None)


def test_unparked_card_rejoins_the_crash_ladder(conn, healer_home) -> None:
    """Evidence clears -> next pass classifies crash and arms rung 1."""
    tid = new_task(conn)
    crash_park(conn, tid, ERR_PARKED)
    marker = park_profile(healer_home, "code-monkey")
    now = time.time()
    heal.heal_board(conn, board=_BOARD, now=now, config=cfg())
    marker.unlink()
    res = heal.heal_board(conn, board=_BOARD, now=now + 90, config=cfg())
    assert [r["task_id"] for r in res.scheduled] == [tid]


# ---------------------------------------------------------------------------
# Drain family: gates on a LIVE pause owner; a dead owner never holds.
# ---------------------------------------------------------------------------

def test_draining_gates_on_live_claim_not_dead_owner(conn, healer_home) -> None:
    tid = new_task(conn)
    crash_park(conn, tid, ERR_DRAINING)
    task = dict(conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone())

    # no pause evidence at all -> plain crash
    assert heal.classify_blocked(conn, task)[0] == "crash"
    # claim whose owner pid is dead -> stale pause must never hold the fleet
    claim = make_claim(healer_home, dead_pid())
    assert heal.classify_blocked(conn, task)[0] == "crash"
    # claim with a live owner -> owner_fault, gated
    claim.unlink()
    make_claim(healer_home, os.getpid())
    assert heal.classify_blocked(conn, task)[0] == "owner_fault"


# ---------------------------------------------------------------------------
# Requirement 2: owner-fault incidents route to ops, never to the victim.
# ---------------------------------------------------------------------------

def _close_run_releasing_claim(conn, task_id: str, outcome: str, **kw):
    """Same harness helper as the main healer suite: close the active run
    through the kernel, then release the claim (a real crash path does
    both; a leftover claim_lock would break later re-claims)."""
    run_id = kb._end_run(conn, task_id, outcome=outcome, **kw)
    conn.execute(
        "UPDATE tasks SET claim_lock = NULL, claim_expires = NULL WHERE id = ?",
        (task_id,),
    )
    return run_id


def _open_fault_group(conn, healer_home, err=ERR_PARKED, n=3, park=True):
    """n crash-parked cards sharing *err*, with the evidence the classifier
    gates on. Each victim books a real crash run (claim -> close run
    crashed -> breaker park), because that run trail is exactly what the
    auto-release recurrence probe reads."""
    ids = []
    for i in range(n):
        tid = new_task(conn, title=f"fault victim {i}")
        assert kb.claim_task(conn, tid, claimer="worker-test") is not None
        _close_run_releasing_claim(conn, tid, "crashed", error=err)
        crash_park(conn, tid, err)
        ids.append(tid)
    if park:
        park_profile(healer_home, "code-monkey")
    res = heal.heal_board(conn, board=_BOARD, now=time.time(), config=cfg())
    return ids, res


def test_owner_fault_incident_is_assigned_to_ops(conn, healer_home, caplog) -> None:
    ids, res = _open_fault_group(conn, healer_home)
    assert len(res.groups_opened) == 1
    problem = res.groups_opened[0]["problem_task_id"]
    row = conn.execute("SELECT assignee, created_by, body FROM tasks WHERE id = ?",
                       (problem,)).fetchone()
    assert row["assignee"] == "ops"          # never the parked profile
    assert row["created_by"] == heal.HEALER_AUTHOR
    assert "ops" in row["body"]
    # The opening pass recorded the proven cause: auto-release reads this
    # verdict, not the fingerprint text (the evidence is gone by design
    # when release fires, so it must be persisted while still provable).
    grp = conn.execute("SELECT owner_cause FROM healer_groups"
                       " WHERE problem_task_id = ?", (problem,)).fetchone()
    assert grp["owner_cause"] == "parked"
    # members paused into the group without any ladder burn
    for tid in ids:
        st = conn.execute("SELECT phase FROM healer_task_state WHERE task_id = ?",
                          (tid,)).fetchone()
        assert st["phase"] == "paused"


def test_plain_incident_keeps_the_old_unassigned_behaviour(conn, healer_home) -> None:
    """Non-fault clusters are untouched by the routing change."""
    ids = [new_task(conn, title=f"scope victim {i}") for i in range(3)]
    err = ("cannot create restart-safe systemd scope for gateway child: "
           "systemd-run --user --scope is unavailable")
    for tid in ids:
        crash_park(conn, tid, err)
    res = heal.heal_board(conn, board=_BOARD, now=time.time(), config=cfg())
    problem = conn.execute(
        "SELECT assignee FROM tasks WHERE id = ?",
        (res.groups_opened[0]["problem_task_id"],)).fetchone()
    assert problem["assignee"] is None


def test_quoted_family_phrase_never_brands_or_releases_the_incident(
        conn, healer_home) -> None:
    """The misquote guard (t_69607cbc doctrine at GROUP level): a crash
    cluster whose shared error QUOTES the owner-silence sentence — no
    parked marker, no pause claim — must open an ordinary incident, not an
    ops-routed owner-fault one, and must NEVER auto-close. Text alone
    neither routes nor releases; only the opening pass's evidence-gated
    verdict does."""
    ids = [new_task(conn, title=f"quote victim {i}") for i in range(3)]
    quote = ("pid 7 exited with code 1 Worker's last output: 'earlier log "
             "line said: Kanban owner refused: Kanban owner silent for 300s: "
             "Gateway starting: deadline ... then disk filled'")
    for tid in ids:
        crash_park(conn, tid, quote)
    t0 = time.time()
    res = heal.heal_board(conn, board=_BOARD, now=t0, config=cfg())
    assert len(res.groups_opened) == 1
    problem = res.groups_opened[0]["problem_task_id"]
    row = conn.execute("SELECT assignee FROM tasks WHERE id = ?",
                       (problem,)).fetchone()
    assert row["assignee"] is None           # ordinary incident, not ops
    grp = conn.execute("SELECT owner_cause FROM healer_groups"
                       " WHERE problem_task_id = ?", (problem,)).fetchone()
    assert grp["owner_cause"] == "none"      # explicit negative verdict
    # Nothing is parked and a full recovery window passes — the incident
    # STILL holds for a human: 'none' is not an auto-release candidate.
    res = heal.heal_board(conn, board=_BOARD,
                          now=t0 + cfg().owner_recovery_window_seconds + 1,
                          config=cfg())
    assert [g for g in res.groups_released
            if g["problem_task_id"] == problem] == []
    row = kb.get_task(conn, problem)
    assert row is not None and row.status != "done"


def test_open_incident_from_before_the_column_still_self_releases(
        conn, healer_home, caplog) -> None:
    """Deploy-transition pin: open fleet incidents were minted before
    owner_cause existed, so the repair leaves them NULL and the member
    stamp must still vouch for the cause — otherwise the very incident
    this feature ships for would wait on a human forever."""
    _ids, res = _open_fault_group(conn, healer_home)
    problem = res.groups_opened[0]["problem_task_id"]
    conn.execute("UPDATE healer_groups SET owner_cause = NULL"
                 " WHERE problem_task_id = ?", (problem,))
    conn.commit()
    (healer_home / "profiles" / "code-monkey" / "gateway.parked").unlink()
    t0 = time.time()
    caplog.clear()
    res = heal.heal_board(conn, board=_BOARD,
                          now=t0 + cfg().owner_recovery_window_seconds + 1,
                          config=cfg())
    assert [g for g in res.groups_released if g["problem_task_id"] == problem]
    assert any("heal_release" in l and "cause=parked" in l for l in lines(caplog))


# ---------------------------------------------------------------------------
# Requirement 3: the cleared cause auto-closes the incident, releases
# members, and logs heal_release naming the cause. No human step.
# ---------------------------------------------------------------------------

def test_unpark_auto_releases_members_and_closes_the_incident(conn, healer_home, caplog) -> None:
    ids, res = _open_fault_group(conn, healer_home)
    problem = res.groups_opened[0]["problem_task_id"]
    marker = healer_home / "profiles" / "code-monkey" / "gateway.parked"
    marker.unlink()

    t0 = time.time()
    # Still inside the recovery window: the parks themselves are the
    # recurrence evidence — release waits one full window.
    res = heal.heal_board(conn, board=_BOARD, now=t0 + 60, config=cfg())
    assert res.groups_released == []
    assert kb.get_task(conn, problem).status != "done"

    caplog.clear()
    res = heal.heal_board(conn, board=_BOARD, now=t0 + cfg().owner_recovery_window_seconds + 1,
                          config=cfg())
    rel = [g for g in res.groups_released if g["problem_task_id"] == problem]
    assert rel and sorted(rel[0]["members"]) == sorted(ids)
    for tid in ids:
        assert kb.get_task(conn, tid).status == "ready"
    assert kb.get_task(conn, problem).status == "done"
    grp = conn.execute("SELECT released_at FROM healer_groups WHERE problem_task_id = ?",
                       (problem,)).fetchone()
    assert grp["released_at"] is not None
    assert any("heal_release" in l and "cause=parked" in l for l in lines(caplog))


def test_release_waits_while_any_member_profile_is_parked(conn, healer_home) -> None:
    a = new_task(conn, title="parked one", assignee="code-monkey")
    b = new_task(conn, title="parked two", assignee="code-monkey")
    c = new_task(conn, title="parked three", assignee="worker2")
    for tid in (a, b, c):
        crash_park(conn, tid, ERR_PARKED)
    park_profile(healer_home, "code-monkey")
    park_profile(healer_home, "worker2")
    heal.heal_board(conn, board=_BOARD, now=time.time(), config=cfg())
    (healer_home / "profiles" / "code-monkey" / "gateway.parked").unlink()
    t0 = time.time()
    res = heal.heal_board(conn, board=_BOARD, now=t0 + cfg().owner_recovery_window_seconds + 1,
                          config=cfg())
    assert res.groups_released == []          # worker2 still parked


def test_drain_release_waits_while_the_pause_owner_lives(conn, healer_home, caplog) -> None:
    claim = make_claim(healer_home, os.getpid())
    _ids, res = _open_fault_group(conn, healer_home, err=ERR_DRAINING, park=False)
    problem = res.groups_opened[0]["problem_task_id"]
    t0 = time.time()
    res = heal.heal_board(conn, board=_BOARD, now=t0 + cfg().owner_recovery_window_seconds + 1,
                          config=cfg())
    assert res.groups_released == []          # live pause -> still held
    claim.unlink()
    caplog.clear()
    res = heal.heal_board(conn, board=_BOARD, now=t0 + cfg().owner_recovery_window_seconds + 30,
                          config=cfg())
    assert [g for g in res.groups_released if g["problem_task_id"] == problem]
    assert any("heal_release" in l and "cause=update_paused" in l for l in lines(caplog))


def test_running_incident_is_left_to_its_responder(conn, healer_home) -> None:
    """A claimed (running) incident card is never auto-completed mid-tick."""
    _ids, res = _open_fault_group(conn, healer_home)
    problem = res.groups_opened[0]["problem_task_id"]
    conn.execute("UPDATE tasks SET status = 'running' WHERE id = ?", (problem,))
    (healer_home / "profiles" / "code-monkey" / "gateway.parked").unlink()
    t0 = time.time()
    res = heal.heal_board(conn, board=_BOARD, now=t0 + cfg().owner_recovery_window_seconds + 1,
                          config=cfg())
    assert res.groups_released == []
    assert kb.get_task(conn, problem).status == "running"


# ---------------------------------------------------------------------------
# Module-level evidence probes (fail-open contract).
# ---------------------------------------------------------------------------

def test_evidence_probes_fail_open(conn, healer_home) -> None:
    assert ofault.owner_fault_cause(None) is None
    assert ofault.owner_fault_cause("pid 1 exited with code 1") is None
    assert ofault.owner_fault_cause(ERR_PARKED) == ofault.CAUSE_PARKED
    assert ofault.owner_fault_cause(ERR_DRAINING) == ofault.CAUSE_UPDATE_PAUSED
    assert ofault.owner_blocked_evidence(ofault.CAUSE_PARKED, None) is False
    assert ofault.owner_blocked_evidence(ofault.CAUSE_PARKED, "no/such/profile") is False
    assert ofault.fault_still_holding([]) is None


# ---------------------------------------------------------------------------
# Fast profile_parked refusal family — multiplexer RUNTIME parks (t_8cc4d425,
# Dec 9 crash-park storm). No gateway.parked marker exists for this class; the
# live evidence is the root gateway_state.json's ``parked_profiles`` map.
# ---------------------------------------------------------------------------

def test_fast_parked_fingerprint_names_the_parked_cause() -> None:
    """Dec 9's fast refusal classified as CAUSE_PARKED. Pre-fix this text
    matched neither silence pattern, so the storm was invisible to the
    healer and every crash-parked member waited on a human."""
    assert ofault.owner_fault_cause(ERR_FAST_PARKED) == ofault.CAUSE_PARKED


def test_fast_parked_fingerprint_without_evidence_is_plain_crash(conn, healer_home) -> None:
    """The new fingerprint obeys the t_69607cbc doctrine too: text match with
    NO live evidence holds nothing — the card rides the ordinary ladder."""
    tid = new_task(conn, assignee="ops")
    crash_park(conn, tid, ERR_FAST_PARKED)
    task = dict(conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone())
    assert heal.classify_blocked(conn, task)[0] == "crash"
    res = heal.heal_board(conn, board=_BOARD, now=time.time(), config=cfg())
    assert res.owner_hold == []
    assert [r["task_id"] for r in res.scheduled] == [tid]


def test_runtime_park_map_holds_the_card_without_a_marker(conn, healer_home, caplog) -> None:
    """The Dec 9 shape end-to-end: runtime-parked ``ops`` (no marker file, only
    the map) -> owner_fault hold, no ladder burn; the map clearing (a rescan
    serves ops) returns the card to the crash ladder."""
    tid = new_task(conn, assignee="ops")
    crash_park(conn, tid, ERR_FAST_PARKED)
    runtime_park_map(healer_home, ops="an earlier serve is still stopping")
    task = dict(conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone())
    assert heal.classify_blocked(conn, task)[0] == "owner_fault"

    now = time.time()
    res = heal.heal_board(conn, board=_BOARD, now=now, config=cfg())
    assert [r["task_id"] for r in res.owner_hold] == [tid]
    st = conn.execute("SELECT phase, attempts, next_retry_at FROM healer_task_state"
                      " WHERE task_id = ?", (tid,)).fetchone()
    assert (st["phase"], st["attempts"], st["next_retry_at"]) == ("owner_hold", 0, None)
    assert any("heal_owner_hold" in l and "cause=parked" in l for l in lines(caplog))

    runtime_park_map(healer_home)  # the map cleared: ops is served again
    res = heal.heal_board(conn, board=_BOARD, now=now + 90, config=cfg())
    assert [r["task_id"] for r in res.scheduled] == [tid]


def test_fault_still_holding_tracks_the_runtime_map(healer_home) -> None:
    """Auto-release's probe reads the map: named there -> held; map empty,
    malformed, or naming another profile -> cleared (fail open)."""
    root = healer_home
    assert ofault.fault_still_holding(["ops"], root=root) is None
    state = runtime_park_map(root, ops="an earlier serve is still stopping")
    assert ofault.fault_still_holding(["ops"], root=root) == ofault.CAUSE_PARKED
    assert ofault.fault_still_holding(["worker2"], root=root) is None
    assert ofault.fault_still_holding(["ops", "worker2"], root=root) == ofault.CAUSE_PARKED
    runtime_park_map(root)
    assert ofault.fault_still_holding(["ops"], root=root) is None
    # A torn state file is ABSENT evidence, never a hold.
    state.write_text("{not json", encoding="utf-8")
    assert ofault.fault_still_holding(["ops"], root=root) is None
    state.write_text('{"parked_profiles": "ops"}', encoding="utf-8")
    assert ofault.fault_still_holding(["ops"], root=root) is None
