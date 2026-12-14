"""K-A4 — per-profile availability (cooldown) declared in config and read by
the dispatcher before every spawn.

``kanban.availability`` in the DISPATCHING home's config maps a profile to an
``unavailable_until`` ISO-8601 instant (plus an optional short ``reason`` and an
informational ``context_cap``). While a hold is active the assignee's
``ready``/``review`` cards keep their lane: nothing is claimed, no worker is
spawned, nothing counts as a failure — a deduplicated ``profile_unavailable``
event names the instant and the reason, and a tick AFTER the instant spawns the
cards normally. An absent key, an unknown profile, an all-expired mapping, and
an entry the parser cannot fully read (fail-safe: dropped with a warning, that
profile dispatches normally while other entries still apply) leave dispatch
exactly as before the schema existed.

All boards are temporary fixtures under an isolated HERMES_HOME — no worker is
ever really spawned and no real board is ticked.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from datetime import UTC
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_diagnostics as kd
from hermes_cli.kanban_profile_availability import availability_resolver
from hermes_cli.kanban_profile_availability import hold_for
from hermes_cli.kanban_profile_availability import hold_payload
from hermes_cli.kanban_profile_availability import parse_availability


@pytest.fixture
def avail_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty default-board kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _write_profile(home: Path, name: str) -> None:
    """A live profile dir (identity marker); the assignee is spawnable."""
    prof = home / "profiles" / name
    prof.mkdir(parents=True, exist_ok=True)
    (prof / "config.yaml").write_text("{}\n", encoding="utf-8")


def _iso(offset_seconds: float) -> str:
    """ISO-8601 UTC instant, offset seconds from now (what the config carries)."""
    moment = datetime.fromtimestamp(time.time() + offset_seconds, UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _hold(profile: str, *, offset: float, reason=None, cap=None) -> dict:
    """One ``kanban.availability`` entry as written in config.yaml."""
    entry: dict = {"unavailable_until": _iso(offset)}
    if reason is not None:
        entry["reason"] = reason
    if cap is not None:
        entry["context_cap"] = cap
    return {profile: entry}


def _fake_spawn_factory(spawns: list):
    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42
    return fake_spawn


def _dispatch(availability, *, board=None, dry_run=False, **kwargs):
    """One real tick (fake spawn) on ``board``; returns (result, spawned ids)."""
    spawns: list = []
    with kbc.connect_closing(board=board) as conn:
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns),
            profile_availability=availability, dry_run=dry_run, **kwargs)
    return res, spawns


def _deferred(res):
    """(task_id, assignee, until, reason) tuples held by the availability gate."""
    return list(res.availability_deferred)


def _events(conn, task_id: str, kind: str) -> list:
    rows = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
        (task_id, kind)).fetchall()
    return [json.loads(r["payload"]) if r["payload"] else None for r in rows]


def _ready_card(assignee: str, title: str = "card") -> str:
    with kbc.connect_closing() as conn:
        return kb.create_task(conn, title=title, assignee=assignee)


def _card(task_id: str):
    with kbc.connect_closing() as conn:
        return kb.get_task(conn, task_id)


# ---------------------------------------------------------------------------
# 1. The parser — holds only what it can fully read
# ---------------------------------------------------------------------------


def test_future_instant_holds_until_it_passes():
    now = time.time()
    holds = parse_availability(
        {"alpha": {"unavailable_until": _iso(3600), "reason": "provider DEGRADED",
                   "context_cap": 12156}},
        now=now)
    assert list(holds) == ["alpha"]
    hold = holds["alpha"]
    assert hold.unavailable_until > now and hold.unavailable_until <= now + 3601
    assert hold.reason == "provider DEGRADED"
    assert hold.context_cap == 12156


def test_expired_instant_is_dropped_silently():
    """An instant already past is normal churn: no hold, no warning."""
    assert parse_availability({"alpha": {"unavailable_until": _iso(-60)}}) == {}
    assert parse_availability({"alpha": {"unavailable_until": _iso(-60)}}) == {}


def test_naive_instant_is_read_as_utc():
    naive = _iso(3600)[:-1]  # strip the trailing Z
    hold = parse_availability({"alpha": {"unavailable_until": naive}})["alpha"]
    aware = parse_availability({"alpha": {"unavailable_until": _iso(3600)}})["alpha"]
    # Same wall-clock reading on both forms: the naive one is UTC, not local.
    assert abs(hold.unavailable_until - aware.unavailable_until) <= 1


@pytest.mark.parametrize("entry", [
    "not-a-mapping",                                  # bare string entry
    [],                                                # empty list entry
    {"reason": "no instant at all"},                   # missing unavailable_until
    {"unavailable_until": "30m"},                      # duration, not an instant
    {"unavailable_until": "next tuesday"},             # unparsable instant
    {"unavailable_until": ""},                         # blank
    {"unavailable_until": _iso(3600), "context_cap": "12k"},     # cap not a number
    {"unavailable_until": _iso(3600), "context_cap": 0},         # cap below 1
])
def test_unreadable_entry_is_dropped_with_a_warning(entry, caplog):
    """Fail-safe: an entry the parser cannot fully read is DROPPED (its profile
    dispatches normally) and the cost is visible in the warning — a half-readable
    hold must never strand the board on a typo."""
    with caplog.at_level(logging.WARNING, logger="hermes_cli.kanban_db"):
        holds = parse_availability({"alpha": entry})
    assert holds == {}
    assert "alpha" in caplog.text or "is not a mapping" in caplog.text


def test_numeric_string_context_cap_is_coerced_not_dropped():
    """A quoted ``context_cap: "12156"`` reads as the intended integer (YAML
    hands strings for quoted scalars); only a NON-numeric value drops."""
    hold = parse_availability(
        {"alpha": {"unavailable_until": _iso(3600), "context_cap": "12156"}})["alpha"]
    assert hold.context_cap == 12156


def test_dropped_entry_does_not_take_the_others_with_it(caplog):
    """Per-entry fail-safe: a broken alpha entry still lets a valid beta hold."""
    with caplog.at_level(logging.WARNING, logger="hermes_cli.kanban_db"):
        holds = parse_availability({
            "alpha": {"reason": "typo, no instant"},
            "beta": {"unavailable_until": _iso(3600), "reason": "quota wall"},
        })
    assert list(holds) == ["beta"]
    assert holds["beta"].reason == "quota wall"


def test_absent_or_empty_config_parses_to_no_holds():
    assert parse_availability(None) == {}
    assert parse_availability({}) == {}
    assert parse_availability("a string, not the kanban section") == {}


def test_resolver_is_none_only_when_nothing_is_held():
    """None is the contract that lets the dispatcher skip the gate entirely:
    unknown profile / absent config / all-expired = today's behaviour."""
    assert availability_resolver(None) is None
    assert availability_resolver({}) is None
    assert availability_resolver({"alpha": {"unavailable_until": _iso(-5)}}) is None
    lookup = availability_resolver(_hold("alpha", offset=3600))
    assert lookup is not None
    hold = lookup("alpha")
    assert hold is not None
    assert hold.unavailable_until > time.time()
    assert lookup("beta") is None       # a profile the config never named
    assert lookup(None) is None


def test_hold_for_matches_the_raw_key_and_the_canonical_name():
    lookup = availability_resolver(_hold("alpha", offset=3600))
    assert lookup is not None
    hold = lookup("alpha")
    assert hold is not None
    assert hold_for({"alpha": hold}, "alpha") is hold
    assert hold_for({"alpha": hold}, "ghost-profile") is None
    assert hold_for({}, "alpha") is None


def test_hold_payload_shape():
    lookup = availability_resolver(
        _hold("alpha", offset=3600, reason="degraded", cap=12156))
    assert lookup is not None
    resolved = lookup("alpha")
    assert resolved is not None
    payload = hold_payload(resolved, "alpha")
    assert payload["assignee"] == "alpha"
    assert payload["reason"] == "degraded"
    assert payload["context_cap"] == 12156
    assert isinstance(payload["unavailable_until"], int)
    assert payload["unavailable_until"] > time.time()
    # A hold written without a reason carries "" — never a missing key.
    bare_lookup = availability_resolver(_hold("alpha", offset=3600))
    assert bare_lookup is not None
    bare = bare_lookup("alpha")
    assert bare is not None
    assert hold_payload(bare, "alpha")["reason"] == ""
    assert "context_cap" not in hold_payload(bare, "alpha")


# ---------------------------------------------------------------------------
# 2. The dispatch gate — hold, expiry, neighbours, dry-run, fail-safe
# ---------------------------------------------------------------------------


def test_active_cooldown_defers_the_card_without_claiming(avail_home):
    _write_profile(avail_home, "alpha")
    card = _ready_card("alpha")

    res, spawned = _dispatch(_hold("alpha", offset=3600, reason="provider DEGRADED"))

    assert spawned == []
    assert _deferred(res) == [(card, "alpha", res.availability_deferred[0][2],
                              "provider DEGRADED")]
    # The card is untouched: still ready, no claim, no worker, no failure.
    task = _card(card)
    assert task.status == "ready"
    assert task.claim_lock is None
    assert task.consecutive_failures == 0
    # The reason is on the board, not only in the tick's memory.
    with kbc.connect_closing() as conn:
        payloads = _events(conn, card, "profile_unavailable")
    assert len(payloads) == 1
    assert payloads[0]["assignee"] == "alpha"
    assert payloads[0]["reason"] == "provider DEGRADED"
    assert payloads[0]["unavailable_until"] > time.time()


def test_cooldown_event_is_deduplicated(avail_home):
    """One row while the card waits, not one per tick."""
    _write_profile(avail_home, "alpha")
    card = _ready_card("alpha")
    raw = _hold("alpha", offset=3600, reason="provider DEGRADED")

    _dispatch(raw)
    _dispatch(raw)
    _dispatch(raw)

    with kbc.connect_closing() as conn:
        assert len(_events(conn, card, "profile_unavailable")) == 1


def test_expired_instant_resumes_the_profile(avail_home):
    """A tick after the deadline spawns the cards normally."""
    _write_profile(avail_home, "alpha")
    card = _ready_card("alpha")

    res, spawned = _dispatch(_hold("alpha", offset=-60, reason="was degraded"))

    assert spawned == [card]
    assert res.availability_deferred == []
    with kbc.connect_closing() as conn:
        assert _events(conn, card, "profile_unavailable") == []


def test_hold_then_expiry_spawns_on_the_later_tick(avail_home):
    """The full lifecycle on one board: held this tick, spawned after the
    deadline passes (the config entry moves into the past)."""
    _write_profile(avail_home, "alpha")
    card = _ready_card("alpha")

    held_raw = _hold("alpha", offset=3600, reason="degraded")
    res, spawned = _dispatch(held_raw)
    assert spawned == [] and len(_deferred(res)) == 1
    assert _card(card).status == "ready"

    # The deadline passes: the operator's edit (or the clock) moves the instant
    # into the past — the same schema now reads as "no hold".
    past = time.time() - 5
    expired = {"alpha": {"unavailable_until": past, "reason": "degraded"}}
    res2, spawned2 = _dispatch(expired)
    assert spawned2 == [card]
    assert res2.availability_deferred == []
    assert _card(card).status == "running"


def test_other_profile_is_unaffected(avail_home):
    _write_profile(avail_home, "alpha")
    _write_profile(avail_home, "beta")
    alpha_card = _ready_card("alpha", "alpha card")
    beta_card = _ready_card("beta", "beta card")

    res, spawned = _dispatch(_hold("alpha", offset=3600))

    assert spawned == [beta_card]
    assert [row[1] for row in _deferred(res)] == ["alpha"]
    assert _card(alpha_card).status == "ready"
    assert _card(beta_card).status == "running"


def test_profile_named_in_config_with_no_cards_is_inert(avail_home):
    """An unknown/absent-assignee entry in the mapping changes nothing."""
    _write_profile(avail_home, "alpha")
    alpha_card = _ready_card("alpha")

    res, spawned = _dispatch({
        "ghost-profile": {"unavailable_until": _iso(3600), "reason": "not on this board"},
        "another-ghost": {"unavailable_until": _iso(86400)},
    })

    assert spawned == [alpha_card]
    assert res.availability_deferred == []


def test_absent_config_behaves_as_before(avail_home):
    _write_profile(avail_home, "alpha")

    # A fresh card per variant: the first dispatch claims its card (fake
    # worker), so the second variant needs its own row to prove the point.
    for availability in (None, {}):
        card = _ready_card("alpha", f"card-{availability!r}")
        res, spawned = _dispatch(availability)
        assert spawned == [card]
        assert res.availability_deferred == []


def test_broken_entry_fails_safe_per_entry(avail_home):
    """The documented fail-safe end to end: a typo in alpha's entry spawns
    alpha normally (with a warning), while beta's valid hold still applies."""
    _write_profile(avail_home, "alpha")
    _write_profile(avail_home, "beta")
    alpha_card = _ready_card("alpha", "alpha card")
    beta_card = _ready_card("beta", "beta card")

    res, spawned = _dispatch({
        "alpha": {"unavailable_until": "soon-ish"},          # dropped: unparsable
        "beta": {"unavailable_until": _iso(3600), "reason": "quota wall"},
    })

    assert spawned == [alpha_card]
    assert [row[1] for row in _deferred(res)] == ["beta"]
    assert _card(alpha_card).status == "running"
    assert _card(beta_card).status == "ready"   # held card keeps its lane


def test_dry_run_reports_the_deferral_without_writing(avail_home):
    _write_profile(avail_home, "alpha")
    card = _ready_card("alpha")

    res, spawned = _dispatch(_hold("alpha", offset=3600), dry_run=True)

    assert spawned == []
    assert [row[0] for row in _deferred(res)] == [card]
    with kbc.connect_closing() as conn:
        assert _events(conn, card, "profile_unavailable") == []
    assert _card(card).claim_lock is None


# ---------------------------------------------------------------------------
# 3. The review lane — hold, reservation mirror, suppression summary
# ---------------------------------------------------------------------------


def _review_card(assignee: str, title: str = "review card") -> str:
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title=title, assignee=assignee)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (tid,))
    return tid


def test_review_lane_card_is_held_too(avail_home):
    _write_profile(avail_home, "alpha")
    _write_profile(avail_home, "beta")
    alpha_review = _review_card("alpha")
    beta_review = _review_card("beta")

    res, spawned = _dispatch(_hold("alpha", offset=3600, reason="degraded"))

    assert spawned == [beta_review]
    assert [row[1] for row in _deferred(res)] == ["alpha"]
    assert _card(alpha_review).status == "review"


def test_held_review_card_does_not_reserve_ready_capacity(avail_home):
    """Mirror gate: a review card the lane loop would refuse must not withhold
    the ready lane's reserved slot — one cooled-down review row would otherwise
    pin ready_budget to 0 forever."""
    _write_profile(avail_home, "alpha")
    review = _review_card("alpha")
    with kbc.connect_closing() as conn:
        rows = kbd._lane_rows(conn, "review")
        held = availability_resolver(_hold("alpha", offset=3600))
        assert kbd._any_spawnable_review(conn, rows, availability_for=held) is False
        free = availability_resolver(_hold("ghost", offset=3600))
        assert kbd._any_spawnable_review(conn, rows, availability_for=free) is True
        assert kbd._any_spawnable_review(conn, [], availability_for=held) is False
    assert _card(review).status == "review"


def test_held_review_does_not_starve_a_ready_card(avail_home):
    """End to end through the reservation: with spawn budget 1, a cooled-down
    review card plus a free ready card still spawns the ready card (the held
    review row is not even visited before the budget runs out, which is the
    point — it never cost the ready card its slot)."""
    _write_profile(avail_home, "alpha")
    _write_profile(avail_home, "beta")
    alpha_review = _review_card("alpha")
    beta_ready = _ready_card("beta", "beta ready")

    res, spawned = _dispatch(
        _hold("alpha", offset=3600), max_spawn=1, max_in_progress=10)

    assert spawned == [beta_ready]
    assert res.availability_deferred == []   # budget spent before the review loop
    assert _card(alpha_review).status == "review"
    assert _card(alpha_review).claim_lock is None


def test_suppression_summary_names_the_bucket(avail_home):
    _write_profile(avail_home, "alpha")
    _ready_card("alpha")
    res, _ = _dispatch(_hold("alpha", offset=3600))

    assert "availability_deferred=1" in kbd.describe_suppression([res])


# ---------------------------------------------------------------------------
# 4. The diagnostic — operator-readable, self-clearing
# ---------------------------------------------------------------------------


def _diag_task(**overrides):
    task = {"id": "t_demo00", "title": "demo", "assignee": "alpha",
            "status": "ready", "consecutive_failures": 0,
            "last_failure_error": None}
    task.update(overrides)
    return task


def _unavailable_event(ts, until, reason="provider DEGRADED"):
    return {"kind": "profile_unavailable", "created_at": ts,
            "payload": {"assignee": "alpha", "unavailable_until": until,
                        "reason": reason}}


def test_diagnostic_names_the_hold_and_clears_itself():
    now = int(time.time())
    until = now + 3600
    diags = kd.compute_task_diagnostics(
        _diag_task(), [_unavailable_event(now - 5, until)], [], now=now)
    assert [d.kind for d in diags] == ["profile_unavailable"]
    d = diags[0]
    assert d.severity == "warning"
    assert d.data["assignee"] == "alpha"
    assert d.data["reason"] == "provider DEGRADED"
    assert d.data["unavailable_until"] == until
    assert "hermes kanban show t_demo00" in d.actions[0].payload["command"]

    # It fires only while the card waits in a dispatchable lane, and it never
    # reads as a failure.
    assert kd.compute_task_diagnostics(
        _diag_task(status="running"), [_unavailable_event(now - 5, until)], [],
        now=now) == []
    assert kd.compute_task_diagnostics(_diag_task(), [], [], now=now) == []

    # An expired hold on a still-ready card is not "stuck": the wording says
    # the next tick should spawn it, and the hold still never blocks the card.
    expired = kd.compute_task_diagnostics(
        _diag_task(), [_unavailable_event(now - 5000, now - 60)], [], now=now)
    assert [d.kind for d in expired] == ["profile_unavailable"]
    assert "expired" in expired[0].detail


# ---------------------------------------------------------------------------
# 5. The CLI path — `hermes kanban dispatch` reads the same schema
# ---------------------------------------------------------------------------


def _cli_args(**overrides):
    base = dict(dry_run=False, max=None, failure_limit=2, json=False)
    base.update(overrides)
    return argparse.Namespace(**base)


def test_cli_dispatch_passes_the_raw_config_mapping(avail_home, monkeypatch, capsys):
    """Regression: `hermes kanban dispatch` hands dispatch_once the RAW
    ``kanban.availability`` mapping. Parsing it here instead made every entry
    re-parse as config and be dropped as "not a mapping", so the CLI silently
    ignored every cooldown while the gateway honoured it."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db_dispatch as dispatch_mod

    raw = _hold("alpha", offset=3600, reason="provider DEGRADED")
    monkeypatch.setattr("hermes_cli.config.load_config",
                        lambda: {"kanban": {"availability": raw}})
    captured: dict = {}

    def fake_dispatch_once(conn, **kwargs):
        captured.update(kwargs)
        return kb.DispatchResult()

    monkeypatch.setattr(dispatch_mod, "dispatch_once", fake_dispatch_once)
    kb_cli._cmd_dispatch(_cli_args())
    capsys.readouterr()

    assert captured["profile_availability"] == raw
    assert captured["profile_availability"]["alpha"]["unavailable_until"] == \
        raw["alpha"]["unavailable_until"]


def test_cli_dispatch_holds_a_cooled_down_profile_end_to_end(avail_home, monkeypatch, capsys):
    """The CLI one-shot honours the cooldown: no worker process is spawned, the
    card stays ready, the print names the profile and deadline, and --json
    reports the bucket."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db_dispatch as dispatch_mod

    _write_profile(avail_home, "alpha")
    card = _ready_card("alpha")
    raw = _hold("alpha", offset=3600, reason="provider DEGRADED")
    monkeypatch.setattr("hermes_cli.config.load_config",
                        lambda: {"kanban": {"availability": raw}})
    spawn_calls: list = []
    monkeypatch.setattr(
        dispatch_mod, "_default_spawn",
        lambda task, workspace, board=None: spawn_calls.append(task.id) or 42)

    kb_cli._cmd_dispatch(_cli_args())
    out = capsys.readouterr().out
    assert spawn_calls == []                       # no worker process
    assert _card(card).status == "ready"
    assert "Deferred (alpha unavailable until" in out
    assert "[provider DEGRADED]" in out
    assert card in out

    # A second pass with --json reports the structured bucket.
    kb_cli._cmd_dispatch(_cli_args(json=True))
    payload = json.loads(capsys.readouterr().out)
    assert spawn_calls == []
    assert payload["availability_deferred"] == [{
        "task_id": card, "assignee": "alpha",
        "unavailable_until": payload["availability_deferred"][0]["unavailable_until"],
        "reason": "provider DEGRADED",
    }]
    assert payload["availability_deferred"][0]["unavailable_until"] > time.time()


def test_cli_dispatch_spawns_after_the_deadline(avail_home, monkeypatch, capsys):
    """Same CLI path with an expired instant: the card spawns (fake worker) and
    prints under Spawned — the deadline lifts the hold with nothing to clear."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db_dispatch as dispatch_mod

    _write_profile(avail_home, "alpha")
    card = _ready_card("alpha")
    raw = _hold("alpha", offset=-60, reason="was degraded")
    monkeypatch.setattr("hermes_cli.config.load_config",
                        lambda: {"kanban": {"availability": raw}})
    spawn_calls: list = []
    monkeypatch.setattr(
        dispatch_mod, "_default_spawn",
        lambda task, workspace, board=None: spawn_calls.append(task.id) or 42)

    kb_cli._cmd_dispatch(_cli_args())
    out = capsys.readouterr().out

    assert spawn_calls == [card]
    assert "Deferred" not in out
    assert "Spawned:      1" in out