"""The review lane's force-injected skill: resolution, the dispatch gate, and the worker fail-soft.

The review lane force-adds ``sdlc-review`` to the reviewer. On a profile that cannot load it the
worker used to die pre-model with ``kanban_skills_unavailable`` — retries burned the card's failure
budget on a skill set that never changed, so a card whose work had landed read "not done", and the
only trace was ``managed-worker.log``. These tests pin the shape that replaces it: resolve the skill
against the assignee's own roots, then either park the card visibly
(``kanban.review_skill_missing: skip``, the default) or run the review and name the missing skill on
the card (``run``), with the worker's fail-soft as the last line of defence.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_lane_skills as lane


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _write_skill(skills_root: Path, rel: str, name: str, body: str = "review the work") -> Path:
    skill_dir = skills_root / rel
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {name} fixture\n---\n\n{body}\n", encoding="utf-8")
    return skill_dir


def _profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    name: str = "reviewer",
    with_skill: bool = True,
    disabled: bool = False,
    no_bundled: bool = False,
) -> Path:
    """A throwaway assignee profile, plus the ``resolve_profile_env`` seam pointing at it."""
    home = tmp_path / "profiles" / name
    (home / "skills").mkdir(parents=True)
    if with_skill:
        _write_skill(home / "skills", "devops/sdlc-review", "sdlc-review")
    if disabled:
        (home / "config.yaml").write_text(
            "skills:\n  disabled:\n    - sdlc-review\n", encoding="utf-8")
    if no_bundled:
        (home / ".no-bundled-skills").write_text("", encoding="utf-8")

    def _resolve(profile_name: str) -> str:
        if profile_name != name:
            raise ValueError(f"no such profile: {profile_name}")
        return str(home)

    monkeypatch.setattr("hermes_cli.profiles.resolve_profile_env", _resolve)
    return home


def _review_card(conn, assignee: str, *, skills=None) -> str:
    task_id = kb.create_task(conn, title="review me", assignee=assignee, skills=skills)
    implementation = kb.claim_task(conn, task_id)
    assert implementation is not None
    assert kb.request_review(
        conn, task_id, summary="ready", expected_run_id=implementation.current_run_id)
    return task_id


def _events(conn, task_id: str, kind: str) -> list[dict]:
    rows = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
        (task_id, kind)).fetchall()
    return [json.loads(row["payload"]) if row["payload"] else {} for row in rows]


def _comments(conn, task_id: str) -> list[str]:
    return [row["body"] for row in conn.execute(
        "SELECT body FROM task_comments WHERE task_id = ? ORDER BY id", (task_id,)).fetchall()]


# ---------------------------------------------------------------------------
# Resolution: what the assignee's own roots say
# ---------------------------------------------------------------------------


def test_available_when_the_profile_root_has_the_skill(
    kanban_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _profile(tmp_path, monkeypatch)
    verdict = lane.resolve_lane_skill("reviewer")
    assert (verdict.reason, verdict.loadable, verdict.blocks_lane) == ("available", True, False)
    assert lane.review_lane_skills(["pinned"], "reviewer") == ["pinned", "sdlc-review"]


def test_repairable_when_the_profiles_launch_would_seed_the_skill(
    kanban_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Absent from the profile is the normal state of a profile that has not launched since the
    skill shipped: ``sync_skills()`` seeds it at launch, so forcing it stays safe and its review
    cards keep moving. Parking them would be the one thing that stops that launch from happening."""
    _profile(tmp_path, monkeypatch, with_skill=False)
    verdict = lane.resolve_lane_skill("reviewer")
    assert (verdict.reason, verdict.injectable, verdict.blocks_lane) == ("repairable", True, False)


def test_disabled_when_the_profile_config_switches_it_off(
    kanban_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _profile(tmp_path, monkeypatch, disabled=True)
    verdict = lane.resolve_lane_skill("reviewer")
    assert (verdict.reason, verdict.injectable, verdict.blocks_lane) == ("disabled", False, True)
    # Never forced into a claim that would only die on it.
    assert lane.review_lane_skills(["pinned"], "reviewer") == ["pinned"]


def test_ambiguous_when_two_skills_share_the_name(
    kanban_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = _profile(tmp_path, monkeypatch)
    _write_skill(home / "skills", "other/sdlc-review", "sdlc-review", body="a different review skill")
    verdict = lane.resolve_lane_skill("reviewer")
    assert (verdict.reason, verdict.blocks_lane) == ("ambiguous", True)


def test_missing_when_the_launch_would_not_seed_it(
    kanban_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _profile(tmp_path, monkeypatch, with_skill=False, no_bundled=True)
    verdict = lane.resolve_lane_skill("reviewer")
    assert (verdict.reason, verdict.blocks_lane) == ("missing", True)


def test_unknown_profile_fails_open(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A profile this host cannot read is not evidence the skill is missing: keep the legacy
    force-inject rather than park a card on a guess."""
    monkeypatch.setattr(
        "hermes_cli.profiles.resolve_profile_env",
        lambda name: (_ for _ in ()).throw(ValueError("no such profile")))
    verdict = lane.resolve_lane_skill("ghost")
    assert (verdict.reason, verdict.injectable, verdict.blocks_lane) == ("unknown_profile", True, False)


# ---------------------------------------------------------------------------
# Dispatcher: park visibly, or claim and name it
# ---------------------------------------------------------------------------


def _configure(monkeypatch: pytest.MonkeyPatch, **kanban) -> None:
    import hermes_cli.config as cfgmod
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda _name: True)
    monkeypatch.setattr(kbd, "check_respawn_guard", lambda _conn, _task_id, **_kw: None)
    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: {"kanban": {"review_dispatch": True, **kanban}})


def test_default_policy_parks_the_card_with_one_event(
    kanban_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _profile(tmp_path, monkeypatch, disabled=True)
    _configure(monkeypatch)
    captured: list[list[str]] = []

    with kbc.connect() as conn:
        task_id = _review_card(conn, "reviewer")
        first = kbd.dispatch_once(conn, spawn_fn=lambda task, ws: captured.append(list(task.skills or [])))
        second = kbd.dispatch_once(conn, spawn_fn=lambda task, ws: captured.append(list(task.skills or [])))
        events = _events(conn, task_id, "review_skill_unavailable")
        task = kb.get_task(conn, task_id)

    assert task is not None and task.status == "review"
    assert captured == []
    assert first.skipped_review_skill_unavailable == [(task_id, "reviewer", "disabled")]
    assert second.skipped_review_skill_unavailable == [(task_id, "reviewer", "disabled")]
    # One event per cause, not one per tick.
    assert events == [{"assignee": "reviewer", "skill": "sdlc-review", "reason": "disabled"}]
    assert _comments(conn, task_id) == []


def test_dry_run_reports_the_parked_card_and_writes_nothing(
    kanban_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _profile(tmp_path, monkeypatch, disabled=True)
    _configure(monkeypatch)

    with kbc.connect() as conn:
        task_id = _review_card(conn, "reviewer")
        result = kbd.dispatch_once(conn, dry_run=True)
        events = _events(conn, task_id, "review_skill_unavailable")

    assert result.skipped_review_skill_unavailable == [(task_id, "reviewer", "disabled")]
    assert events == []
    assert kb.get_task(conn, task_id).status == "review"


def test_run_policy_claims_the_card_and_names_the_missing_skill_once(
    kanban_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _profile(tmp_path, monkeypatch, disabled=True)
    _configure(monkeypatch, review_skill_missing="run")
    captured: list[list[str]] = []

    with kbc.connect() as conn:
        task_id = _review_card(conn, "reviewer", skills=["domain-specific-review"])
        result = kbd.dispatch_once(conn, spawn_fn=lambda task, ws: captured.append(list(task.skills or [])))
        comments = _comments(conn, task_id)

    assert task_id in [task[0] for task in result.spawned]
    assert result.skipped_review_skill_unavailable == []
    assert captured == [["domain-specific-review"]]
    assert len(comments) == 1 and comments[0].startswith("skills_unavailable: sdlc-review")


def test_healthy_profile_still_gets_the_review_skill_injected(
    kanban_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _profile(tmp_path, monkeypatch)
    _configure(monkeypatch)
    captured: list[list[str]] = []

    with kbc.connect() as conn:
        task_id = _review_card(conn, "reviewer", skills=["domain-specific-review"])
        result = kbd.dispatch_once(conn, spawn_fn=lambda task, ws: captured.append(list(task.skills or [])))
        events = _events(conn, task_id, "review_skill_unavailable")

    assert task_id in [task[0] for task in result.spawned]
    assert captured == [["domain-specific-review", "sdlc-review"]]
    assert events == []


def test_the_knob_is_read_through_the_real_config_loader(
    kanban_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dispatcher reads ``kanban.review_skill_missing`` from the home it serves, not from a
    default nobody set — and an unknown spelling stays on the safe default rather than guessing."""
    _profile(tmp_path, monkeypatch, disabled=True)
    import hermes_cli.profiles as profmod
    monkeypatch.setattr(profmod, "profile_exists", lambda _name: True)
    monkeypatch.setattr(kbd, "check_respawn_guard", lambda _conn, _task_id, **_kw: None)
    (kanban_home / "config.yaml").write_text(
        "kanban:\n  review_dispatch: true\n  review_skill_missing: run\n", encoding="utf-8")
    assert lane.review_skill_missing_policy() == "run"

    import hermes_cli.config as cfgmod
    monkeypatch.setattr(
        cfgmod, "load_config", lambda *a, **k: {"kanban": {"review_skill_missing": "sometimes"}})
    assert lane.review_skill_missing_policy() == "skip"


def test_has_spawnable_review_ignores_a_card_the_gate_would_park(
    kanban_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _profile(tmp_path, monkeypatch, disabled=True)
    _configure(monkeypatch)

    with kbc.connect() as conn:
        _review_card(conn, "reviewer", skills=["domain-specific-review"])
        assert kbd.has_spawnable_review(conn) is False

    _configure(monkeypatch, review_skill_missing="run")
    with kbc.connect() as conn:
        assert kbd.has_spawnable_review(conn) is True


def test_a_parked_review_card_does_not_reserve_ready_capacity(
    kanban_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A card the gate parks can never consume the reservation, so it must not withhold a spawn
    slot from ready work (one such row would pin the ready budget to 0)."""
    _profile(tmp_path, monkeypatch, disabled=True)
    _configure(monkeypatch)
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: (lambda _name: True))

    with kbc.connect() as conn:
        _review_card(conn, "reviewer")
        rows = kbd._lane_rows(conn, "review")
        assert kbd._any_spawnable_review(conn, rows) is False

    _configure(monkeypatch, review_skill_missing="run")
    with kbc.connect() as conn:
        rows = kbd._lane_rows(conn, "review")
        assert kbd._any_spawnable_review(conn, rows) is True


# ---------------------------------------------------------------------------
# Worker: the fail-soft that covers every path the dispatcher gate cannot see
# ---------------------------------------------------------------------------


class _StubAgent:
    """Enough agent for ``_run_task_turns`` to reach a model turn and settle."""

    session_id = "stub-session"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def run_conversation(self, prompt, conversation_history=None, **kwargs):
        self.prompts.append(prompt)
        return {"exit_code": 0, "final_response": "done", "messages": []}


def _worker_context(kanban_home: Path, skills: list[str]) -> dict:
    return {
        "skills": skills,
        "context": "",
        "task_id": _card_id,
        "db": str(kb.kanban_db_path()),
        "goal_mode": False,
        "run_id": 1,
    }


_card_id = ""


def test_worker_runs_instead_of_raising_on_an_unresolvable_pinned_skill(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A card pinned to a skill this profile cannot load used to kill the run pre-model. It now
    runs, and the card carries the reason — once, not once per retry."""
    global _card_id
    from gateway import session_kanban

    with kbc.connect() as conn:
        _card_id = kb.create_task(conn, title="pinned to a typo", assignee="reviewer",
                                  skills=["no-such-skill-xyz"])

    agent = _StubAgent()
    context = _worker_context(kanban_home, ["no-such-skill-xyz"])
    result = session_kanban._run_task_turns(agent, {"text": "do the thing"}, [], context)
    assert result["final_response"] == "done"
    assert len(agent.prompts) == 1

    session_kanban._run_task_turns(agent, {"text": "do the thing"}, [], context)
    with kbc.connect() as conn:
        comments = _comments(conn, _card_id)
    assert len(comments) == 1
    assert comments[0].startswith("skills_unavailable:")
    assert "no-such-skill-xyz" in comments[0]
