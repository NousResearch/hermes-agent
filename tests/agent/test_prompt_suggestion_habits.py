"""Tests for cross-session user prompt habits (agent/prompt_suggestion/habits.py)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import prompt_suggestion
from agent.prompt_suggestion import habits


def test_two_hit_promotion_and_latest_casing(tmp_path):
    now = 1_800_000_000.0
    assert habits.record_user_prompt("run targeted tests", hermes_home=tmp_path, now=now) is True
    assert habits.top_habits(hermes_home=tmp_path, now=now) == []

    assert habits.record_user_prompt("Run Targeted Tests", hermes_home=tmp_path, now=now + 60) is True
    assert habits.top_habits(hermes_home=tmp_path, now=now + 60) == ["Run Targeted Tests"]


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "y",
        "12345",
        "???",
        "line one\nline two",
        "/rewind",
        "!git status",
        "[Kanban] task completed",
        "check https://example.com/pr/1",
        "email user@example.com",
        "look at @file:src/app.py",
        "open ~/src/app.py",
        "read /etc/passwd",
        'open "/etc/passwd"',
        "open C:/Users/bob/key.pem",
        "open C:\\Users\\bob\\key.pem",
        "set FOO=bar",
        "password: hunter2",
        "api key: my-secret-value",
        "Bearer abc123def456ghi789",
        "Basic dXNlcjpwYXNz",
        "use " + "sk-" + "proj-1234567890",
        "token " + "ghp_" + "abcdef1234567890",
        "key abcdefghijklmnopqrstuvwxyz012345",
        "jwt eyJhbGci.eyJzdWIi.SflKxwRJSM",
        "one two three four five six seven eight nine ten eleven",
        "a" * 81,
    ],
)
def test_noise_and_privacy_filters_reject_unsafe_inputs(tmp_path, bad):
    assert habits.clean_habit_phrase(bad) is None
    assert habits.record_user_prompt(bad, hermes_home=tmp_path) is False
    assert not habits.habits_path(tmp_path).exists()


@pytest.mark.parametrize("good", ["run targeted tests", "bump to v1.2.3", "arm it", "check CI"])
def test_benign_phrases_pass_filter(good):
    assert habits.clean_habit_phrase(good) == good


@pytest.mark.platforms("posix")
def test_store_file_is_owner_only_0600(tmp_path):
    assert habits.record_user_prompt("check CI", hermes_home=tmp_path) is True
    mode = stat.S_IMODE(os.stat(habits.habits_path(tmp_path)).st_mode)
    assert mode == 0o600


def test_bounded_store_keeps_promoted_ahead_of_one_offs(tmp_path):
    base = 1_800_000_000.0
    # Promote one early habit.
    habits.record_user_prompt("arm it", hermes_home=tmp_path, now=base)
    habits.record_user_prompt("arm it", hermes_home=tmp_path, now=base + 1)
    # Flood with more than MAX_ENTRIES unique one-off prompts.
    for i in range(habits.MAX_ENTRIES + 20):
        habits.record_user_prompt(f"one off phrase {i}", hermes_home=tmp_path, now=base + 10 + i)

    assert habits.top_habits(hermes_home=tmp_path, now=base + 1000) == ["arm it"]
    loaded = habits._load_entries(habits.habits_path(tmp_path))
    assert len(loaded) == habits.MAX_ENTRIES


def test_full_promoted_store_still_learns_new_two_hit_habit(tmp_path):
    base = 1_800_000_000.0
    for i in range(habits.MAX_ENTRIES + 5):
        habits.record_user_prompt(f"old habit {i}", hermes_home=tmp_path, now=base + i)
        habits.record_user_prompt(f"old habit {i}", hermes_home=tmp_path, now=base + i + 0.5)

    now = base + 10_000.0
    habits.record_user_prompt("brand new habit", hermes_home=tmp_path, now=now)
    habits.record_user_prompt("brand new habit", hermes_home=tmp_path, now=now + 1)
    assert "brand new habit" in habits.top_habits(limit=20, hermes_home=tmp_path, now=now + 2)


def test_recency_weighted_ranking_favors_active_habits(tmp_path):
    now = 1_800_000_000.0
    old = now - 60 * 86400.0  # 60 days ago
    for step in range(4):
        habits.record_user_prompt("stale old habit", hermes_home=tmp_path, now=old + step)
    for step in range(2):
        habits.record_user_prompt("fresh habit", hermes_home=tmp_path, now=now - 60 + step)

    assert habits.top_habits(hermes_home=tmp_path, now=now) == ["fresh habit", "stale old habit"]


def test_unreadable_or_corrupt_store_fails_closed_without_wiping(tmp_path):
    """TLA+ Inv_NoStoreWipeOnReadError: unreadable/corrupt file is never overwritten."""
    path = habits.habits_path(tmp_path)
    corrupt_bytes = "{not valid json"
    path.write_text(corrupt_bytes, encoding="utf-8")
    assert habits.top_habits(hermes_home=tmp_path) == []

    # Writes fail closed instead of clobbering a potentially transient partial/unreadable store.
    assert habits.record_user_prompt("check CI", hermes_home=tmp_path) is False
    assert path.read_text(encoding="utf-8") == corrupt_bytes

    # Explicit reset clears the store cleanly and restores learning.
    assert habits.clear_habits(hermes_home=tmp_path) is True
    assert habits.record_user_prompt("check CI", hermes_home=tmp_path) is True
    assert habits.record_user_prompt("check CI", hermes_home=tmp_path) is True
    assert habits.top_habits(hermes_home=tmp_path) == ["check CI"]


@pytest.mark.parametrize("filler", ["yes", "Yes.", "ok", "okay!", "thanks", "thank you", "continue", "looks good", "lgtm"])
def test_low_entropy_fillers_are_rejected(filler):
    assert habits.clean_habit_phrase(filler) is None


def test_explicit_dismiss_immediately_suppresses_until_rehabilitated(tmp_path):
    """TLA+ Inv_NoZombieAfterDismiss + NoRehabYet witness."""
    t0 = 1_700_000_000.0
    habits.record_user_prompt("check CI", hermes_home=tmp_path, now=t0)
    habits.record_user_prompt("check CI", hermes_home=tmp_path, now=t0 + 1)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 2) == ["check CI"]

    # One explicit Esc dismiss suppresses immediately.
    assert habits.record_suggestion_dismissed("check CI", hermes_home=tmp_path, now=t0 + 3) is True
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 4) == []
    assert [e.text for e in habits.list_habits(hermes_home=tmp_path, include_suppressed=False)] == []
    suppressed = habits.list_habits(hermes_home=tmp_path, include_suppressed=True)
    assert len(suppressed) == 1 and suppressed[0].suppressed is True

    # 1st fresh user send does not yet rehabilitate; 2nd fresh send rehabilitates cleanly.
    habits.record_user_prompt("check CI", hermes_home=tmp_path, now=t0 + 5)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 6) == []
    habits.record_user_prompt("check CI", hermes_home=tmp_path, now=t0 + 7)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 8) == ["check CI"]


def test_repeated_ignores_auto_demote_and_fresh_send_recovers(tmp_path):
    """TLA+ Inv_NoIgnoredSpam: consecutive ignored offers self-prune without waiting a week."""
    t0 = 1_700_000_000.0
    habits.record_user_prompt("rebase on main", hermes_home=tmp_path, now=t0)
    habits.record_user_prompt("rebase on main", hermes_home=tmp_path, now=t0 + 1)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 2) == ["rebase on main"]

    # 1st ignore keeps it eligible; 2nd consecutive ignore auto-demotes it.
    habits.record_suggestion_ignored("rebase on main", hermes_home=tmp_path, now=t0 + 3)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 4) == ["rebase on main"]
    habits.record_suggestion_ignored("rebase on main", hermes_home=tmp_path, now=t0 + 5)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 6) == []

    # Fresh user send resets ignore streak and restores promotion.
    habits.record_user_prompt("rebase on main", hermes_home=tmp_path, now=t0 + 7)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 8) == ["rebase on main"]


def test_edit_after_accept_suppresses_original_and_learns_replacement(tmp_path):
    t0 = 1_700_000_000.0
    habits.record_user_prompt("run tests", hermes_home=tmp_path, now=t0)
    habits.record_user_prompt("run tests", hermes_home=tmp_path, now=t0 + 1)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 2) == ["run tests"]

    # Accepted with Tab then rewritten before Enter -> original suppressed, replacement learned.
    habits.record_turn_outcome(
        user_text="run desktop e2e",
        offered="run tests",
        accepted=True,
        hermes_home=tmp_path,
        now=t0 + 3,
    )
    assert "run tests" not in habits.top_habits(hermes_home=tmp_path, now=t0 + 4)
    habits.record_user_prompt("run desktop e2e", hermes_home=tmp_path, now=t0 + 5)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 6) == ["run desktop e2e"]


def test_exact_accept_does_not_inflate_raw_count_while_extension_learns_new_phrase(tmp_path):
    t0 = 1_700_000_000.0
    habits.record_user_prompt("check CI", hermes_home=tmp_path, now=t0)
    habits.record_user_prompt("check CI", hermes_home=tmp_path, now=t0 + 1)

    habits.record_turn_outcome(user_text="check CI", offered="check CI", accepted=True, hermes_home=tmp_path, now=t0 + 2)
    entry = habits.list_habits(hermes_home=tmp_path, now=t0 + 3)[0]
    assert entry.count == 2
    assert entry.accepts == 1

    # Extending the suggestion accepts the base and records the extended phrase.
    habits.record_turn_outcome(
        user_text="check CI on netcup", offered="check CI", accepted=True, hermes_home=tmp_path, now=t0 + 4
    )
    habits.record_user_prompt("check CI on netcup", hermes_home=tmp_path, now=t0 + 5)
    top = habits.top_habits(hermes_home=tmp_path, now=t0 + 6)
    assert "check CI" in top and "check CI on netcup" in top


def test_hand_typed_match_increments_count_and_rehabilitates_after_dismiss(tmp_path):
    t0 = 1_700_000_000.0
    # Typing the phrase by hand while it is offered (accepted=False) still promotes it.
    habits.record_turn_outcome(user_text="check CI", offered="check CI", accepted=False, hermes_home=tmp_path, now=t0)
    habits.record_turn_outcome(user_text="check CI", offered="check CI", accepted=False, hermes_home=tmp_path, now=t0 + 1)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 2) == ["check CI"]

    # After Esc dismiss, two hand-typed sends rehabilitate it even if offered again.
    habits.record_suggestion_dismissed("check CI", hermes_home=tmp_path, now=t0 + 3)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 4) == []
    habits.record_turn_outcome(user_text="check CI", offered="check CI", accepted=False, hermes_home=tmp_path, now=t0 + 5)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 6) == []
    habits.record_turn_outcome(user_text="check CI", offered="check CI", accepted=False, hermes_home=tmp_path, now=t0 + 7)
    assert habits.top_habits(hermes_home=tmp_path, now=t0 + 8) == ["check CI"]


def test_dismissed_unseen_phrase_binds_to_first_workspace_not_global(tmp_path):
    t0 = 1_700_000_000.0
    habits.record_suggestion_dismissed("deploy prod", scope="aaa000000001", hermes_home=tmp_path, now=t0)
    habits.record_user_prompt("deploy prod", scope="aaa000000001", hermes_home=tmp_path, now=t0 + 1)
    habits.record_user_prompt("deploy prod", scope="aaa000000001", hermes_home=tmp_path, now=t0 + 2)
    assert habits.top_habits(scope="aaa000000001", hermes_home=tmp_path, now=t0 + 3) == ["deploy prod"]
    assert habits.top_habits(scope="bbb000000002", hermes_home=tmp_path, now=t0 + 3) == []


def test_ignoring_old_habit_does_not_boost_its_recency_rank(tmp_path):
    now = 1_800_000_000.0
    old = now - 14 * 86400
    for step in range(3):
        habits.record_user_prompt("run tests", hermes_home=tmp_path, now=old + step)
    for step in range(2):
        habits.record_user_prompt("check CI", hermes_home=tmp_path, now=now - 60 + step)
    assert habits.top_habits(hermes_home=tmp_path, now=now) == ["check CI", "run tests"]

    # One ignore on the old habit must keep its old last_seen so it never jumps ahead of fresh habits.
    habits.record_suggestion_ignored("run tests", hermes_home=tmp_path, now=now + 1)
    assert habits.top_habits(hermes_home=tmp_path, now=now + 2) == ["check CI", "run tests"]


def test_cross_workspace_ignore_and_dismiss_do_not_clobber_other_repo_habit(tmp_path):
    habits.record_user_prompt("deploy staging", scope="repoaaaaaaaa", hermes_home=tmp_path)
    habits.record_user_prompt("deploy staging", scope="repoaaaaaaaa", hermes_home=tmp_path)
    habits.record_suggestion_ignored("deploy staging", scope="repobbbbbbbb", hermes_home=tmp_path)
    habits.record_suggestion_ignored("deploy staging", scope="repobbbbbbbb", hermes_home=tmp_path)
    habits.record_suggestion_dismissed("deploy staging", scope="repobbbbbbbb", hermes_home=tmp_path)
    assert habits.top_habits(scope="repoaaaaaaaa", hermes_home=tmp_path) == ["deploy staging"]


def test_full_suppressed_pool_never_starves_new_habit_candidates(tmp_path):
    t0 = 1_700_000_000.0
    # Fill all 192 promoted slots + 80 suppressed entries (> MAX_SUPPRESSED).
    for i in range(habits.MAX_PROMOTED):
        habits.record_user_prompt(f"promoted phrase {i}", hermes_home=tmp_path, now=t0 + i)
        habits.record_user_prompt(f"promoted phrase {i}", hermes_home=tmp_path, now=t0 + i + 0.5)
    for i in range(80):
        habits.record_suggestion_dismissed(f"dismissed phrase {i}", hermes_home=tmp_path, now=t0 + 500 + i)

    # A brand new phrase must still survive its 1st send and promote on its 2nd send.
    habits.record_user_prompt("brand new habit", hermes_home=tmp_path, now=t0 + 1000)
    habits.record_user_prompt("brand new habit", hermes_home=tmp_path, now=t0 + 1001)
    assert "brand new habit" in habits.top_habits(limit=20, hermes_home=tmp_path, now=t0 + 1002)


@pytest.mark.platforms("posix")
def test_readonly_hermes_home_degrades_cleanly_without_breaking_predictions(tmp_path, monkeypatch):
    ro_home = tmp_path / "readonly-home"
    ro_home.mkdir()
    os.chmod(ro_home, 0o500)
    try:
        monkeypatch.setenv("HERMES_HOME", str(ro_home))
        assert habits.top_habits(hermes_home=ro_home) == []
        assert habits.list_habits(hermes_home=ro_home) == []
        assert prompt_suggestion.build_prediction_prompt() == prompt_suggestion.PROMPT
    finally:
        os.chmod(ro_home, 0o700)


def test_workspace_scoping_promotes_to_global_across_two_repos(tmp_path):
    repo_a = tmp_path / "repo-alpha"
    repo_b = tmp_path / "repo-beta"
    repo_a.mkdir()
    repo_b.mkdir()
    scope_a = habits.workspace_scope(repo_a)
    scope_b = habits.workspace_scope(repo_b)
    assert scope_a and scope_b and scope_a != scope_b

    # Seen twice in repo A -> visible in repo A, hidden in repo B.
    habits.record_user_prompt("deploy staging", scope=scope_a, hermes_home=tmp_path)
    habits.record_user_prompt("deploy staging", scope=scope_a, hermes_home=tmp_path)
    assert habits.top_habits(scope=scope_a, hermes_home=tmp_path) == ["deploy staging"]
    assert habits.top_habits(scope=scope_b, hermes_home=tmp_path) == []

    # Raw filesystem path must never appear in the persisted JSON.
    raw_json = habits.habits_path(tmp_path).read_text(encoding="utf-8-sig")
    assert "repo-alpha" not in raw_json and "repo-beta" not in raw_json

    # Used once in repo B -> promotes to global across all workspaces.
    habits.record_user_prompt("deploy staging", scope=scope_b, hermes_home=tmp_path)
    assert habits.top_habits(scope=scope_b, hermes_home=tmp_path) == ["deploy staging"]
    assert habits.top_habits(scope="other0000000", hermes_home=tmp_path) == ["deploy staging"]


def test_v1_schema_entries_load_as_global_habits(tmp_path):
    path = habits.habits_path(tmp_path)
    path.write_text(
        json.dumps({"version": 1, "entries": {"check ci": {"text": "check CI", "count": 3, "last_seen": 1_700_000_000.0}}}),
        encoding="utf-8",
    )
    assert habits.top_habits(scope="anyscope1234", hermes_home=tmp_path, now=1_700_000_010.0) == ["check CI"]


def _mp_worker_record(home_str: str, phrase: str, repeats: int) -> None:
    home = Path(home_str)
    for _ in range(repeats):
        habits.record_user_prompt(phrase, hermes_home=home)


def test_cross_process_file_lock_prevents_lost_updates(tmp_path):
    """TLA+ Inv_NoLostCrossProcessFeedback: concurrent processes never overwrite each other."""
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    p1 = ctx.Process(target=_mp_worker_record, args=(str(tmp_path), "run targeted tests", 6))
    p2 = ctx.Process(target=_mp_worker_record, args=(str(tmp_path), "check CI status", 6))
    p1.start()
    p2.start()
    p1.join(timeout=30)
    p2.join(timeout=30)
    assert p1.exitcode == 0 and p2.exitcode == 0

    rows = {e.text: e.count for e in habits.list_habits(hermes_home=tmp_path)}
    assert rows["run targeted tests"] == 6
    assert rows["check CI status"] == 6


def test_profile_isolation_via_hermes_home(tmp_path, monkeypatch):
    home_a = tmp_path / "profile-a"
    home_b = tmp_path / "profile-b"
    home_a.mkdir()
    home_b.mkdir()

    monkeypatch.setenv("HERMES_HOME", str(home_a))
    habits.record_user_prompt("run tests on netcup")
    habits.record_user_prompt("run tests on netcup")
    assert habits.top_habits() == ["run tests on netcup"]

    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert habits.top_habits() == []


def test_prompt_suggestion_records_eligible_turns_and_enriches_tail(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(prompt_suggestion, "enabled", lambda: True)

    agent = SimpleNamespace(
        platform="tui",
        _last_turn_usage={"cache_read_tokens": 0, "cache_write_tokens": 0, "output_tokens": 10},
    )
    messages = [
        {"role": "user", "content": "run targeted tests"},
        {"role": "assistant", "content": "Done."},
    ]

    # Eligible turn 1 records the phrase even though <2 assistant replies skips capture.
    prompt_suggestion.capture_after_turn(agent, messages, "t1")
    assert prompt_suggestion.build_prediction_prompt() == prompt_suggestion.PROMPT

    # Second occurrence promotes it into the trailing prediction prompt for this workspace.
    prompt_suggestion.capture_after_turn(agent, messages, "t2")
    built = prompt_suggestion.build_prediction_prompt(scope=prompt_suggestion._agent_scope(agent))
    assert built.startswith(prompt_suggestion.PROMPT)
    assert "run targeted tests" in built

    # Disabled flag neither records nor breaks.
    monkeypatch.setattr(prompt_suggestion, "enabled", lambda: False)
    disabled_messages = [
        {"role": "user", "content": "never record me"},
        {"role": "assistant", "content": "ok"},
    ]
    prompt_suggestion.capture_after_turn(agent, disabled_messages, "t3")
    prompt_suggestion.capture_after_turn(agent, disabled_messages, "t4")
    assert "never record me" not in habits.top_habits()


def test_capture_after_turn_settles_ignored_and_scoped_offers(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(prompt_suggestion, "enabled", lambda: True)

    repo_a = tmp_path / "repo-a"
    repo_b = tmp_path / "repo-b"
    repo_a.mkdir()
    repo_b.mkdir()
    agent = SimpleNamespace(
        platform="tui",
        session_cwd=str(repo_a),
        _last_turn_usage={"cache_read_tokens": 0, "cache_write_tokens": 0, "output_tokens": 10},
    )

    # Promote a repo-A habit across two turns.
    for turn in ("t1", "t2"):
        prompt_suggestion.capture_after_turn(
            agent,
            [{"role": "user", "content": "run targeted tests"}, {"role": "assistant", "content": "Done."}],
            turn,
        )
    scope_a = habits.workspace_scope(repo_a)
    scope_b = habits.workspace_scope(repo_b)
    assert "run targeted tests" in prompt_suggestion.build_prediction_prompt(scope=scope_a)
    assert "run targeted tests" not in prompt_suggestion.build_prediction_prompt(scope=scope_b)
    # Unknown scope (e.g. GC'd agent) must only expose global habits, never repo-A local ones.
    assert "run targeted tests" not in prompt_suggestion.build_prediction_prompt(scope=None)

    # Publish the habit as a suggestion twice and ignore it both times -> auto-demoted.
    capture = SimpleNamespace(parent_ref=lambda: agent)
    for turn, reply in (("t3", "check git status"), ("t4", "rebase onto main")):
        prompt_suggestion.note_published(capture, "run targeted tests")
        prompt_suggestion.capture_after_turn(
            agent,
            [{"role": "user", "content": reply}, {"role": "assistant", "content": "Done."}],
            turn,
        )
    assert "run targeted tests" not in prompt_suggestion.build_prediction_prompt(scope=scope_a)


def test_note_feedback_and_edit_after_accept_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(prompt_suggestion, "enabled", lambda: True)
    repo = tmp_path / "repo"
    repo.mkdir()
    agent = SimpleNamespace(
        platform="tui",
        session_cwd=str(repo),
        _last_turn_usage={"cache_read_tokens": 0, "cache_write_tokens": 0, "output_tokens": 10},
    )
    scope = habits.workspace_scope(repo)

    for turn in ("t1", "t2"):
        prompt_suggestion.capture_after_turn(
            agent,
            [{"role": "user", "content": "run tests"}, {"role": "assistant", "content": "Done."}],
            turn,
        )
    assert "run tests" in habits.top_habits(scope=scope)

    # Composer reports Tab accept, user rewrites to "run desktop e2e" and sends -> suppresses "run tests".
    capture = SimpleNamespace(parent_ref=lambda: agent)
    prompt_suggestion.note_published(capture, "run tests")
    assert prompt_suggestion.note_feedback(agent, action="accept", text="run tests") is True
    prompt_suggestion.capture_after_turn(
        agent,
        [{"role": "user", "content": "run desktop e2e"}, {"role": "assistant", "content": "Done."}],
        "t3",
    )
    assert "run tests" not in habits.top_habits(scope=scope)

    # Composer reports Esc dismiss -> immediately suppresses and voids pending offer.
    prompt_suggestion.capture_after_turn(
        agent,
        [{"role": "user", "content": "run desktop e2e"}, {"role": "assistant", "content": "Done."}],
        "t4",
    )
    assert "run desktop e2e" in habits.top_habits(scope=scope)
    prompt_suggestion.note_published(capture, "run desktop e2e")
    assert prompt_suggestion.note_feedback(agent, action="dismiss", text="run desktop e2e") is True
    assert "run desktop e2e" not in habits.top_habits(scope=scope)
