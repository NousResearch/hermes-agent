"""Tests for cross-session user prompt habits (agent/prompt_suggestion/habits.py)."""

from __future__ import annotations

import os
import stat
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


def test_corrupt_store_fails_open_and_recovers(tmp_path):
    path = habits.habits_path(tmp_path)
    path.write_text("{not valid json", encoding="utf-8")
    assert habits.top_habits(hermes_home=tmp_path) == []

    assert habits.record_user_prompt("check CI", hermes_home=tmp_path) is True
    assert habits.record_user_prompt("check CI", hermes_home=tmp_path) is True
    assert habits.top_habits(hermes_home=tmp_path) == ["check CI"]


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

    # Second occurrence promotes it into the trailing prediction prompt.
    prompt_suggestion.capture_after_turn(agent, messages, "t2")
    built = prompt_suggestion.build_prediction_prompt()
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
