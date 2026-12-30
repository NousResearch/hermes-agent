"""``auxiliary.background_review.level``: how much an automatic review is asked to save."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import agent.background_review as bg
from agent.review_levels import ReviewLevel, parse_review_level

SCOPES = {
    "_MEMORY_REVIEW_PROMPT": {"review_memory": True, "review_skills": False},
    "_SKILL_REVIEW_PROMPT": {"review_memory": False, "review_skills": True},
    "_COMBINED_REVIEW_PROMPT": {"review_memory": True, "review_skills": True},
}
SKILL_SCOPES = ("_SKILL_REVIEW_PROMPT", "_COMBINED_REVIEW_PROMPT")
MEMORY_SCOPES = ("_MEMORY_REVIEW_PROMPT", "_COMBINED_REVIEW_PROMPT")
# What makes the shipped prompts save by default.
PUSHES_TO_SAVE = ("Be ACTIVE", "missed learning", "should NOT be the default",
                  "don't reach for that conclusion as a default", "not WHETHER you update")


def _stock_agent():
    """An agent carrying the shipped class-level prompts, as ``AIAgent`` does."""
    return SimpleNamespace(**{name: getattr(bg, name) for name in SCOPES})


def _prompt(scope: str, level: object = None, *, agent=None, **kwargs) -> str:
    cfg = {} if level is None else {"level": level}
    _target, prompt = bg.spawn_background_review_thread(
        agent or _stock_agent(), [], task_cfg=cfg, **SCOPES[scope], **kwargs)
    return prompt


@pytest.mark.parametrize("scope", SCOPES)
def test_unset_and_high_keep_the_shipped_prompt(scope):
    assert _prompt(scope) == _prompt(scope, "high") == getattr(bg, scope)


@pytest.mark.parametrize("scope", SCOPES)
def test_each_level_asks_for_something_different(scope):
    assert len({_prompt(scope, level.value) for level in ReviewLevel}) == len(ReviewLevel)


@pytest.mark.parametrize("scope", SKILL_SCOPES)
@pytest.mark.parametrize("level", ["low", "medium"])
def test_lower_levels_do_not_push_the_reviewer_to_save(scope, level):
    prompt = _prompt(scope, level)
    assert [phrase for phrase in PUSHES_TO_SAVE if phrase in prompt] == []
    assert "Nothing to save." in prompt


@pytest.mark.parametrize("scope", SKILL_SCOPES)
def test_only_low_withholds_skill_creation(scope):
    marker = "CREATE A NEW CLASS-LEVEL UMBRELLA"
    assert {level.value: marker in _prompt(scope, level.value) for level in ReviewLevel} == {
        "low": False, "medium": True, "high": True}


@pytest.mark.parametrize("level", list(ReviewLevel))
def test_every_level_keeps_the_shared_safety_rules(level):
    for scope in MEMORY_SCOPES:
        assert bg._MEMORY_ROUTING_BLOCK in _prompt(scope, level.value)
    for scope in SKILL_SCOPES:
        prompt = _prompt(scope, level.value)
        assert bg._LESSON_LAYER_BLOCK in prompt and bg._DO_NOT_CAPTURE_BLOCK in prompt
        assert "Read-before-write (ENFORCED" in prompt and "Never delete a skill here." in prompt


def test_level_is_read_from_the_profile_that_owns_the_review(tmp_path, monkeypatch):
    seen = {}
    for name, level in (("one", "low"), ("two", "medium")):
        home = tmp_path / name
        home.mkdir()
        (home / "config.yaml").write_text(
            f"auxiliary:\n  background_review:\n    level: {level}\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))
        _target, seen[level] = bg.spawn_background_review_thread(_stock_agent(), [], review_skills=True)
    assert seen == {level: _prompt("_SKILL_REVIEW_PROMPT", level) for level in ("low", "medium")}


@pytest.mark.parametrize("scope", SCOPES)
def test_user_requested_review_ignores_the_level(scope):
    assert _prompt(scope, "low", explicit=True) == getattr(bg, scope)
    assert _prompt(scope, "low", focus="save the deploy steps").startswith(getattr(bg, scope))


def test_replaced_agent_prompt_wins_over_the_level():
    agent = _stock_agent()
    agent._SKILL_REVIEW_PROMPT = "house rules"
    assert _prompt("_SKILL_REVIEW_PROMPT", "low", agent=agent) == "house rules"


@pytest.mark.parametrize("raw, level", [("low", "low"), (" Medium ", "medium"), ("HIGH", "high")])
def test_level_spelling_is_forgiving(raw, level):
    assert parse_review_level(raw).value == level


@pytest.mark.parametrize("raw", ["lots", "", False, 3, ["low"], None])
def test_unusable_level_keeps_the_shipped_prompt(raw, caplog):
    with caplog.at_level(logging.WARNING):
        assert _prompt("_SKILL_REVIEW_PROMPT", raw) == bg._SKILL_REVIEW_PROMPT
    assert bool(caplog.records) is (raw not in (None, ""))


def test_plugin_vetoed_skill_half_keeps_the_memory_level():
    fork = SimpleNamespace(
        model="m", provider="p", base_url="", api_mode="chat_completions", _memory_enabled=True,
        _user_profile_enabled=False, _fallback_chain=[], run_conversation=MagicMock(), _session_messages=[],
        release_clients=MagicMock())
    with patch.object(bg, "build_cache_parity_fork", return_value=(fork, {}, True)), \
         patch("hermes_cli.plugins.invoke_hook", lambda name, **_: [{"action": "skip_skills"}]), \
         patch.object(bg, "_track_review_fork", lambda *a, **k: None), \
         patch.object(bg, "_record_review_usage_to_parent", lambda *a, **k: None):
        bg._run_review_fork(_stock_agent(), [], "COMBINED", {"level": "low"}, None,
                            bg._ReviewForkState(), review_memory=True)
    message = fork.run_conversation.call_args.kwargs["user_message"]
    assert message.startswith(_prompt("_MEMORY_REVIEW_PROMPT", "low"))
