"""Inline invocation content participates in skill_view's task-scoped dedup."""

import json
from types import SimpleNamespace

import pytest

from agent.skill_commands import (
    build_skill_invocation_message,
    build_stacked_skill_invocation_message,
)
from agent.turn_context import _stage_turn_user_message
from cron.scheduler_prompt import _build_job_prompt
from tools.registry import registry
from tools.skills_tool_dedup import reset_skill_view_dedup


NAME = "inline-dedup-demo"
BODY = "Follow the inline demo procedure completely."
TASK = "cron:demo:execution-one"


@pytest.fixture
def skill(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    directory = home / "skills" / NAME
    directory.mkdir(parents=True)
    md = directory / "SKILL.md"
    md.write_text(f"---\nname: {NAME}\ndescription: Inline dedup demo.\n---\n\n{BODY}\n", encoding="utf-8")
    (directory / "references").mkdir()
    (directory / "references" / "guide.md").write_text("Detailed demo reference.", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    reset_skill_view_dedup()
    yield md
    reset_skill_view_dedup()


def _inline(kind):
    # Builders run before the final tool task ID exists. In messaging, this is
    # a route key; cron's builder similarly only knows the job ID on the base.
    if kind == "cron":
        return _build_job_prompt({"id": "demo", "skills": [NAME], "prompt": "Run the demo."})
    if kind == "stacked":
        return build_stacked_skill_invocation_message([f"/{NAME}"], task_id="route-key")[0]
    return build_skill_invocation_message(f"/{NAME}", task_id="route-key")


def _stage(message, task=TASK):
    agent = SimpleNamespace(_current_task_id=task)
    row, _ = _stage_turn_user_message(agent, message, None, None, None, None, None)
    assert row["content"] == message


def _view(task=TASK, file_path=None):
    args = {"name": NAME}
    if file_path:
        args["file_path"] = file_path
    return json.loads(registry.dispatch("skill_view", args, task_id=task))


@pytest.mark.parametrize("kind", ["cron", "slash", "stacked"])
def test_inline_then_view_returns_truthful_stub(skill, kind):
    message = _inline(kind)
    assert BODY in message
    # Gateway context may surround the invocation without changing its bytes.
    _stage("Current turn:\n" + message)
    for _ in range(2):
        result = _view()
        assert result.get("dedup") is True
        assert result["content_returned"] is False
        assert "content" not in result
        assert "invocation message" in result["message"]
        assert "earlier skill_view result" not in result["message"]


@pytest.mark.parametrize("kind", ["cron", "slash"])
@pytest.mark.parametrize("change", ["rewrite", "other_task", "reset", "reference"])
def test_inline_exceptions_return_full_content(skill, kind, change):
    _stage(_inline(kind))
    task, file_path, expected = TASK, None, BODY
    if change == "rewrite":
        expected = "Follow the NEWEST demo procedure completely."
        skill.write_text(skill.read_text(encoding="utf-8").replace(BODY, expected), encoding="utf-8")
    elif change == "other_task":
        task = "cron:demo:execution-two"
    elif change == "reset":
        reset_skill_view_dedup(TASK)
    else:
        file_path, expected = "references/guide.md", "Detailed demo reference."
    result = _view(task, file_path)
    assert expected in result.get("content", "")
    assert not result.get("dedup")


def test_unsubmitted_inline_does_not_mark_an_unrelated_turn(skill):
    assert BODY in _inline("slash")
    _stage("An unrelated request.")
    assert BODY in _view().get("content", "")


def test_background_review_returns_full_after_inline(skill):
    from tools.skill_provenance import reset_current_write_origin, set_current_write_origin

    _stage(_inline("slash"))
    token = set_current_write_origin("background_review")
    try:
        assert BODY in _view().get("content", "")
    finally:
        reset_current_write_origin(token)
    assert _view().get("dedup") is True


def test_setup_needed_returns_full_after_inline(skill, monkeypatch):
    import tools.skills_tool as st

    monkeypatch.setattr(st, "_skill_readiness", lambda *_: ({"setup_needed": True}, {}))
    _stage(_inline("slash"))
    for _ in range(2):
        result = _view()
        assert result["setup_needed"] is True
        assert BODY in result["content"]


def test_preprocessed_body_must_match_what_was_inlined(skill):
    skill.write_text(skill.read_text(encoding="utf-8") + "\n${HERMES_SESSION_ID}\n", encoding="utf-8")
    message = _inline("slash")
    assert "route-key" in message
    _stage(message)
    result = _view()
    assert TASK in result.get("content", "")
    assert not result.get("dedup")


def test_release_replaced_skill_view_coexists_with_inline_entry(skill):
    from approval.context import reset_current_observability_context, set_current_observability_context
    from tools.skills_tool_dedup import release_replaced_skill_view

    _stage(_inline("slash"))
    tokens = set_current_observability_context(tool_call_id="call_ref")
    try:
        first_ref = _view(file_path="references/guide.md")
    finally:
        reset_current_observability_context(tokens)
    assert "Detailed demo reference." in first_ref["content"]

    release_replaced_skill_view(TASK, "call_ref", "[spilled preview]")
    assert _view().get("dedup") is True
    assert "Detailed demo reference." in _view(file_path="references/guide.md").get("content", "")


def test_bind_fast_path_skips_home_lookup_on_non_skill_turns(skill, monkeypatch):
    from unittest.mock import Mock

    import tools.skills_tool_dedup as dedup

    home_spy = Mock(wraps=dedup.hermes_home_key)
    monkeypatch.setattr(dedup, "hermes_home_key", home_spy)

    # Empty pending registry: O(1) return without resolving home.
    dedup.bind_inline_skill_views(TASK, "Just a normal message.")
    assert home_spy.call_count == 0

    inline_msg = _inline("slash")
    assert home_spy.call_count == 1  # registration resolved home once
    home_spy.reset_mock()

    # Short normal turn (< min block length) and long normal turn (marker absent) both skip home lookup.
    dedup.bind_inline_skill_views(TASK, "Short non-skill turn.")
    dedup.bind_inline_skill_views(TASK, "Normal log line without skill markers.\n" * 200)
    assert home_spy.call_count == 0

    # Actual inline message passes the guard and binds the dedup entry.
    dedup.bind_inline_skill_views(TASK, inline_msg)
    assert home_spy.call_count == 1
    assert _view().get("dedup") is True


def test_bind_fast_path_matches_auto_load_and_custom_blocks(skill):
    from agent.skill_commands import _build_skill_message
    import tools.skills_tool_dedup as dedup

    # Gateway auto-load prefix ("[IMPORTANT: The ...") is distinct from slash/cron invocation text.
    raw = _view(task="probe-load")
    auto_msg = _build_skill_message(
        raw, skill.parent,
        f'[IMPORTANT: The "{NAME}" skill is auto-loaded. Follow its instructions for this session.]',
    )
    _stage(auto_msg, task="task-auto")
    assert _view(task="task-auto").get("dedup") is True

    # Arbitrary non-standard block prefix still binds with zero false skips.
    reset_skill_view_dedup()
    assert dedup._pending_inline_guard == (0, ())
    custom_block = f"CUSTOM-INLINE-HEADER::{NAME}\n\n{raw['content']}"
    dedup.register_inline_skill_block(custom_block, raw, raw["content"])
    _stage("Prefix\n" + custom_block, task="task-custom")
    assert _view(task="task-custom").get("dedup") is True

