"""Tests for AIAgent._summarize_background_review_actions.

Regression coverage for issue #14944: the background memory/skill review used
to re-surface tool results that were already present in the conversation
history before the review started (e.g. an earlier "Cron job '...' created.").
"""

import json
import threading
from types import SimpleNamespace

import pytest

from run_agent import AIAgent

_summarize = AIAgent._summarize_background_review_actions

def _tool_msg(tool_call_id, payload):
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": json.dumps(payload),
    }

def test_skips_prior_tool_messages_by_tool_call_id():
    """Stale 'created' tool result from prior history must not be re-surfaced."""
    prior_payload = {"success": True, "message": "Cron job 'remind-me' created."}
    new_payload = {
        "success": True,
        "message": "Entry added",
        "target": "user",
    }

    snapshot = [
        {"role": "user", "content": "create a reminder"},
        _tool_msg("call_old", prior_payload),
        {"role": "assistant", "content": "done"},
    ]
    review_messages = list(snapshot) + [
        {"role": "user", "content": "<review prompt>"},
        _tool_msg("call_new", new_payload),
    ]

    actions = _summarize(review_messages, snapshot)

    assert "Cron job 'remind-me' created." not in actions
    assert "User profile updated" in actions

def test_includes_genuinely_new_actions():
    new_payload = {
        "success": True,
        "message": "Memory entry created.",
    }
    review_messages = [_tool_msg("call_new", new_payload)]

    actions = _summarize(review_messages, prior_snapshot=[])

    assert actions == ["Memory entry created."]

def test_falls_back_to_content_equality_when_tool_call_id_missing():
    """If a tool message has no tool_call_id, match prior entries by content."""
    payload = {"success": True, "message": "Cron job 'X' created."}
    raw = json.dumps(payload)
    prior_msg = {"role": "tool", "content": raw}  # no tool_call_id
    review_messages = [
        {"role": "tool", "content": raw},  # same content -> stale, skip
        _tool_msg("call_new", {"success": True, "message": "Skill created."}),
    ]

    actions = _summarize(review_messages, [prior_msg])

    assert "Cron job 'X' created." not in actions
    assert "Skill created." in actions

def test_handles_non_json_tool_content_gracefully():
    review_messages = [
        {"role": "tool", "tool_call_id": "x", "content": "not-json"},
        _tool_msg("call_y", {"success": True, "message": "Memory updated."}),
    ]

    actions = _summarize(review_messages, [])

    assert actions == ["Memory updated."]

def test_empty_inputs():
    assert _summarize([], []) == []
    assert _summarize(None, None) == []


def _review_turn(tool, arguments, payload):
    call = {"id": "c1", "function": {"name": tool, "arguments": json.dumps(arguments)}}
    return [{"role": "assistant", "tool_calls": [call]}, _tool_msg("c1", payload)]


@pytest.mark.parametrize(("action", "expected"), [
    ("create", "создан"), ("patch", "исправлен"), ("edit", "переписан"),
    ("write_file", "записан файл scripts/demo.py"), ("remove_file", "удалён файл scripts/demo.py"),
    ("delete", "удалён"),
])
@pytest.mark.parametrize("mode", ["on", "verbose"])
def test_skill_confirmation_uses_display_language(monkeypatch, action, expected, mode):
    monkeypatch.setenv("HERMES_LANGUAGE", "ru")
    args = {"name": "hermes-agent", "action": action}
    if action.endswith("_file"):
        args["file_path"] = "scripts/demo.py"
    messages = _review_turn("skill_manage", args, {"success": True, "message": "Internal English tool receipt"})
    [line] = _summarize(messages, [], notification_mode=mode)
    assert "Навык «hermes-agent»" in line and expected in line
    assert "receipt" not in line


def test_batch_review_uses_parent_profile_language_in_worker(monkeypatch):
    from agent.background_review import _classify_review_result, _publish_review_summary
    from agent.secret_scope import reset_secret_scope, set_secret_scope
    from tools.thread_context import propagate_context_to_thread

    monkeypatch.setenv("HERMES_LANGUAGE", "en")
    result = {"name": "hermes-agent", "action": "patch", "success": True}
    messages = _review_turn("skill_manage", {"operations": [result]},
                            {"success": True, "operations_applied": 1, "results": [result]})
    published = []
    agent = SimpleNamespace(_safe_print=lambda _: None, background_review_callback=published.append)
    def review():
        actions = _summarize(messages, [])
        published.append(_classify_review_result(actions))
        _publish_review_summary(agent, actions)

    token = set_secret_scope({"HERMES_LANGUAGE": "ru"})
    try:
        worker = threading.Thread(target=propagate_context_to_thread(review))
        worker.start()
        worker.join(5)
    finally:
        reset_secret_scope(token)
    assert published == ["skill", "💾 Проверка улучшений: Навык «hermes-agent» исправлен"]
    assert _summarize(messages, []) == ["Skill 'hermes-agent' patched"]


def test_memory_changes_and_approval_in_russian(monkeypatch):
    monkeypatch.setenv("HERMES_LANGUAGE", "ru")
    args = {"action": "patch", "target": "user"}
    applied = _review_turn("memory", args, {"success": True, "message": "Entry patched."})
    assert _summarize(applied, []) == ["Профиль пользователя обновлён"]
    staged = _review_turn("memory", args, {"success": True, "staged": True, "proposal_staged": True})
    assert _summarize(staged, []) == [
        "Изменения в памяти ждут вашего подтверждения. Откройте /memory pending, чтобы принять или отклонить их."]
    duplicate = _review_turn("memory", {"action": "add"},
                             {"success": True, "message": "Entry already exists (no duplicate added)."})
    assert _summarize(duplicate, []) == []


def test_batch_delete_uses_confirmed_archive_outcome(monkeypatch):
    monkeypatch.setenv("HERMES_LANGUAGE", "ru")
    args = {"operations": [{"action": "delete", "name": "demo"}]}
    archived = _review_turn("skill_manage", args, {"success": True, "_archived": True})
    assert _summarize(archived, []) == ["Навык «demo» перенесён в архив"]
    staged = _review_turn("skill_manage", args, {"success": True, "staged": True})
    assert _summarize(staged, []) == []
