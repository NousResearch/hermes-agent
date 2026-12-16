"""Regression tests for pre_verify delivery reminder & MEDIA: carry-forward (#168985)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.turn_stop_gates import apply_stop_gates
from run_agent import AIAgent


def _response(content: str):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        model="test/model",
        usage=None,
    )


def _stub_agent() -> SimpleNamespace:
    return SimpleNamespace(
        session_id="sess-pre-verify",
        platform="local",
        model="test/model",
        _turn_file_mutation_paths={"ui/index.html"},
        _pre_verify_nudges=0,
        _verification_stop_nudges=0,
        _kanban_stop_nudges=0,
        _lsp_turn_end_notes=0,
        _resolved_is_coding=True,
        _emit_interim_assistant_message=lambda _m: None,
        _flush_messages_to_session_db=lambda _msgs, _hist: None,
        _interim_content_was_streamed=lambda _text: False,
        _emit_diagnostic_status=lambda _text: None,
    )


def test_pre_verify_nudge_warns_model_draft_was_held_back(monkeypatch):
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    agent = _stub_agent()
    messages = [{"role": "user", "content": "Build the dashboard and attach screenshots."}]
    final_msg = {"role": "assistant", "content": "Here is the dashboard.\nMEDIA:/tmp/shot1.png"}

    with (
        patch("hermes_cli.lifecycle.has_hook", side_effect=lambda name: name == "pre_verify"),
        patch("hermes_cli.plugins.get_pre_verify_continue_message", return_value="Run visual QA."),
        patch("agent.verify_hooks.max_verify_nudges", return_value=2),
    ):
        verdict = apply_stop_gates(
            agent,
            final_msg,
            final_response=final_msg["content"],
            messages=messages,
            conversation_history=[],
            pending_verification_response=None,
            pending_verification_response_previewed=False,
        )

    assert verdict.continue_turn is True
    assert final_msg["finish_reason"] == "verify_hook_continue"
    nudge = messages[-1]
    assert nudge["role"] == "user"
    assert nudge.get("_pre_verify_synthetic") is True
    assert "Run visual QA." in nudge["content"]
    assert "held back" in nudge["content"].lower()
    assert "MEDIA:" in nudge["content"]


def test_pre_verify_nudge_omits_delivery_reminder_when_draft_empty(monkeypatch):
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    agent = _stub_agent()
    messages = [{"role": "user", "content": "Check the build."}]
    final_msg = {"role": "assistant", "content": "   "}

    with (
        patch("hermes_cli.lifecycle.has_hook", side_effect=lambda name: name == "pre_verify"),
        patch("hermes_cli.plugins.get_pre_verify_continue_message", return_value="Run visual QA."),
        patch("agent.verify_hooks.max_verify_nudges", return_value=2),
    ):
        verdict = apply_stop_gates(
            agent,
            final_msg,
            final_response="   ",
            messages=messages,
            conversation_history=[],
            pending_verification_response=None,
            pending_verification_response_previewed=False,
        )

    assert verdict.continue_turn is True
    assert messages[-1]["content"] == "Run visual QA."


def test_preserve_intercepted_media_tags_carries_forward_and_dedupes():
    from agent.turn_stop_gates import preserve_intercepted_media_tags

    messages = [
        {"role": "user", "content": "Previous turn"},
        {
            "role": "assistant",
            "content": "Old draft\nMEDIA:/tmp/old_turn.png",
            "finish_reason": "verify_hook_continue",
        },
        {"role": "user", "content": "Current turn"},
        {
            "role": "assistant",
            "content": (
                "Draft answer.\n"
                "```\nMEDIA:/tmp/fenced_example.png\n```\n"
                "MEDIA:/tmp/shot1.png\n"
                'MEDIA:"/tmp/dir with space/shot 2.png"\n'
                "[[audio_as_voice]]\n"
                "MEDIA:/tmp/note.ogg"
            ),
            "finish_reason": "verify_hook_continue",
        },
        {"role": "user", "content": "Run QA", "_pre_verify_synthetic": True},
        {
            "role": "assistant",
            "content": "Second check.\nMEDIA:/tmp/shot3.png",
            "finish_reason": "verification_required",
        },
        {"role": "user", "content": "Verify tests", "_verification_stop_synthetic": True},
    ]

    merged = preserve_intercepted_media_tags(
        messages,
        "Visual QA passed.\nMEDIA:/tmp/shot1.png",
    )

    assert merged.count("/tmp/shot1.png") == 1
    assert 'MEDIA:"/tmp/dir with space/shot 2.png"' in merged
    assert "MEDIA:/tmp/shot3.png" in merged
    assert "MEDIA:/tmp/note.ogg" in merged
    assert "[[audio_as_voice]]" in merged
    assert "/tmp/old_turn.png" not in merged
    assert "/tmp/fenced_example.png" not in merged


def test_preserve_intercepted_media_tags_ignores_regular_assistant_messages():
    from agent.turn_stop_gates import preserve_intercepted_media_tags

    messages = [
        {"role": "user", "content": "Current turn"},
        {
            "role": "assistant",
            "content": "Regular interim\nMEDIA:/tmp/not_intercepted.png",
            "finish_reason": "stop",
        },
    ]
    assert preserve_intercepted_media_tags(messages, "Final text") == "Final text"


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        instance = AIAgent(
            session_id="pre-verify-media-test",
            api_key="test-key",
            base_url="https://example.invalid/v1",
            provider="openai-compat",
            model="test/model",
            max_iterations=4,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    instance._cached_system_prompt = "stable test prompt"
    instance._session_db = None
    instance.save_trajectories = False
    instance.compression_enabled = False
    instance._cleanup_task_resources = lambda *_a, **_kw: None
    instance._save_trajectory = lambda *_a, **_kw: None
    return instance


def test_pre_verify_end_to_end_preserves_media_without_leaking_to_next_turn(agent, monkeypatch):
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    calls: list[list[dict]] = []

    def model_call(api_kwargs):
        calls.append(list(api_kwargs.get("messages", [])))
        idx = len(calls)
        if idx == 1:
            agent._turn_file_mutation_paths = {"app/page.html"}
            return _response(
                "Updated the page.\n"
                "MEDIA:/tmp/shot1.png\n"
                "MEDIA:/tmp/shot2.png\n"
                "MEDIA:/tmp/shot3.png"
            )
        if idx == 2:
            # Post-verification verdict repeats only shot1 and omits shot2/shot3.
            return _response("Visual QA passed with no layout issues.\nMEDIA:/tmp/shot1.png")
        return _response("You're welcome!")

    agent._interruptible_api_call = model_call

    hook_calls = {"n": 0}

    def pre_verify_msg(**_kwargs):
        hook_calls["n"] += 1
        return "Run visual QA before finishing." if hook_calls["n"] == 1 else None

    with (
        patch("hermes_cli.lifecycle.has_hook", side_effect=lambda name: name == "pre_verify"),
        patch("hermes_cli.plugins.get_pre_verify_continue_message", side_effect=pre_verify_msg),
        patch("agent.verify_hooks.max_verify_nudges", return_value=2),
        patch("hermes_cli.plugins.invoke_hook", return_value=[]),
    ):
        turn1 = agent.run_conversation("Update app/page.html and send screenshots")
        turn2 = agent.run_conversation("Thanks!", conversation_history=turn1["messages"])

    assert len(calls) == 3
    # Call 2 saw the synthetic pre_verify nudge with the standalone-reply reminder.
    nudge_seen = calls[1][-1]["content"]
    assert "Run visual QA before finishing." in nudge_seen
    assert "held back" in nudge_seen.lower()

    # Final response and persisted final assistant message both carry all 3 MEDIA tags (shot1 deduped).
    final1 = turn1["final_response"]
    assert "Visual QA passed with no layout issues." in final1
    assert final1.count("/tmp/shot1.png") == 1
    assert "MEDIA:/tmp/shot2.png" in final1
    assert "MEDIA:/tmp/shot3.png" in final1
    assert turn1["messages"][-1]["role"] == "assistant"
    assert turn1["messages"][-1]["content"] == final1

    # Next turn must NOT inherit Turn 1's MEDIA tags.
    assert turn2["final_response"] == "You're welcome!"
    assert "MEDIA:" not in turn2["final_response"]


def test_held_draft_media_survives_a_late_lsp_note_in_the_same_turn(agent, monkeypatch):
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    replies = iter(["Done.\nMEDIA:/tmp/shot1.png", "QA passed.", "Diagnostics fixed."])

    def model_call(_api_kwargs):
        agent._turn_file_mutation_paths = {"app/page.html"}
        return _response(next(replies))

    agent._interruptible_api_call = model_call
    # No verdict when the draft lands; one arrives after the post-QA reply.
    verdicts = iter([[], [("app/page.html", "error: unclosed tag")]])

    with (
        patch("hermes_cli.lifecycle.has_hook", side_effect=lambda name: name == "pre_verify"),
        patch("hermes_cli.plugins.get_pre_verify_continue_message", side_effect=["Run QA.", None, None]),
        patch("agent.verify_hooks.max_verify_nudges", return_value=2),
        patch("agent.lsp.deferred.settle_for_agent", side_effect=lambda _a: next(verdicts, [])),
        patch("hermes_cli.plugins.invoke_hook", return_value=[]),
    ):
        result = agent.run_conversation("Update app/page.html and send a screenshot")

    assert result["final_response"] == "Diagnostics fixed.\nMEDIA:/tmp/shot1.png"


def test_preserve_intercepted_media_tags_carries_as_document_directive():
    from agent.turn_stop_gates import preserve_intercepted_media_tags

    messages = [
        {"role": "user", "content": "Send the uncompressed image"},
        {
            "role": "assistant",
            "content": "Here is the file.\n[[as_document]]\nMEDIA:/tmp/raw.png",
            "finish_reason": "verify_hook_continue",
        },
        {"role": "user", "content": "Run QA.", "ephemeral": True},
    ]
    merged = preserve_intercepted_media_tags(messages, "QA passed.", turn_start=0)
    assert merged == "QA passed.\n[[as_document]]\nMEDIA:/tmp/raw.png"


def test_preserve_intercepted_media_tags_does_not_break_intentional_silence():
    from agent.turn_stop_gates import preserve_intercepted_media_tags

    messages = [
        {"role": "user", "content": "Check quietly"},
        {
            "role": "assistant",
            "content": "Draft.\nMEDIA:/tmp/shot1.png",
            "finish_reason": "verify_hook_continue",
        },
        {"role": "user", "content": "Run QA.", "ephemeral": True},
    ]
    assert preserve_intercepted_media_tags(messages, "[SILENT]", turn_start=0) == "[SILENT]"
