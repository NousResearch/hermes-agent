"""A vetoed prompt's submit-time row is rewritten to the withheld placeholder when the agent writes through a
storage interface handle, as the gateway, one-shot, cron and TUI agents do."""

from __future__ import annotations

import pytest

from agent.turn_context import PRE_LLM_BLOCK_WITHHELD_PROMPT, _withhold_blocked_prompt

SECRET = "CUSTOMER-ID-4242"


@pytest.mark.parametrize("kept", [True, False])
def test_a_submit_time_row_is_rewritten_to_the_placeholder_through_the_handle(tmp_path, monkeypatch, kept):
    """The TUI and Desktop store the user row at submit time; the veto rewrites that row in place, so the stored
    content is the placeholder and the typed text is kept only in the row's display metadata. Its preview of a
    large paste goes from the stored row, and after a ``store_prompt: false`` veto so does the typed text."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    from session_rules.withheld_prompts import UNSTORED_PROMPT
    from session_rules.turns import withheld_prompt_text
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    typed = f"look up {SECRET}"
    shown = typed if kept else UNSTORED_PROMPT
    preview = {"title_preview": typed, "reply_to": "m1"}
    store = open_persistence(profile_scope(home=tmp_path), eager=True)
    try:
        store.sessions.create(NewSession(session_id="s-block", source="tui"))
        row_id = store.messages.append("s-block", NewMessage(role="user", content=typed, display_metadata=preview))
        agent = AIAgent(
            api_key="test-key", base_url="http://127.0.0.1:9/v1", provider="openai-compat", model="test-model",
            enabled_toolsets=[], quiet_mode=True, skip_context_files=True, skip_memory=True,
            save_trajectories=False, platform="tui", persistence=store, session_id="s-block",
        )
        try:
            row = {"role": "user", "content": typed, "_row_id": row_id, "display_metadata": dict(preview)}
            _withhold_blocked_prompt(agent, row, shown)
        finally:
            agent.close()
        (stored,) = [message.as_openai_message() for message in store.messages.read_conversation("s-block")]
        assert stored["content"] == PRE_LLM_BLOCK_WITHHELD_PROMPT
        assert withheld_prompt_text(stored) == shown
        assert stored["display_metadata"] == row["display_metadata"] == {"withheld_prompt": shown, "reply_to": "m1"}
    finally:
        store.close()
