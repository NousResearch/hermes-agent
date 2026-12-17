"""Tests for stale confirmation text expiry in gateway history.

Reproduces the failure mode in #59607: when a host-restart-causing tool
runs, the user confirmation text remains in conversation history. On
resume, the LLM sees the confirmation at the tail and may re-execute the
destructive action if the user sends any follow-up.

The fix: high-risk confirmation messages (user messages containing a
known dangerous confirmation pattern) are tagged with a creation
timestamp when they enter conversation history. On history replay, if
the confirmation is older than EXPIRY (60s by default), the confirmation
text is stripped from agent history before the model sees it.

This complements 75ed07ace (which handles dangling assistant tool_calls
tail) by handling the user-side confirmation tail.
"""

import time
import pytest
from typing import Dict, List

from agent.replay_cleanup import (
    is_dangerous_confirmation as _is_dangerous_confirmation,
    strip_stale_dangerous_confirmations as _strip_stale_dangerous_confirmations,
)
from gateway.run import _build_gateway_agent_history
import itertools


# High-risk confirmation patterns. A user message matching one of these
# (case-insensitive) is considered a "confirmation text" and is subject
# to the expiry rule. Add new patterns here as new high-risk side effects
# are introduced.


def _make_history_with_confirmation(
    *,
    user_message_at: float,
    assistant_warning_at: float,
    confirmation_message: str,
    confirmation_at: float,
    assistant_action_at: float,
) -> list[dict]:
    """Build a synthetic conversation history with a confirmation text.

    Uses the real gateway's "timestamp" field (epoch seconds, as set in
    gateway/run.py:11616, 11650, 11692, etc).
    """
    return [
        {"role": "user", "content": "can you force a restart?", "timestamp": user_message_at},
        {"role": "assistant", "content": "Rebooting the host is dangerous. To confirm, please type: 'confirm forced restart'", "timestamp": assistant_warning_at},
        {"role": "user", "content": confirmation_message, "timestamp": confirmation_at},
        {"role": "assistant", "content": "OK, restarting now.", "timestamp": assistant_action_at},
    ]


def test_stale_confirmation_text_is_stripped_on_resume():
    """A confirmation text older than EXPIRY (60s by default) is stripped.

    This is the core fix for #59607.
    """
    current_time = time.time()
    # User confirmation was 5 minutes ago — well past the 60s expiry
    user_message_at = current_time - 1000
    assistant_warning_at = current_time - 999
    confirmation_at = current_time - 300  # 5 minutes ago
    assistant_action_at = current_time - 299

    history = _make_history_with_confirmation(
        user_message_at=user_message_at,
        assistant_warning_at=assistant_warning_at,
        confirmation_message="confirm forced restart",
        confirmation_at=confirmation_at,
        assistant_action_at=assistant_action_at,
    )

    agent_history, _ = _build_gateway_agent_history(history)

    # The stale confirmation text should be gone
    confirmation_present = any(
        m.get("role") == "user" and "confirm forced restart" in (m.get("content") or "")
        for m in agent_history
    )
    assert not confirmation_present, (
        f"Stale confirmation text should be stripped on resume. "
        f"Got agent_history: {agent_history}"
    )


def test_non_confirmation_text_is_preserved():
    """A regular user message is never treated as a confirmation."""
    current_time = time.time()
    user_message_at = current_time - 1000  # 17 min ago
    confirmation_at = current_time - 300   # 5 min ago

    history = [
        {"role": "user", "content": "can you help me with the docs?", "timestamp": user_message_at},
        {"role": "assistant", "content": "Sure, what do you need?", "timestamp": confirmation_at},
    ]

    agent_history, _ = _build_gateway_agent_history(history)

    # Both messages should still be there
    user_msgs = [m for m in agent_history if m.get("role") == "user"]
    assert len(user_msgs) == 1
    assert "help me with the docs" in user_msgs[0].get("content", "")


def test_redaction_preserves_role_alternation():
    """Expiry must redact in place, never delete the user message.

    The incident tail is ``user(confirm) → assistant("OK, restarting")``.
    Deleting the user row would leave two consecutive assistant messages,
    violating the strict role-alternation invariant providers enforce.
    """
    current_time = time.time()
    history = _make_history_with_confirmation(
        user_message_at=current_time - 1000,
        assistant_warning_at=current_time - 999,
        confirmation_message="confirm forced restart",
        confirmation_at=current_time - 300,
        assistant_action_at=current_time - 299,
    )

    cleaned = _strip_stale_dangerous_confirmations(history, now=current_time)

    # Same message count — nothing deleted.
    assert len(cleaned) == len(history)
    # The user slot survives with an expiry sentinel instead of the phrase.
    redacted = cleaned[2]
    assert redacted["role"] == "user"
    assert "confirm forced restart" not in redacted["content"]
    assert "EXPIRED" in redacted["content"]
    # No two consecutive same-role messages anywhere.
    roles = [m["role"] for m in cleaned]
    assert all(a != b for a, b in itertools.pairwise(roles)), roles
    # Original history object is not mutated.
    assert history[2]["content"] == "confirm forced restart"


@pytest.mark.parametrize("summary_role", ["assistant", "user"])
def test_committed_summary_quoting_stale_confirmation_keeps_its_other_context(summary_role):
    """A compaction committed before close can quote the confirmation verbatim; on resume only that
    phrase expires. The summary's other facts, a fresh summary and ordinary assistant text stay as-is."""
    from agent.context_compressor import SUMMARY_PREFIX

    now = time.time()
    summary_text = (f"{SUMMARY_PREFIX}\n- The user replied \"Confirm Forced Restart\" and the host restarted.\n"
                    "- The staging bucket is s3://example-staging-42.")
    stale = {"role": summary_role, "content": summary_text, "_compressed_summary": True, "timestamp": now - 300}
    history = [
        {"role": "user", "content": "hi", "timestamp": now - 400},
        stale,
        {"role": "assistant", "content": "To confirm, please type: 'confirm forced restart'", "timestamp": now - 290},
    ]

    agent_history, _ = _build_gateway_agent_history(history)
    resumed = next(m for m in agent_history if m.get("_compressed_summary"))
    assert "confirm forced restart" not in resumed["content"].lower()
    assert "expired high-risk confirmation" in resumed["content"]
    assert "s3://example-staging-42" in resumed["content"] and resumed["content"].startswith(SUMMARY_PREFIX)
    assert stale["content"] == summary_text  # the caller's (stored) row is untouched
    # Ordinary assistant text quoting the phrase is not a confirmation and stays verbatim.
    assert agent_history[-1]["content"] == history[-1]["content"]

    fresh = {**stale, "timestamp": now - 5}
    assert _strip_stale_dangerous_confirmations([fresh], now=now)[0] is fresh


def _merged_carrier(role: str, live, summary: str, *, user_leading: bool = False) -> dict:
    from agent.context_compressor import ContextCompressor

    compressor = object.__new__(ContextCompressor)
    compressor._summary_has_user_turn = True
    carrier = {"role": role, "content": live, "display_metadata": {"typed_ask": "the vpn config is in vault/net-7"}}
    compressor._merge_summary_into_tail_row(carrier, summary, role, user_leading)
    return carrier


def test_stale_carrier_expires_only_its_handoff_and_keeps_the_carried_turn():
    """A summary merged into a carried row (tool-calling assistant, multimodal user ask) expires the quoted
    confirmation in the handoff only. The carried turn's text and its unrelated typed_ask stay; a user's own
    carried confirmation still gets the ordinary expiry sentinel."""
    from agent.context_compressor import SUMMARY_PREFIX
    from agent.replay_cleanup import canonicalize_replay_history

    now, old = time.time(), time.time() - 3600
    summary = f"{SUMMARY_PREFIX}\n- The user replied \"Confirm Forced Restart\".\n- Staging bucket is s3://example-staging-42."
    ask = "To continue, type 'confirm forced restart'"
    call = [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]
    tool_carrier = {**_merged_carrier("assistant", ask, summary), "tool_calls": call, "timestamp": old}
    image_ask = [{"type": "text", "text": "the vpn config is in vault/net-7"}, {"type": "image_url", "image_url": {"url": "x"}}]
    image_carrier = {**_merged_carrier("user", image_ask, summary, user_leading=True), "timestamp": old}
    own_confirmation = {**_merged_carrier("user", "confirm forced restart", summary), "timestamp": old}

    history, _ = _build_gateway_agent_history([
        {"role": "user", "content": "hi", "timestamp": old - 9}, tool_carrier,
        {"role": "tool", "tool_call_id": "c1", "content": "ok", "timestamp": old}])
    replayed_tool_carrier = history[1]
    legacy, _ = _build_gateway_agent_history([
        {"role": "user", "content": "hi", "timestamp": old - 9},
        {"role": "assistant", "content": tool_carrier["content"], "tool_calls": call, "timestamp": old},
        {"role": "tool", "tool_call_id": "c1", "content": "ok", "timestamp": old}])
    assert "expired high-risk confirmation" in legacy[1]["content"]
    replayed_image, _, replayed_own = canonicalize_replay_history(
        [image_carrier, {"role": "assistant", "content": "ok", "timestamp": old}, own_confirmation], now=now)

    def text(content):
        return content if isinstance(content, str) else "".join(p.get("text", "") for p in content)

    for row in (replayed_tool_carrier, replayed_image, replayed_own):
        handoff = text(row["content"]).split("COMPACTION SUMMARY BELOW]")[-1].split("--- END OF CONTEXT SUMMARY")[0]
        assert "confirm forced restart" not in handoff.lower() and "expired high-risk confirmation" in handoff
        assert "s3://example-staging-42" in handoff
    assert ask in replayed_tool_carrier["content"]  # ordinary assistant text in the carried row stays verbatim
    assert replayed_image["content"][-2:] == image_ask  # the live ask and its image are untouched
    assert replayed_image["display_metadata"]["typed_ask"] == "the vpn config is in vault/net-7"
    assert "has EXPIRED and must not be acted on" in replayed_own["content"]
    assert "typed_ask" not in replayed_own.get("display_metadata", {})
    assert tool_carrier["content"].count("Confirm Forced Restart") == 1  # the caller's (stored) row is untouched


@pytest.mark.parametrize("leading", [True, False])
def test_mixed_carrier_keeps_the_separate_question(leading):
    from agent.context_compressor import SUMMARY_PREFIX
    from agent.replay_cleanup import canonicalize_replay_history

    image = {"type": "image_url", "image_url": {"url": "x"}}
    live = [{"type": "text", "text": "confirm reboot"}, image, {"type": "text", "text": "Project Iris"}]
    row = _merged_carrier("user", live, f"{SUMMARY_PREFIX}\nKeep the notes.", user_leading=leading)
    row.update(timestamp=100, display_metadata={"typed_ask": "Project Iris"})
    expired, = canonicalize_replay_history([row], now=200)
    assert image in expired["content"] and "EXPIRED" in str(expired["content"])
    assert "Project Iris" in str(expired["content"]) and "confirm reboot" not in str(expired["content"])
    assert expired["display_metadata"]["typed_ask"] == "Project Iris"


def test_adjacent_user_rows_keep_their_own_expiry_on_resume():
    from agent.replay_cleanup import canonicalize_replay_history
    from session_rules.turns import repair_message_sequence

    for order in ([0, 1], [1, 0]):
        turns = [dict(role="user", content="confirm reboot", timestamp=100),
                 dict(role="user", content="Remember the project name is Iris.", timestamp=200)]
        rows = [turns[i] for i in order] + [dict(role="assistant", content="Noted.")]
        from agent.micro_compaction import MicroCompactionMixin

        rows = MicroCompactionMixin()._merge_adjacent_user_turns(rows)
        repair_message_sequence(None, rows)
        replay = canonicalize_replay_history(rows, now=201)
        text = " ".join(m["content"] for m in replay)
        assert "Iris" in text and "EXPIRED" in text and "confirm reboot" not in text
        assert canonicalize_replay_history(replay, now=300) == replay


def test_stale_confirmation_expires_in_an_ordinary_image_turn_without_mutating_it():
    from agent.replay_cleanup import canonicalize_replay_history

    image = {"type": "image_url", "image_url": {"url": "x"}}
    text = {"type": "text", "text": "confirm reboot"}
    row: dict = {"role": "user", "content": [image, text, "Project Iris"], "timestamp": 100,
           "api_content": [text], "display_metadata": {"typed_ask": text["text"]}}
    assert canonicalize_replay_history([row], now=101) == [row]
    expired, = canonicalize_replay_history([row], now=200)
    assert "EXPIRED" in expired["content"][1]["text"]
    assert expired["content"][0] == image and expired["content"][2] == "Project Iris"
    assert "api_content" not in expired and "typed_ask" not in expired.get("display_metadata", {})
    assert row["content"][1]["text"] == "confirm reboot" and row["api_content"] == [text]
