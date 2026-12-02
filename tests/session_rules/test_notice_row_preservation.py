"""Consecutive notice rows stay distinct across sequence repair, gateway replay, and compaction (#162701).

Notice rows (``hidden``, ``internal_notification``, ``process_complete``,
``async_delegation_complete``) carry distinct display visibility and metadata.
Sequence repair must not fold them into each other or into typed user turns,
gateway replay must keep their ``display_kind`` and ``display_metadata``, and
only the outgoing per-call API copy joins adjacent user messages for strict
provider alternation.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from agent.agent_runtime_helpers import drop_thinking_only_and_merge_users
from agent.turn_context import build_api_messages
from gateway.run import _build_gateway_agent_history
from run_agent import AIAgent
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import (
    append_messages_batch,
    archive_and_compact,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session
from session_rules.turns import NOTICE_DISPLAY_KINDS, _merge_consecutive_users, repair_message_sequence


@pytest.mark.parametrize("first_kind", sorted(NOTICE_DISPLAY_KINDS))
@pytest.mark.parametrize("second_kind", sorted(NOTICE_DISPLAY_KINDS))
def test_consecutive_notice_rows_do_not_merge(first_kind, second_kind):
    messages = [
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "first", "display_kind": first_kind, "display_metadata": {"id": 1}},
        {"role": "user", "content": "second", "display_kind": second_kind, "display_metadata": {"id": 2}},
    ]
    repaired = copy.deepcopy(messages)
    assert repair_message_sequence(SimpleNamespace(), repaired) == 0
    assert [(m["content"], m.get("display_kind"), m.get("display_metadata")) for m in repaired[1:]] == [
        ("first", first_kind, {"id": 1}),
        ("second", second_kind, {"id": 2}),
    ]


@pytest.mark.parametrize("notice_kind", sorted(NOTICE_DISPLAY_KINDS))
def test_notice_and_plain_user_rows_stay_apart_in_both_orders(notice_kind):
    notice = {"role": "user", "content": "notice", "display_kind": notice_kind, "display_metadata": {"k": "v"}}
    plain = {"role": "user", "content": "human turn"}

    merged_a, repairs_a = _merge_consecutive_users([copy.deepcopy(notice), copy.deepcopy(plain)])
    assert repairs_a == 0
    assert [(m["content"], m.get("display_kind")) for m in merged_a] == [("notice", notice_kind), ("human turn", None)]

    merged_b, repairs_b = _merge_consecutive_users([copy.deepcopy(plain), copy.deepcopy(notice)])
    assert repairs_b == 0
    assert [(m["content"], m.get("display_kind")) for m in merged_b] == [("human turn", None), ("notice", notice_kind)]


def test_outgoing_api_copy_strips_notice_fields_and_joins_adjacent_users():
    history = [
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "note A", "display_kind": "internal_notification", "display_metadata": {"job": 1}},
        {"role": "user", "content": "note B", "display_kind": "process_complete", "display_metadata": {"pid": 2}},
        {"role": "user", "content": "wake", "display_kind": "hidden", "display_metadata": {"wake": True}},
    ]
    replayed, _ = _build_gateway_agent_history(history)
    agent = AIAgent.__new__(AIAgent)
    agent._current_turn_timestamp = 1_700_000_000.0
    agent.api_mode = "chat_completions"
    agent.provider = "openai"
    agent.model = "gpt-4o"
    agent.base_url = "https://api.openai.com/v1"
    agent.ephemeral_system_prompt = ""
    agent._reasoning_echo_opt_in = lambda: False
    api_msgs, _ = build_api_messages(
        agent,
        replayed,
        current_turn_user_idx=None,
        ext_prefetch_cache=None,
        plugin_user_context=None,
        moa_config=None,
        active_system_prompt="",
    )
    for m in api_msgs:
        assert "display_kind" not in m
        assert "display_metadata" not in m
    wire_msgs = drop_thinking_only_and_merge_users(api_msgs)
    assert wire_msgs == [
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "note A\n\nnote B\n\nwake"},
    ]


def test_compaction_round_trip_preserves_separate_notice_rows(tmp_path):
    holder = StoreHolder(tmp_path / "state.db")
    try:
        sid = "notice-round-trip"
        create_session(holder, sid, "gateway")
        append_messages_batch(holder, sid, [
            {"role": "user", "content": "initial ask"},
            {"role": "assistant", "content": "working on it"},
            {
                "role": "user",
                "content": "cron report 1",
                "display_kind": "internal_notification",
                "display_metadata": {"job": "c1"},
            },
            {
                "role": "user",
                "content": "cron report 2",
                "display_kind": "async_delegation_complete",
                "display_metadata": {"task": "d2"},
            },
            {
                "role": "user",
                "content": "background wake",
                "display_kind": "hidden",
                "display_metadata": {"wake": True},
            },
        ])

        loaded = get_messages_as_conversation(holder, sid, repair_alternation=True, include_row_ids=True)
        replayed, _ = _build_gateway_agent_history(loaded)
        tail = replayed[1:]  # assistant + 3 notice rows kept verbatim across compaction
        compacted = [
            {"role": "user", "content": "[CONTEXT SUMMARY]\nsummary", "_compressed_summary": True, "display_kind": "hidden"},
            *tail,
        ]
        archive_and_compact(holder, sid, compacted, tail_count=len(tail))

        after = get_messages_as_conversation(holder, sid, repair_alternation=True)
        assert [(m["role"], m["content"], m.get("display_kind"), m.get("display_metadata")) for m in after] == [
            ("user", "[CONTEXT SUMMARY]\nsummary", "hidden", None),
            ("assistant", "working on it", None, None),
            ("user", "cron report 1", "internal_notification", {"job": "c1"}),
            ("user", "cron report 2", "async_delegation_complete", {"task": "d2"}),
            ("user", "background wake", "hidden", {"wake": True}),
        ]
    finally:
        holder.close()
