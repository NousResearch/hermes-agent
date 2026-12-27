"""A concurrent user append during an attested in-place compression stays live (#174601 review #2).

The gateway shortens a fresh turn's wait for an in-place attempt that attested its watermark, on
the promise that the watermark-fenced commit keeps every row appended during the summary as live
concurrent tail. The held history the compressor commits can carry this turn's user message before
the turn persists it (preflight). The commit resolves such an unpersisted dict by role and content;
it must not claim a row appended after the watermark, or the other turn's identical message is
archived (or rewound) as if the compressor had summarized it.
"""

import os
from unittest.mock import patch

import pytest

from persistence.conversation.messages import ConversationRequest, TranscriptRead
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle

SID = "sess-coverage"
DUP = "please continue"


def _agent(db):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id=SID, skip_context_files=True,
                        skip_memory=True)
    agent._compression_feasibility_checked = True
    agent.compression_in_place = True
    agent._cached_system_prompt = "sys"
    agent.context_compressor.threshold_tokens = 1_000
    return agent


def _live_user_texts(db):
    return [row.get("content") for row in transcript_rows(db, SID, TranscriptRead())
            if row.get("role") == "user"]


@pytest.mark.parametrize("held_in_tail", [True, False])
def test_concurrent_identical_user_append_survives_in_place_commit(tmp_path, held_in_tail):
    from agent.compaction import compression_lock_attestation as attestation
    from agent.conversation_compression import compress_context

    db = storage_handle(tmp_path)
    seed_session(db, SID, "telegram")
    seed_messages(db, SID, *({"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
                             for i in range(20)))
    agent = _agent(db)
    held = conversation(db, SID, ConversationRequest(include_row_ids=True))
    # This turn's own prompt, not yet persisted (the CLI and gateway persist it after preflight).
    held.append({"role": "user", "content": DUP})
    seen = {}

    def summarize(messages, **_kwargs):
        seen["attested"] = attestation.is_in_place_fenced(agent._active_compression_lock_holder)
        # Another turn, admitted while this attempt holds the lock, appends the same text.
        seen["appended"] = seed_messages(db, SID, {"role": "user", "content": DUP})[0]
        tail = messages[-2:] if held_in_tail else messages[-3:-1]
        return [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}, *tail]

    agent.context_compressor.compress = summarize
    compress_context(agent, held, "sys", approx_tokens=500_000)

    assert seen["attested"]  # the gateway would grant early release for this attempt
    assert agent._last_compaction_in_place is True
    live = _live_user_texts(db)
    # The other turn's row stays live beside this turn's carried prompt (when the tail kept it).
    expected = 2 if held_in_tail else 1
    assert live.count(DUP) == expected, f"concurrent append row {seen['appended']} lost: {live}"
