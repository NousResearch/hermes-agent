"""An automatic compaction that leaves the chat as it was still closes the "Compacting context" phase (#179583)."""
import pytest

from agent.compaction.attempt import _claim_compressor_attempt
from agent.compaction.conversation_compression import COMPACTION_DONE_STATUS, COMPACTION_STATUS
from gateway.run import _prepare_gateway_status_message
from tests.agent.test_compression_concurrent_fork import _build_agent_with_db
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


@pytest.mark.parametrize("superseded", [False, True])
def test_unchanged_automatic_compaction_closes_only_its_own_phase(tmp_path, monkeypatch, superseded):
    db = storage_handle(tmp_path)
    seed_session(db, "early-turn", "cli")
    agent = _build_agent_with_db(db, "early-turn", stub_compressor=False)
    agent._compression_feasibility_checked = True
    events = []
    agent.status_callback = lambda kind, text: events.append((kind, text))
    if superseded:  # a timed-out attempt unwinds after the next one announced itself
        compress = agent.context_compressor.compress

        def overtaken(*args, **kwargs):
            _claim_compressor_attempt(agent.context_compressor)
            return compress(*args, **kwargs)

        monkeypatch.setattr(agent.context_compressor, "compress", overtaken)
    messages = [{"role": "user", "content": "read the notes"}, {"role": "assistant", "content": "done"}]
    try:
        returned, _ = agent._compress_context(messages, "sys", approx_tokens=120_000, trigger="post_tool")
    finally:
        agent.close()

    assert returned is messages and events[0] == ("lifecycle", COMPACTION_STATUS)
    closing = [text for kind, text in events if kind == "compacted"]
    assert len(closing) == (0 if superseded else 1)
    if closing:  # never claims success, and messaging chats stay quiet about it
        assert closing[0].strip() and closing[0] != COMPACTION_DONE_STATUS
        assert _prepare_gateway_status_message("telegram", "compacted", closing[0]) is None
