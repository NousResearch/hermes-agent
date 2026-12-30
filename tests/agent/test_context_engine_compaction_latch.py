"""The host arms ``awaiting_real_usage_after_compression`` on whatever context engine is active (local and
codex compaction both set it), and every turn gate reads it. A plugin engine follows the ``ContextEngine``
contract, which only asks it to track tokens, so the host must consume the latch itself on the next accepted
response, or post-tool, idle and gateway compaction stay blocked for the rest of the session."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.compaction.persistence.locks import CompressionCommitFence
from agent.context_engine.contract import ContextEngine

BIG_TOOL_RESULT = "x" * 60_000


def _response(prompt_tokens: int, *, content=None, tool_calls=None, finish_reason: str):
    message = SimpleNamespace(content=content, reasoning_content=None, reasoning=None, tool_calls=tool_calls)
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=1, total_tokens=prompt_tokens + 1)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)], model="test/model", usage=usage)


def _tool_response(i: int, prompt_tokens: int):
    function = SimpleNamespace(name="web_search", arguments=f'{{"query": "x{i}"}}')  # distinct, so nothing is deduplicated
    call = SimpleNamespace(id=f"call_{i}", type="function", function=function)
    return _response(prompt_tokens, tool_calls=[call], finish_reason="tool_calls")


def _stop_response(prompt_tokens: int):
    return _response(prompt_tokens, content="done", finish_reason="stop")


class _PluginEngine(ContextEngine):
    def __init__(self) -> None:
        self.updates: list[dict] = []
        self.context_length, self.threshold_tokens = 128_000, 64_000

    @property
    def name(self) -> str:
        return "plugin"

    def update_from_response(self, usage: dict) -> None:
        self.updates.append(dict(usage))
        self.last_prompt_tokens = usage["prompt_tokens"]  # the contract says it is always present

    def should_compress(self, prompt_tokens=None) -> bool:
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        return messages


def _usage(prompt):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=7, total_tokens=prompt + 7,
                           prompt_tokens_details=None, completion_tokens_details=None)


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from run_agent import AIAgent

    agent = AIAgent(api_key="k", base_url="https://inference-api.nousresearch.com/v1", provider="nous",
                    api_mode="chat_completions", model="anthropic/claude-fable-5.1", session_id="t", platform="cli",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, save_trajectories=False,
                    enabled_toolsets=["file"])
    try:
        agent.context_compressor = _PluginEngine()
        agent._compression_feasibility_checked = True
        yield agent
    finally:
        agent.close()


def _record(agent, messages, usage, attempts):
    from agent import turn_usage

    return turn_usage.record_response_usage(
        agent, SimpleNamespace(usage=usage, id=None, model=agent.model),
        messages=messages, api_call_count=agent.session_api_calls + 1, api_duration=0.1,
        compression_attempts=attempts, max_compression_attempts=3)


@pytest.mark.parametrize("usage, prompt_tokens", [(_usage(70_000), 70_000), (None, 0)])
def test_next_accepted_response_consumes_the_latch_on_a_plugin_engine(agent, usage, prompt_tokens):
    engine = agent.context_compressor
    engine.awaiting_real_usage_after_compression = True  # what a completed compaction leaves behind
    _record(agent, [{"role": "user", "content": "hi"}], usage, 0)
    assert engine.awaiting_real_usage_after_compression is False
    assert engine.updates[-1]["prompt_tokens"] == prompt_tokens


@pytest.mark.parametrize("usage, rearmed", [(_usage(20_000), True), (_usage(70_000), False), (None, False)])
def test_plugin_budget_needs_the_first_reading_after_shrinkage(agent, usage, rearmed):
    """#103355: the plugin tracks usage only. Even a same-length list can shrink the prompt."""
    agent.context_compressor.compress = lambda messages, **kw: [dict(messages[0], content="summary"), *messages[1:]]
    messages = [{"role": "user", "content": "history " * 900}, {"role": "assistant", "content": "reply"}]
    messages, _ = agent._compress_context(messages, "sys", approx_tokens=80_000, task_id="t")
    assert messages[0]["content"] == "summary"
    result = _record(agent, messages, usage, 3)
    assert result.rearmed is rearmed
    assert result.compression_attempts == (0 if rearmed else 3)

    # A later low reading cannot refund another attempt on the same verdict.
    assert _record(agent, messages, _usage(20_000), 3).compression_attempts == 3


def test_plugin_can_compact_past_three_rounds_in_one_turn(agent, monkeypatch):
    engine = agent.context_compressor
    engine.threshold_tokens = 10_000
    engine.should_compress = lambda prompt_tokens=None: (prompt_tokens or 0) >= engine.threshold_tokens
    rounds = []

    def compress(rows, **kwargs):
        rounds.append(len(rows))
        return [dict(row, content="summary") if row["role"] == "tool" else row for row in rows]

    engine.compress = compress
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent._disable_streaming = True
    agent.tool_delay = 0
    responses = [_tool_response(i, 5_000) for i in range(4)]
    for i, response in enumerate(responses):
        response.choices[0].message.tool_calls[0].function = SimpleNamespace(
            name="read_file", arguments=f'{{"path":"file{i}"}}')
    agent.client = MagicMock()
    agent.client.chat.completions.create.side_effect = [*responses, _stop_response(5_000)]
    monkeypatch.setattr("tools.calls.handle_function_call", lambda name, args, task_id=None, **kw: f"{args}:{BIG_TOOL_RESULT}")
    result = agent.run_conversation("work through four large results")
    assert result["completed"] is True
    assert len(rounds) > 3


@pytest.mark.parametrize("case", ["unchanged", "equal_size", "longer", "refused", "cancelled", "rollback"])
def test_plugin_budget_requires_committed_shrinkage(agent, case):
    fence = CompressionCommitFence()
    messages = [{"role": "user", "content": "a" * 900}, {"role": "assistant", "content": "reply"}]

    def compress(rows, **kwargs):
        if case == "cancelled":
            assert fence.cancel_before_commit()
        if case in {"cancelled", "rollback"}:
            return [dict(rows[0], content="summary"), rows[1]]
        if case == "equal_size":
            return [dict(rows[0], content="b" * 900), rows[1]]
        if case == "unchanged":
            return rows
        # A small in-memory expansion is allowed. A transcript over the trigger is refused.
        return [*rows, {"role": "user", "content": "more " * (100_000 if case == "refused" else 10)}]

    if case == "rollback":
        agent._session_db = MagicMock()
        agent._session_db.try_acquire_compression_lock.return_value = True
        agent._session_db.get_active_message_watermark.return_value = 0
        agent._session_db.archive_and_compact.side_effect = RuntimeError("commit refused")
    agent.context_compressor.compress = compress
    out, _ = agent._compress_context(messages, "sys", approx_tokens=80_000, task_id="t", commit_fence=fence)
    if case == "rollback":
        agent._session_db.archive_and_compact.assert_called_once()
        agent._session_db = None
    if case in {"unchanged", "refused", "cancelled", "rollback"}:
        assert out == messages
    else:
        assert out != messages
    assert _record(agent, out, _usage(20_000), 3).compression_attempts == 3
