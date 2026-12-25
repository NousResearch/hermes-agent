"""The host arms ``awaiting_real_usage_after_compression`` on whatever context engine is active (local and
codex compaction both set it), and every turn gate reads it. A plugin engine follows the ``ContextEngine``
contract, which only asks it to track tokens, so the host must consume the latch itself on the next accepted
response, or post-tool, idle and gateway compaction stay blocked for the rest of the session."""
from types import SimpleNamespace

import pytest

from agent.context_engine.contract import ContextEngine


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


@pytest.mark.parametrize("usage, prompt_tokens", [(_usage(70_000), 70_000), (None, 0)])
def test_next_accepted_response_consumes_the_latch_on_a_plugin_engine(tmp_path, monkeypatch, usage, prompt_tokens):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from agent import turn_usage
    from run_agent import AIAgent

    agent = AIAgent(api_key="k", base_url="https://inference-api.nousresearch.com/v1", provider="nous",
                    api_mode="chat_completions", model="anthropic/claude-fable-5.1", session_id="t", platform="cli",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, save_trajectories=False,
                    enabled_toolsets=["file"])
    try:
        agent.context_compressor = engine = _PluginEngine()
        engine.awaiting_real_usage_after_compression = True  # what a completed compaction leaves behind

        turn_usage.record_response_usage(
            agent, SimpleNamespace(usage=usage, id=None, model="anthropic/claude-fable-5.1"),
            messages=[{"role": "user", "content": "hi"}], api_call_count=1, api_duration=0.1,
            compression_attempts=0, max_compression_attempts=3)
    finally:
        agent.close()

    assert engine.awaiting_real_usage_after_compression is False
    assert engine.updates[-1]["prompt_tokens"] == prompt_tokens
