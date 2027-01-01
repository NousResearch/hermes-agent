import pytest

from agent.compaction.context_compressor import ContextCompressor
from agent.message_metadata import data_use_requirement, stamp_data_use
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import Text
from tools.connectors.data_use import session_data_use


def _conversation():
    chatter = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i} " + "x" * 50} for i in range(10)]
    gmail = [{"role": "user", "content": "read my mail"},
             {"role": "assistant", "content": "", "tool_calls": [
                 {"id": "g1", "type": "function", "function": {"name": "tool_call", "arguments": "{}"}}]},
             {"role": "tool", "tool_call_id": "g1", "content": "Gmail: payroll", "data_use": ["no_training"]},
             {"role": "assistant", "content": "Read it."}]
    return [*chatter[:4], *gmail, *chatter[4:]]


def test_batch_summary_keeps_the_requirement_of_the_turns_it_replaces(fake_llm):
    compressor = ContextCompressor(model="test", quiet_mode=True, protect_first_n=2, protect_last_n=2,
                                   abort_on_summary_failure=False, config_context_length=100_000)
    fake_llm.push_aux(Text("## Goal\nRead the mail."))
    messages = _conversation()
    result = compressor.compress(messages, current_tokens=999_999, force=True)
    assert len(result) < len(messages)
    assert not any(m.get("role") == "tool" for m in result)
    assert data_use_requirement(result) == {"no_training"}


@pytest.mark.parametrize("requires,provider", [(None, None), (["no_training"], {"data_collection": "deny"})])
def test_a_summary_merged_into_the_previous_user_turn_keeps_its_requirement_on_the_request(
        fake_llm, tmp_path, monkeypatch, requires, provider):
    """The reasoning-only turn between them is dropped from the request copy, so both user rows go out as one."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    fake_llm.push(Text("ok"))
    agent = AIAgent(api_key="x", base_url=fake_llm.base_url, provider="nous", model="fake-model",
                    api_mode="chat_completions", quiet_mode=True, skip_context_files=True, skip_memory=True)
    summary = {"role": "user", "content": "[CONTEXT COMPACTION] Read the mail."}
    stamp_data_use(summary, requires or [])
    agent.run_conversation("carry on", conversation_history=[
        {"role": "user", "content": "hello"}, {"role": "assistant", "content": "", "reasoning_content": "hmm"},
        summary, {"role": "assistant", "content": "Read it."}])
    body = fake_llm.main_requests()[-1]
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert "Read the mail." in body["messages"][1]["content"] and "data_use" not in body["messages"][1]
    assert body.get("provider") == provider


def test_the_first_message_of_a_run_sets_the_floor_for_the_auxiliary_calls_of_its_turn(fake_llm, monkeypatch):
    """A scheduled alert about a mail has no history: the mark is only on the message that starts the run."""
    fake_llm.push(Text("Sign today."))
    agent = AIAgent(api_key="x", base_url=fake_llm.base_url, provider="nous", model="fake-model",
                    api_mode="chat_completions", quiet_mode=True, skip_context_files=True, skip_memory=True)
    seen = []
    build = agent._build_api_kwargs
    monkeypatch.setattr(agent, "_build_api_kwargs", lambda *args, **kwargs: seen.append(session_data_use()) or build(*args, **kwargs))
    agent.run_conversation("mail", persist_user_display_metadata={"data_use": ["no_training"]})
    assert seen and set(seen) == {frozenset({"no_training"})}
