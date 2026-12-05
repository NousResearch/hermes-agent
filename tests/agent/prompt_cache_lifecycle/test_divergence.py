"""Where a request stopped extending the previous one: provider-neutral rewrites never count as a break,
and a re-serialized tool call is told apart from a real content change."""

from types import SimpleNamespace

from agent.prompt_cache_lifecycle.divergence import Divergence, observe_request_prefix


def _call(arguments: str) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": arguments}}]}


def _request(*messages: dict) -> dict:
    return {"model": "m", "tools": [{"type": "function", "function": {"name": "terminal"}}],
            "messages": [{"role": "system", "content": "sys"}, *messages]}


def test_breakpoint_moves_and_key_order_extend_the_prefix_but_reserialized_arguments_do_not():
    agent = SimpleNamespace(session_id="s")
    user = {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}
    assert observe_request_prefix(agent, _request(user, _call('{"a": 1, "b": 2}'))) is None

    moved = {"content": "hi", "role": "user"}  # marker gone, lone text part unwrapped, keys reordered
    tool = {"role": "tool", "tool_call_id": "c1", "content": "ok"}
    assert observe_request_prefix(agent, _request(moved, _call('{"a": 1, "b": 2}'), tool)) is None

    reserialized = observe_request_prefix(agent, _request(moved, _call('{"b":2,"a":1}'), tool))
    assert reserialized == Divergence(4, "messages[2] (assistant)", "reformatted", 6, 6)


def test_a_changed_row_is_content_and_a_shorter_request_is_truncated():
    agent = SimpleNamespace(session_id="s")
    observe_request_prefix(agent, _request({"role": "user", "content": "one"}, {"role": "assistant", "content": "x"}))

    edited = observe_request_prefix(agent, _request({"role": "user", "content": "two"}, {"role": "assistant", "content": "x"}))
    assert edited == Divergence(3, "messages[1] (user)", "content", 5, 5)

    shorter = observe_request_prefix(agent, _request({"role": "user", "content": "two"}))
    assert shorter == Divergence(4, "messages[2] (assistant)", "truncated", 5, 4)
