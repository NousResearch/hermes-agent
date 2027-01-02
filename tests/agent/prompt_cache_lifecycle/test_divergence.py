"""Where a request stopped extending the previous one: rewrites the provider never renders are not a
break, and a real change is named by the kind of the first piece it hit."""

from agent.prompt_cache_lifecycle.divergence import diverged_at, request_pieces


def _request(*messages: dict, system: str = "sys") -> dict:
    return {"model": "m", "tools": [{"type": "function", "function": {"name": "terminal"}}],
            "messages": [{"role": "system", "content": system}, *messages]}


def test_breakpoint_moves_and_key_order_extend_the_prefix_and_a_changed_piece_is_named():
    marked = {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}
    moved = {"content": "hi", "role": "user"}  # marker gone, lone text part unwrapped, keys reordered
    first = request_pieces(_request(marked))
    grown = request_pieces(_request(moved, {"role": "assistant", "content": "ok"}))

    assert diverged_at(None, first) == "unknown"
    assert diverged_at(first, grown) == "none"
    assert diverged_at(grown, request_pieces(_request(moved, {"role": "assistant", "content": "edited"}))) == "assistant"
    assert diverged_at(grown, request_pieces(_request(moved, system="rebuilt"))) == "system"
    assert diverged_at(grown, request_pieces(_request(moved))) == "truncated"
