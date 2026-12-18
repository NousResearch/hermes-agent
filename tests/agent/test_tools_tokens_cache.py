"""Regression for #172852: the tools-token cache must not serve a freed list's estimate."""

import agent.model_metadata as mm


def _tool(name: str, description: str) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": {"type": "object"}},
    }


def test_tools_cache_pins_the_list_so_its_id_cannot_be_recycled():
    # The cache key is ``id(tools)``, so the entry has to keep that list alive. A freed
    # list's id is handed to the next list of the same size most of the time; with the
    # old (len, first, last) signature alone the new list then read the freed list's
    # token count.
    mm._TOOLS_TOKENS_CACHE.clear()
    tools = [_tool("read_file", "d")]
    mm._estimate_tools_tokens_rough(tools)

    entry = mm._TOOLS_TOKENS_CACHE[id(tools)]
    assert any(value is tools for value in entry)
