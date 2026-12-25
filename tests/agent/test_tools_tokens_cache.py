"""Regression for #172852: a recycled tools-list id must not serve a freed list's estimate."""

import gc
import sys
import threading

import agent.model_metadata as mm


def _tool(name: str, description: str) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": {"type": "object"}},
    }


def test_recycled_list_id_recomputes_estimate():
    mm._TOOLS_TOKENS_CACHE.clear()
    old_tools = [_tool("read_file", "d")]
    stale = mm._estimate_tools_tokens_rough(old_tools)
    old_id = id(old_tools)

    twin = [_tool("read_file", "x" * 4096)]
    expected = mm._estimate_tools_tokens_rough(twin)
    assert expected != stale

    del old_tools
    gc.collect()
    # Either the cache pins the list (so CPython keeps the id allocated, as with this fix) or the
    # id is recycled to a same-shape list; in that case the replacement must get a fresh estimate.
    candidates = []
    replacement = None
    for _ in range(200):
        candidate = [_tool("read_file", "x" * 4096)]
        candidates.append(candidate)
        if id(candidate) == old_id:
            replacement = candidate
            break
    if replacement is not None:
        assert mm._estimate_tools_tokens_rough(replacement) == expected


def test_tools_cache_bound_holds_under_concurrent_callers():
    mm._TOOLS_TOKENS_CACHE.clear()
    cap = mm._TOOLS_TOKENS_CACHE_MAX
    workers = 24
    errors = []
    barrier = threading.Barrier(workers)

    def insert_many(worker: int) -> None:
        try:
            barrier.wait()
            held = []
            for i in range(500):
                tools = [_tool(f"tool_{worker}_{i}", "d")]
                held.append(tools)
                mm._estimate_tools_tokens_rough(tools)
                if len(held) > cap + 50:
                    held.clear()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=insert_many, args=(w,)) for w in range(workers)]
    previous_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # narrow the race window between iterating and popping the dict
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(previous_interval)
    assert errors == []
    assert len(mm._TOOLS_TOKENS_CACHE) <= cap
