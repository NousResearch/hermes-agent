"""Clean-history fast path for ``sanitize_api_messages`` (issue #173878).

Request assembly re-clones every row per API call, so the sanitizer cannot
cache by row identity; instead a single traversal proves every sanitizer
pass would be a no-op and skips them. The contract is differential: for
ANY history, the public entry point must return exactly what the full
multi-pass pipeline returns.
"""

import copy

import pytest
from hypothesis import given, strategies as st

from agent.agent_runtime_helpers import _sanitize_api_messages_full, sanitize_api_messages
from agent.message_sanitization import api_messages_already_clean
from run_agent import AIAgent


def _api_messages_already_clean(messages):
    return api_messages_already_clean(messages, AIAgent._VALID_API_ROLES)


def _call(cid, name="read_file"):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": "{}"}}


CLEAN = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "task"},
    {"role": "assistant", "content": None, "tool_calls": [_call("c1"), _call("c2", "search")]},
    {"role": "tool", "name": "read_file", "tool_call_id": "c1", "content": "out"},
    {"role": "tool", "name": "search", "tool_call_id": "c2", "content": "out"},
    {"role": "assistant", "content": "done"},
    {"role": "user", "content": "next"},
]


def test_clean_history_skips_the_passes_and_is_returned_unchanged():
    messages = copy.deepcopy(CLEAN)
    assert _api_messages_already_clean(messages)
    assert sanitize_api_messages(messages) is messages
    assert messages == CLEAN


def test_constant_id_reuse_after_result_is_clean():
    # llama.cpp-style: the same id every turn, answered each time.
    messages = []
    for _ in range(3):
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [_call("call_0")]},
            {"role": "tool", "name": "read_file", "tool_call_id": "call_0", "content": "out"},
            {"role": "user", "content": "again"},
        ]
    assert _api_messages_already_clean(messages)


DIRTY_HISTORIES = [
    # orphan tool result
    [{"role": "user", "content": "x"},
     {"role": "tool", "name": "read_file", "tool_call_id": "nope", "content": "out"}],
    # unanswered call (stub injection)
    [{"role": "assistant", "content": None, "tool_calls": [_call("c1")]},
     {"role": "user", "content": "x"}],
    # invalid role
    [{"role": "bogus", "content": "x"}, {"role": "user", "content": "y"}],
    # empty non-final assistant turn
    [{"role": "assistant", "content": ""}, {"role": "user", "content": "y"}],
    # empty tool_calls array
    [{"role": "assistant", "content": "hi", "tool_calls": []},
     {"role": "user", "content": "y"}],
    # invalid function name
    [{"role": "assistant", "content": None, "tool_calls": [_call("c1", "multi_tool_use.parallel")]},
     {"role": "tool", "tool_call_id": "c1", "content": "out"}],
    # same-turn id collision (alias pass)
    [{"role": "assistant", "content": None,
      "tool_calls": [_call("c1"), _call("c1", "search")]},
     {"role": "tool", "name": "read_file", "tool_call_id": "c1", "content": "a"},
     {"role": "tool", "name": "search", "tool_call_id": "c1", "content": "b"}],
    # duplicate result
    [{"role": "assistant", "content": None, "tool_calls": [_call("c1")]},
     {"role": "tool", "name": "read_file", "tool_call_id": "c1", "content": "a"},
     {"role": "tool", "name": "read_file", "tool_call_id": "c1", "content": "b"}],
    # tool-result name mismatch (realign)
    [{"role": "assistant", "content": None, "tool_calls": [_call("c1")]},
     {"role": "tool", "name": "mcp__github__create_issue", "tool_call_id": "c1", "content": "a"}],
    # id reused under a different name later: realign keys on the LAST name,
    # so the first result is rewritten too — the fast path must not miss it.
    [{"role": "assistant", "content": None, "tool_calls": [_call("c1", "read_file")]},
     {"role": "tool", "name": "read_file", "tool_call_id": "c1", "content": "a"},
     {"role": "user", "content": "again"},
     {"role": "assistant", "content": None, "tool_calls": [_call("c1", "search")]},
     {"role": "tool", "name": "search", "tool_call_id": "c1", "content": "b"}],
    # whitespace-only non-final turn (healed; found by the differential test)
    [{"role": "user", "content": "  "}, {"role": "system", "content": "text"}],
    # missing tool_call_id
    [{"role": "assistant", "content": None, "tool_calls": [_call("c1")]},
     {"role": "tool", "content": "a"}],
]


@pytest.mark.parametrize("history", DIRTY_HISTORIES)
def test_dirty_histories_match_full_pipeline(history):
    assert not _api_messages_already_clean(copy.deepcopy(history))
    assert sanitize_api_messages(copy.deepcopy(history)) == \
        _sanitize_api_messages_full(copy.deepcopy(history))


_IDS = st.sampled_from(["c1", "c2", "call_0", "c1|fc_1", " c1 ", "", None])
_NAMES = st.sampled_from(["read_file", "search", "multi_tool_use.parallel", "", None])
_CONTENT = st.sampled_from(["text", "", None, "  "])


def _tool_call():
    return st.fixed_dictionaries({
        "id": _IDS,
        "type": st.just("function"),
        "function": st.fixed_dictionaries({"name": _NAMES, "arguments": st.just("{}")}),
    })


def _row():
    return st.one_of(
        st.fixed_dictionaries({"role": st.just("system"), "content": _CONTENT}),
        st.fixed_dictionaries({"role": st.just("user"), "content": _CONTENT}),
        st.fixed_dictionaries({"role": st.just("assistant"), "content": _CONTENT}),
        st.fixed_dictionaries({
            "role": st.just("assistant"), "content": _CONTENT,
            "tool_calls": st.lists(_tool_call(), max_size=3),
        }),
        st.fixed_dictionaries({
            "role": st.just("tool"), "content": _CONTENT,
            "tool_call_id": _IDS, "name": _NAMES,
        }),
        st.fixed_dictionaries({"role": st.sampled_from(["bogus", "developer", "function"]),
                               "content": _CONTENT}),
    )


@given(st.lists(_row(), max_size=12))
def test_fast_path_is_differentially_identical_to_full_pipeline(messages):
    assert sanitize_api_messages(copy.deepcopy(messages)) == \
        _sanitize_api_messages_full(copy.deepcopy(messages))
