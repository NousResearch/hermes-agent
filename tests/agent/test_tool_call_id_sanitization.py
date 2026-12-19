"""Behaviour contracts for sanitizing non-conforming tool-call IDs on replayed history.

Regression for #167419: OpenAI-compatible routes (e.g. Moonshot/Kimi) mint tool-call IDs
such as ``read_file:17``, ``terminal:38``, or ``functions.read_file:0`` containing
characters outside ``^[A-Za-z0-9_-]+$``. When the session switches to an Anthropic-backed
model behind an OpenAI-compatible proxy (``chat_completions`` -> Anthropic Messages), the
upstream validator rejects the replayed IDs with HTTP 400.

Contracts verified here:
- Non-conforming IDs are rewritten deterministically to ``^[A-Za-z0-9_-]+$`` and every
  paired ``role: "tool"`` message's ``tool_call_id`` is rewritten to the exact same ID.
- Already-valid IDs (and valid composite Responses IDs ``call_x|fc_y``) stay
  byte-identical so prompt-cache prefixes are never broken.
- Collisions (two distinct malformed IDs collapsing to the same candidate, or a malformed
  ID colliding with an existing valid ID) resolve deterministically without mutating any
  existing valid ID, keeping every call paired with its own result.
- All-illegal-character IDs (e.g. ``:::``) fall back deterministically to a non-empty
  valid ID.
- Composite malformed IDs (``call:1|fc_2``) sanitize the call half while preserving
  ``|fc_2`` on ``id`` and matching ``tool_call_id`` to the sanitized call half.
- Persisted history dicts and SDK objects are never mutated in place.
"""

from __future__ import annotations

import copy
import logging
import re
import types

from agent.transports.chat_completions import ChatCompletionsTransport
from agent.turn_request_assembly import assemble_api_request
from run_agent import AIAgent

_VALID_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _assistant_call(call_id: str, name: str = "read_file", *, extra: dict | None = None) -> dict:
    tc = {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": "{}"},
    }
    if extra:
        tc.update(extra)
    return tc


def _tool_result(call_id: str, content: str = "ok", name: str = "read_file") -> dict:
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}


class TestToolCallIdSanitization:

    def test_single_malformed_id_rewritten_and_paired_deterministically(self):
        msgs = [
            {"role": "user", "content": "read foo"},
            {"role": "assistant", "content": "", "tool_calls": [_assistant_call("read_file:17")]},
            _tool_result("read_file:17", "file contents"),
            {"role": "assistant", "content": "done"},
        ]
        before = copy.deepcopy(msgs)

        out1 = AIAgent._sanitize_api_messages(msgs)
        out2 = AIAgent._sanitize_api_messages(msgs)

        # Original persisted history must not be mutated.
        assert msgs == before
        # Deterministic across calls.
        assert out1 == out2

        new_call_id = out1[1]["tool_calls"][0]["id"]
        new_result_id = out1[2]["tool_call_id"]
        assert _VALID_ID_RE.fullmatch(new_call_id), f"invalid sanitized id: {new_call_id!r}"
        assert new_result_id == new_call_id

    def test_multi_call_turn_rewrites_and_pairs_all_calls(self):
        msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _assistant_call("functions.read_file:0", "read_file"),
                    _assistant_call("terminal:38", "terminal"),
                ],
            },
            _tool_result("functions.read_file:0", "alpha", "read_file"),
            _tool_result("terminal:38", "beta", "terminal"),
        ]

        out = AIAgent._sanitize_api_messages(msgs)

        call_ids = [tc["id"] for tc in out[0]["tool_calls"]]
        result_ids = [m["tool_call_id"] for m in out[1:]]
        assert len(set(call_ids)) == 2
        assert all(_VALID_ID_RE.fullmatch(cid) for cid in call_ids)
        assert result_ids == call_ids
        assert [m["content"] for m in out[1:]] == ["alpha", "beta"]

    def test_already_valid_ids_and_valid_composite_stay_byte_identical(self):
        valid_ids = [
            "call_3f616e9509554b4298a678f7",
            "toolu_01ABC",
            "call-uuid",
            "terminal_38",
        ]
        msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    *(_assistant_call(cid) for cid in valid_ids),
                    _assistant_call("call_abc|fc_123", extra={"call_id": "call_abc"}),
                ],
            },
            *(_tool_result(cid) for cid in valid_ids),
            _tool_result("call_abc"),
        ]
        before = copy.deepcopy(msgs)

        out = AIAgent._sanitize_api_messages(msgs)

        assert out == before
        assert [tc["id"] for tc in out[0]["tool_calls"]] == [*valid_ids, "call_abc|fc_123"]
        assert [m["tool_call_id"] for m in out[1:]] == [*valid_ids, "call_abc"]

    def test_colliding_malformed_ids_disambiguate_deterministically(self):
        msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _assistant_call("a:1", "read_file"),
                    _assistant_call("a.1", "terminal"),
                ],
            },
            _tool_result("a:1", "from-colon", "read_file"),
            _tool_result("a.1", "from-dot", "terminal"),
        ]

        out1 = AIAgent._sanitize_api_messages(msgs)
        out2 = AIAgent._sanitize_api_messages(msgs)
        assert out1 == out2

        call_ids = [tc["id"] for tc in out1[0]["tool_calls"]]
        result_ids = [m["tool_call_id"] for m in out1[1:]]
        assert len(set(call_ids)) == 2, f"collision not resolved: {call_ids!r}"
        assert all(_VALID_ID_RE.fullmatch(cid) for cid in call_ids)
        assert result_ids == call_ids
        assert [m["content"] for m in out1[1:]] == ["from-colon", "from-dot"]

    def test_malformed_id_colliding_with_existing_valid_id_preserves_valid_id(self):
        # Valid ID appears BEFORE malformed ID and ANOTHER valid ID appears AFTER malformed ID:
        # neither existing valid ID may ever be mutated (prompt-cache prefix stability).
        msgs = [
            {"role": "assistant", "content": "", "tool_calls": [_assistant_call("a_1")]},
            _tool_result("a_1", "valid-first"),
            {"role": "assistant", "content": "", "tool_calls": [_assistant_call("a:1"), _assistant_call("b:2")]},
            _tool_result("a:1", "malformed-a"),
            _tool_result("b:2", "malformed-b"),
            {"role": "assistant", "content": "", "tool_calls": [_assistant_call("b_2")]},
            _tool_result("b_2", "valid-after"),
        ]

        out = AIAgent._sanitize_api_messages(msgs)

        # Existing valid IDs are untouched (byte-identical).
        assert out[0]["tool_calls"][0]["id"] == "a_1"
        assert out[1]["tool_call_id"] == "a_1"
        assert out[5]["tool_calls"][0]["id"] == "b_2"
        assert out[6]["tool_call_id"] == "b_2"

        # Malformed IDs got distinct valid IDs that do not collide with a_1 or b_2.
        rewritten_a = out[2]["tool_calls"][0]["id"]
        rewritten_b = out[2]["tool_calls"][1]["id"]
        assert _VALID_ID_RE.fullmatch(rewritten_a) and rewritten_a != "a_1"
        assert _VALID_ID_RE.fullmatch(rewritten_b) and rewritten_b != "b_2"
        assert out[3]["tool_call_id"] == rewritten_a
        assert out[4]["tool_call_id"] == rewritten_b
        assert len({"a_1", "b_2", rewritten_a, rewritten_b}) == 4

    def test_all_illegal_char_ids_get_non_empty_deterministic_distinct_ids(self):
        msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _assistant_call(":::", "read_file"),
                    _assistant_call("???", "terminal"),
                ],
            },
            _tool_result(":::", "colons", "read_file"),
            _tool_result("???", "questions", "terminal"),
        ]

        out1 = AIAgent._sanitize_api_messages(msgs)
        out2 = AIAgent._sanitize_api_messages(msgs)
        assert out1 == out2

        call_ids = [tc["id"] for tc in out1[0]["tool_calls"]]
        result_ids = [m["tool_call_id"] for m in out1[1:]]
        assert all(cid and _VALID_ID_RE.fullmatch(cid) for cid in call_ids)
        assert len(set(call_ids)) == 2
        assert result_ids == call_ids

    def test_composite_malformed_id_preserves_item_half_and_pairs_call_half(self):
        msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _assistant_call("call:1|fc_2", extra={"call_id": "call:1"}),
                ],
            },
            _tool_result("call:1", "composite-result"),
        ]
        before = copy.deepcopy(msgs)

        out = AIAgent._sanitize_api_messages(msgs)

        assert msgs == before
        tc = out[0]["tool_calls"][0]
        call_half, sep, item_half = tc["id"].partition("|")
        assert sep == "|" and item_half == "fc_2"
        assert _VALID_ID_RE.fullmatch(call_half)
        assert tc["call_id"] == call_half
        assert out[1]["tool_call_id"] == call_half

    def test_sdk_object_tool_call_with_malformed_id_not_mutated_in_place(self):
        fn = types.SimpleNamespace(name="read_file", arguments='{"path": "a.py"}')
        tc_obj = types.SimpleNamespace(id="read_file:17", function=fn)
        stored = {"role": "assistant", "content": "", "tool_calls": [tc_obj]}
        msgs = [dict(stored), _tool_result("read_file:17")]

        out = AIAgent._sanitize_api_messages(msgs)

        assert tc_obj.id == "read_file:17"
        assert stored["tool_calls"][0] is tc_obj
        new_id = out[0]["tool_calls"][0]["id"]
        assert _VALID_ID_RE.fullmatch(new_id)
        assert out[1]["tool_call_id"] == new_id

    def test_chat_completions_transport_sanitizes_malformed_ids_on_wire_copy(self):
        """Sibling path: direct ChatCompletionsTransport callers (e.g. auxiliary/MoA wire)
        also sanitize non-conforming IDs without mutating input history."""
        msgs = [
            {"role": "user", "content": "check"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _assistant_call("functions.read_file:0", "read_file"),
                    _assistant_call("call_valid_123", "terminal"),
                ],
            },
            _tool_result("functions.read_file:0", "one", "read_file"),
            _tool_result("call_valid_123", "two", "terminal"),
        ]
        before = copy.deepcopy(msgs)

        sent = ChatCompletionsTransport().convert_messages(
            msgs, provider="openrouter", model="anthropic/claude-sonnet-4.6",
            base_url="https://openrouter.ai/api/v1",
        )

        assert msgs == before
        call_ids = [tc["id"] for tc in sent[1]["tool_calls"]]
        result_ids = [m["tool_call_id"] for m in sent[2:]]
        assert _VALID_ID_RE.fullmatch(call_ids[0])
        assert call_ids[1] == "call_valid_123"
        assert result_ids == call_ids

    def test_end_to_end_assemble_api_request_repairs_replayed_history_without_mutating_origin(self):
        """End-to-end through build_api_messages + assemble_api_request when switching a
        Kimi-minted session to an Anthropic model on an OpenAI-compatible proxy."""
        agent = AIAgent(
            platform="cli", provider="openrouter", api_key="fixture-key",
            base_url="https://openrouter.ai/api/v1", model="anthropic/claude-sonnet-4.6",
            quiet_mode=True, skip_context_files=True, skip_memory=True,
            save_trajectories=False, enabled_toolsets=["file"],
        )
        history = [
            {"role": "user", "content": "Inspect the repo"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _assistant_call("read_file:17", "read_file"),
                    _assistant_call("functions.read_file:0", "read_file"),
                    _assistant_call("call_3f616e9509554b4298a678f7", "read_file"),
                ],
            },
            _tool_result("read_file:17", "README contents", "read_file"),
            _tool_result("functions.read_file:0", "pyproject contents", "read_file"),
            _tool_result("call_3f616e9509554b4298a678f7", "valid contents", "read_file"),
            {"role": "assistant", "content": "Inspected."},
            {"role": "user", "content": "Now summarize"},
        ]
        before = copy.deepcopy(history)
        try:
            agent._current_turn_timestamp = 10_000.0
            assembled = assemble_api_request(
                agent,
                messages=history,
                current_turn_user_idx=len(history) - 1,
                _ext_prefetch_cache="",
                _plugin_user_context="",
                moa_config=None,
                active_system_prompt="You are helpful.",
                original_user_message="Now summarize",
                pending_moa_prepared_request=None,
                request_logger=logging.getLogger(__name__),
            )
            # Persisted history is untouched.
            assert history == before

            wire = assembled.api_messages
            assistant_turn = next(m for m in wire if m.get("role") == "assistant" and m.get("tool_calls"))
            tool_turns = [m for m in wire if m.get("role") == "tool"]

            call_ids = [tc["id"] for tc in assistant_turn["tool_calls"]]
            result_ids = [m["tool_call_id"] for m in tool_turns]

            assert all(_VALID_ID_RE.fullmatch(cid) for cid in call_ids), f"bad wire ids: {call_ids!r}"
            assert call_ids[2] == "call_3f616e9509554b4298a678f7"
            assert result_ids == call_ids
        finally:
            agent.close()
