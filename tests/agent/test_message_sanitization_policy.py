"""Tests for the single-owner call_id + reasoning_content policies.

Audit F4 consolidation: agent/message_sanitization.py now owns the
deterministic call_id synthesis, call_id coalescing/dedup, and the
reasoning_content strip-vs-repad provider-direction policy. These tests pin
the owner functions' behavior (including byte-exact hash outputs — they feed
prompt-cache keys) and verify the legacy entry points still delegate here.
"""

import json
from types import SimpleNamespace

import pytest

from agent.message_sanitization import (
    apply_reasoning_content_policy, deterministic_call_id, matches_reasoning_echo_family,
    needs_reasoning_echo, reapply_reasoning_echo, reasoning_echo_family, sanitize_outbound_kwargs, uniquify_tool_call_ids,
)
from session_rules.turns import coalesce_tool_call_id

# ---------------------------------------------------------------------------
# deterministic_call_id — byte-exact (prompt-cache keys)
# ---------------------------------------------------------------------------

class TestDeterministicCallId:
    def test_known_hash_outputs_are_stable(self):
        # Golden values: sha256(f"{fn}:{args}:{index}")[:12] prefixed call_.
        # Any change here invalidates users' prompt caches — do NOT update
        # these expectations without a migration plan.
        assert deterministic_call_id("terminal", '{"command":"ls"}', 0) == \
            "call_40ccaef54d02"
        assert deterministic_call_id("terminal", '{"command":"ls"}', 1) == \
            "call_567cb168d22d"
        assert deterministic_call_id("", "", 0) == "call_feda901d71ea"

    def test_surrogates_do_not_crash(self):
        out = deterministic_call_id("t", "bad \ud800 arg", 0)
        assert out.startswith("call_")

# ---------------------------------------------------------------------------
# coalesce_tool_call_id
# ---------------------------------------------------------------------------

class TestCoalesceToolCallId:
    def test_dict_call_id_wins_over_id(self):
        assert coalesce_tool_call_id({"call_id": "c", "id": "i"}) == "c"

    def test_dict_falls_back_to_id_and_strips(self):
        assert coalesce_tool_call_id({"id": " i "}) == "i"
        assert coalesce_tool_call_id({"call_id": "", "id": "i2"}) == "i2"

    def test_dict_empty(self):
        assert coalesce_tool_call_id({}) == ""

    def test_object_forms(self):
        assert coalesce_tool_call_id(SimpleNamespace(call_id="c", id="i")) == "c"
        assert coalesce_tool_call_id(SimpleNamespace(call_id=None, id=" i ")) == "i"
        assert coalesce_tool_call_id(SimpleNamespace(call_id=None, id=None)) == ""

# ---------------------------------------------------------------------------
# uniquify_tool_call_ids
# ---------------------------------------------------------------------------

class TestUniquifyToolCallIds:
    def test_no_duplicates_untouched(self):
        tcs = [
            {"id": "a", "function": {"name": "f", "arguments": "{}"}},
            {"id": "b", "function": {"name": "g", "arguments": "{}"}},
        ]
        out = uniquify_tool_call_ids(tcs)
        assert out is tcs
        assert [tc["id"] for tc in out] == ["a", "b"]

    def test_duplicate_gets_deterministic_suffix(self):
        tcs = [
            {"id": "x", "call_id": "x", "function": {"name": "f", "arguments": "{}"}},
            {"id": "x", "call_id": "x", "function": {"name": "g", "arguments": "{}"}},
            {"id": "x", "function": {"name": "h", "arguments": "{}"}},
        ]
        uniquify_tool_call_ids(tcs)
        assert tcs[0]["id"] == "x"
        assert tcs[1]["id"] == "x_d2"
        assert tcs[1]["call_id"] == "x_d2"
        assert tcs[2]["id"] == "x_d3"

    def test_composite_id_collides_on_call_half_and_preserves_item_half(self):
        tcs = [
            {"id": "call_y|fc_1", "function": {"name": "f", "arguments": "{}"}},
            {"id": "call_y|fc_2", "function": {"name": "g", "arguments": "{}"}},
        ]
        uniquify_tool_call_ids(tcs)
        assert tcs[0]["id"] == "call_y|fc_1"
        assert tcs[1]["id"] == "call_y_d2|fc_2"

    def test_suffix_collision_advances_counter(self):
        tcs = [
            {"id": "z", "function": {"name": "a", "arguments": "{}"}},
            {"id": "z_d2", "function": {"name": "b", "arguments": "{}"}},
            {"id": "z", "function": {"name": "c", "arguments": "{}"}},
        ]
        uniquify_tool_call_ids(tcs)
        assert tcs[2]["id"] == "z_d3"

    def test_id_used_earlier_in_the_session_is_renamed_and_history_is_not(self):
        # Providers that name every call "call_0" turn after turn: the session's
        # earlier ids stay as stored (prompt cache); the incoming call moves.
        taken = {"call_0", "call_0_d2"}
        tcs = [
            {"id": "call_0", "function": {"name": "f", "arguments": "{}"}},
            {"id": "call_fresh", "function": {"name": "g", "arguments": "{}"}},
        ]
        uniquify_tool_call_ids(tcs, taken=taken)
        assert [tc["id"] for tc in tcs] == ["call_0_d3", "call_fresh"]
        assert taken == {"call_0", "call_0_d2"}

    def test_blank_and_non_string_ids_skipped(self):
        tcs = [
            {"id": "", "function": {"name": "a", "arguments": "{}"}},
            {"id": None, "function": {"name": "b", "arguments": "{}"}},
            SimpleNamespace(id=42, call_id=None, function=None),
        ]
        uniquify_tool_call_ids(tcs)
        assert tcs[0]["id"] == ""
        assert tcs[1]["id"] is None

    def test_namespace_objects_mutated(self):
        tcs = [
            SimpleNamespace(id="n", call_id="n",
                            function=SimpleNamespace(name="a", arguments="{}")),
            SimpleNamespace(id="n", call_id="n",
                            function=SimpleNamespace(name="b", arguments="{}")),
        ]
        uniquify_tool_call_ids(tcs)
        assert tcs[1].id == "n_d2"
        assert tcs[1].call_id == "n_d2"

    def test_empty_and_none_inputs(self):
        assert uniquify_tool_call_ids([]) == []
        assert uniquify_tool_call_ids(None) is None

# ---------------------------------------------------------------------------
# reasoning_echo_family — the provider-direction table
# ---------------------------------------------------------------------------

class TestReasoningEchoFamily:
    @pytest.mark.parametrize("provider,model,base_url,family", [
        ("kimi-coding", None, "https://x", "kimi"),
        ("kimi-coding-cn", None, "https://x", "kimi"),
        ("custom", None, "https://api.kimi.com/v1", "kimi"),
        ("custom", None, "https://api.moonshot.ai/v1", "kimi"),
        ("custom", None, "https://api.moonshot.cn/v1", "kimi"),
        ("deepseek", "whatever", "https://x", "deepseek"),
        ("DeepSeek", "whatever", "https://x", "deepseek"),
        ("openrouter", "deepseek/deepseek-v3", "https://openrouter.ai", "deepseek"),
        ("custom", None, "https://api.deepseek.com", "deepseek"),
        ("xiaomi", None, "https://x", "mimo"),
        ("custom", "MiMo-7B", "https://x", "mimo"),
        ("custom", None, "https://api.xiaomimimo.com/v1", "mimo"),
        # Ollama has no echo-back requirement: replayed (as reasoning + reasoning_content) but never padded.
        ("ollama-cloud", "kimi-k3", "https://x", None),
        ("custom", "kimi-k3", "https://ollama.com/v1", None),
        ("custom", "kimi-k3:cloud", "http://127.0.0.1:11434/v1", None),
        ("gmi", "gmi-cloud", "https://x", None),
        ("openai", "gpt-5", "https://api.openai.com/v1", None),
        ("mistral", "mistral-large", "https://api.mistral.ai/v1", None),
        (None, None, None, None),
    ])
    def test_table(self, provider, model, base_url, family):
        assert reasoning_echo_family(provider, model, base_url) == family
        assert needs_reasoning_echo(provider, model, base_url) is (family is not None)

    def test_membership_is_per_family(self):
        # A deepseek model pointed at a kimi host matches both families
        # independently (the per-family predicates on AIAgent rely on this).
        assert matches_reasoning_echo_family(
            "kimi", "custom", "deepseek-chat", "https://api.kimi.com") is True
        assert matches_reasoning_echo_family(
            "deepseek", "custom", "deepseek-chat", "https://api.kimi.com") is True

# ---------------------------------------------------------------------------
# apply_reasoning_content_policy
# ---------------------------------------------------------------------------

class TestApplyReasoningContentPolicy:
    def test_non_assistant_untouched(self):
        api = {"role": "user", "content": "u", "reasoning_content": "keep"}
        apply_reasoning_content_policy(
            {"role": "user", "content": "u", "reasoning_content": "keep"}, api, True)
        assert api["reasoning_content"] == "keep"

    def test_require_side_preserves_existing(self):
        api = {"role": "assistant", "content": "x"}
        apply_reasoning_content_policy(
            {"role": "assistant", "content": "x", "reasoning_content": "thoughts"},
            api, True)
        assert api["reasoning_content"] == "thoughts"

    def test_require_side_upgrades_empty_string_to_space(self):
        api = {"role": "assistant", "content": "x", "reasoning_content": ""}
        apply_reasoning_content_policy(
            {"role": "assistant", "content": "x", "reasoning_content": ""}, api, True)
        assert api["reasoning_content"] == " "

    def test_strict_side_strips_existing(self):
        api = {"role": "assistant", "content": "x", "reasoning_content": " "}
        apply_reasoning_content_policy(
            {"role": "assistant", "content": "x", "reasoning_content": " "}, api, False)
        assert "reasoning_content" not in api

    def test_cross_provider_poisoned_history_pads_with_space(self):
        src = {"role": "assistant", "content": "x", "reasoning": "other-provider CoT",
               "tool_calls": [{"id": "c", "function": {"name": "t", "arguments": "{}"}}]}
        api = {"role": "assistant", "content": "x"}
        apply_reasoning_content_policy(src, api, True)
        assert api["reasoning_content"] == " "  # pad, never the foreign CoT

    def test_reasoning_promoted_only_on_require_side(self):
        src = {"role": "assistant", "content": "x", "reasoning": "healthy"}
        api = {"role": "assistant", "content": "x"}
        apply_reasoning_content_policy(src, api, True)
        assert api["reasoning_content"] == "healthy"
        api2 = {"role": "assistant", "content": "x", "reasoning_content": "stale"}
        apply_reasoning_content_policy(src, api2, False)
        assert "reasoning_content" not in api2

    def test_require_side_pads_bare_assistant_turn(self):
        api = {"role": "assistant", "content": "x"}
        apply_reasoning_content_policy({"role": "assistant", "content": "x"}, api, True)
        assert api["reasoning_content"] == " "

    def test_non_string_reasoning_content_removed(self):
        api = {"role": "assistant", "content": "x", "reasoning_content": None}
        apply_reasoning_content_policy(
            {"role": "assistant", "content": "x", "reasoning_content": None}, api, False)
        assert "reasoning_content" not in api

# ---------------------------------------------------------------------------
# reapply_reasoning_echo
# ---------------------------------------------------------------------------

class TestReapplyReasoningEcho:
    MSGS = [
        {"role": "assistant", "content": "a1", "reasoning_content": " "},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u"},
        {"role": "tool", "content": "t", "tool_call_id": "c"},
    ]

    def test_require_side_pads_missing_only(self):
        import copy
        msgs = copy.deepcopy(self.MSGS)
        assert reapply_reasoning_echo(msgs, True) == 1
        assert msgs[0]["reasoning_content"] == " "  # untouched
        assert msgs[1]["reasoning_content"] == " "  # padded
        assert "reasoning_content" not in msgs[2]

    def test_strict_side_strips_all(self):
        import copy
        msgs = copy.deepcopy(self.MSGS)
        assert reapply_reasoning_echo(msgs, False) == 1
        assert all("reasoning_content" not in m for m in msgs)

    def test_idempotent(self):
        import copy
        msgs = copy.deepcopy(self.MSGS)
        reapply_reasoning_echo(msgs, True)
        assert reapply_reasoning_echo(msgs, True) == 0
        reapply_reasoning_echo(msgs, False)
        assert reapply_reasoning_echo(msgs, False) == 0

# ---------------------------------------------------------------------------
# Per-provider reasoning_echo config opt-in — preserves reasoning_content
# on replay for custom providers / OpenAI-compatible gateways that proxy
# thinking-mode models but are not matched by the built-in host-based
# _REASONING_ECHO_RULES (DeepSeek / Kimi / MiMo).
#
# The flag is per-active-provider:
#   - Primary: read from ``model.reasoning_echo`` in config at init / switch_model
#   - Fallback: set by try_activate_fallback from the fallback entry's field
#   - Restore: restore_primary_runtime copies the snapshot saved by switch_model
#
# Unlike a global toggle, the flag travels with the active provider, so
# falling back to a strict provider (Mistral, Groq, Cerebras) correctly
# strips reasoning_content even when the primary had the flag enabled.
# ---------------------------------------------------------------------------

class TestPerProviderReasoningEcho:
    """Verify the per-provider reasoning_echo opt-in flag."""

    def _make_agent(self, reasoning_echo_flag=False, provider="custom",
                    model="my-model", base_url="https://gw.example.com/v1"):
        """Build a minimal AIAgent-shaped object without full init."""
        from run_agent import AIAgent
        agent = object.__new__(AIAgent)
        agent.provider = provider
        agent.model = model
        agent.base_url = base_url
        agent._base_url_lower = base_url.lower()
        agent._thinking_pad_cache = None
        agent._reasoning_echo_flag = reasoning_echo_flag
        agent._needs_deepseek_tool_reasoning = lambda: False
        agent._needs_kimi_tool_reasoning = lambda: False
        agent._needs_mimo_tool_reasoning = lambda: False
        return agent

    def test_strict_fallback_strips_despite_primary_opt_in(self):
        """Primary has flag=True, fallback switches to a strict provider.
        The fallback reconciling path (reapply_reasoning_echo_for_provider)
        uses _needs_thinking_reasoning_pad which checks the *current*
        provider's flag — strict providers have flag=False, so the field
        is stripped (no HTTP 400)."""
        agent = self._make_agent(reasoning_echo_flag=True)  # primary opt-in
        # Simulate fallback to a strict provider
        agent.provider = "groq"
        agent.model = "llama-3.3-70b-versatile"
        agent.base_url = "https://api.groq.com/openai/v1"
        agent._base_url_lower = "https://api.groq.com/openai/v1"
        agent._thinking_pad_cache = None  # invalidate per-provider cache
        agent._reasoning_echo_flag = False  # fallback entry has no opt-in
        assert agent._needs_thinking_reasoning_pad() is False
        # End-to-end: reapply_reasoning_echo strips the field
        from agent.agent_runtime_helpers import reapply_reasoning_echo_for_provider
        api_msgs = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi", "reasoning_content": "thoughts"},
            {"role": "assistant", "content": "hi2", "reasoning_content": " "},
            {"role": "user", "content": "bye"},
        ]
        changed = reapply_reasoning_echo_for_provider(agent, api_msgs)
        assert changed == 2
        for m in api_msgs:
            if m["role"] == "assistant":
                assert "reasoning_content" not in m

    def test_fallback_opt_in_preserves_reasoning(self):
        """Fallback to a custom provider with reasoning_echo=True:
        the field is preserved/re-padded."""
        agent = self._make_agent(reasoning_echo_flag=False)  # primary no opt-in
        # Simulate fallback to a custom provider with opt-in
        agent.provider = "custom"
        agent.model = "t9s/kimi-k3"
        agent.base_url = "https://gw.example.com/v1"
        agent._base_url_lower = "https://gw.example.com/v1"
        agent._thinking_pad_cache = None
        agent._reasoning_echo_flag = True  # fallback entry has opt-in
        assert agent._needs_thinking_reasoning_pad() is True
        # End-to-end: reapply_reasoning_echo re-pads
        from agent.agent_runtime_helpers import reapply_reasoning_echo_for_provider
        api_msgs = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},  # no reasoning_content
            {"role": "user", "content": "bye"},
        ]
        changed = reapply_reasoning_echo_for_provider(agent, api_msgs)
        assert changed == 1
        assert api_msgs[1].get("reasoning_content") == " "

    def test_restore_primary_reverts_flag(self):
        """After fallback, restore_primary_runtime reverts the flag
        from the snapshot saved by switch_model."""
        from run_agent import AIAgent
        agent = object.__new__(AIAgent)
        agent._reasoning_echo_flag = True  # primary had opt-in
        agent._fallback_activated = True
        agent._rate_limited_until = 0
        agent._primary_runtime = {
            "model": "glm-5.2",
            "provider": "custom",
            "requested_provider": "custom",
            "base_url": "https://gw.example.com/v1",
            "api_mode": "chat_completions",
            "api_key": "sk-test",
            "client_kwargs": {"api_key": "sk-test", "base_url": "https://gw.example.com/v1"},
            "use_prompt_caching": True,
            "use_native_cache_layout": False,
            "reasoning_echo_flag": True,  # snapshot saved by switch_model
        }
        agent._transport_cache = {}
        agent.client = None
        agent._client_kwargs = {"api_key": "sk-fallback", "base_url": "https://fallback.com/v1"}
        agent._use_prompt_caching = False
        agent._use_native_cache_layout = False
        agent.api_mode = "chat_completions"
        agent.api_key = "sk-fallback"
        agent.model = "fallback-model"
        agent.provider = "fallback-provider"
        agent.requested_provider = "fallback-provider"
        agent.base_url = "https://fallback.com/v1"
        agent.context_compressor = None
        agent._config_context_length = None

        # Simulate: fallback set the flag to False
        agent._reasoning_echo_flag = False

        from agent.agent_runtime_helpers import restore_primary_runtime
        restore_primary_runtime(agent)

        # Flag should be restored from snapshot
        assert agent._reasoning_echo_flag is True
        assert agent.model == "glm-5.2"


from agent.message_sanitization import normalize_provider_tool_call_ids

def test_normalize_provider_parallel_ids_is_deterministic_and_preserves_composite():
    calls = [
        {"id": "chatcmpl-tool-alpha|item-a", "call_id": "chatcmpl-tool-alpha|item-a"},
        {"id": "chatcmpl-tool-beta", "call_id": "chatcmpl-tool-beta"},
    ]
    normalize_provider_tool_call_ids(calls)
    first = [c.copy() for c in calls]
    normalize_provider_tool_call_ids(calls)
    assert calls == first
    assert calls[0]["id"].endswith("|item-a")
    assert all(c["id"].startswith("call_") for c in calls)

def test_normalize_provider_ids_leaves_single_and_mixed_batches_unchanged():
    for calls in [
        [{"id": "chatcmpl-tool-alpha"}],
        [{"id": "chatcmpl-tool-alpha"}, {"id": "call_1"}],
    ]:
        before = [c.copy() for c in calls]
        normalize_provider_tool_call_ids(calls)
        assert calls == before


# ---------------------------------------------------------------------------
# outbound tool-call id length cap
# ---------------------------------------------------------------------------

class TestOutboundToolCallIdCap:
    """Responses-backed OpenAI models reject a REPLAYED tool-call id longer than 64 chars with a
    non-retryable 400 (`Invalid 'input[N].call_id': string too long`), which bricks the chat for
    every later turn. Contracts: (1) both sides of a call/result pair must clamp to the SAME
    surrogate — clamping one side orphans the pair; (2) ids already within the cap must pass through
    byte-identically, because these ids feed prompt-cache prefixes."""

    @staticmethod
    def _pair(call_id: str) -> dict:
        return {"messages": [
            {"role": "assistant", "tool_calls": [
                {"id": call_id, "call_id": call_id, "type": "function",
                 "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": call_id, "content": "ok"},
        ]}

    def test_oversized_pair_clamps_to_one_matching_surrogate(self):
        oversized = "call_546764__thought__" + "A" * 2000
        api_kwargs = self._pair(oversized)
        sanitize_outbound_kwargs(SimpleNamespace(_force_ascii_payload=False), api_kwargs)

        assistant, tool_msg = api_kwargs["messages"]
        tc = assistant["tool_calls"][0]
        assert len(tc["id"]) <= 64
        assert len(tool_msg["tool_call_id"]) <= 64
        # The whole contract: a clamped call and its result must still agree.
        assert tc["id"] == tool_msg["tool_call_id"] == tc["call_id"]
        assert tc["id"] != oversized

    def test_ids_within_the_cap_are_untouched(self):
        short = "call_40ccaef54d02"
        api_kwargs = self._pair(short)
        sanitize_outbound_kwargs(SimpleNamespace(_force_ascii_payload=False), api_kwargs)

        assistant, tool_msg = api_kwargs["messages"]
        assert assistant["tool_calls"][0]["id"] == short
        assert tool_msg["tool_call_id"] == short

    def test_composite_id_keeps_fc_tail_when_it_fits(self):
        # Oversized call half + a response-item half that still fits after clamping.
        oversized = "call_" + "B" * 70 + "|fc_0abc123"
        api_kwargs = self._pair(oversized)
        sanitize_outbound_kwargs(SimpleNamespace(_force_ascii_payload=False), api_kwargs)

        tc = api_kwargs["messages"][0]["tool_calls"][0]
        tool_msg = api_kwargs["messages"][1]
        assert tc["id"].endswith("|fc_0abc123")
        assert len(tc["id"]) <= 64
        assert tc["id"] == tool_msg["tool_call_id"] == tc["call_id"]

    def test_composite_long_tail_is_hashed_under_the_cap(self):
        # Call half fits; the response-item half alone blows the budget — it must be hashed, not
        # passed through, or the composite still 400s.
        oversized = "call_ok|fc_" + "Z" * 200
        api_kwargs = self._pair(oversized)
        sanitize_outbound_kwargs(SimpleNamespace(_force_ascii_payload=False), api_kwargs)

        tc = api_kwargs["messages"][0]["tool_calls"][0]
        tool_msg = api_kwargs["messages"][1]
        assert tc["id"].startswith("call_ok|")
        assert len(tc["id"]) <= 64
        assert tc["id"] == tool_msg["tool_call_id"] == tc["call_id"]

    def test_input_messages_are_never_mutated(self):
        # api_kwargs["messages"] may alias the LIVE transcript; persisted rows carry the ORIGINAL
        # ids, so the clamp must rebind the wire list instead of rewriting shared dicts (the
        # live/DB pair the _DB_PERSISTED_MARKER contract guards must not diverge).
        oversized = "call_" + "C" * 80
        messages = [
            {"role": "assistant", "tool_calls": [
                {"id": oversized, "call_id": oversized, "type": "function",
                 "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": oversized, "content": "ok"},
        ]
        snapshot = json.loads(json.dumps(messages))
        api_kwargs = {"messages": messages}
        sanitize_outbound_kwargs(SimpleNamespace(_force_ascii_payload=False), api_kwargs)

        assert messages == snapshot, "live transcript dicts must stay untouched"
        assert api_kwargs["messages"] is not messages, "wire must be a rebound list"
        tc = api_kwargs["messages"][0]["tool_calls"][0]
        assert len(tc["id"]) <= 64
        assert tc["id"] == api_kwargs["messages"][1]["tool_call_id"]
