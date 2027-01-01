"""Tests for agent/prompt_caching.py — Anthropic cache control injection."""

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.prompt_caching import (
    _apply_cache_marker,
    _can_carry_marker,
    _count_cache_markers,
    _find_cacheable_part,
    _is_eligible_cache_part,
    apply_anthropic_cache_control,
    build_prompt_cache_plan,
    catalog_cache_markers,
    effective_cache_ttl,
    strip_anthropic_cache_control,
    strip_anthropic_tool_cache_control,
)


MARKER = {"type": "ephemeral"}


def _native_marker_indexes(messages):
    return {
        index
        for index, message in enumerate(messages)
        if isinstance(message, dict)
        and (
            "cache_control" in message
            or any(
                isinstance(part, dict) and "cache_control" in part
                for part in (message.get("content") if isinstance(message.get("content"), list) else [])
            )
        )
    }


def _tool_heavy_native_history():
    return [
        {"role": "system", "content": "stable prefix\nvolatile suffix"},
        {"role": "user", "content": "first request"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "first", "function": {"name": "tool_00", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "first", "content": "first result"},
        {"role": "user", "content": "second request"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "second", "function": {"name": "tool_01", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "second", "content": "second result"},
    ]


def _tool_heavy_native_tools():
    return [
        {
            "type": "function",
            "function": {
                "name": f"tool_{index:02d}",
                "description": f"Deterministic tool {index}",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for index in range(28)
    ]


def test_t20880_tool_heavy_native_loop_reproduction():
    """A 28-tool native loop needs a tool marker and a retained transaction endpoint."""
    tools = _tool_heavy_native_tools()
    before_exchange = build_prompt_cache_plan(
        _tool_heavy_native_history(),
        tools,
        native_anthropic=True,
        static_system_prefix="stable prefix",
        direct_native_tool_cache=True,
    )
    after_exchange = build_prompt_cache_plan(
        _tool_heavy_native_history() + [
            {"role": "user", "content": "third request"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "third", "function": {"name": "tool_02", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "third", "content": "third result"},
        ],
        tools,
        native_anthropic=True,
        static_system_prefix="stable prefix",
        direct_native_tool_cache=True,
    )

    before_markers = _native_marker_indexes(before_exchange.messages)
    after_markers = _native_marker_indexes(after_exchange.messages)
    final_tool_marked = "cache_control" in after_exchange.tools[-1]
    shared_transaction_endpoint = bool((before_markers - {0}) & (after_markers - {0}))

    assert final_tool_marked
    assert shared_transaction_endpoint
    assert _count_cache_markers(after_exchange.messages, after_exchange.tools) <= 4


class TestPromptCachePlan:
    def test_copies_sections_and_keeps_canonical_tools_plain(self):
        import copy

        messages = _tool_heavy_native_history()
        tools = _tool_heavy_native_tools()
        original_messages = copy.deepcopy(messages)
        original_tools = copy.deepcopy(tools)

        plan = build_prompt_cache_plan(
            messages,
            tools,
            native_anthropic=True,
            static_system_prefix="stable prefix",
            direct_native_tool_cache=True,
        )

        assert messages == original_messages
        assert tools == original_tools
        assert plan.messages is not messages
        assert plan.tools is not tools
        assert "cache_control" not in tools[-1]
        assert plan.tools[-1]["cache_control"] == MARKER
        assert _count_cache_markers(plan.messages, plan.tools) == 4

    def test_shares_only_unmodified_history_rows(self):
        """Request-local planning copies marker carriers, not the entire transcript."""
        messages = _tool_heavy_native_history() + [
            {"role": "user", "content": "third request"},
            {
                "role": "assistant", "content": "",
                "tool_calls": [{
                    "id": "third",
                    "function": {"name": "tool_02", "arguments": "{}"},
                }],
            },
            {"role": "tool", "tool_call_id": "third", "content": "third result"},
        ]
        tools = _tool_heavy_native_tools()

        for direct_tool_cache in (False, True):
            original = copy.deepcopy(messages)
            plan = build_prompt_cache_plan(
                messages,
                tools,
                native_anthropic=True,
                static_system_prefix="stable prefix",
                direct_native_tool_cache=direct_tool_cache,
            )

            assert messages == original
            assert plan.messages is not messages
            assert plan.messages[1] is messages[1]
            assert plan.messages[0] is not messages[0]
            assert plan.messages[-1] is not messages[-1]

    def test_unmarked_text_parts_keep_string_equivalent_cache_plan(self):
        """Planner cleanup preserves plain-text canonicalization without stale markers."""
        plain = _tool_heavy_native_history()
        part_form = copy.deepcopy(plain)
        part_form[0]["content"] = [
            {"type": "text", "text": "stable prefix"},
            {"type": "text", "text": plain[0]["content"][len("stable prefix"):]},
        ]
        part_form[1]["content"] = [{"type": "text", "text": plain[1]["content"]}]
        original = copy.deepcopy(part_form)
        for native in (False, True):
            for direct in (False, True):
                actual = build_prompt_cache_plan(
                    part_form, _tool_heavy_native_tools(), native_anthropic=native,
                    direct_native_tool_cache=direct, static_system_prefix="stable prefix",
                )
                expected = build_prompt_cache_plan(
                    plain, _tool_heavy_native_tools(), native_anthropic=native,
                    direct_native_tool_cache=direct, static_system_prefix="stable prefix",
                )
                assert actual == expected
                assert part_form == original

    def test_unmarkable_endpoint_does_not_consume_a_slot(self):
        messages = [
            {"role": "system", "content": "stable prefix\nvolatile"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "pending", "function": {"name": "tool_00", "arguments": "{}"}}]},
        ]
        plan = build_prompt_cache_plan(
            messages,
            _tool_heavy_native_tools(),
            native_anthropic=True,
            static_system_prefix="stable prefix",
            direct_native_tool_cache=True,
        )

        assert _count_cache_markers(plan.messages, plan.tools) == 2
        assert "cache_control" not in plan.messages[-1]

    def test_static_prefix_equal_to_whole_prompt_emits_no_empty_block(self):
        """Empty volatile suffix must not produce an empty text block.

        Anthropic rejects text blocks whose ``text`` is empty; when the
        stored system prompt IS the static prefix (no volatile tier), the
        plan must mark it as one whole block instead of a two-part split
        with a trailing ``{"type": "text", "text": ""}``.
        """
        messages = [
            {"role": "system", "content": "stable prefix"},
            {"role": "user", "content": "lookup"},
        ]
        plan = build_prompt_cache_plan(
            messages,
            _tool_heavy_native_tools(),
            native_anthropic=True,
            static_system_prefix="stable prefix",
            direct_native_tool_cache=True,
        )

        system_content = plan.messages[0]["content"]
        assert isinstance(system_content, list)
        for part in system_content:
            assert part.get("text"), "no empty text blocks on the wire"
        assert any("cache_control" in part for part in system_content)
        assert plan.tools[-1]["cache_control"] == MARKER

    def test_tool_strip_is_request_local(self):
        tools = _tool_heavy_native_tools()
        tools[-1]["cache_control"] = MARKER

        stripped = strip_anthropic_tool_cache_control(tools)

        assert "cache_control" in tools[-1]
        assert "cache_control" not in stripped[-1]

    def test_direct_tool_cache_with_no_tools_falls_back_safely(self):
        """direct_native_tool_cache=True with an empty tools list must fall
        back to the message-only layout: exactly one marker per message here
        (system + user + assistant), none on tools.
        """
        messages = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]
        plan = build_prompt_cache_plan(
            messages,
            [],
            native_anthropic=True,
            direct_native_tool_cache=True,
        )
        assert _count_cache_markers(plan.messages, plan.tools) == 3
        assert len(plan.tools) == 0


class TestApplyCacheMarker:
    def test_tool_message_gets_top_level_marker_on_native_anthropic(self):
        """Native Anthropic path: cache_control injected top-level (adapter moves it inside tool_result)."""
        msg = {"role": "tool", "content": "result"}
        _apply_cache_marker(msg, MARKER, native_anthropic=True)
        assert msg["cache_control"] == MARKER

    def test_tool_message_skips_marker_on_openrouter(self):
        """OpenRouter path: top-level cache_control on role:tool is invalid and causes silent hang."""
        msg = {"role": "tool", "content": "result"}
        _apply_cache_marker(msg, MARKER, native_anthropic=False)
        assert "cache_control" not in msg


    def test_string_content_wrapped_in_list(self):
        msg = {"role": "user", "content": "Hello"}
        _apply_cache_marker(msg, MARKER)
        assert isinstance(msg["content"], list)
        assert len(msg["content"]) == 1
        assert msg["content"][0]["type"] == "text"
        assert msg["content"][0]["text"] == "Hello"
        assert msg["content"][0]["cache_control"] == MARKER


class TestCanCarryMarker:


    def test_openrouter_empty_or_none_does_not_carry_marker(self):
        assert _can_carry_marker({"role": "assistant", "content": ""}, native_anthropic=False) is False
        assert _can_carry_marker({"role": "assistant", "content": None}, native_anthropic=False) is False
        assert _can_carry_marker({"role": "tool", "content": "result"}, native_anthropic=False) is True
        assert _can_carry_marker({"role": "tool", "content": ""}, native_anthropic=False) is False

    def test_native_anthropic_empty_assistant_still_carries_marker(self):
        """Native envelope can attach a top-level marker even to an empty
        assistant turn; only the OpenRouter-style layout must skip it.
        """
        assert _can_carry_marker({"role": "assistant", "content": None}, native_anthropic=True) is True

    def test_openrouter_list_carrier_requires_last_part_dict(self):
        """Carrier predicate must agree with _apply_cache_marker, which only marks
        the LAST content part. A list whose last element isn't a dict cannot carry
        a marker and must not consume a breakpoint."""
        # Last part is a dict -> carrier.
        assert _can_carry_marker(
            {"role": "user", "content": [{"type": "text", "text": "a"}]},
            native_anthropic=False,
        ) is True
        # Last part is a non-dict (stray raw string) -> NOT a carrier, even though
        # an earlier part is a dict. Previously this passed the gate but got no
        # marker, wasting a breakpoint.
        assert _can_carry_marker(
            {"role": "user", "content": [{"type": "text", "text": "a"}, "trailing raw"]},
            native_anthropic=False,
        ) is False
        # Empty list -> not a carrier.
        assert _can_carry_marker({"role": "user", "content": []}, native_anthropic=False) is False


class TestApplyAnthropicCacheControl:


    def test_caller_list_not_mutated_and_unmarked_msgs_shared(self):
        """Guard the shallow-copy change (was full deepcopy).

        The optimization returns ``list(api_messages)`` and deep-copies ONLY
        the <=4 messages that receive a cache_control marker. This test pins
        two invariants that a "deep-copies too little / too much" regression
        would break (prompt caching is sacred — the caller's history must
        never be mutated):

        1. The caller's original list and every message dict in it is left
           byte-identical after the call (no in-place marker leaks upstream).
        2. Un-marked messages in the middle are returned as the SAME object
           (shared reference) — proving we did not needlessly deep-copy the
           whole history — while marked messages are fresh copies.
        """
        import copy

        msgs = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "middle-unmarked-1"},
            {"role": "assistant", "content": "middle-unmarked-2"},
            {"role": "user", "content": "m3"},
            {"role": "assistant", "content": "m4"},
            {"role": "user", "content": "m5"},
        ]
        before = copy.deepcopy(msgs)
        result = apply_anthropic_cache_control(msgs, cache_ttl="5m")

        # (1) caller list + every element unchanged after the call.
        assert msgs == before, "apply_anthropic_cache_control mutated the caller's list"

        # System (0) + last 3 non-system (3,4,5) get markers => index 1 and 2
        # are un-marked and must be the SAME objects (shallow, not deep-copied).
        assert result[1] is msgs[1]
        assert result[2] is msgs[2]
        # Marked messages must be fresh copies (never the caller's objects).
        assert result[0] is not msgs[0]
        assert result[-1] is not msgs[-1]

        # Mutating a returned marked message must not bleed into the caller.
        result[0]["content"] = "TAMPERED"
        assert msgs[0]["content"] == "System"


    def test_static_system_prefix_gets_its_own_marker(self):
        messages = [
            {"role": "system", "content": "stable prefix\n\nper-session context"},
            {"role": "user", "content": "old request"},
            {"role": "assistant", "content": "old response"},
            {"role": "user", "content": "new request"},
        ]

        result = apply_anthropic_cache_control(
            messages,
            static_system_prefix="stable prefix",
        )

        system_blocks = result[0]["content"]
        assert system_blocks == [
            {
                "type": "text",
                "text": "stable prefix",
                "cache_control": {"type": "ephemeral"},
            },
            {
                "type": "text",
                "text": "\n\nper-session context",
                "cache_control": {"type": "ephemeral"},
            },
        ]
        assert result[1]["content"] == "old request"
        assert result[2]["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert result[3]["content"][0]["cache_control"] == {"type": "ephemeral"}


    def test_1h_ttl(self):
        msgs = [{"role": "system", "content": "System prompt"}]
        result = apply_anthropic_cache_control(msgs, cache_ttl="1h")
        sys_content = result[0]["content"]
        assert isinstance(sys_content, list)
        assert sys_content[0]["cache_control"]["ttl"] == "1h"


class TestStripAnthropicCacheControl:
    """strip must undo decoration so failover can re-render for a new policy."""

    def test_removes_top_level_and_part_markers(self):
        messages = apply_anthropic_cache_control(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "yo"},
            ],
            native_anthropic=True,
        )
        assert any(
            "cache_control" in (m if isinstance(m.get("content"), str) else {})
            or (
                isinstance(m.get("content"), list)
                and any(
                    isinstance(p, dict) and "cache_control" in p for p in m["content"]
                )
            )
            or "cache_control" in m
            for m in messages
        )
        strip_anthropic_cache_control(messages)
        for msg in messages:
            assert "cache_control" not in msg
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        assert "cache_control" not in part


    def test_preserves_multimodal_part_structure(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "see", "cache_control": {"type": "ephemeral"}},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}},
                ],
            }
        ]
        strip_anthropic_cache_control(messages)
        content = messages[0]["content"]
        assert isinstance(content, list) and len(content) == 2
        assert content[0] == {"type": "text", "text": "see"}
        assert content[1]["type"] == "image_url"


class TestEffectiveCacheTtl:
    """#84733: Qwen/Alibaba routes document a 5-minute context cache only.

    ``effective_cache_ttl`` clamps a requested ``1h`` tier down to ``5m`` on
    those routes so the marker the provider would ignore/reject is never
    shipped and no false 1h-cache expectation survives.
    """

    def test_none_resolves_to_default_5m(self):
        assert effective_cache_ttl(None) == "5m"
        assert effective_cache_ttl(None, provider="anthropic", model="claude-x") == "5m"

    def test_1h_preserved_on_non_qwen_routes(self):
        assert effective_cache_ttl("1h", provider="anthropic", model="claude-opus-4.8") == "1h"
        assert effective_cache_ttl("1h", provider="openrouter", model="claude-3-5-sonnet") == "1h"
        assert effective_cache_ttl("1h", provider="", model="") == "1h"

    def test_1h_clamped_for_alibaba_family_providers(self):
        # opencode-go is excluded: MEASURED to honour the 1h tier, see
        # test_1h_preserved_on_measured_opencode_go_route. The rest stay
        # clamped because they are unmeasured, not because they are known bad.
        for provider in ("opencode", "opencode-zen", "alibaba"):
            assert effective_cache_ttl("1h", provider=provider, model="qwen-max") == "5m", provider
            assert effective_cache_ttl("1h", provider=provider.upper(), model="claude-x") == "5m", provider

    def test_1h_preserved_on_measured_opencode_go_route(self):
        """opencode-go was MEASURED to honour the 1h tier (#84733 follow-up).

        Controlled run: identical request, only the ttl flag varying, read back
        after 11 minutes with no intervening call (a read renews the window and
        masks expiry).

            qwen3.8-max   ttl=1h -> cache_read 2122  SURVIVED
            qwen3.8-max   ttl=-  -> cache_read    0  EXPIRED   <- control
            glm-5.2       ttl=1h -> cache_read 2092  SURVIVED
            minimax-m2.5  ttl=1h -> cache_read    0  EXPIRED

        NB the provider labels every write ``ephemeral_5m_input_tokens``
        regardless of the ttl requested; that label is not evidence of the
        retention window.
        """
        assert effective_cache_ttl("1h", provider="opencode-go", model="qwen3.8-max") == "1h"
        assert effective_cache_ttl("1h", provider="opencode-go", model="glm-5.2") == "1h"

    def test_1h_clamped_for_measured_no_1h_model_even_on_allowed_route(self):
        assert effective_cache_ttl("1h", provider="opencode-go", model="minimax-m2.5") == "5m"
        # aggregator-prefixed spelling resolves to the same bare id
        assert effective_cache_ttl("1h", provider="opencode-go", model="vendor/MiniMax-M2.5") == "5m"


class TestApplyIdempotency:
    """apply_anthropic_cache_control on pre-decorated input (#90971).

    Before the idempotency fix, a second call on already-marked messages
    pushed the marker total to 5, reproducing the ``cache_control can only
    be specified up to 4 times`` HTTP 400.
    """

    @staticmethod
    def _fixture_messages():
        messages = [{"role": "system", "content": "STATIC_PREFIX rest of the prompt"}]
        for i in range(8):
            messages.append({"role": "user", "content": f"Hello {i}"})
            messages.append({"role": "assistant", "content": f"Hi {i}"})
        return messages

    def test_empty_messages_is_noop(self):
        assert apply_anthropic_cache_control([]) == []

    def test_repeated_apply_is_idempotent_and_keeps_exact_layout(self):
        """Repeated calls on the function's own output (no intervening
        strip_anthropic_cache_control) must converge to the exact same
        marker placement AND keep the intended four-breakpoint layout.
        Structural equality alone would still pass if a later round moved
        the breakpoints or dropped every marker; the exact count pins the
        layout.
        """
        messages = self._fixture_messages()

        round1 = apply_anthropic_cache_control(messages, static_system_prefix="STATIC_PREFIX")
        round2 = apply_anthropic_cache_control(round1, static_system_prefix="STATIC_PREFIX")
        round3 = apply_anthropic_cache_control(round2, static_system_prefix="STATIC_PREFIX")

        assert round1 == round2 == round3
        assert _count_cache_markers(round1, []) == 4

    def test_does_not_mutate_caller_messages_with_stale_top_level_markers(self):
        """A caller's live message list must never be mutated in place, even
        when it already carries stale cache_control markers (e.g. replayed
        history). The function's contract is copy-on-write.
        """
        caller_history = [
            {"role": "user", "content": f"u{i}", "cache_control": {"type": "ephemeral"}}
            for i in range(5)
        ]
        snapshot = copy.deepcopy(caller_history)

        apply_anthropic_cache_control(caller_history)

        assert caller_history == snapshot

    def test_does_not_mutate_caller_messages_with_stale_part_markers(self):
        """Same contract for the other detection branch: markers living on
        content parts (the shape decoration itself produces), where part-dict
        aliasing is the mutation risk.
        """
        caller_history = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"u{i}", "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "tail"},
                ],
            }
            for i in range(5)
        ]
        snapshot = copy.deepcopy(caller_history)

        result = apply_anthropic_cache_control(caller_history)

        assert caller_history == snapshot
        assert _count_cache_markers(result, []) <= 4


class TestOpenCodeGoOneHourPrecedence:
    """Precedence + eligibility guards for the opencode-go 1h allowance.

    The historical repair (payload ``d6b33faae1``, merged as ``a43fe4918d``)
    is not on the current upstream lineage, so ``effective_cache_ttl`` had
    regressed to evaluating the generic :func:`is_qwen_model` clamp *before*
    any route allowance. That ordering silently turned a configured
    ``prompt_caching.cache_ttl: 1h`` back into ``5m`` for every Qwen model on
    opencode-go.

    These tests pin the two things the historical suite left implicit:

    * the allowance must win over the generic Qwen clamp (ordering), and
    * restoring the 1h tier must not cost prompt-cache *eligibility* —
      the tempting "just drop opencode-go from ALIBABA_FAMILY_PROVIDERS"
      repair disables caching outright rather than extending its window,
      because that same set is the cache-marker-layout opt-in in
      ``agent_runtime_helpers.anthropic_prompt_cache_policy``.

    Evidence scope, stated honestly: the wire measurement behind the
    allowance was taken on ``qwen3.8-max`` and ``glm-5.2``. The rule is keyed
    on the *route*, not the model, so the currently deployed
    ``qwen3.7-plus`` is covered by it — but ``qwen3.7-plus`` itself has not
    been measured against a >5-minute delayed read. That claim stays open
    until field validation closes it.
    """

    DEPLOYED_MODEL = "qwen3.7-plus"

    def test_caching_remains_enabled_for_opencode_go_qwen(self):
        """M1': prompt caching must stay ON, not merely be re-tiered.

        Guards the dangerous naive repair. Dropping ``opencode-go`` from
        ``ALIBABA_FAMILY_PROVIDERS`` would make ``effective_cache_ttl``
        return ``1h`` while ``anthropic_prompt_cache_policy`` stops opting
        the route in at all — 5-minute caching quietly becomes *no* caching.
        Asserting the TTL alone cannot see that.
        """
        from agent.agent_runtime_helpers import (
            anthropic_prompt_cache_policy,
            blank_cache_policy_stub,
        )

        stub = blank_cache_policy_stub(cache_disabled=False)
        # Built-in route: keep the catalog/config fallback out of the test.
        stub._custom_providers = []

        should_cache, native_layout = anthropic_prompt_cache_policy(
            stub,
            provider="opencode-go",
            base_url="",
            api_mode="chat_completions",
            model=self.DEPLOYED_MODEL,
        )
        assert should_cache is True, "opencode-go/qwen lost prompt-cache eligibility"
        assert native_layout is False, "opencode-go takes the envelope layout"
        assert effective_cache_ttl(
            "1h", provider="opencode-go", model=self.DEPLOYED_MODEL
        ) == "1h"

    # -- precedence ----------------------------------------------------------

    def test_route_allowance_precedes_generic_qwen_clamp(self):
        """M8: kills the ordering mutation.

        The same model is clamped off-route and preserved on-route. That can
        only hold if the route allowance is evaluated *before*
        :func:`is_qwen_model`; hoisting the generic clamp back above it turns
        the second assertion red.
        """
        for model in ("qwen3.7-plus", "qwen3.8-max", "Qwen-Max"):
            assert effective_cache_ttl("1h", provider="openrouter", model=model) == "5m", model
            assert effective_cache_ttl("1h", provider="opencode-go", model=model) == "1h", model


    def test_no_1h_denial_does_not_leak_off_the_measured_route(self):
        """The denial is scoped to the route it was measured on.

        ``minimax-m2.5`` was observed ignoring the tier *on opencode-go*. That
        says nothing about MiniMax on its own Anthropic-compatible endpoint,
        which is a separate and genuinely cache-eligible route
        (``anthropic_prompt_cache_policy`` opts it in by provider id / host
        match). Consulting ``NO_1H_TIER_MODELS`` globally silently regressed
        that route's configured 1h to 5m off the back of an unrelated
        observation — an out-of-scope behaviour change this repair must not
        make.
        """
        for provider in ("minimax", "minimax-cn", "anthropic", "openrouter"):
            assert effective_cache_ttl("1h", provider=provider, model="MiniMax-M2.5") == "1h", provider

    def test_provider_spelling_variants_hit_the_allowance(self):
        """M7: alias/normalization must not route around the allow-list."""
        for spelling in ("opencode-go", "OpenCode-Go", "OPENCODE-GO"):
            assert effective_cache_ttl("1h", provider=spelling, model=self.DEPLOYED_MODEL) == "1h", spelling


    # -- call-site coverage --------------------------------------------------

    def test_destination_planner_emits_1h_marker_on_opencode_go(self):
        """M4 (behavior form): the shared destination planner honours the tier.

        ``plan_cache_sections_for_destination`` is the fan-in for the MoA
        aggregator and auxiliary senders; the conversation-loop and moa_loop
        call sites clamp through :func:`effective_cache_ttl` themselves (their
        emitted plans are covered by the marker tests above). Driving the
        planner end-to-end asserts the *wire artifact* — the marker's ``ttl``
        — instead of regex-scanning source files for the clamp call.
        """
        from agent.agent_runtime_helpers import plan_cache_sections_for_destination

        def _markers(messages, tools):
            found = []
            for msg in messages:
                if isinstance(msg.get("cache_control"), dict):
                    found.append(msg["cache_control"])
                content = msg.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and isinstance(
                            part.get("cache_control"), dict
                        ):
                            found.append(part["cache_control"])
            for tool in tools or []:
                if isinstance(tool, dict) and isinstance(
                    tool.get("cache_control"), dict
                ):
                    found.append(tool["cache_control"])
            return found

        history = [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second"},
        ]

        planned_messages, planned_tools = plan_cache_sections_for_destination(
            history,
            [],
            provider="opencode-go",
            base_url="",
            api_mode="chat_completions",
            model=self.DEPLOYED_MODEL,
            cache_disabled=False,
            cache_ttl="1h",
        )
        markers = _markers(planned_messages, planned_tools)
        assert markers, "opencode-go/qwen must stay cache-eligible"
        assert all(m.get("ttl") == "1h" for m in markers), markers

        # Clamped-route negative control through the same production path:
        # ``opencode`` is cache-eligible (alibaba family) but unmeasured, so
        # the central clamp strips the 1h tier and the emitted markers carry
        # no ttl key at all (5m is the wire default).
        planned_messages, planned_tools = plan_cache_sections_for_destination(
            history,
            [],
            provider="opencode",
            base_url="",
            api_mode="chat_completions",
            model=self.DEPLOYED_MODEL,
            cache_disabled=False,
            cache_ttl="1h",
        )
        markers = _markers(planned_messages, planned_tools)
        assert markers, "opencode/qwen stays cache-eligible"
        assert all("ttl" not in m for m in markers), markers


@pytest.mark.parametrize(("cache_write", "markers"), [
    ("0.0000000000", False), ("0", False), (0.0, False), (None, False), ("free", False), ("nan", False),
    ("-1", False), ("0.000001", True), (3.75, True)])
def test_only_a_positive_catalog_cache_write_price_buys_markers(cache_write, markers):
    """The live Nous catalog lists free / automatic caching as ``"0.0000000000"`` (``~x-ai/grok-latest``)."""
    profile = SimpleNamespace(prompt_cache_markers_from_catalog=True, base_url="https://n.example/v1")
    rows = {"m": {"pricing": {"cache_write": cache_write}}}
    with patch("providers.get_provider_profile", return_value=profile), \
            patch("agent.model_metadata.fetch_endpoint_model_metadata", return_value=rows):
        assert catalog_cache_markers("nous", "https://n.example/v1", "m") is markers


class TestMediaAndEmptyPartCacheGuard:
    """Media, file, and empty/whitespace text parts must never carry ``cache_control`` markers."""

    @pytest.mark.parametrize(
        "media_part",
        [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}},
            {"type": "audio_url", "audio_url": {"url": "data:audio/mpeg;base64,AA=="}},
            {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
            {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
            {"type": "file", "file": {"filename": "doc.pdf", "file_data": "data:application/pdf;base64,AA=="}},
            {"type": "thinking", "thinking": "internal"},
            {"type": "redacted_thinking", "data": "opaque"},
        ],
    )
    def test_media_and_unsupported_parts_are_ineligible_on_both_layouts(self, media_part):
        assert _is_eligible_cache_part(media_part, native_anthropic=False) is False
        assert _is_eligible_cache_part(media_part, native_anthropic=True) is False

    @pytest.mark.parametrize(
        "blank_part",
        [
            {"type": "text", "text": ""},
            {"type": "text", "text": "   "},
            {"type": "text", "text": "\n\t  \r\n"},
            {"type": "text", "text": None},
            {"type": "text"},
            {"type": "text", "text": 123},
        ],
    )
    def test_empty_and_whitespace_text_parts_are_ineligible(self, blank_part):
        assert _is_eligible_cache_part(blank_part, native_anthropic=False) is False
        assert _is_eligible_cache_part(blank_part, native_anthropic=True) is False

    def test_nonempty_text_part_is_eligible_on_both_layouts(self):
        part = {"type": "text", "text": "hello"}
        assert _is_eligible_cache_part(part, native_anthropic=False) is True
        assert _is_eligible_cache_part(part, native_anthropic=True) is True

    @pytest.mark.parametrize(
        "native_block",
        [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "AA=="}},
            {"type": "tool_use", "id": "tu_1", "name": "search", "input": {}},
            {"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"},
        ],
    )
    def test_native_anthropic_accepts_native_cacheable_blocks_only_on_native_layout(self, native_block):
        assert _is_eligible_cache_part(native_block, native_anthropic=True) is True
        assert _is_eligible_cache_part(native_block, native_anthropic=False) is False

    def test_find_cacheable_part_walks_backwards_to_last_eligible_part(self):
        first = {"type": "text", "text": "first"}
        second = {"type": "text", "text": "second"}
        parts = [
            first,
            second,
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}},
            {"type": "text", "text": "   \n"},
        ]
        assert _find_cacheable_part(parts, native_anthropic=False) is second
        assert _find_cacheable_part(parts, native_anthropic=True) is second
        assert _find_cacheable_part([], native_anthropic=False) is None
        assert _find_cacheable_part([first, "trailing raw"], native_anthropic=False) is None

    @pytest.mark.parametrize(
        "trailing_part",
        [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,xx"}},
            {"type": "audio_url", "audio_url": {"url": "data:audio/mpeg;base64,xx"}},
            {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
            {"type": "file", "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,xx"}},
            {"type": "text", "text": ""},
            {"type": "text", "text": "   \n\t "},
        ],
    )
    @pytest.mark.parametrize("native", [False, True])
    def test_multimodal_or_trailing_blank_marks_text_part_not_trailing_part(self, trailing_part, native):
        msg = {
            "role": "user",
            "content": [{"type": "text", "text": "Inspect this"}, copy.deepcopy(trailing_part)],
        }
        assert _can_carry_marker(msg, native_anthropic=native) is True
        _apply_cache_marker(msg, MARKER, native_anthropic=native)
        assert msg["content"][0]["cache_control"] == MARKER
        assert "cache_control" not in msg["content"][1]

    @pytest.mark.parametrize("native", [False, True])
    def test_skips_multiple_mixed_trailing_media_and_blank_parts(self, native):
        msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Analyze all attachments"},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,xx"}},
                {"type": "audio_url", "audio_url": {"url": "data:audio/mpeg;base64,xx"}},
                {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
                {"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,xx"}},
                {"type": "text", "text": ""},
                {"type": "text", "text": "  \t\n "},
            ],
        }
        assert _can_carry_marker(msg, native_anthropic=native) is True
        _apply_cache_marker(msg, MARKER, native_anthropic=native)
        assert msg["content"][0]["cache_control"] == MARKER
        for skipped in msg["content"][1:]:
            assert "cache_control" not in skipped

    @pytest.mark.parametrize(
        "uncacheable_content",
        [
            [{"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}],
            [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,xx"}}],
            [{"type": "audio_url", "audio_url": {"url": "data:audio/mpeg;base64,xx"}}],
            [{"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}],
            [{"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,xx"}}],
            [{"type": "text", "text": ""}],
            [{"type": "text", "text": "   \n\t"}],
            [{"type": "text", "text": ""}, {"type": "text", "text": "   "}],
            [{"type": "text", "text": "   "}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}],
        ],
    )
    @pytest.mark.parametrize("native", [False, True])
    def test_uncacheable_only_message_is_skipped_and_falls_back_to_earlier_message(
        self, uncacheable_content, native
    ):
        msgs = [
            {"role": "system", "content": "static prefix\nvolatile suffix"},
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "Reply 1"},
            {"role": "user", "content": "Turn 2"},
            {"role": "assistant", "content": "Reply 2"},
            {"role": "user", "content": copy.deepcopy(uncacheable_content)},
        ]
        before = copy.deepcopy(msgs)
        assert _can_carry_marker(msgs[-1], native_anthropic=native) is False

        result = apply_anthropic_cache_control(
            msgs,
            native_anthropic=native,
            static_system_prefix="static prefix",
        )

        # Caller input is never mutated.
        assert msgs == before
        # Uncacheable trailing message carries no marker at top level or on any part.
        assert "cache_control" not in result[-1]
        if isinstance(result[-1]["content"], list):
            for part in result[-1]["content"]:
                assert "cache_control" not in part
        # Breakpoint budget falls back cleanly to the two preceding eligible messages (Turn 2 & Reply 2).
        assert result[3]["content"][0]["cache_control"] == MARKER
        assert result[4]["content"][0]["cache_control"] == MARKER
        assert _count_cache_markers(result, []) == 4

    def test_multimodal_apply_does_not_mutate_caller_and_is_idempotent(self):
        cases = [
            [
                {"role": "system", "content": "System"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this screenshot?"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}},
                    ],
                },
            ],
            [
                {"role": "system", "content": "System"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Trailing blank text"},
                        {"type": "text", "text": ""},
                    ],
                },
            ],
            [
                {"role": "system", "content": "System"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Trailing whitespace text"},
                        {"type": "text", "text": "   \n"},
                    ],
                },
            ],
        ]
        for msgs in cases:
            before = copy.deepcopy(msgs)
            round1 = apply_anthropic_cache_control(msgs)
            assert msgs == before
            round2 = apply_anthropic_cache_control(copy.deepcopy(round1))
            assert round1 == round2
            assert round1[1]["content"][0]["cache_control"] == MARKER
            assert "cache_control" not in round1[1]["content"][1]

    def test_direct_native_tool_cache_plan_skips_media_only_user_tail(self):
        tools = _tool_heavy_native_tools()
        messages = _tool_heavy_native_history() + [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}]},
        ]
        before = copy.deepcopy(messages)

        plan = build_prompt_cache_plan(
            messages,
            tools,
            native_anthropic=True,
            static_system_prefix="stable prefix",
            direct_native_tool_cache=True,
        )

        assert messages == before
        assert "cache_control" not in plan.messages[-1]
        assert "cache_control" not in plan.messages[-1]["content"][0]
        assert _count_cache_markers(plan.messages, plan.tools) == 4

    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("tool_part_markers", [False, True])
    @pytest.mark.parametrize(
        "msg",
        [
            {"role": "user", "content": "hello"},
            {"role": "user", "content": ""},
            {"role": "user", "content": "   \n"},
            {"role": "user", "content": None},
            {"role": "user", "content": []},
            {"role": "user", "content": [{"type": "text", "text": "ok"}, {"type": "image_url", "image_url": {"url": "x"}}]},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]},
            {"role": "user", "content": [{"type": "text", "text": "   "}]},
            {"role": "user", "content": [{"type": "text", "text": "ok"}, "stray raw"]},
            {"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "x"}}]},
            {"role": "assistant", "content": None},
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": "   "},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {}}]},
            {"role": "tool", "content": "result"},
            {"role": "tool", "content": ""},
            {"role": "tool", "content": [{"type": "image_url", "image_url": {"url": "x"}}]},
        ],
    )
    def test_can_carry_marker_always_agrees_with_apply_cache_marker(self, msg, native, tool_part_markers):
        expected = _can_carry_marker(msg, native_anthropic=native, tool_part_markers=tool_part_markers)
        mutated = copy.deepcopy(msg)
        _apply_cache_marker(
            mutated,
            MARKER,
            native_anthropic=native,
            tool_part_markers=tool_part_markers,
        )
        content = mutated.get("content")
        placed = "cache_control" in mutated or (
            isinstance(content, list)
            and any(isinstance(part, dict) and "cache_control" in part for part in content)
        )
        assert placed is expected
