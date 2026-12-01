"""Behavior contracts for request-local intent and tool routing."""

from __future__ import annotations

from agent.intent_router import (
    FAST_MAX_OUTPUT_TOKENS,
    LOOKUP_MAX_TOOL_ROUNDS,
    TIER_DEEP,
    TIER_FAST,
    TIER_LOOKUP,
    IntentRoute,
    clamp_output_tokens,
    classify_intent,
    is_bridge_noop,
    tools_for_route,
)


def _tool(name: str) -> dict:
    return {"type": "function", "function": {"name": name}}


def test_self_contained_turn_is_fast_and_toolless():
    route = classify_intent("What is 2 + 2?")

    assert route.tier == TIER_FAST
    assert route.max_output_tokens == FAST_MAX_OUTPUT_TOKENS
    assert tools_for_route([_tool("terminal")], route) == []


def test_named_file_lookup_has_only_file_tools_and_one_round():
    route = classify_intent("Please read config.yaml and tell me the value of x")

    assert route.tier == TIER_LOOKUP
    assert route.allowed_tool_names == frozenset({"read_file"})
    assert route.max_tool_rounds == LOOKUP_MAX_TOOL_ROUNDS
    assert [
        item["function"]["name"]
        for item in tools_for_route([_tool("read_file"), _tool("terminal"), _tool("web_search")], route)
    ] == ["read_file"]
    assert tools_for_route([_tool("read_file")], route, completed_tool_rounds=1) == []
    assert classify_intent("Please read README").tier == TIER_LOOKUP


def test_runtime_lookup_is_narrow_but_external_action_is_deep():
    assert classify_intent("Is port 443 listening?").tier == TIER_LOOKUP
    assert classify_intent("What time is it on this machine?").tier == TIER_LOOKUP
    assert classify_intent("What is the current version of Python?").tier == TIER_DEEP
    assert classify_intent("What version is installed on this machine?").tier == TIER_LOOKUP
    assert classify_intent("Deploy the service and verify it").tier == TIER_DEEP
    assert classify_intent("hello", force_deep=True).tier == TIER_DEEP


def test_remote_folder_and_vision_requests_keep_full_route():
    route = classify_intent(
        "There is a folder on the Mac called Next Cut on the desktop; identify the bottles in the photo and title them."
    )

    assert route.tier == TIER_DEEP
    assert route.label == "remote-or-vision-workflow"


def test_uncertain_or_mutating_requests_keep_full_route():
    assert classify_intent("Edit the repository to add a retry loop").tier == TIER_DEEP
    assert classify_intent("x" * 1201).tier == TIER_DEEP


def test_bridge_noop_requires_machine_context():
    assert is_bridge_noop("[ACK]", turn_author={"is_bot": True})
    assert is_bridge_noop("status", display_kind="internal_notification")
    assert not is_bridge_noop("status")
    assert not classify_intent("[ACK]").bridge_short_circuit


def test_output_cap_is_request_local_and_does_not_raise_small_caps():
    route = IntentRoute(TIER_FAST, "test", max_output_tokens=FAST_MAX_OUTPUT_TOKENS)
    payload = {
        "max_tokens": 1200,
        "extra_body": {"max_output_tokens": 900},
        "inferenceConfig": {"maxTokens": 700},
    }

    clamp_output_tokens(payload, route)

    assert payload["max_tokens"] == FAST_MAX_OUTPUT_TOKENS
    assert payload["extra_body"]["max_output_tokens"] == FAST_MAX_OUTPUT_TOKENS
    assert payload["inferenceConfig"]["maxTokens"] == FAST_MAX_OUTPUT_TOKENS


def test_deep_route_keeps_tool_registry():
    tools = [_tool("terminal"), _tool("write_file")]
    assert tools_for_route(tools, classify_intent("Run the tests and fix failures")) == tools
