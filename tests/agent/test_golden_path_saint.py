"""Bounded golden-path pilot for Saint's bridge parsing failure."""

from __future__ import annotations

import json
from pathlib import Path

from agent.tool_guardrails import (
    BRIDGE_PARSE_ERROR_CALLS,
    ToolCallGuardrailConfig,
    ToolCallGuardrailController,
    bridge_parse_error_fingerprint,
)


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "fixtures" / "golden_paths" / "saint_parse_failure.json"


def _parse_error(offset: int) -> str:
    return json.dumps(
        {
            "error": (
                "That tool_call's calls is JSON text that couldn't be read "
                f"(Expecting ',' delimiter: line 1 column {offset} (char {offset - 1}))"
            )
        }
    )


def test_same_bridge_parse_failure_is_bounded_across_changed_offsets():
    scenario = json.loads(FIXTURE.read_text(encoding="utf-8"))
    args = scenario["payload"]["tool_call"]["args"]
    controller = ToolCallGuardrailController(
        ToolCallGuardrailConfig(
            bridge_parse_error_halt_after=scenario["expected"]["automated_recovery_attempts"]
        )
    )

    decisions = [
        controller.observe_blocked_call(
            "tool_call", args, _parse_error(offset), error_type="plugin_block"
        )
        for offset in scenario["provider_error"]["offsets"][:3]
    ]

    assert bridge_parse_error_fingerprint("tool_call", args=args) == BRIDGE_PARSE_ERROR_CALLS
    assert decisions[-1].action == "halt"
    assert decisions[-1].code == "repeated_bridge_parse_error_halt"
    assert controller.begin_turn(automated=True) is not None

    # A real successful recovery is a meaningful change and clears the fence.
    controller.after_call("work_start", {"title": "recovered"}, '{"ok":true}', failed=False)
    assert controller.begin_turn(automated=True) is None


def test_malformed_bridge_fixture_never_authorizes_dispatch():
    scenario = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert scenario["expected"]["dispatch"] is False
    assert scenario["expected"]["terminal_state"] == "halted"
