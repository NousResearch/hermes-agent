"""User-facing reasoning extraction must not render opaque replay tokens."""

from types import SimpleNamespace

from agent.agent_runtime_helpers import extract_reasoning


def _message(**overrides):
    values = {
        "content": "Final answer",
        "reasoning": None,
        "reasoning_content": None,
        "reasoning_details": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_opaque_reasoning_fields_do_not_mask_readable_summary():
    opaque = "rt1.0.ABCDEFGHIJKLMNOP"
    message = _message(
        reasoning=opaque,
        reasoning_content=opaque,
        reasoning_details=[
            {"type": "reasoning.encrypted", "data": opaque},
            {"type": "reasoning.summary", "summary": "I checked the relevant constraints."},
        ],
    )

    assert extract_reasoning(None, message) == "I checked the relevant constraints."
    # Display extraction must not mutate replay state.
    assert message.reasoning == opaque
    assert message.reasoning_content == opaque
    assert message.reasoning_details[0]["data"] == opaque


def test_opaque_reasoning_only_is_not_displayed():
    opaque = "rt1.0.ABCDEFGHIJKLMNOP"
    message = _message(reasoning=opaque, reasoning_content=opaque)

    assert extract_reasoning(None, message) is None


def test_opaque_reasoning_details_are_not_displayed():
    message = _message(
        reasoning_details=[
            {"type": "reasoning.encrypted", "data": "rt1.0.ABCDEFGHIJKLMNOP"},
        ],
    )

    assert extract_reasoning(None, message) is None


def test_plaintext_reasoning_is_still_displayed():
    message = _message(reasoning="I should inspect the response shape first.")

    assert extract_reasoning(None, message) == "I should inspect the response shape first."


def test_reasoning_with_non_opaque_prefix_is_not_filtered():
    message = _message(reasoning="The token rt1.0 is mentioned as an example.")

    assert extract_reasoning(None, message) == "The token rt1.0 is mentioned as an example."


def test_serialized_reasoning_details_extracts_only_readable_fields():
    import json

    details = [
        {"type": "reasoning.summary", "summary": "Checked the response shape.", "signature": "sig-secret"},
        {"type": "redacted_thinking", "data": "encrypted-replay-payload"},
        {"type": "reasoning.text", "text": "The fields are consistent."},
    ]
    message = _message(reasoning_details=json.dumps(details))

    assert extract_reasoning(None, message) == (
        "Checked the response shape.\n\nThe fields are consistent."
    )
    assert message.reasoning_details == json.dumps(details)


def test_serialized_opaque_only_details_do_not_render_payload():
    import json

    details = [
        {"type": "redacted_thinking", "data": "encrypted-replay-payload"},
        {"type": "reasoning.encrypted", "data": "rt1.0.ABCDEFGHIJKLMNOP"},
    ]
    message = _message(reasoning_details=json.dumps(details))

    assert extract_reasoning(None, message) is None


def test_native_assistant_carrier_does_not_render_answer_or_signature_as_reasoning():
    import json

    carrier = [{
        "type": "provider.native_assistant",
        "messages": [{
            "content": [
                {"type": "thinking", "thinking": "", "signature": "opaque-signature"},
                {"type": "text", "text": "This is the public answer."},
            ],
        }],
        "projection": {"content": "This is the public answer.", "tool_calls": []},
    }]
    message = _message(reasoning_details=json.dumps(carrier))

    assert extract_reasoning(None, message) is None


def test_malformed_serialized_reasoning_details_are_not_rendered():
    message = _message(reasoning_details='[{"type":"thinking","thinking":"truncated"')

    assert extract_reasoning(None, message) is None


def test_plain_string_reasoning_details_remain_displayable():
    message = _message(reasoning_details="Readable persisted reasoning.")

    assert extract_reasoning(None, message) == "Readable persisted reasoning."

def test_nested_encrypted_carrier_fields_are_not_rendered():
    message = _message(
        reasoning_details=[
            {
                "type": "reasoning.encrypted",
                "thinking": "opaque-carrier-string",
                "data": "encrypted-replay-payload",
            },
        ],
    )

    assert extract_reasoning(None, message) is None
