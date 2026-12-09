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
