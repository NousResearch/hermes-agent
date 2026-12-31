"""Free-text Other on ACP clarify form elicitation (#169076)."""
import json

from acp_adapter.elicitation import build_clarify_elicitation, elicited_answer


def _schema(prompt):
    return build_clarify_elicitation("session-1", prompt)["requestedSchema"]


def test_choices_offer_optional_other():
    schema = _schema({"question": "Pick", "choices": ["red", "green"]})
    assert schema["properties"]["answer"] == {"type": "string", "enum": ["red", "green"]}
    assert schema["properties"]["answer__other"]["type"] == "string"
    assert "other" not in schema["properties"]
    assert schema["required"] == []


def test_multi_select_choices_offer_optional_other():
    schema = _schema({"question": "Pick", "choices": ["red"], "multi_select": True})
    assert schema["properties"]["answer"] == {
        "type": "array", "items": {"type": "string", "enum": ["red"]}}
    assert "answer__other" in schema["properties"]
    assert schema["required"] == []


def test_free_text_question_keeps_required_answer():
    schema = _schema({"question": "Why?"})
    assert schema == {"type": "object", "properties": {"answer": {"type": "string"}},
                      "required": ["answer"]}


def test_other_text_wins_over_single_choice():
    response = {"action": "accept", "content": {"answer": "red", "answer__other": " purple "}}
    assert elicited_answer(response) == "purple"


def test_other_text_appends_to_multi_select():
    response = {"action": "accept", "content": {"answer": ["red"], "answer__other": "purple"}}
    assert json.loads(elicited_answer(response)) == ["red", "purple"]


def test_other_text_alone_answers_multi_select():
    response = {"action": "accept", "content": {"answer__other": "purple"}}
    assert elicited_answer(response) == "purple"


def test_accept_with_neither_field_is_skip():
    assert elicited_answer({"action": "accept", "content": {}}) == ""
    assert elicited_answer({"action": "accept", "content": {"answer__other": "  "}}) == ""
