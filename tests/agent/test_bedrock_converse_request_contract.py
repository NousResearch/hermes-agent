"""Contract: every request the Bedrock adapter builds is one Converse accepts.

Converse revalidates the whole history on every request, so one malformed block recorded in a past turn
fails every later request of the session with a 400, and every retry fails the same way. The request
``build_converse_kwargs`` builds goes through botocore's own rest-json serializer, then the loopback fake's
validators judge the wire body (``tests/fakes/providers/bedrock_converse.py``): the service model's types,
unions, patterns, lengths and enums, and the conversation rules the model cannot express (user turn first,
roles alternate, no blank text, every toolUse answered by the next turn's toolResult).

Regressions for #9486 / #39829 (blank text blocks), #55092 (empty tool result), #33317 (image bytes),
#115865 (reasoning union) and #90008 (replayed ``toolUse.name``, on every replay carrier).
"""

from __future__ import annotations

import base64
import json

import pytest

pytest.importorskip("botocore.session", reason="botocore (bedrock extra) required")

import botocore.session
from botocore.serialize import create_serializer
from hypothesis import given
from hypothesis import strategies as st

from agent.bedrock_adapter import build_converse_kwargs
from tests.fakes.providers import bedrock_converse as fake

CLAUDE = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
GLM = "zai.glm-4.7-flash"
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file", "parameters": {"type": "object", "properties": {}}}}]
_SERIALIZER = create_serializer("rest-json", include_validation=False)
_CONVERSE = botocore.session.get_session().get_service_model("bedrock-runtime").operation_model("Converse")


def wire_body(kwargs: dict) -> dict:
    """The JSON body boto3 would send for these ``converse()`` kwargs (``modelId`` travels in the URI)."""
    return json.loads(_SERIALIZER.serialize_to_request(kwargs, _CONVERSE)["body"])


def rejection(messages: list[dict], *, model: str = CLAUDE, signatures: dict[str, str] | None = None) -> str | None:
    """The ValidationException text Converse would answer this history with, or None when it is accepted."""
    body = wire_body(build_converse_kwargs(model=model, messages=messages, tools=TOOLS))
    try:
        fake.validate_shape("Converse", model, body)
        fake.validate_conversation(body, signatures or {}, set())
    except fake.Rejection as exc:
        return exc.message
    return None


def _call(call_id: str, name, arguments: str = "{}") -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _tool_round(name, carrier: str) -> list[dict]:
    """A past tool round whose recorded name is ``name``, replayed from ``carrier``, then a plain ``hi``."""
    assistant: dict = {"role": "assistant", "content": "", "tool_calls": [_call("t1", name)]}
    if carrier == "bedrock_content_blocks":
        assistant[carrier] = [{"toolUse": {"toolUseId": "t1", "name": name, "input": {}}}]
    elif carrier == "anthropic_content_blocks":
        assistant[carrier] = [{"type": "tool_use", "id": "t1", "name": name, "input": {}}]
    return [{"role": "user", "content": "go"}, assistant,
            {"role": "tool", "tool_call_id": "t1", "content": "ok"}, {"role": "user", "content": "hi"}]


@pytest.mark.parametrize("carrier", ["tool_calls", "bedrock_content_blocks", "anthropic_content_blocks"])
@pytest.mark.parametrize("name", ["brain</arg_value>", "x" * 80, "", "read.file"])
def test_replayed_tool_name_is_accepted_on_every_carrier(carrier, name):
    """#90008: a recorded name outside ``[a-zA-Z0-9_-]{1,64}`` must not 400 the rest of the session, whichever
    carrier the assistant turn is replayed from (the anthropic sidecar is what a Claude turn made on the
    AnthropicBedrock wire replays from after the stream-denied fallback to Converse)."""
    assert rejection(_tool_round(name, carrier)) is None


_U = {"role": "user", "content": "hi"}


@pytest.mark.parametrize("messages", [
    pytest.param([{"role": "user", "content": ""}], id="empty-user"),
    pytest.param([{"role": "user", "content": "\n\t "}], id="whitespace-user"),
    pytest.param([{"role": "user", "content": [{"type": "text", "text": ""}, {"type": "text", "text": " "}]}],
                 id="blank-user-parts"),
    pytest.param([_U, {"role": "assistant", "content": ""}, _U], id="empty-assistant"),
    pytest.param([{"role": "assistant", "content": "resumed"}, _U], id="assistant-first-pad-39829"),
    pytest.param([_U, {"role": "assistant", "content": None, "tool_calls": [_call("t1", "read_file")]},
                  {"role": "tool", "tool_call_id": "t1", "content": ""}], id="empty-tool-result-55092"),
    pytest.param([_U, {"role": "assistant", "content": None, "tool_calls": [_call("t1", "read_file")]},
                  {"role": "tool", "tool_call_id": "t1", "content": " \n"}], id="whitespace-tool-result"),
])
@pytest.mark.parametrize("model", [CLAUDE, GLM])
def test_no_blank_text_block_reaches_the_wire(messages, model):
    """#9486 / #39829 / #55092: Converse rejects empty and whitespace-only text blocks, including the
    placeholder turns the adapter pads the history with."""
    assert rejection(messages, model=model) is None


@pytest.mark.parametrize("messages", [
    pytest.param([_U, _U], id="two-users"),
    pytest.param([_U, {"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}, _U],
                 id="two-assistants"),
    pytest.param([_U, {"role": "assistant", "content": "trailing"}], id="assistant-last"),
    pytest.param([_U, {"role": "assistant", "content": None, "tool_calls": [_call("a", "read_file"), _call("b", "x")]},
                  {"role": "tool", "tool_call_id": "a", "content": "1"},
                  {"role": "tool", "tool_call_id": "b", "content": "2"}, _U], id="parallel-results-then-user"),
])
def test_roles_alternate_from_a_user_turn_to_a_user_turn(messages):
    """Converse needs a user turn first, strict alternation, and (no prefill) a user turn last; parallel
    tool results answer their toolUse blocks from ONE user turn."""
    assert rejection(messages) is None


def test_image_data_url_reaches_the_wire_as_its_own_bytes():
    """#33317: the image goes out as raw bytes that boto3 base64-encodes once; passing the data-URL string
    through double-encodes it and Bedrock cannot read the image."""
    png = b"\x89PNG\r\n\x1a\n" + bytes(range(32))
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    messages = [{"role": "user", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": url}}]}]
    body = wire_body(build_converse_kwargs(model=CLAUDE, messages=messages, tools=TOOLS))

    image = body["messages"][0]["content"][1]["image"]
    assert (image["format"], base64.b64decode(image["source"]["bytes"])) == ("png", png)
    assert rejection(messages) is None


def test_reasoning_text_and_redacted_content_go_out_as_separate_union_members():
    """#115865: ``ReasoningContentBlock`` is a tagged union, so a captured turn holding both readable and
    redacted reasoning replays as two blocks, the signature and the redacted bytes unmodified. Acceptance
    alone also passes when a reasoning block is dropped, so the wire content is asserted first."""
    captured = {"text": "think", "signature": "sig-1", "redactedContentBase64": base64.b64encode(b"sealed").decode()}
    messages = [_U, {"role": "assistant", "content": "ok",
                     "bedrock_content_blocks": [{"reasoningContent": captured}, {"text": "ok"}]}, _U]
    body = wire_body(build_converse_kwargs(model=CLAUDE, messages=messages, tools=TOOLS))

    assistant = body["messages"][1]
    assert assistant["role"] == "assistant"
    reasoning = [block["reasoningContent"] for block in assistant["content"] if "reasoningContent" in block]
    assert reasoning == [
        {"reasoningText": {"text": "think", "signature": "sig-1"}},
        {"redactedContent": base64.b64encode(b"sealed").decode()},  # a blob travels base64-encoded
    ]
    assert rejection(messages, signatures={"think": "sig-1"}) is None


_ANY_TEXT = st.one_of(st.none(), st.text(max_size=6), st.sampled_from(["", " ", "\n\t"]))
_ANY_NAME = st.one_of(st.none(), st.text(max_size=80), st.sampled_from(["brain</arg_value>", "a.b", "-", "ok_name"]))


@st.composite
def openai_history(draw) -> list[dict]:
    """Histories as the agent records them: any order of user, assistant, system and complete tool rounds,
    with any text (blank included) and any recorded tool name."""
    units = draw(st.lists(st.sampled_from(["user", "assistant", "system", "tools"]), min_size=1, max_size=8))
    messages: list[dict] = []
    for unit in units + ([] if set(units) - {"system"} else ["user"]):
        if unit == "tools":
            names = draw(st.lists(_ANY_NAME, min_size=1, max_size=3))
            ids = [f"call_{len(messages)}_{i}" for i in range(len(names))]
            messages.append({"role": "assistant", "content": draw(_ANY_TEXT),
                             "tool_calls": [_call(i, n) for i, n in zip(ids, names)]})
            messages += [{"role": "tool", "tool_call_id": i, "content": draw(_ANY_TEXT) or ""} for i in ids]
        else:
            content = draw(st.one_of(_ANY_TEXT, st.lists(st.builds(lambda t: {"type": "text", "text": t}, _ANY_TEXT),
                                                          max_size=3))) if unit == "user" else draw(_ANY_TEXT)
            messages.append({"role": unit, "content": content})
    return messages


@given(messages=openai_history(), model=st.sampled_from([CLAUDE, GLM]))
def test_any_recorded_history_builds_a_request_converse_accepts(messages, model):
    """The rules above hold together, for any mix of turns, blank text and recorded tool names."""
    assert rejection(messages, model=model) is None
