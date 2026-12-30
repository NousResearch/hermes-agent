"""Images in tool results reach every Bedrock Converse model that reads them, where that model accepts them;
a model that does not keeps the text (#55134, #117729)."""

import json

import pytest

from agent.bedrock_adapter import convert_messages_to_converse

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
PARTS = [{"type": "text", "text": "Loaded cat.png"}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}]


@pytest.fixture(autouse=True)
def _catalog(monkeypatch):
    """What the model catalog says, without a network fetch; the GPT and Nova Micro rows hold without it too."""
    known = {"meta.llama4-maverick-17b-instruct-v1:0": True, "deepseek.v3-v1:0": False}
    monkeypatch.setattr("agent.image_routing._VISION_PROBES", (("catalog", lambda provider, model, cfg: known.get(model)),))


def _turn(model, *results):
    calls = [{"id": f"t{i}", "type": "function", "function": {"name": "vision", "arguments": "{}"}} for i in range(len(results))]
    _, msgs = convert_messages_to_converse([
        {"role": "user", "content": "look"}, {"role": "assistant", "content": "", "tool_calls": calls},
        *({"role": "tool", "tool_call_id": f"t{i}", "content": c} for i, c in enumerate(results)),
    ], model=model)
    return msgs[-1]["content"]


@pytest.mark.parametrize("model, inside, beside", [
    ("global.anthropic.claude-opus-5-5", 2, 0), ("us.amazon.nova-pro-v1:0", 2, 0),
    ("us.openai.gpt-6.1-sol", 0, 2), ("us.meta.llama4-maverick-17b-instruct-v1:0", 0, 2),
    ("us.amazon.nova-micro-v1:0", 0, 0), ("deepseek.v3-v1:0", 0, 0),
])
def test_images_go_where_the_model_reads_them(model, inside, beside):
    content = _turn(model, PARTS, {"_multimodal": True, "content": PARTS, "text_summary": "a cat"})
    results = [b["toolResult"] for b in content if "toolResult" in b]
    # Converse wants every result of the turn together, first.
    assert [("toolResult" in b) for b in content] == [True, True] + [False] * beside
    assert sum("image" in b for r in results for b in r["content"]) == inside
    assert sum("image" in b for b in content) == beside
    assert all(r["content"][0] == {"text": "Loaded cat.png"} for r in results)
    assert PNG not in json.dumps(content, default=lambda raw: "<bytes>")  # never base64 as text


def test_an_image_without_text_keeps_its_summary_and_plain_data_is_unchanged():
    data = [{"type": "text", "value": 1}, {"row": 2}]
    content = _turn("deepseek.v3-v1:0", {"_multimodal": True, "content": PARTS[1:], "text_summary": "a cat"}, data)
    assert content[0]["toolResult"]["content"][0] == {"text": "a cat"}
    assert content[1]["toolResult"]["content"] == [{"text": json.dumps(data)}]


def test_the_main_models_vision_setting_does_not_speak_for_a_fallback(monkeypatch):
    config = {"model": {"provider": "bedrock", "default": "arn:custom-main", "supports_vision": True}}
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: config)
    assert sum("image" in b for b in _turn("arn:custom-main", PARTS)) == 1
    assert not any("image" in b for b in _turn("deepseek.v3-v1:0", PARTS))
