"""Relocation of tool-result images for role-strict servers (user-only images).

Covers relocate_tool_images_for_role_strict_provider: part lists AND _multimodal
envelopes, insertion AFTER the whole tool block (never mid-block — pairing),
idempotence, and no-op for unmarked models.
"""
import pytest

from agent.context_compressor import relocate_tool_images_for_role_strict_provider as rel
from agent.message_sanitization import note_image_role_rejection

KEY = ("custom", "role-strict-test")
IMG = lambda b: {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}}


@pytest.fixture(autouse=True)
def _mark():
    import agent.message_sanitization as ms
    ms._IMAGE_ROLE_STRICT.add(KEY)
    yield
    ms._IMAGE_ROLE_STRICT.discard(KEY)


def _tool(cid, parts):
    return {"role": "tool", "tool_call_id": cid, "content": parts}


def test_part_list_run_moved_after_block():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
        _tool("a", [{"type": "text", "text": "shot"}, IMG("A")]),
        _tool("b", [{"type": "text", "text": "plain"}]),  # text sibling of a parallel batch
        {"role": "user", "content": "next"},
    ]
    assert rel(msgs, KEY) == 1
    roles = [m["role"] for m in msgs]
    assert roles == ["user", "assistant", "tool", "tool", "user", "user"]  # user AFTER the block
    assert msgs[3]["role"] == "tool" and msgs[3]["tool_call_id"] == "b"  # untouched sibling stays adjacent
    assert any(isinstance(p, dict) and p.get("type") == "image_url" for p in msgs[4]["content"])
    assert rel(msgs, KEY) == 0  # idempotent


def test_envelope_and_user_images_untouched():
    env = {"_multimodal": True, "text_summary": "s", "content": [{"type": "text", "text": "e"}, IMG("B")]}
    msgs = [_tool("c", env), {"role": "user", "content": [IMG("U")]}]
    assert rel(msgs, KEY) == 1
    assert msgs[0]["role"] == "tool"
    assert not (isinstance(msgs[0]["content"], list) and any(p.get("type") == "image_url" for p in msgs[0]["content"]))
    synthetic = [m for m in msgs if m["role"] == "user" and isinstance(m["content"], list) and isinstance(m["content"][0], dict) and m["content"][0].get("type") == "text"]
    assert len(synthetic) == 1 and sum(1 for p in synthetic[0]["content"] if isinstance(p, dict) and p.get("type") == "image_url") == 1
    assert msgs[-1] == {"role": "user", "content": [IMG("U")]}  # original user image byte-identical


def test_unmarked_model_noop():
    msgs = [_tool("d", [IMG("C")])]
    assert rel(msgs, ("custom", "other")) == 0
    assert msgs[0]["content"][0].get("type") == "image_url"
