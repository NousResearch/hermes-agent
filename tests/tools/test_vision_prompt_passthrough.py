"""vision_analyze legacy path: the caller's question must reach the aux VLM verbatim.

A small local VLM sent "Fully describe and explain everything about this image" invents app
names and panel labels it cannot read; sent the bare question it answers from what is visible.
A missing or blank question still gets a short default, because the aux model needs a request.
"""

import json
from unittest.mock import AsyncMock, patch

import pytest

from tools.vision_tools import _handle_vision_analyze


@pytest.mark.asyncio
async def test_question_reaches_aux_model_without_verbose_wrapper():
    q = "What software window is shown in this screenshot and what is in the 3D viewport?"
    with patch("tools.vision_tools.vision_analyze_tool", new_callable=AsyncMock) as mock_tool, \
            patch("tools.vision_tools._should_use_native_vision_fast_path", return_value=False):
        mock_tool.return_value = json.dumps({"result": "ok"})
        await _handle_vision_analyze({"image_url": "/tmp/does-not-matter.png", "question": q})
        sent = mock_tool.call_args[0][1]
    assert sent == q, f"vision prompt was rewritten before reaching the aux model: {sent!r}"


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [
    {"image_url": "/tmp/does-not-matter.png"},  # question omitted (self-checked arg)
    {"image_url": "/tmp/does-not-matter.png", "question": ""},
    {"image_url": "/tmp/does-not-matter.png", "question": "    "},
])
async def test_blank_question_falls_back_to_short_default(args):
    with patch("tools.vision_tools.vision_analyze_tool", new_callable=AsyncMock) as mock_tool, \
            patch("tools.vision_tools._should_use_native_vision_fast_path", return_value=False):
        mock_tool.return_value = json.dumps({"result": "ok"})
        await _handle_vision_analyze(args)
        sent = mock_tool.call_args[0][1]
    assert sent.strip(), "aux model was sent an image with no instruction text"
    assert sent == "Describe this image."
