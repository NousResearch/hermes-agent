"""Native tool images (``vision_analyze``, a browser screenshot) are re-sent on turns rebuilt from the
session DB (#142288): the DB keeps the tool row as text, so without the kept copy the next turn's
request differs from the first image on and the prompt cache misses from there."""

import asyncio
import base64
import io
import json
import os
import time
from pathlib import Path

import pytest
from PIL import Image

from agent.image_replay import retain_tool_image
from agent.provider_media import MEDIA_CACHE_MAX_AGE_HOURS
from agent.tool_dispatch_helpers import make_tool_result_message
from agent.turn_context import build_api_messages
from gateway.session_ingress_media import sweep_settled_media
from hermes_constants import get_hermes_home
from session_rules.turns import _durable_content
from tests.agent.test_image_replay import _Agent, _config
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tools.browser_use_cli import _native_screenshot_result
from tools.vision_tools import _vision_analyze_native


def _png(shade):
    out = io.BytesIO()
    Image.new("RGB", (8, 8), (shade, 40, 90)).save(out, "PNG")
    return out.getvalue()


def _vision_analyze(image):
    return "vision_analyze", asyncio.run(_vision_analyze_native(str(image), "What is on this label?"))


def _browser_screenshot(image):
    return "browser_exec", _native_screenshot_result({"success": True, "output": "captured"}, str(image))


def _request(history):
    request, _ = build_api_messages(
        _Agent(), history, current_turn_user_idx=len(history) - 1,
        ext_prefetch_cache="", plugin_user_context="", active_system_prompt="")
    return [(m["role"], m["content"]) for m in request]


@pytest.mark.parametrize("call_tool", [_vision_analyze, _browser_screenshot])
def test_next_turn_repeats_every_tool_image_byte_identical(tmp_path, monkeypatch, call_tool):
    _config()  # the default window of 3 is for the user's own images
    monkeypatch.setattr("tools.vision_tools._should_use_native_vision_fast_path", lambda: True)
    live = [{"role": "user", "content": "Check these labels", "timestamp": 1000.0}]
    for i in range(12):
        image = tmp_path / f"label{i}.png"
        image.write_bytes(_png(i))
        tool, envelope = call_tool(image)
        call = {"id": f"call_{i}", "type": "function", "function": {"name": tool, "arguments": "{}"}}
        live += [{"role": "assistant", "content": f"label {i}", "tool_calls": [call], "timestamp": 1001.0 + i},
                 {**make_tool_result_message(tool, envelope["content"], call["id"]), "timestamp": 1001.5 + i}]
    db = storage_handle(tmp_path)
    seed_session(db, "s", "telegram")
    for row in live:
        keys = ("role", "tool_calls", "tool_call_id", "tool_name", "timestamp")
        seed_messages(db, "s", {**{k: row[k] for k in keys if k in row}, "content": _durable_content(row["content"])})
    follow_up = [{"role": "user", "content": "and the expiry dates?"}]

    assert json.dumps(_request(live + follow_up)).count("base64,") == 12
    assert _request(conversation(db, "s") + follow_up) == _request(live + follow_up)


def test_kept_tool_images_leave_at_the_media_cache_age():
    def kept(shade):
        _, hint = retain_tool_image("data:image/png;base64," + base64.b64encode(_png(shade)).decode())
        return Path(hint.removeprefix("[Image attached at: ").removesuffix("]"))

    old, fresh = kept(1), kept(2)
    aged = time.time() - MEDIA_CACHE_MAX_AGE_HOURS * 3600 - 60
    os.utime(old, (aged, aged))
    db = storage_handle(get_hermes_home())  # the sweep only empties its own profile's store
    seed_session(db, "s", "telegram")
    seed_messages(db, "s", {"role": "tool", "content": f"[Image attached at: {old}]\n[screenshot]", "tool_call_id": "c"})

    assert sweep_settled_media(db) == 1
    assert not old.exists() and fresh.exists()
