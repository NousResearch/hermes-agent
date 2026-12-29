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

from agent.compaction.media import _retire_stale_tool_result_images, _strip_historical_media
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


class _Claude(_Agent):
    provider, model = "nous", "anthropic/claude-opus-5.6"


def _request(history, agent=None):
    request, _ = build_api_messages(
        agent or _Claude(), history, current_turn_user_idx=len(history) - 1,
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


def test_compaction_retires_tool_images_of_a_rebuilt_history():
    """Rebuilt rows are text until the request is built: compaction must still count and drop their images,
    or every one in the kept tail is re-sent and the compacted request stays over its trigger."""
    _config()
    history = [{"role": "user", "content": "Check these labels"}]
    for i in range(6):
        _, hint = retain_tool_image("data:image/png;base64," + base64.b64encode(_png(i)).decode())
        call = {"id": f"c{i}", "type": "function", "function": {"name": "vision_analyze", "arguments": "{}"}}
        history += [{"role": "assistant", "content": f"label {i}", "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": f"c{i}", "content": f"{hint}\n[screenshot]"}]
    history.append({"role": "user", "content": "and now?"})
    assert json.dumps(_request(history)).count("base64,") == 6

    assert _retire_stale_tool_result_images(history, keep_newest=3) == 3
    assert json.dumps(_request(history)).count("base64,") == 3
    kept = _strip_historical_media(history)
    assert json.dumps(_request(kept)).count("base64,") == 1
    assert "base64," in json.dumps(_request(kept)[-2])  # the newest one


def test_no_tool_image_goes_to_a_route_that_refuses_them():
    """Xiaomi takes images from the user but not in tool results; any route can say so mid-session."""
    _config()
    _, hint = retain_tool_image("data:image/png;base64," + base64.b64encode(_png(3)).decode())
    history = [{"role": "user", "content": "look"},
               {"role": "assistant", "content": "", "tool_calls": [
                   {"id": "c", "type": "function", "function": {"name": "vision_analyze", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "c", "content": f"{hint}\n[screenshot]"},
               {"role": "user", "content": "and now?"}]
    xiaomi, refused = _Claude(), _Claude()
    xiaomi.provider, xiaomi.model = "xiaomi", "mimo-v2.5"
    refused._no_list_tool_content_models = {(refused.provider, refused.model)}

    assert "base64," in json.dumps(_request(history))
    assert "base64," not in json.dumps(_request(history, xiaomi))
    assert "base64," not in json.dumps(_request(history, refused))


def test_a_changed_kept_copy_never_reaches_the_model():
    url = "data:image/png;base64," + base64.b64encode(_png(4)).decode()
    _, hint = retain_tool_image(url)
    Path(hint.removeprefix("[Image attached at: ").removesuffix("]")).write_bytes(_png(5))

    assert retain_tool_image(url) == (url, None)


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
