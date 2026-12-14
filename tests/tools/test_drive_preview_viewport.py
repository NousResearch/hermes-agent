"""``drive_preview`` action='viewport': a temporary CSS viewport for responsive checks.

The backend resolves presets and ``WxH`` sizes to numbers so the renderer only
ever receives a validated width/height (or a reset), through the real registry
dispatch the model's call takes.
"""

import json

import tools.drive_preview_tool  # registers drive_preview
from tools.registry import registry


def _dispatch(args):
    sent = []

    def callback(payload):
        sent.append(payload)
        return json.dumps({"success": True})

    result = json.loads(registry.dispatch("drive_preview", args, callback=callback))
    return result, sent


def test_presets_and_explicit_sizes_reach_the_renderer_as_numbers():
    result, sent = _dispatch({"action": "viewport", "size": "mobile"})
    assert result == {"success": True}
    assert sent == [{"action": "viewport", "width": 390, "height": 844, "label": "mobile"}]

    _, sent = _dispatch({"action": "viewport", "size": " 1024X768 "})
    assert sent == [{"action": "viewport", "width": 1024, "height": 768, "label": "1024x768"}]

    _, sent = _dispatch({"action": "viewport", "size": "reset"})
    assert sent == [{"action": "viewport", "reset": True}]


def test_bad_sizes_are_refused_before_the_bridge():
    for size in (None, "", "phone", "10x10", "99999x800", "390by844"):
        result, sent = _dispatch({"action": "viewport", "size": size})
        assert "size" in result["error"], size
        assert sent == [], size
