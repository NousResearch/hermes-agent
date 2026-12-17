"""``drive_preview`` action='viewport': a temporary CSS viewport for responsive checks.

Driven through the agent's real path for the tool (the inline executor a desktop
session dispatches it with) into the ``preview.act`` wire model, so an argument
the schema offers but the executor or the wire drops shows up here; the renderer
only ever receives validated numbers.
"""

import json
from types import SimpleNamespace

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from tools.drive_preview_tool import ACT_PREVIEW_SCHEMA
from tui_gateway.contracts.server_requests import PreviewActRequestParams


def _dispatch(args):
    sent = []

    def callback(payload):
        PreviewActRequestParams.model_validate({"session_id": "s1", **payload})  # the preview.act wire takes it
        sent.append(payload)
        return json.dumps({"success": True})

    agent = SimpleNamespace(session_id="s1", drive_preview_callback=callback)
    result = INLINE_TOOL_EXECUTORS["drive_preview"](agent, args, InlineToolContext(effective_task_id="t1"))
    return json.loads(result), sent


def test_presets_and_sizes_reach_the_renderer_as_numbers_and_bad_ones_do_not():
    assert _dispatch({"action": "viewport", "size": "mobile"})[1] == [
        {"action": "viewport", "width": 390, "height": 844, "label": "mobile"}]
    assert _dispatch({"action": "viewport", "size": " 1024X768 "})[1] == [
        {"action": "viewport", "width": 1024, "height": 768, "label": "1024x768"}]
    assert _dispatch({"action": "viewport", "size": "reset"})[1] == [{"action": "viewport", "reset": True}]
    assert _dispatch({"action": "viewport", "size": "mobile@3"})[1] == [
        {"action": "viewport", "width": 390, "height": 844, "label": "mobile", "scale": 3.0}]
    assert _dispatch({"action": "viewport", "size": "1440x900@2x"})[1] == [
        {"action": "viewport", "width": 1440, "height": 900, "label": "1440x900", "scale": 2.0}]

    for size in ("", "phone", "phone@2", "10x10", "99999x800", "390by844", "mobile@9", "mobile@0", 123, None, ["mobile"]):
        result, sent = _dispatch({"action": "viewport", "size": size})
        assert "size" in result["error"], size
        assert sent == [], size


def test_every_schema_parameter_reaches_the_renderer():
    """No drive_preview parameter is advertised to the model and then dropped on the way."""
    sample = {"ref": "btn-x", "selector": "#x", "text": "hi", "submit": True, "key": "Enter",
              "allow_shortcut": True, "amount": 40, "to": "top", "max": 5, "full": True}
    advertised = set(ACT_PREVIEW_SCHEMA["parameters"]["properties"]) - {"action", "size"}
    assert advertised == set(sample)

    _, sent = _dispatch({"action": "scroll", **sample})
    assert sent and {k: sent[0].get(k) for k in sample} == sample
