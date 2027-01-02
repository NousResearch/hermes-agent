"""Tests for the GUI-surface ``drive_preview`` tool."""

import json

from tools import drive_preview_tool as ap




def test_requires_callback():
    """Outside the desktop GUI there is no bridge — a clear error, no crash."""
    result = json.loads(ap.drive_preview_tool(action="elements", callback=None))
    assert "desktop" in result["error"]


def test_rejects_an_unknown_action():
    result = json.loads(ap.drive_preview_tool(action="teleport", callback=lambda _p: "{}"))
    assert "action must be one of" in result["error"]


def test_interaction_verbs_need_a_target():
    """A click with nowhere to land is a mistake worth naming before the bridge."""
    for verb in ("click", "type", "press"):
        result = json.loads(ap.drive_preview_tool(action=verb, text="x", key="Enter", callback=lambda _p: "{}"))
        assert "ref" in result["error"], verb


def test_type_needs_text_and_press_needs_a_key():
    calls = []

    def cb(payload):
        calls.append(payload)
        return json.dumps({"success": True})

    assert "text" in json.loads(ap.drive_preview_tool(action="type", ref="@e1", callback=cb))["error"]
    assert "key" in json.loads(ap.drive_preview_tool(action="press", ref="@e1", callback=cb))["error"]
    assert calls == []


def test_typing_an_empty_string_is_allowed():
    """Clearing a field is a real intent — only a missing `text` is an error."""
    seen = {}
    ap.drive_preview_tool(action="type", ref="@e1", text="", callback=lambda p: seen.update(p) or "{}")

    assert seen["text"] == ""


def test_scroll_needs_no_target_and_validates_its_destination():
    seen = {}

    def cb(payload):
        seen.clear()
        seen.update(payload)
        return json.dumps({"success": True})

    ap.drive_preview_tool(action="scroll", callback=cb)
    assert seen == {"action": "scroll"}

    result = json.loads(ap.drive_preview_tool(action="scroll", to="sideways", callback=cb))
    assert "to must be one of" in result["error"]


def test_payload_forwards_only_what_was_given():
    seen = {}
    ap.drive_preview_tool(
        action="type",
        ref="inp-password",
        text="hunter2",
        submit=True,
        callback=lambda p: seen.update(p) or json.dumps({"success": True}),
    )

    assert seen == {"action": "type", "ref": "inp-password", "text": "hunter2", "submit": True}




def test_numeric_arguments_are_validated():
    result = json.loads(ap.drive_preview_tool(action="scroll", amount="lots", callback=lambda _p: "{}"))
    assert "integers" in result["error"]


def test_passes_the_renderer_answer_through():
    payload = {
        "success": True,
        "acted": 'clicked button "Sign in"',
        "url": "https://example.com/app",
        "elements": [{"ref": "@e1", "role": "button", "label": "Log out", "selector": "#out"}],
    }
    result = json.loads(ap.drive_preview_tool(action="click", ref="@e2", callback=lambda _p: json.dumps(payload)))

    assert result == payload


def test_wraps_non_json_text():
    result = json.loads(ap.drive_preview_tool(action="elements", callback=lambda _p: "plain words"))
    assert result == {"text": "plain words"}


def test_callback_failure_is_reported():
    def _boom(_payload):
        raise RuntimeError("renderer went away")

    result = json.loads(ap.drive_preview_tool(action="elements", callback=_boom))
    assert "renderer went away" in result["error"]


def test_empty_answer_distinguishes_no_tab_from_a_stale_app():
    """An empty bridge answer used to be one merged "timed out, or no window
    answered" string that blamed a closed tab even when the pane was open on an
    app older than this backend (#94272): the two cases need different next
    steps (open a tab vs update the app)."""
    result = json.loads(ap.drive_preview_tool(action="elements", callback=lambda _p: ""))

    assert "no preview tab is open" in result["error"]
    assert "older than this backend" in result["error"]


def test_upload_sends_the_file_as_base64(tmp_path):
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4")
    seen = {}
    result = json.loads(
        ap.drive_preview_tool(
            action="upload",
            selector=".ashby-application-form-input-file",
            path=str(resume),
            callback=lambda p: seen.update(p) or json.dumps({"success": True}),
        )
    )

    assert result == {"success": True}
    assert seen["action"] == "upload"
    assert seen["selector"] == ".ashby-application-form-input-file"
    assert seen["file"] == {"name": "resume.pdf", "type": "application/pdf", "b64": "JVBERi0xLjQ="}


def test_upload_overrides_name_and_type(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("hi")
    seen = {}
    ap.drive_preview_tool(
        action="upload", path=str(notes), filename="resume.pdf", mime="application/pdf",
        callback=lambda p: seen.update(p) or "{}",
    )

    assert seen["file"]["name"] == "resume.pdf"
    assert seen["file"]["type"] == "application/pdf"


def test_upload_needs_a_readable_file(tmp_path):
    calls = []

    def cb(payload):
        calls.append(payload)
        return "{}"

    assert "needs path" in json.loads(ap.drive_preview_tool(action="upload", callback=cb))["error"]
    assert "cannot read" in json.loads(ap.drive_preview_tool(action="upload", path=str(tmp_path / "missing.pdf"), callback=cb))["error"]
    assert "is not a file" in json.loads(ap.drive_preview_tool(action="upload", path=str(tmp_path), callback=cb))["error"]
    assert calls == []

    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    assert "is empty" in json.loads(ap.drive_preview_tool(action="upload", path=str(empty), callback=cb))["error"]
    assert calls == []


def test_every_schema_argument_reaches_the_app():
    """The agent's own dispatch lists the arguments it passes on by hand; one missing there is dropped in
    silence and the tool answers as if it was never given (#97115)."""
    from types import SimpleNamespace

    from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext

    sample = {"string": "x", "boolean": True, "integer": 7}
    properties = ap.ACT_PREVIEW_SCHEMA["parameters"]["properties"]
    args = {name: (spec.get("enum") or [sample[spec["type"]]])[0] for name, spec in properties.items()}
    seen = {}
    agent = SimpleNamespace(drive_preview_callback=lambda payload: seen.update(payload) or "{}")
    INLINE_TOOL_EXECUTORS["drive_preview"](agent, args, InlineToolContext(effective_task_id="t", tool_call_id="c"))

    assert seen == args
    assert args["action"] == "elements"
    assert "file" not in seen


def test_errors_name_the_tool_that_opens_a_page():
    from gateway import local_desktop_ui
    from tools.annotate_preview_tool import annotate_preview_tool
    from tools.read_preview_tool import read_preview_tool
    from tui_gateway import server

    def silent(*_args, **_kwargs):
        return ""

    for error in (
        ap.drive_preview_tool(action="elements", callback=silent), annotate_preview_tool(action="clear", callback=silent),
        read_preview_tool(callback=silent), server._PREVIEW_ACTION_BRIDGE_UNAVAILABLE,
        local_desktop_ui._PREVIEW_ACTION_BRIDGE_UNAVAILABLE,
    ):
        assert "desktop_preview" in error and "open_preview" not in error
