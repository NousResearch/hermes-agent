"""ACP edit approval shows what a V4A patch will do to each file, and a stale approval never applies.

Builds on the single-file preview of #160088 (rakeshgangwar) and #92374 (ianovi)."""
import json

from acp_adapter.edit_approval import (
    build_acp_edit_tool_call, maybe_require_edit_approval, reset_edit_approval_requester,
    set_edit_approval_requester,
)
from tools.builtin.files.tool import patch_tool


def _rename_and_edit(tmp_path):
    (tmp_path / "old_name.py").write_text("def greet():\n    return 'hi'\n")
    (tmp_path / "main.py").write_text("from old_name import greet\nprint(greet())\n")
    return (
        "*** Begin Patch\n"
        f"*** Move File: {tmp_path / 'old_name.py'} -> {tmp_path / 'new_name.py'}\n"
        f"*** Update File: {tmp_path / 'main.py'}\n"
        "@@\n-from old_name import greet\n+from new_name import greet\n print(greet())\n"
        "*** End Patch"
    )


def _run(requester, patch_body):
    token = set_edit_approval_requester(requester)
    try:
        return maybe_require_edit_approval("patch", {"mode": "patch", "patch": patch_body})
    finally:
        reset_edit_approval_requester(token)


def test_multi_file_patch_previews_each_file_and_a_denial_touches_none(tmp_path):
    tmp_path = tmp_path / "ws"
    tmp_path.mkdir()
    patch_body = _rename_and_edit(tmp_path)
    seen = []
    denied = _run(lambda proposal: seen.append(proposal) or False, patch_body)

    assert "denied" in json.loads(denied)["error"]
    diffs = {d.path: (d.old_text, d.new_text) for d in build_acp_edit_tool_call(seen[0]).content}
    assert diffs == {
        str(tmp_path / "old_name.py"): ("def greet():\n    return 'hi'\n", ""),
        str(tmp_path / "new_name.py"): (None, "def greet():\n    return 'hi'\n"),
        str(tmp_path / "main.py"): ("from old_name import greet\nprint(greet())\n",
                                     "from new_name import greet\nprint(greet())\n"),
    }
    assert sorted(p.name for p in tmp_path.iterdir()) == ["main.py", "old_name.py"]
    assert (tmp_path / "main.py").read_text().startswith("from old_name")

    # A patch that will not apply keeps the exact raw patch as the card, as before.
    broken = patch_body.replace("-from old_name import greet", "-a line that is nowhere in main.py at all")
    _run(lambda proposal: seen.append(proposal) or False, broken)
    (only,) = build_acp_edit_tool_call(seen[-1]).content
    assert only.new_text == broken and only.old_text is None


def test_a_file_changed_after_the_preview_invalidates_the_approval(tmp_path):
    tmp_path = tmp_path / "ws"
    tmp_path.mkdir()
    patch_body = _rename_and_edit(tmp_path)

    def approve_after_the_user_edits(proposal):
        (tmp_path / "main.py").write_text("from old_name import greet\nprint(greet(), 'edited')\n")
        return True

    refused = _run(approve_after_the_user_edits, patch_body)

    assert refused is not None and "changed after" in json.loads(refused)["error"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["main.py", "old_name.py"]
    assert (tmp_path / "main.py").read_text().endswith("'edited')\n")
    # An unchanged workspace still applies the approved patch.
    (tmp_path / "main.py").write_text("from old_name import greet\nprint(greet())\n")
    assert _run(lambda proposal: True, patch_body) is None
    assert json.loads(patch_tool(mode="patch", patch=patch_body))["success"] is True
    assert (tmp_path / "new_name.py").exists() and "new_name" in (tmp_path / "main.py").read_text()
