"""ACP edit approval shows what a V4A patch will do to each file, and a stale approval never applies.

Builds on the single-file preview of #160088 (rakeshgangwar) and #92374 (ianovi)."""
import json

import pytest

from acp_adapter.edit_approval import (
    build_acp_edit_tool_call, edit_changes, maybe_require_edit_approval, reset_edit_approval_requester,
    set_edit_approval_requester,
)
from tools.builtin.files.tool import patch_tool


def _patch(*operations):
    return "\n".join(["*** Begin Patch", *operations, "*** End Patch"])


def _run(requester, patch_body):
    token = set_edit_approval_requester(requester)
    try:
        return maybe_require_edit_approval("patch", {"mode": "patch", "patch": patch_body})
    finally:
        reset_edit_approval_requester(token)


def _card(patch_body):
    """The diffs the editor is shown, ``path -> (before, after)``; the edit is then denied."""
    cards = []
    denied = _run(lambda p: cards.append(build_acp_edit_tool_call(p, edit_changes(p))) and False, patch_body)
    assert "denied" in json.loads(denied)["error"]
    return {diff.path: (diff.old_text, diff.new_text) for diff in cards[0].content}


@pytest.fixture
def ws(tmp_path):
    folder = tmp_path / "ws"
    folder.mkdir()
    (folder / "a.txt").write_text("same\n")
    (folder / "b.txt").write_text("old\n")
    return folder


def test_the_card_shows_each_file_or_the_exact_patch(ws):
    body = _patch(f"*** Move File: {ws / 'b.txt'} -> {ws / 'moved.txt'}",
                  f"*** Update File: {ws / 'a.txt'}", "@@", "-same", "+new")
    assert _card(body) == {
        str(ws / "b.txt"): ("old\n", ""),
        str(ws / "moved.txt"): (None, "old\n"),
        str(ws / "a.txt"): ("same\n", "new\n"),
    }
    assert (ws / "a.txt").read_text() == "same\n" and not (ws / "moved.txt").exists()

    # What the card cannot show truthfully keeps the exact patch: a patch that will not apply, a link, a
    # binary, and a file whose text would not fit the approval event.
    (ws / "link.txt").symlink_to("b.txt")
    (ws / "image.bin").write_bytes(b"\x89PNG\0")
    (ws / "big.txt").write_text("x" * 3_000_000)
    for unshown in (body.replace("-same", "-a line that is nowhere in a.txt at all"),
                    *(body.replace(str(ws / "b.txt"), str(ws / name)) for name in ("link.txt", "image.bin", "big.txt"))):
        ((_, raw),) = _card(unshown).values()
        assert raw == unshown


def test_a_file_edited_while_the_card_was_open_voids_the_approval(ws):
    """a.txt is deleted and added back with the same text, so no diff shows it; the user's newer edit of
    it would still be lost."""
    body = _patch(f"*** Delete File: {ws / 'a.txt'}", f"*** Add File: {ws / 'a.txt'}", "+same", "+",
                  f"*** Update File: {ws / 'b.txt'}", "@@", "-old", "+new")
    assert str(ws / "a.txt") not in _card(body)

    def approve_after_the_user_typed(_proposal):
        (ws / "a.txt").write_text("the user's newer text\n")
        return True

    refused = _run(approve_after_the_user_typed, body)
    assert refused is not None and "no longer applies" in json.loads(refused)["error"]
    assert (ws / "a.txt").read_text() == "the user's newer text\n" and (ws / "b.txt").read_text() == "old\n"
    assert _run(lambda _p: True, body) is None  # nobody typed: the approval applies

    # The same through a folder link that is pointed elsewhere meanwhile.
    (ws / "other").mkdir()
    (ws / "other" / "b.txt").write_text("old\n")
    (ws / "current").symlink_to(ws)

    def approve_after_the_link_moved(_proposal):
        (ws / "current").unlink()
        (ws / "current").symlink_to(ws / "other")
        return True

    through = _patch(f"*** Update File: {ws / 'current' / 'b.txt'}", "@@", "-old", "+new")
    assert "no longer applies" in json.loads(_run(approve_after_the_link_moved, through) or "{}").get("error", "")
