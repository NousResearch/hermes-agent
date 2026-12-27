"""Codex ``apply_patch`` lines the V4A parser must read the way Codex-trained models mean them."""

import json

import pytest

from acp_adapter.edit_approval import build_edit_proposal, should_auto_approve_edit
from agent.tool_dispatch_helpers import _extract_file_mutation_targets
from tools.builtin.files.tool import patch_tool

_CLASSES = "class Reader:\n    x = 1\n\n\nclass Writer:\n    y = 2\n"


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Send one V4A body, with ``@D@`` naming the workspace, through the real ``patch`` tool."""
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))

    def _run(body: str) -> dict:
        body = body.replace("@D@", str(tmp_path))
        return json.loads(patch_tool(patch=f"*** Begin Patch\n{body}\n*** End Patch", task_id=str(tmp_path)))
    return _run


@pytest.mark.parametrize("anchor", ["@@ class Reader:", "@@ class Reader: @@"])
def test_an_anchor_places_added_lines_under_it_or_is_named_when_missing(run, tmp_path, anchor):
    target = tmp_path / "io.py"
    target.write_text(_CLASSES)
    missing = run(f"*** Update File: @D@/io.py\n{anchor.replace('Reader', 'Nope')}\n+    z = 3")
    assert "'class Nope:' not found" in missing["error"]
    assert target.read_text() == _CLASSES

    assert not run(f"*** Update File: @D@/io.py\n{anchor}\n+    z = 3").get("error")
    assert target.read_text() == _CLASSES.replace("class Reader:\n", "class Reader:\n    z = 3\n")


def test_a_bare_anchor_still_appends_at_the_end(run, tmp_path):
    (tmp_path / "io.py").write_text(_CLASSES)
    assert not run("*** Update File: @D@/io.py\n@@ \n+    z = 3").get("error")
    assert (tmp_path / "io.py").read_text() == _CLASSES + "    z = 3\n"


def test_end_of_file_marker_is_not_hunk_content(run, tmp_path):
    (tmp_path / "f.txt").write_text("x = 1\ny = 2\n")
    result = run("*** Update File: @D@/f.txt\n@@\n x = 1\n-y = 2\n+y = 3\n*** End of File")
    assert not result.get("error"), result
    assert (tmp_path / "f.txt").read_text() == "x = 1\ny = 3\n"


@pytest.mark.parametrize("body", [
    "*** Move to: @D@/b.txt\n*** Update File: @D@/a.txt\n@@\n-x\n+z",
    "*** Delete File: @D@/a.txt\n*** Move to: @D@/b.txt",
    "*** Update File: @D@/a.txt\n*** Move to: @D@/b.txt",
], ids=["before-any-header", "after-delete", "rename-only"])
def test_a_move_to_line_that_cannot_be_honoured_is_refused_with_the_form_to_use(run, tmp_path, body):
    (tmp_path / "a.txt").write_text("x\n")
    assert "*** Move File: " in run(body)["error"]
    assert (tmp_path / "a.txt").read_text() == "x\n" and not (tmp_path / "b.txt").exists()


def test_marker_text_inside_content_is_untouched(run, tmp_path):
    assert not run("*** Add File: @D@/n.md\n+*** End of File\n+*** Move to: elsewhere").get("error")
    assert (tmp_path / "n.md").read_text() == "*** End of File\n*** Move to: elsewhere"


_RENAME = "*** Update File: @D@/a.txt\n*** Move to: {dst}\n@@\n-x\n+z"


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf-body", "crlf-body"])
def test_move_to_under_an_update_edits_and_renames(run, tmp_path, newline):
    (tmp_path / "a.txt").write_text("x\n")
    (tmp_path / "c.txt").write_text("x\n")
    body = _RENAME.format(dst="@D@/sub/b.txt") + "\n*** Update File: @D@/c.txt\n@@\n-x\n+y"
    result = run(body.replace("\n", newline))
    assert not result.get("error"), result
    assert not (tmp_path / "a.txt").exists()
    assert (tmp_path / "sub/b.txt").read_text() == "z\n" and (tmp_path / "c.txt").read_text() == "y\n"


@pytest.mark.parametrize("dst", ["@D@/taken.txt", "@D@/../out.txt", "~/.ssh/id_ed25519"])
def test_move_to_meets_the_same_refusals_as_move_file_and_edits_nothing(run, tmp_path, dst):
    (tmp_path / "a.txt").write_text("x\n")
    (tmp_path / "taken.txt").write_text("keep\n")
    move_file = run("*** Update File: @D@/a.txt\n@@\n-x\n+z\n*** Move File: @D@/a.txt -> " + dst)
    assert run(_RENAME.format(dst=dst))["error"] == move_file["error"]
    assert (tmp_path / "a.txt").read_text() == "x\n" and (tmp_path / "taken.txt").read_text() == "keep\n"


def test_move_to_destination_is_seen_by_edit_approval_and_overlap_checks(tmp_path):
    args = {"patch": _RENAME.format(dst="@D@/.env").replace("@D@", str(tmp_path))}
    assert not should_auto_approve_edit(build_edit_proposal("patch", args), "session", str(tmp_path))
    assert str(tmp_path / ".env") in _extract_file_mutation_targets("patch", args)


def test_end_of_file_marker_beats_the_anchor_for_added_lines(run, tmp_path):
    (tmp_path / "io.py").write_text(_CLASSES)
    assert not run("*** Update File: @D@/io.py\n@@ class Reader:\n+z = 3\n*** End of File").get("error")
    assert (tmp_path / "io.py").read_text() == _CLASSES + "z = 3\n"


def test_a_later_hunk_sees_lines_an_earlier_hunk_added(run, tmp_path):
    """Validation used to skip added lines, so it refused what apply accepts, and passed an anchor the
    patch itself had made ambiguous, which then failed after other files were already written."""
    (tmp_path / "a.py").write_text("ANCHOR = 1\n")
    (tmp_path / "other.py").write_text("x\n")
    clash = "*** Update File: @D@/other.py\n@@\n-x\n+z\n*** Update File: @D@/a.py\n@@ ANCHOR = 1\n+ANCHOR = 2\n@@ ANCHOR\n+N = 3"
    assert "no files were modified" in run(clash)["error"]
    assert (tmp_path / "other.py").read_text() == "x\n"

    assert not run("*** Update File: @D@/a.py\n@@ ANCHOR = 1\n+T = 30\n@@ T = 30\n+R = T").get("error")
    assert (tmp_path / "a.py").read_text() == "ANCHOR = 1\nT = 30\nR = T\n"


def test_two_additions_under_one_anchor_keep_the_patch_order(run, tmp_path):
    (tmp_path / "a.py").write_text("D = 0\nE = 0\n")
    assert not run("*** Update File: @D@/a.py\n@@ D = 0\n+T = 30\n@@ D = 0\n+R = T").get("error")
    assert (tmp_path / "a.py").read_text() == "D = 0\nT = 30\nR = T\nE = 0\n"


@pytest.mark.parametrize("rest, skipped", [
    ("*** Move File: @D@/a.json -> @D@/b.json", "move @D@/a.json"),
    ("*** Delete File: @D@/a.json", "delete @D@/a.json"),
    ("*** Delete File: @D@/source.json", "delete @D@/source.json"),
    ("*** Move File: @D@/a.json -> @D@/b.json\n*** Delete File: @D@/b.json", "delete @D@/b.json"),
    ("*** Update File: @D@/source.json\n@@\n-{}\n+[]", "update @D@/source.json"),
], ids=["move", "delete", "delete-the-file-its-data-came-from", "move-then-delete", "update"])
def test_nothing_runs_after_a_refused_edit(run, tmp_path, rest, skipped):
    """Validation passes, then the write is refused for its JSON syntax: what follows was planned on that edit."""
    before = {"a.json": '{"x": 1}\n', "source.json": "{}\n"}
    for name, text in before.items():
        (tmp_path / name).write_text(text)
    error = run('*** Update File: @D@/a.json\n@@\n-{"x": 1}\n+{"x": \n' + rest)["error"]
    assert "Failed to update" in error and "Not run" in error and skipped.replace("@D@", str(tmp_path)) in error
    assert {f.name: f.read_text() for f in tmp_path.glob("*.json")} == before


def test_a_refused_move_to_edit_can_be_corrected_and_sent_again(run, tmp_path):
    (tmp_path / "a.json").write_text('{"x": 1}\n')
    body = '*** Update File: @D@/a.json\n*** Move to: @D@/b.json\n@@\n-{"x": 1}\n+{"x": '
    assert run(body)["error"] and not (tmp_path / "b.json").exists()
    assert not run(body + "2}").get("error")
    assert (tmp_path / "b.json").read_text() == '{"x": 2}\n' and not (tmp_path / "a.json").exists()


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("before, hunks, after", [
    ("X = 0\nY = 0\n", "@@ X = 0\n+A = 1\n@@ Y = 0\n+B = 2\n@@ X = 0\n+C = 3", "X = 0\nA = 1\nC = 3\nY = 0\nB = 2\n"),
    ("Y = 0\nX = 0", "@@ X = 0\n+A = 1\n@@\n-Y = 0\n+Y = 1\n@@ X = 0\n+C = 3", "Y = 1\nX = 0\nA = 1\nC = 3"),
    ("X = 0\n", "@@ X = 0\n+def f():\n@@ def f():\n+    pass\n@@ X = 0\n+C = 3", "X = 0\ndef f():\n    pass\nC = 3\n"),
], ids=["other-anchor-between", "replacement-between-no-final-newline", "anchor-inside-the-added-lines"])
def test_additions_under_one_anchor_keep_order_across_other_hunks(run, tmp_path, before, hunks, after, newline):
    (tmp_path / "a.cfg").write_bytes(before.replace("\n", newline).encode())
    result = run("*** Update File: @D@/a.cfg\n" + hunks)
    assert not result.get("error"), result
    assert (tmp_path / "a.cfg").read_bytes().decode() == after.replace("\n", newline)
