"""Codex ``apply_patch`` lines the V4A parser must read the way Codex-trained models mean them."""

import json

import pytest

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
