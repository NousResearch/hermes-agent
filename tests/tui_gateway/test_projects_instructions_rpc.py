"""projects.instructions / projects.save_instructions: what a new chat in each project folder loads, and a
revision-checked edit of the folder's own .hermes.md, driven through the real RPC handlers."""

from __future__ import annotations

from pathlib import Path

from tui_gateway import server


def _rpc(method, params):
    return server._methods[method](1, params)


def _repo(root: Path, name: str, rule: str) -> Path:
    folder = root / name
    (folder / ".git").mkdir(parents=True)
    (folder / "AGENTS.md").write_text(rule, encoding="utf-8")
    return folder


def _sources(result, folder: Path) -> dict[str, str]:
    row = next(f for f in result["folders"] if f["path"] == str(folder))
    return {Path(s["path"]).name: s["status"] for s in row["sources"]}


def test_conflicting_folders_and_a_save_that_never_overwrites_an_outside_edit(tmp_path):
    app = _repo(tmp_path, "app", "Use tabs.\n")
    docs = _repo(tmp_path, "docs", "Use spaces.\n")
    pid = _rpc("projects.create", {"name": "Site", "folders": [str(app), str(docs)]})["result"]["project"]["id"]

    seen = _rpc("projects.instructions", {"id": pid})["result"]
    assert seen["conflict"] is True and seen["read_only_reason"] is None
    assert [f["primary"] for f in seen["folders"]] == [True, False]
    assert _sources(seen, app) == {"AGENTS.md": "loaded"}
    editable = seen["folders"][0]["editable"]
    assert editable == {"path": str(app / ".hermes.md"), "exists": False, "symlink": False, "content": "",
                        "revision": ""}

    saved = _rpc("projects.save_instructions", {"id": pid, "path": str(app), "content": "Use spaces.",
                                                "revision": editable["revision"]})["result"]["editable"]
    assert (app / ".hermes.md").read_text(encoding="utf-8") == "Use spaces.\n"
    after = _rpc("projects.instructions", {"id": pid})["result"]
    assert _sources(after, app) == {".hermes.md": "loaded", "AGENTS.md": "shadowed"}

    (app / ".hermes.md").write_text("Edited in another editor.\n", encoding="utf-8")
    stale = _rpc("projects.save_instructions", {"id": pid, "path": str(app), "content": "Mine.",
                                                "revision": saved["revision"]})
    assert stale["error"]["code"] == 5067
    assert stale["error"]["data"]["revision"] != saved["revision"]
    assert (app / ".hermes.md").read_text(encoding="utf-8") == "Edited in another editor.\n"

    outside = tmp_path / "elsewhere"
    outside.mkdir()
    refused = _rpc("projects.save_instructions", {"id": pid, "path": str(outside), "content": "x", "revision": ""})
    assert refused["error"]["code"] == 5068
    assert not (outside / ".hermes.md").exists()
