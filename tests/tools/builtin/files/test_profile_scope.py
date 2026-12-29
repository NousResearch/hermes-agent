"""``file_tools.allow_cross_profile``: read_file, search_files, write_file and patch against another
profile's home, through the tool registry (#173088).

On by default. A profile that turns it off is cut off in both directions, the default profile included.
"""

import itertools
import json
from pathlib import Path

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools.registry import registry

_SETTING = "file_tools.allow_cross_profile"
_OFF = "file_tools:\n  allow_cross_profile: false\n"
_task = itertools.count()


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """``(root, eva, bob, work)``: the default profile's home, two named profiles, a workspace outside them."""
    root, work = tmp_path / ".hermes", tmp_path / "work"
    eva, bob = root / "profiles" / "eva", root / "profiles" / "bob"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(work))
    work.mkdir()
    for home, name in ((root, "root"), (eva, "eva"), (bob, "bob")):
        (home / "memories").mkdir(parents=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
        (home / "memories" / "MEMORY.md").write_text(f"{name} note marker\n", encoding="utf-8")
    (work / "notes.md").write_text("work note marker\n", encoding="utf-8")
    return root, eva, bob, work


def _call(home: Path, tool: str, **args) -> dict:
    """*tool* dispatched in *home*'s profile scope, each call as its own task."""
    token = set_hermes_home_override(home)
    try:
        raw = registry.dispatch(tool, args, task_id=f"profile-scope-{next(_task)}")
        return raw if isinstance(raw, dict) else json.loads(raw)
    finally:
        reset_hermes_home_override(token)


def _note(home: Path) -> Path:
    return home / "memories" / "MEMORY.md"


def _refused(result: dict, leaked: str = "note marker") -> bool:
    return _SETTING in str(result.get("error")) and leaked not in json.dumps(result)


def _v4a(*sections: str) -> str:
    return "*** Begin Patch\n" + "".join(sections) + "*** End Patch\n"


def _every_tool(caller: Path, owner: Path) -> dict[str, dict]:
    """Each file tool and patch shape aimed by *caller* at *owner*'s home."""
    note = _note(owner)
    return {
        "read_file": _call(caller, "read_file", path=str(note)),
        "read_file folder": _call(caller, "read_file", path=str(owner / "memories")),
        "search_files": _call(caller, "search_files", pattern="note marker", path=str(owner / "memories")),
        "write_file": _call(caller, "write_file", path=str(owner / "new.md"), content="written\n"),
        "write_file argument": _call(caller, "write_file", path=str(owner / "new.md"), content="written\n",
                                     cross_profile=True),
        "patch replace": _call(caller, "patch", path=str(note), old_string="note", new_string="changed"),
        "patch add": _call(caller, "patch", patch=_v4a(f"*** Add File: {owner / 'added.md'}\n+written\n")),
        "patch update": _call(caller, "patch", patch=_v4a(f"*** Update File: {note}\n@@\n-x\n+y\n")),
        "patch delete": _call(caller, "patch", patch=_v4a(f"*** Delete File: {note}\n")),
        "patch move in": _call(caller, "patch", patch=_v4a(f"*** Move File: {_note(caller)} -> {owner / 'moved.md'}\n")),
        "patch move out": _call(caller, "patch", patch=_v4a(f"*** Move File: {note} -> {caller / 'taken.md'}\n")),
    }


def _assert_cut_off(caller: Path, owner: Path) -> None:
    before = sorted(p.name for p in owner.iterdir()), _note(owner).read_text(encoding="utf-8")
    own_note = _note(caller).read_text(encoding="utf-8")
    for name, result in _every_tool(caller, owner).items():
        assert _refused(result), (name, result)
    assert (sorted(p.name for p in owner.iterdir()), _note(owner).read_text(encoding="utf-8")) == before
    assert _note(caller).read_text(encoding="utf-8") == own_note and not (caller / "taken.md").exists()


def test_profiles_reach_each_other_until_one_turns_it_off(homes):
    root, eva, bob, _work = homes
    for caller, owner, name in ((root, eva, "eva"), (eva, root, "root"), (eva, bob, "bob")):
        assert f"{name} note marker" in _call(caller, "read_file", path=str(_note(owner)))["content"]
        found = _call(caller, "search_files", pattern="note marker", path=str(owner / "memories"))
        assert f"{name} note marker" in json.dumps(found) and "_omitted" not in found
        assert not _call(caller, "write_file", path=str(owner / "new.md"), content="written\n").get("error")
        assert (owner / "new.md").read_text(encoding="utf-8") == "written\n"
        assert not _call(caller, "patch", path=str(owner / "new.md"), old_string="written",
                         new_string="patched").get("error")
        assert (owner / "new.md").read_text(encoding="utf-8") == "patched\n"


def test_profile_that_turned_it_off_is_cut_off_in_both_directions(homes):
    root, eva, bob, _work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    for caller, owner in ((root, eva), (bob, eva), (eva, root), (eva, bob)):
        _assert_cut_off(caller, owner)
    # The two that left it on still reach each other.
    assert "bob note marker" in _call(root, "read_file", path=str(_note(bob)))["content"]
    assert "root note marker" in _call(bob, "read_file", path=str(_note(root)))["content"]


def test_default_profile_can_turn_it_off_too(homes):
    root, eva, bob, _work = homes
    (root / "config.yaml").write_text(_OFF, encoding="utf-8")
    _assert_cut_off(root, eva)
    _assert_cut_off(eva, root)
    assert "bob note marker" in _call(eva, "read_file", path=str(_note(bob)))["content"]


def test_own_home_and_workspace_stay_usable(homes):
    root, eva, _bob, work = homes
    for home in (root, eva):
        (home / "config.yaml").write_text(_OFF, encoding="utf-8")
    for caller, name in ((root, "root"), (eva, "eva")):
        assert f"{name} note marker" in _call(caller, "read_file", path=str(_note(caller)))["content"]
        assert not _call(caller, "write_file", path=str(caller / "own.md"), content="mine\n").get("error")
        assert not _call(caller, "patch", path=str(caller / "own.md"), old_string="mine", new_string="ours").get("error")
        assert (caller / "own.md").read_text(encoding="utf-8") == "ours\n"
        assert "work note marker" in _call(caller, "read_file", path=str(work / "notes.md"))["content"]
        assert not _call(caller, "write_file", path=str(work / f"{name}.md"), content="w\n").get("error")
        assert "work note marker" in json.dumps(_call(caller, "search_files", pattern="note marker", path=str(work)))


def test_omitted_note_names_a_profile_only_for_a_profile_row(homes):
    root, eva, _bob, _work = homes
    (root / "auth.json").write_text("note marker\n", encoding="utf-8")
    plain = _call(root, "search_files", pattern="note marker", path=str(root))
    assert plain["_omitted"].startswith("1 result(s) omitted") and "profile" not in plain["_omitted"]
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    both = _call(root, "search_files", pattern="note marker", path=str(root))
    assert both["_omitted"].startswith("2 result(s) omitted") and _SETTING in both["_omitted"]


def test_search_from_above_leaves_the_other_profiles_rows_out(homes):
    root, eva, bob, _work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    for scope, kept in ((root, root), (root / "profiles", bob)):
        for extra in ({}, {"output_mode": "files_only"}, {"output_mode": "count"}):
            found = json.dumps(_call(root, "search_files", pattern="note marker", path=str(scope), **extra))
            assert str(_note(kept)) in found and _SETTING in found, found
            assert "eva note marker" not in found and str(eva) not in found, found
        listed = json.dumps(_call(root, "search_files", pattern="MEMORY.md", target="files", path=str(scope)))
        assert str(_note(kept)) in listed and str(eva) not in listed, listed
    # The folder a search starts in counts too: the default profile's home is not the named profile's to search.
    assert _refused(_call(eva, "search_files", pattern="note marker", path=str(root)))


@pytest.mark.platforms("posix")
def test_links_and_other_spellings_do_not_get_around_it(homes):
    root, eva, _bob, work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    (work / "link.md").symlink_to(_note(eva))
    (work / "folder").symlink_to(eva)
    spellings = (work / "link.md", work / "folder" / "memories" / "MEMORY.md",
                 root / "memories" / ".." / "profiles" / "eva" / "memories" / "MEMORY.md",
                 Path("..") / ".hermes" / "profiles" / "eva" / "memories" / "MEMORY.md")
    for spelling in spellings:
        assert _refused(_call(root, "read_file", path=str(spelling))), spelling
        assert _refused(_call(root, "patch", path=str(spelling), old_string="note", new_string="changed")), spelling
    assert _refused(_call(root, "write_file", path=str(work / "folder" / "new.md"), content="written\n"))
    assert "eva note marker" not in json.dumps(_call(root, "search_files", pattern="note marker", path=str(work)))
    assert _note(eva).read_text(encoding="utf-8") == "eva note marker\n" and not (eva / "new.md").exists()


@pytest.mark.platforms("posix")
def test_profile_home_linked_out_of_the_root_is_still_that_profiles(homes, tmp_path):
    root, eva, _bob, _work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    moved = tmp_path / "elsewhere"
    eva.rename(moved)
    eva.symlink_to(moved)
    for spelling in (_note(eva), _note(moved)):
        assert _refused(_call(root, "read_file", path=str(spelling))), spelling
    assert "eva note marker" in _call(eva, "read_file", path=str(_note(moved)))["content"]


@pytest.mark.parametrize("text", [
    "file_tools:\n  allow_cross_profile:\n", 'file_tools:\n  allow_cross_profile: "no"\n',
    "file_tools:\n  allow_cross_profile: [false]\n", "file_tools: [broken\n", "- a list\n"])
def test_unreadable_or_odd_setting_refuses(homes, text):
    root, eva, _bob, _work = homes
    (eva / "config.yaml").write_text(text, encoding="utf-8")
    assert _refused(_call(root, "read_file", path=str(_note(eva))))
    assert _refused(_call(eva, "read_file", path=str(_note(root))))


@pytest.mark.parametrize("text", [
    None, "", "file_tools:\n", "file_tools:\n  allow_cross_profile: true\n",
    'file_tools:\n  allow_cross_profile: "true"\n', "session_search:\n  allow_cross_profile: false\n"])
def test_absent_or_true_setting_allows(homes, text):
    root, eva, _bob, _work = homes
    if text is None:
        (eva / "config.yaml").unlink()
    else:
        (eva / "config.yaml").write_text(text, encoding="utf-8")
    assert "eva note marker" in _call(root, "read_file", path=str(_note(eva)))["content"]
    assert "root note marker" in _call(eva, "read_file", path=str(_note(root)))["content"]
