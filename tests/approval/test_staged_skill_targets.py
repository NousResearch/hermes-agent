"""A held skill write is approved only onto the content it was written against, and is checked before it is held."""

import json
from pathlib import Path

import pytest

from agent.delegation_context import delegated_child_context
from approval import write_approval as wa
from hermes_cli import write_approval_commands as commands
from tools.skill_manager_tool import skill_manage

HEAD = "---\nname: demo\ndescription: Use when probing. Probe.\n---\n# Demo\n"
BODY = HEAD + "\nWait 120 seconds for the server to start.\nKeep the log.\n"


@pytest.fixture
def skill(tmp_path, monkeypatch):
    """An installed skill with one supporting file; ``skills.write_approval`` stays at its default, off."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    folder = home / "skills" / "demo"
    (folder / "references").mkdir(parents=True)
    (folder / "SKILL.md").write_text(BODY, encoding="utf-8")
    (folder / "references" / "notes.md").write_text("first notes\n", encoding="utf-8")
    return folder


def _by_subagent(*ops, flat=False):
    with delegated_child_context("child-session"):
        return json.loads(skill_manage(**ops[0]) if flat else skill_manage(action="", name="", operations=list(ops)))


def _review(*args):
    return commands.handle_pending_subcommand("skills", list(args))


def _files(folder: Path):
    return {p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8") for p in folder.rglob("*") if p.is_file()}


WRITES = {
    "rewrite": {"action": "patch", "content": HEAD + "\nRewritten.\n"},
    "write_file": {"action": "write_file", "file_path": "references/notes.md", "file_content": "from the subagent\n"},
    "remove_file": {"action": "remove_file", "file_path": "references/notes.md"},
    "delete": {"action": "delete"},
    "patch": {"action": "patch", "old_string": "Wait 120 seconds for the server to start.",
              "new_string": "Wait 90 seconds for the server to start."},
}


@pytest.mark.parametrize("flat", [False, True], ids=["batch", "flat"])
@pytest.mark.parametrize("write", WRITES)
def test_approval_refuses_a_target_that_changed_and_applies_one_that_did_not(skill, write, flat):
    op = {"name": "demo", **WRITES[write]}
    stale = _by_subagent(op, flat=flat)["pending_id"]
    # The user or the chat's own agent changes the same files while the write waits.
    (skill / "SKILL.md").write_text(BODY.replace("120", "180") + "Keep this too.\n", encoding="utf-8")
    (skill / "references" / "notes.md").write_text("newer notes\n", encoding="utf-8")
    newer = _files(skill)

    out = _review("approve", stale)

    assert out.startswith("Approved 0 ") and "changed after this write was proposed" in out, out
    assert _files(skill) == newer
    assert wa.get_pending("skills", stale), "a refused write stays pending"

    fresh = _by_subagent({**op, **({"old_string": "Wait 180 seconds for the server to start."} if write == "patch" else {})},
                         flat=flat)["pending_id"]
    assert _review("approve", fresh).startswith("Approved 1 ")
    assert not skill.exists() if write == "delete" else _files(skill) != newer


@pytest.mark.parametrize("write", ["rewrite", "patch"])
def test_a_skill_file_linked_from_elsewhere_is_compared_too(skill, tmp_path, write):
    shared = tmp_path / "shared.md"
    (skill / "SKILL.md").rename(shared)
    (skill / "SKILL.md").symlink_to(shared)
    stale = _by_subagent({"name": "demo", **WRITES[write]})["pending_id"]
    newer = BODY.replace("120", "180")
    shared.write_text(newer, encoding="utf-8")
    out = _review("approve", stale)
    assert out.startswith("Approved 0 ") and "changed after this write was proposed" in out, out
    assert shared.read_text(encoding="utf-8") == newer
    shared.write_text(BODY, encoding="utf-8")
    assert _review("approve", stale).startswith("Approved 1 ")
    assert shared.read_text(encoding="utf-8") != BODY and (skill / "SKILL.md").is_symlink()


def test_a_folder_delete_ignores_bytecode_a_script_run_left_behind(skill):
    held = _by_subagent({"name": "demo", "action": "delete"})["pending_id"]
    (skill / "scripts" / "__pycache__").mkdir(parents=True)
    (skill / "scripts" / "__pycache__" / "x.pyc").write_bytes(b"\0")
    assert _review("approve", held).startswith("Approved 1 ")
    assert not skill.exists()


def test_writes_held_one_after_the_other_are_approved_in_that_order(skill):
    new = {"name": "fresh"}
    held = [_by_subagent(op)["pending_id"] for op in (
        {**new, "action": "create", "content": HEAD.replace("demo", "fresh") + "\nOne.\n"},
        {**new, "action": "write_file", "file_path": "references/a.md", "file_content": "a\n"},
        {**new, "action": "patch", "old_string": "One.", "new_string": "Two."},
        {**new, "action": "patch", "content": HEAD.replace("demo", "fresh") + "\nThree.\n"},
        {**new, "action": "write_file", "file_path": "references/a.md", "file_content": "b\n"})]
    assert _review("approve", "all").startswith(f"Approved {len(held)} ")
    saved = _files(skill.parent / "fresh")
    assert saved["SKILL.md"].endswith("Three.\n") and saved["references/a.md"] == "b\n"


def test_a_stale_write_stays_refused_after_another_write_to_the_skill_is_approved(skill):
    patch = _by_subagent({"name": "demo", **WRITES["patch"]})["pending_id"]
    stale = _by_subagent({"name": "demo", **WRITES["write_file"]})["pending_id"]
    (skill / "references" / "notes.md").write_text("by hand\n", encoding="utf-8")
    assert _review("approve", patch).startswith("Approved 1 ")
    assert _review("approve", stale).startswith("Approved 0 ")
    assert _files(skill)["references/notes.md"] == "by hand\n"


def test_an_older_held_write_does_not_replace_a_newer_approved_one(skill):
    op = {"name": "demo", "action": "write_file", "file_path": "references/notes.md"}
    older, newer = (_by_subagent({**op, "file_content": text})["pending_id"] for text in ("older\n", "newer\n"))
    assert _review("approve", newer).startswith("Approved 1 ")
    assert _review("approve", older).startswith("Approved 0 ")
    assert _files(skill)["references/notes.md"] == "newer\n"


@pytest.mark.parametrize("flat", [False, True], ids=["batch", "flat"])
@pytest.mark.parametrize("op, reason", [
    ({"action": "create", "name": "fresh", "content": "no frontmatter\n"}, "frontmatter"),
    ({"action": "create", "name": "Bad Name", "content": HEAD}, "Invalid skill name"),
    ({"action": "create", "name": "fresh", "content": HEAD + "x", "category": "a/b"}, "Invalid category"),
    ({"action": "create", "name": "fresh", "content": HEAD.replace("Probe.", "long " * 60) + "x"}, "Description is"),
    ({"action": "patch", "name": "demo", "content": HEAD.replace("# Demo\n", "")}, "content after the frontmatter"),
    ({"action": "patch", "name": "demo", "old_string": "Keep"}, "new_string is required"),
    ({"action": "patch", "name": "demo", "old_string": "Keep", "new_string": "Keep"}, "identical"),
    ({"action": "patch", "name": "demo", "old_string": " \n", "new_string": "x"}, "only whitespace"),
    ({"action": "delete", "name": "demo", "absorbed_into": "demo"}, "cannot equal"),
    ({"action": "delete", "name": "demo", "absorbed_into": ["other"]}, "absorbed_into must be a string"),
    ({"action": "write_file", "name": "demo", "file_path": "../out.md", "file_content": "x"}, "traversal"),
    ({"action": "write_file", "name": "demo", "file_path": "references/a\0.md", "file_content": "x"}, "null"),
    ({"action": "write_file", "name": "demo", "file_path": "references/big.md", "file_content": "x" * 100_001}, "limit"),
    ({"action": "remove_file", "name": "demo", "file_path": "other/a.md"}, "must be under one of"),
    ({"action": "write_file", "name": "demo", "file_path": "references/a.md", "file_content": 7}, "must be a string"),
], ids=lambda value: value["action"] if isinstance(value, dict) else "")
def test_a_write_that_could_never_be_approved_is_refused_to_the_subagent(skill, op, reason, flat):
    result = _by_subagent(op, flat=flat)
    assert result["success"] is False and reason in result["error"], result
    assert wa.list_pending("skills") == []


def test_a_delete_with_a_stray_file_path_is_still_held(skill):
    assert _by_subagent({"name": "demo", "action": "delete", "file_path": "other/a.md"}, flat=True)["staged"]


@pytest.mark.parametrize("flat", [False, True], ids=["batch", "flat"])
@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), OSError()], ids=["message", "bare"])
def test_a_write_that_could_not_be_stored_is_reported_as_lost(skill, monkeypatch, flat, error):
    def full_disk(*_args, **_kwargs):
        raise error
    monkeypatch.setattr(wa, "atomic_json_write", full_disk)
    result = _by_subagent({"name": "demo", **WRITES["write_file"]}, flat=flat)
    assert result["success"] is False and "Nothing was saved" in result["error"], result
    assert "pending_id" not in result
    assert _files(skill)["references/notes.md"] == "first notes\n"
