"""``hermes memory save-reference``: the pointer lands only after the full note is verified."""

from argparse import Namespace

import pytest

from hermes_cli.memory_reference import save_reference

NOTE = "# Release checklist\n" + "".join(f"{i}. verify component {i} and sign off.\n" for i in range(120))


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skill = tmp_path / "skills" / "ops" / "release-notes"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: release-notes\ndescription: Use when writing release "
                                    "notes. Collect changes.\n---\n# Release notes\n", encoding="utf-8")
    (tmp_path / "memories").mkdir()
    (tmp_path / "memories" / "MEMORY.md").write_text("short fact", encoding="utf-8")
    note = tmp_path / "note.md"
    note.write_text(NOTE, encoding="utf-8")
    return tmp_path, skill, note


def _args(note):
    return Namespace(file=str(note), skill="release-notes", title="Release checklist", yes=True)


def test_saved_note_is_byte_identical_and_memory_holds_only_a_short_pointer(home):
    root, skill, note = home
    assert save_reference(_args(note)) == 0
    assert (skill / "references" / "release-checklist.md").read_text(encoding="utf-8") == NOTE
    memory = (root / "memories" / "MEMORY.md").read_text(encoding="utf-8")
    assert "skill_view(name='release-notes', file_path='references/release-checklist.md')" in memory
    assert "verify component 7" not in memory and len(memory) < 200


def test_failed_note_write_leaves_no_pointer_and_no_partial_file(home):
    root, skill, note = home
    skill.chmod(0o555)  # references/ cannot be created: the topic write itself fails
    try:
        assert save_reference(_args(note)) == 1
    finally:
        skill.chmod(0o755)
    assert (root / "memories" / "MEMORY.md").read_text(encoding="utf-8") == "short fact"
    assert not (skill / "references").exists()
