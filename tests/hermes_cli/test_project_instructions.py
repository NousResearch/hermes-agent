"""Project instructions preview and save: matches what a new chat's prompt carries, and never overwrites
what it did not show. Under a managed (hosted) scope nothing is read or written (real scope binding)."""

from __future__ import annotations

import os

import pytest

from agent.prompt_builder import build_context_files_prompt
from agent.runtime_scope import bind_state
from hermes_cli import project_instructions as pi
from hermes_scope import Principal, Scope
from tui_gateway.contracts.projects_pets import ProjectInstructionsResult
from utils import files


def test_external_replace_during_final_digest_survives(tmp_path, monkeypatch):
    rules = tmp_path / ".hermes.md"
    rules.write_bytes(b"original")
    digest = pi.revision_of
    seen = digest(rules.read_bytes())
    calls = 0

    def replace_while_hashing(data):
        nonlocal calls
        calls += 1
        if calls == 2:  # the final check has read the old bytes, but has not returned its digest
            other = tmp_path / "other"
            other.write_bytes(b"external")
            other.replace(rules)
        return digest(data)

    monkeypatch.setattr(pi, "revision_of", replace_while_hashing)
    with pytest.raises(pi.StaleRevision):
        pi.save_instructions(str(tmp_path), "mine", seen)
    assert rules.read_bytes() == b"external"
    assert not list(tmp_path.glob("..hermes.md.*"))


def test_managed_scope_neither_reads_nor_overwrites_project_rules(tmp_path):
    (tmp_path / ".git").mkdir()
    rules = tmp_path / ".hermes.md"
    rules.write_text("Managed rule.\n", encoding="utf-8")
    revision = pi.revision_of(rules.read_bytes())
    assert pi.project_instructions([(str(tmp_path), True)])["folders"][0]["editable"]["content"] == "Managed rule.\n"

    with bind_state(Scope("acme", "agent-7", Principal("u1"), owner=Principal("u1"), can_administer=True)):
        assert build_context_files_prompt(cwd=str(tmp_path), skip_soul=True) == ""
        seen = pi.project_instructions([(str(tmp_path), True)])
        assert seen["read_only_reason"] == "hosted"
        assert seen["folders"][0]["sources"] == [] and seen["folders"][0]["editable"] is None
        with pytest.raises(PermissionError):
            pi.save_instructions(str(tmp_path), "Overwritten.", revision)

    assert rules.read_text(encoding="utf-8") == "Managed rule.\n"


def test_conflict_and_cutoff_follow_the_rendered_prompt(tmp_path):
    """Frontmatter the prompt strips is no conflict; a file the new chat's window fits is not truncated; a
    missing folder still answers a contract-valid result."""
    body = "Use tabs.\n" + "x" * 25_000 + "\n"
    for name, meta in (("a", "owner: ann"), ("b", "owner: bob")):
        (tmp_path / name / ".git").mkdir(parents=True)
        (tmp_path / name / ".hermes.md").write_text(f"---\n{meta}\n---\n{body}", encoding="utf-8")
    folders = [(str(tmp_path / "a"), True), (str(tmp_path / "b"), False), (str(tmp_path / "gone"), False)]

    seen = pi.project_instructions(folders, context_length=128_000)
    ProjectInstructionsResult.model_validate(seen)
    assert seen["conflict"] is False
    assert [s["status"] for s in seen["folders"][0]["sources"]] == ["loaded"]
    assert [s["status"] for s in pi.project_instructions(folders[:1])["folders"][0]["sources"]] == ["truncated"]

    (tmp_path / "b" / ".hermes.md").write_text("---\nowner: bob\n---\nUse spaces.\n", encoding="utf-8")
    assert pi.project_instructions(folders, context_length=128_000)["conflict"] is True


@pytest.mark.skipif(not hasattr(os, "fchmod") or os.geteuid() == 0, reason="POSIX modes, non-root reads")
def test_save_keeps_shared_access_and_never_overwrites_unseen_content(tmp_path, monkeypatch):
    rules = tmp_path / ".hermes.md"
    rules.write_text("Shared.\n", encoding="utf-8")
    rules.chmod(0o644)
    seen = pi.revision_of(rules.read_bytes())
    saved = pi.save_instructions(str(tmp_path), "Mine.", seen)
    assert rules.read_text(encoding="utf-8") == "Mine.\n" and rules.stat().st_mode & 0o777 == 0o644

    real_fsync = files.os.fsync

    def editor_saves_during_staging(fd):  # another editor writes while our bytes are being staged
        rules.write_text("Theirs.\n", encoding="utf-8")
        real_fsync(fd)

    monkeypatch.setattr(files.os, "fsync", editor_saves_during_staging)
    with pytest.raises(pi.StaleRevision):
        pi.save_instructions(str(tmp_path), "Mine again.", saved["revision"])
    monkeypatch.undo()
    assert rules.read_text(encoding="utf-8") == "Theirs.\n"
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".hermes.md.")]

    rules.chmod(0o000)
    row = pi.project_instructions([(str(tmp_path), True)])["folders"][0]
    assert [s["status"] for s in row["sources"]] == ["unreadable"]
    assert row["editable"]["exists"] is True and row["editable"]["content"] == ""
    with pytest.raises(PermissionError):
        pi.save_instructions(str(tmp_path), "Blind.", row["editable"]["revision"])
    rules.chmod(0o644)
    assert rules.read_text(encoding="utf-8") == "Theirs.\n"
