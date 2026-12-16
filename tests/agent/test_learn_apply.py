"""An approved /learn proposal saves every file exactly as reviewed, or none (real filesystem)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent import learn_review_turn
from agent.learn_proposal import LessonKind, ProposalScope, StagedChange

SKILL = "---\nname: deploy-notes\ndescription: Use when deploying. Read first.\n---\n\n# Deploy\n"


def _lesson(kind: str, destination: str, before: str, after: str) -> dict:
    return {"kind": kind, "destination": destination, "evidence": "e", "reason": "r",
            "before": before, "after": after}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    home, repo = tmp_path / "home", tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (home / "skills").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_CWD", str(repo))
    learn_review_turn._STORES.clear()
    scope = ProposalScope("s1", str(home), str(repo))

    def approve(*lessons: dict) -> str:
        view = learn_review_turn._store().stage(scope, {"lessons": list(lessons)}, learn_review_turn._reader(scope))
        return learn_review_turn.approve_command("s1", f"v{view.version} {view.digest[:12]}")

    return home, repo, scope, approve


def _snapshot(*roots: Path) -> dict:
    """Every file's bytes, minus the skill lock files skill_manage itself leaves behind."""
    return {p: p.read_bytes() for root in roots for p in sorted(root.rglob("*"))
            if p.is_file() and ".locks" not in p.parts}


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs POSIX permissions as non-root")
def test_a_write_failure_on_a_later_file_leaves_every_file_untouched(env):
    """Rule first, then a skill whose directory refuses writes: nothing may be saved, not even the rule."""
    home, repo, _, approve = env
    (repo / "AGENTS.md").write_text("# Rules\n", encoding="utf-8")
    blocked = home / "skills" / "deploy-notes"
    blocked.mkdir()
    blocked.chmod(0o555)
    before = _snapshot(repo, home / "skills")
    try:
        result = approve(_lesson("rule", "AGENTS.md", "# Rules\n", "# Rules\n- new\n"),
                         _lesson("skill", "deploy-notes", "", SKILL))
    finally:
        blocked.chmod(0o755)
    assert result.startswith("Not saved"), result
    assert _snapshot(repo, home / "skills") == before
    assert not list(repo.glob(".learn_*")) and not list(blocked.iterdir())


def test_a_target_edited_after_verification_aborts_the_whole_save(env):
    """The writer re-checks each target itself: a stale second file keeps the first one unwritten too."""
    _, repo, scope, _ = env
    (repo / "AGENTS.md").write_text("# A\n", encoding="utf-8")
    (repo / "CLAUDE.md").write_text("# C edited meanwhile\n", encoding="utf-8")
    changes = (StagedChange(LessonKind.RULE, "AGENTS.md", "# A\n", "# A2\n", False),
               StagedChange(LessonKind.RULE, "CLAUDE.md", "# C\n", "# C2\n", False))
    with pytest.raises(ValueError, match="changed"):
        learn_review_turn._applier(scope)(changes)
    assert (repo / "AGENTS.md").read_text(encoding="utf-8-sig") == "# A\n"
    assert (repo / "CLAUDE.md").read_text(encoding="utf-8-sig") == "# C edited meanwhile\n"


def test_saved_bytes_are_exactly_the_reviewed_text_keeping_bom_and_line_endings(env):
    """A CRLF, BOM-prefixed rules file is diffed with its real line endings and saved byte for byte."""
    _, repo, _, approve = env
    rules = repo / "AGENTS.md"
    rules.write_bytes(b"\xef\xbb\xbf# Rules\r\n- a\r\n")
    result = approve(_lesson("rule", "AGENTS.md", "# Rules\r\n- a\r\n", "# Rules\r\n- a\r\n- b\r\n"))
    assert result.startswith("Saved Proposal"), result
    assert rules.read_bytes() == b"\xef\xbb\xbf# Rules\r\n- a\r\n- b\r\n"


@pytest.mark.parametrize("case", ["valid", "no_frontmatter", "write_approval_on"])
def test_skill_lessons_pass_the_skill_write_gates_or_nothing_is_saved(env, case):
    home, repo, _, approve = env
    (repo / "AGENTS.md").write_text("# Rules\n", encoding="utf-8")
    skill_after = "# Deploy\nno frontmatter here\n" if case == "no_frontmatter" else SKILL
    if case == "write_approval_on":
        (home / "config.yaml").write_text("skills:\n  write_approval: true\n", encoding="utf-8")
    result = approve(_lesson("rule", "AGENTS.md", "# Rules\n", "# Rules\n- new\n"),
                     _lesson("skill", "deploy-notes", "", skill_after))
    skill_md = home / "skills" / "deploy-notes" / "SKILL.md"
    if case == "valid":
        assert result.startswith("Saved Proposal"), result
        assert (repo / "AGENTS.md").read_text(encoding="utf-8-sig") == "# Rules\n- new\n" and skill_md.read_text(encoding="utf-8-sig") == SKILL
        return
    assert result.startswith("Not saved"), result
    assert (repo / "AGENTS.md").read_text(encoding="utf-8-sig") == "# Rules\n"
    assert not (home / "skills" / "deploy-notes").exists()
