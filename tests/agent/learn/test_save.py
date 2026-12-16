"""An approved /learn proposal saves every file exactly as reviewed, or none (real filesystem)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agent.learn import review_turn
from agent.learn.proposal import LessonKind, ProposalScope, StagedChange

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
    review_turn._STORES.clear()
    scope = ProposalScope("s1", str(home), str(repo))

    def approve(*lessons: dict) -> str:
        view = review_turn._store().stage(scope, {"lessons": list(lessons)}, review_turn._reader(scope))
        return review_turn.approve_command("s1", f"v{view.version} {view.digest[:12]}")

    return home, repo, scope, approve


def _snapshot(*roots: Path) -> dict:
    """Every file's bytes, minus the skill lock files skill_manage itself leaves behind."""
    return {p: p.read_bytes() for root in roots for p in sorted(root.rglob("*"))
            if p.is_file() and ".locks" not in p.parts}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("redirect", [False, True])
def test_new_skill_never_adopts_a_directory_or_redirect(env, redirect):
    home, repo, _, approve = env
    folder = home / "skills" / "deploy-notes"
    if redirect:
        folder.symlink_to(repo, target_is_directory=True)
    else:
        folder.mkdir()
        (folder / "README.md").write_bytes(b"not part of this lesson")
    before = _snapshot(repo, home / "skills")
    result = approve(_lesson("skill", "deploy-notes", "", SKILL))
    assert result.startswith("Not saved"), result
    assert _snapshot(repo, home / "skills") == before


def test_review_preserves_markdown_after_a_nested_closing_fence(env):
    from hermes_cli.cli_render import _strip_markdown_syntax, strip_markdown_line

    _, repo, scope, _ = env
    before = "````python\npass\n````\nOld.\n"
    (repo / "AGENTS.md").write_bytes(before.encode())
    added = "Use **bold** and `literal`."
    lesson = _lesson("rule", "AGENTS.md", before, before.replace("Old.", added))
    view = review_turn._store().stage(scope, {"lessons": [lesson]}, review_turn._reader(scope))
    text = review_turn._format_view(view)
    assert "+" + added in _strip_markdown_syntax(text)
    fence = None
    streamed = []
    for line in text.splitlines():
        rendered, fence = strip_markdown_line(line, fence)
        streamed.append(rendered)
    assert "+" + added in streamed


def test_rollback_keeps_the_original_when_an_editor_changes_the_file(tmp_path):
    from agent.learn import save

    path = tmp_path / "AGENTS.md"
    path.write_bytes(b"original\r\n")
    bound = save.bind(path)
    target = save.Target(path, "original\r\n", "approved", False, bound.location, bound.state)
    save._prepare(target)
    save._commit(target)
    path.write_bytes(b"another editor")
    with pytest.raises(save.ProposalError, match="AGENTS.md"):
        save._undo(target)
    assert path.read_bytes() == b"another editor"
    assert target._backup is not None
    assert target._backup.read_bytes() == b"original\r\n"


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: -1)() == 0, reason="needs non-root permissions")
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
    from agent.learn import save

    (repo / "AGENTS.md").write_text("# A\n", encoding="utf-8")
    (repo / "CLAUDE.md").write_text("# C\n", encoding="utf-8")
    reviewed = {name: save.bind(repo / name) for name in ("AGENTS.md", "CLAUDE.md")}
    (repo / "CLAUDE.md").write_text("# C edited meanwhile\n", encoding="utf-8")
    changes = tuple(StagedChange(LessonKind.RULE, name, text, text.replace("\n", "2\n"), False,
                                 reviewed[name].location, reviewed[name].state)
                    for name, text in (("AGENTS.md", "# A\n"), ("CLAUDE.md", "# C\n")))
    with pytest.raises(ValueError, match="changed"):
        review_turn._applier(scope)(changes)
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


@pytest.mark.parametrize("where", ["external_dirs", "create_dir"])
def test_skill_lessons_save_where_skill_manage_would(env, tmp_path, where):
    """An edit reaches the skill skill_view shows (an external dir); a create lands in skills.create_dir."""
    home, _, _, approve = env
    shared = tmp_path / "shared-skills"
    (home / "config.yaml").write_text(f"skills:\n  {where}: {shared}\n" if where == "create_dir"
                                      else f"skills:\n  {where}:\n    - {shared}\n", encoding="utf-8")
    skill_md = shared / "deploy-notes" / "SKILL.md"
    before = ""
    if where == "external_dirs":
        skill_md.parent.mkdir(parents=True)
        skill_md.write_text(SKILL, encoding="utf-8")
        before = SKILL
    result = approve(_lesson("skill", "deploy-notes", before, SKILL + "- new\n"))
    assert result.startswith("Saved Proposal"), result
    assert skill_md.read_text(encoding="utf-8-sig") == SKILL + "- new\n"
    assert not (home / "skills" / "deploy-notes").exists()


def test_an_approved_skill_save_lands_in_the_skill_history(env):
    """The save is recorded in the skills ledger with its before/after, like any skill_manage write."""
    home, _, _, approve = env
    skill_md = home / "skills" / "deploy-notes" / "SKILL.md"
    skill_md.parent.mkdir(parents=True)
    skill_md.write_text(SKILL, encoding="utf-8")
    assert approve(_lesson("skill", "deploy-notes", SKILL, SKILL + "- new\n")).startswith("Saved Proposal")
    ledger = home / "skills" / ".curator_ledger.jsonl"
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8-sig").splitlines()] if ledger.exists() else []
    assert [(r.get("action"), r.get("skill")) for r in rows] == [("edit", "deploy-notes")], rows
    assert ".learn_" not in ledger.read_text(encoding="utf-8-sig")  # no save temp file enters the history


@pytest.mark.parametrize("change", ["same_skill_in_earlier_root", "redirected_parent", "bom_added", "bom_removed"])
def test_approval_refuses_a_target_that_now_resolves_or_reads_differently(env, tmp_path, change):
    """Same text is not enough: approval needs the reviewed resolved file and its exact raw bytes."""
    home, repo, scope, _ = env
    shared = tmp_path / "shared"
    (home / "config.yaml").write_text(f"skills:\n  external_dirs:\n    - {shared}\n", encoding="utf-8")
    skill_md = shared / "deploy-notes" / "SKILL.md"
    skill_md.parent.mkdir(parents=True)
    skill_md.write_text(SKILL, encoding="utf-8")
    rules = repo / "AGENTS.md"
    rules.write_bytes(b"\xef\xbb\xbf# Rules\n" if change == "bom_removed" else b"# Rules\n")
    lessons = [_lesson("rule", "AGENTS.md", "# Rules\n", "# Rules\n- new\n"),
               _lesson("skill", "deploy-notes", SKILL, SKILL + "- new\n")]
    view = review_turn._store().stage(scope, {"lessons": lessons}, review_turn._reader(scope))
    elsewhere = tmp_path / "elsewhere"
    if change == "same_skill_in_earlier_root":  # identical bytes, but a different skill wins lookup now
        (home / "skills" / "deploy-notes").mkdir()
        (home / "skills" / "deploy-notes" / "SKILL.md").write_text(SKILL, encoding="utf-8")
    elif change == "redirected_parent":  # the reviewed skill dir now links to an identical copy
        (elsewhere / "deploy-notes").mkdir(parents=True)
        (elsewhere / "deploy-notes" / "SKILL.md").write_text(SKILL, encoding="utf-8")
        skill_md.parent.rename(tmp_path / "reviewed")
        skill_md.parent.symlink_to(elsewhere / "deploy-notes", target_is_directory=True)
    else:
        rules.write_bytes(b"\xef\xbb\xbf# Rules\n" if change == "bom_added" else b"# Rules\n")
    before = _snapshot(repo, home / "skills", shared, *([elsewhere] if elsewhere.exists() else []))

    result = review_turn.approve_command("s1", f"v{view.version} {view.digest[:12]}")

    assert result.startswith("Not saved") and "changed" in result, result
    assert _snapshot(repo, home / "skills", shared, *([elsewhere] if elsewhere.exists() else [])) == before
