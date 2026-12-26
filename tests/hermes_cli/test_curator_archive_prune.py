"""`hermes curator archive` refuses pinned skills (with an `unpin` hint) and never archives them."""

from __future__ import annotations

from types import SimpleNamespace


def _ns(**kwargs):
    return SimpleNamespace(**kwargs)


# ─── archive ────────────────────────────────────────────────────────────────


def test_archive_refuses_pinned(monkeypatch, capsys):
    import hermes_cli.curator as curator_cli
    from tools import skill_usage

    monkeypatch.setattr(skill_usage, "get_record", lambda name: {"pinned": True})
    called = []
    monkeypatch.setattr(
        skill_usage, "archive_skill",
        lambda name: called.append(name) or (True, "should not get here"),
    )

    rc = curator_cli._cmd_archive(_ns(skill="pinned-skill"))
    assert rc == 1
    assert called == []
    out = capsys.readouterr().out
    assert "pinned" in out.lower()
    assert "hermes curator unpin" in out


# ─── restore ────────────────────────────────────────────────────────────────


def test_restore_prints_pin_hint_on_success(monkeypatch, capsys):
    import hermes_cli.curator as curator_cli
    from tools import skill_usage

    called = []
    monkeypatch.setattr(
        skill_usage, "restore_skill",
        lambda name: called.append(name) or (True, f"restored to /tmp/skills/{name}"),
    )

    rc = curator_cli._cmd_restore(_ns(skill="my-restored-skill"))
    assert rc == 0
    assert called == ["my-restored-skill"]
    out = capsys.readouterr().out
    assert "curator: restored to /tmp/skills/my-restored-skill" in out
    assert (
        "curator: activity clock anchored to now — `hermes curator pin my-restored-skill` "
        "exempts it from future automatic archival"
    ) in out


def test_restore_omits_pin_hint_on_failure(monkeypatch, capsys):
    import hermes_cli.curator as curator_cli
    from tools import skill_usage

    monkeypatch.setattr(
        skill_usage, "restore_skill",
        lambda name: (False, f"skill '{name}' not found in archive"),
    )

    rc = curator_cli._cmd_restore(_ns(skill="missing-skill"))
    assert rc == 1
    out = capsys.readouterr().out
    assert "curator: skill 'missing-skill' not found in archive" in out
    assert "hermes curator pin" not in out
    assert "activity clock anchored" not in out


# ─── purge ──────────────────────────────────────────────────────────────────


def test_purge_ages_an_archive_from_when_it_was_archived(tmp_path, monkeypatch):
    """The TTL counts from archival, not from the skill's last edit: a long-idle skill the
    curator archives today must survive `purge --days 30`."""
    import os
    import time

    import hermes_cli.curator as curator_cli
    from tools import skill_usage

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skill_dir = tmp_path / "skills" / "old-helper"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: old-helper\ndescription: x\n---\n# body\n", encoding="utf-8")
    long_ago = time.time() - 100 * 86400
    for path in (skill_dir / "SKILL.md", skill_dir):
        os.utime(path, (long_ago, long_ago))
    skill_usage.record_created("old-helper", agent_created=True)
    ok, msg = skill_usage.archive_skill("old-helper")
    assert ok, msg
    # A stale archived_at (left by a manual un-archive + re-archive) must not beat the fresh mtime.
    usage = skill_usage.load_usage()
    usage["old-helper"]["archived_at"] = "2000-01-01T00:00:00+00:00"
    assert skill_usage.save_usage(usage)

    assert curator_cli._cmd_purge(_ns(days=30, dry_run=False, yes=True)) == 0
    assert (tmp_path / "skills" / ".archive" / "old-helper" / "SKILL.md").is_file()


def test_purge_prefers_recorded_archived_at_over_a_stale_dir_mtime(tmp_path, monkeypatch):
    """An archive made before the mtime stamp keeps an old dir mtime; its usage record's
    archived_at (today) is what the TTL counts from."""
    import os
    import time

    import hermes_cli.curator as curator_cli
    from tools import skill_usage

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skill_dir = tmp_path / "skills" / "legacy"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: legacy\ndescription: x\n---\n# body\n", encoding="utf-8")
    skill_usage.record_created("legacy", agent_created=True)
    ok, msg = skill_usage.archive_skill("legacy")
    assert ok, msg
    archived = tmp_path / "skills" / ".archive" / "legacy"
    long_ago = time.time() - 100 * 86400
    os.utime(archived, (long_ago, long_ago))
    # A legacy archive flattened under its folder name: the record is keyed by the
    # SKILL.md frontmatter name, so that is where its archived_at must be read from.
    flattened = tmp_path / "skills" / ".archive" / "accelerate"
    flattened.mkdir()
    (flattened / "SKILL.md").write_text(
        "---\nname: huggingface-accelerate\ndescription: x\n---\n# body\n", encoding="utf-8")
    os.utime(flattened, (long_ago, long_ago))
    usage = skill_usage.load_usage()
    usage["huggingface-accelerate"] = {
        "state": skill_usage.STATE_ARCHIVED, "archived_at": usage["legacy"]["archived_at"]}
    assert skill_usage.save_usage(usage)

    assert curator_cli._cmd_purge(_ns(days=30, dry_run=False, yes=True)) == 0
    assert (archived / "SKILL.md").is_file()
    assert (flattened / "SKILL.md").is_file()


def _aged_archive(home, name, files):
    import os

    folder = home / "skills" / ".archive" / name
    for rel, data in files.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(data)
    os.utime(folder, (1, 1))
    return folder


def test_purge_only_removes_archives_with_retained_undo(tmp_path, monkeypatch):
    from hermes_cli import curator
    from tools import skill_ledger

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    # The ledger only has room for the newest entry of this batch.
    (tmp_path / "config.yaml").write_text("skills:\n  ledger_max_bytes: 1\n", encoding="utf-8")
    alpha, bravo = (_aged_archive(tmp_path, n, {"SKILL.md": n.encode(), "scripts/run": b"\x00\xff"})
                    for n in ("alpha", "bravo"))

    assert curator.cli_main(["purge", "--yes", "--days", "30"]) == 1
    assert (alpha / "SKILL.md").read_bytes() == b"alpha"
    assert not bravo.exists()
    row, = skill_ledger.list_entries()
    assert curator.cli_main(["rollback", row["id"], "--yes"]) == 0
    assert (bravo / "scripts" / "run").read_bytes() == b"\x00\xff"


def test_purge_undo_restores_only_archived_files_but_archive_undo_uses_the_backup(tmp_path, monkeypatch):
    from agent import curator_backup
    from hermes_cli import curator
    from tools import skill_ledger, skill_usage

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    live = tmp_path / "skills" / "bread"
    (live / "references").mkdir(parents=True)
    (live / "SKILL.md").write_text("---\nname: bread\ndescription: x\n---\nBake.\n", encoding="utf-8")
    (live / "references" / "doc.md").write_text("recipe", encoding="utf-8")
    assert curator_backup.snapshot_skills()
    (live / "references" / "doc.md").unlink()
    assert skill_usage.archive_skill("bread")[0]
    archived_entry = skill_ledger.list_entries(skill="bread")[0]["id"]
    archive = _aged_archive(tmp_path, "bread", {})
    usage = skill_usage.load_usage()
    usage.pop("bread", None)
    assert skill_usage.save_usage(usage)

    assert curator.cli_main(["purge", "--yes", "--days", "30"]) == 0
    assert not archive.exists()
    purge_entry = skill_ledger.list_entries(skill="bread")[0]["id"]
    assert curator.cli_main(["rollback", purge_entry, "--yes"]) == 0
    assert [p.name for p in archive.rglob("*") if p.is_file()] == ["SKILL.md"]
    assert curator.cli_main(["rollback", archived_entry, "--yes"]) == 0
    assert (live / "references" / "doc.md").read_text(encoding="utf-8") == "recipe"


# ─── prune ──────────────────────────────────────────────────────────────────


# ─── argparse wiring ────────────────────────────────────────────────────────


