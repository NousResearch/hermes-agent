"""Tests for tools/skill_usage.py — sidecar telemetry + provenance filtering."""

import json
import multiprocessing as mp
import os
from pathlib import Path

import pytest


def _bump_view_many(hermes_home: str, skill_name: str, iterations: int) -> None:
    os.environ["HERMES_HOME"] = hermes_home
    from tools.skill_usage import bump_view

    for _ in range(iterations):
        bump_view(skill_name)


@pytest.fixture
def skills_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with a clean skills/ dir for each test.

    Pins ``curator.prune_builtins`` OFF so the bundled/hub-protection tests in
    this module exercise the off-path semantics regardless of the shipped
    default. Tests that want built-ins to be curation-eligible flip it back on
    explicitly via ``monkeypatch.setattr(mod, "_prune_builtins_enabled", ...)``.
    """
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "skills").mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    # Force skill_usage module to re-resolve paths per test
    import importlib
    import tools.skill_usage as mod
    importlib.reload(mod)
    monkeypatch.setattr(mod, "_prune_builtins_enabled", lambda: False)
    return home


def _write_skill(skills_dir: Path, name: str, category: str = ""):
    """Create a minimal SKILL.md with a name: frontmatter field."""
    if category:
        d = skills_dir / category / name
    else:
        d = skills_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"""---
name: {name}
description: test skill
---

# body
""",
        encoding="utf-8",
    )
    return d


# ---------------------------------------------------------------------------
# Round-trip
# ---------------------------------------------------------------------------



def test_get_record_missing_returns_empty_record(skills_home):
    from tools.skill_usage import get_record
    rec = get_record("nonexistent")
    assert rec["use_count"] == 0
    assert rec["view_count"] == 0
    assert rec["state"] == "active"
    assert rec["pinned"] is False
    assert rec["archived_at"] is None


def test_load_usage_handles_corrupt_file(skills_home):
    from tools.skill_usage import load_usage, _usage_file
    _usage_file().write_text("{ not json }", encoding="utf-8")
    assert load_usage() == {}


# ---------------------------------------------------------------------------
# Counter bumps
# ---------------------------------------------------------------------------

def test_bump_view_increments_and_timestamps(skills_home):
    from tools.skill_usage import bump_view, get_record
    bump_view("my-skill")
    bump_view("my-skill")
    rec = get_record("my-skill")
    assert rec["view_count"] == 2
    assert rec["last_viewed_at"] is not None


def test_skill_reuse_and_post_patch_reuse_are_derived_atomically(
    skills_home,
    monkeypatch,
):
    from hermes_cli import lifecycle
    from tools.skill_usage import bump_patch, bump_use, get_record, record_created

    events = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: True)
    monkeypatch.setattr(
        lifecycle,
        "invoke_hook",
        lambda name, **kwargs: events.append((name, kwargs)),
    )

    record_created("private-skill-name", agent_created=True, task_id="task")
    bump_use("private-skill-name", task_id="task")
    bump_use("private-skill-name", task_id="task")
    bump_patch("private-skill-name", task_id="task")
    bump_use("private-skill-name", task_id="task")
    bump_use("private-skill-name", task_id="task")

    loaded = [event for _, event in events if event["action"] == "loaded"]
    assert [event["reused"] for event in loaded] == [False, True, True, True]
    assert [event["reuse_after_patch"] for event in loaded] == [
        False,
        False,
        True,
        False,
    ]
    assert all(event["provenance"] == "agent_created" for event in loaded)
    record = get_record("private-skill-name")
    assert record["use_count"] == 4
    assert record["patch_generation"] == 1
    assert record["last_reused_patch_generation"] == 1

def test_skill_state_events_emit_only_for_real_transitions(skills_home, monkeypatch):
    from hermes_cli import lifecycle
    from tools.skill_usage import (
        STATE_ACTIVE,
        STATE_ARCHIVED,
        STATE_STALE,
        record_created,
        set_state,
    )

    events = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: True)
    monkeypatch.setattr(
        lifecycle,
        "invoke_hook",
        lambda name, **kwargs: events.append(kwargs),
    )

    record_created("my-skill", agent_created=True)
    set_state("my-skill", STATE_STALE)
    set_state("my-skill", STATE_STALE)
    set_state("my-skill", STATE_ARCHIVED)
    set_state("my-skill", STATE_ARCHIVED)
    set_state("my-skill", STATE_ACTIVE)
    set_state("my-skill", STATE_ACTIVE)

    assert [event["action"] for event in events] == [
        "created",
        "stale",
        "archived",
        "restored",
    ]

def test_skill_event_is_not_emitted_when_usage_state_cannot_commit(
    skills_home,
    monkeypatch,
):
    from hermes_cli import lifecycle
    from tools import skill_usage

    events = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: True)
    monkeypatch.setattr(
        lifecycle,
        "invoke_hook",
        lambda name, **kwargs: events.append(kwargs),
    )
    monkeypatch.setattr(skill_usage, "save_usage", lambda data: False)

    skill_usage.bump_use("private-skill-name")

    assert events == []

def test_installed_lifecycle_uses_persisted_provenance_when_hub_lookup_misses(
    skills_home,
    monkeypatch,
):
    from hermes_cli import lifecycle
    from tools import skill_usage

    events = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: True)
    monkeypatch.setattr(
        lifecycle,
        "invoke_hook",
        lambda name, **kwargs: events.append(kwargs),
    )
    monkeypatch.setattr(skill_usage, "is_hub_installed", lambda _name: False)
    monkeypatch.setattr(skill_usage, "is_bundled", lambda _name: False)

    skill_usage.record_installed("private-installed-skill")

    assert len(events) == 1
    assert events[0]["action"] == "installed"
    assert events[0]["provenance"] == "installed"

def test_created_skill_does_not_inherit_stale_identity_or_continuity(
    skills_home,
    monkeypatch,
):
    from hermes_cli import lifecycle
    from tools import skill_usage

    events = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: True)
    monkeypatch.setattr(
        lifecycle,
        "invoke_hook",
        lambda name, **kwargs: events.append(kwargs),
    )
    skill_usage.save_usage({
        "recreated": {
            "created_by": "agent",
            "use_count": 11,
            "patch_count": 4,
            "patch_generation": 4,
            "last_reused_patch_generation": 3,
            "pinned": True,
            "state": skill_usage.STATE_ARCHIVED,
        }
    })

    skill_usage.record_created("recreated", agent_created=False)
    skill_usage.bump_use("recreated")

    record = skill_usage.get_record("recreated")
    assert record["created_by"] == "learn"  # foreground re-create: learning-signal marker, not curator opt-in
    assert record["use_count"] == 1
    assert record["patch_count"] == 0
    assert record["patch_generation"] == 0
    assert record["last_reused_patch_generation"] == 0
    assert record["pinned"] is False
    assert record["state"] == skill_usage.STATE_ACTIVE
    assert [event["provenance"] for event in events] == ["local", "local"]
    assert events[-1]["reused"] is False
    assert events[-1]["reuse_after_patch"] is False

def test_malformed_usage_counters_recover_without_losing_patch_reuse(
    skills_home,
    monkeypatch,
):
    from hermes_cli import lifecycle
    from tools import skill_usage

    events = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: True)
    monkeypatch.setattr(
        lifecycle,
        "invoke_hook",
        lambda name, **kwargs: events.append(kwargs),
    )
    skill_usage.save_usage({
        "damaged": {
            "view_count": "not-a-number",
            "use_count": "not-a-number",
            "patch_generation": 1,
            "last_reused_patch_generation": 999,
        }
    })

    skill_usage.bump_view("damaged")
    skill_usage.bump_use("damaged")
    skill_usage.bump_patch("damaged")
    skill_usage.bump_use("damaged")

    record = skill_usage.get_record("damaged")
    assert record["view_count"] == 1
    assert record["use_count"] == 2
    assert record["patch_generation"] == 2
    assert record["last_reused_patch_generation"] == 2
    loaded = [event for event in events if event["action"] == "loaded"]
    assert [event["reused"] for event in loaded] == [False, True]
    assert [event["reuse_after_patch"] for event in loaded] == [False, True]

def test_registered_skill_view_counts_view_and_use_in_one_write(skills_home, monkeypatch):
    from tools import skill_usage
    from tools.skills_tool import _skill_view_with_bump

    skill = skills_home / "skills" / "seen"
    skill.mkdir(parents=True, exist_ok=True)
    (skill / "SKILL.md").write_text("---\nname: seen\ndescription: d\n---\nbody\n", encoding="utf-8")
    saves = []
    real_save = skill_usage.save_usage
    monkeypatch.setattr(skill_usage, "save_usage", lambda data: saves.append(1) or real_save(data))

    assert json.loads(_skill_view_with_bump({"name": "seen"}))["success"] is True

    record = skill_usage.load_usage()["seen"]
    assert (record["view_count"], record["use_count"]) == (1, 1)
    assert record["last_viewed_at"] and record["last_used_at"]
    assert len(saves) == 1
    if os.name == "posix":
        assert skill_usage._usage_file().stat().st_mode & 0o077 == 0


def test_bumps_do_not_corrupt_other_skills(skills_home):
    from tools.skill_usage import bump_view, bump_use, get_record
    bump_view("skill-a")
    bump_use("skill-b")
    bump_view("skill-a")
    assert get_record("skill-a")["view_count"] == 2
    assert get_record("skill-a")["use_count"] == 0
    assert get_record("skill-b")["use_count"] == 1


def test_concurrent_bump_view_preserves_all_updates(skills_home):
    from tools.skill_usage import get_record

    process_count = 6
    iterations = 25
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(
            target=_bump_view_many,
            args=(str(skills_home), "shared-skill", iterations),
        )
        for _ in range(process_count)
    ]

    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=20)

    for process in processes:
        assert process.exitcode == 0
    assert get_record("shared-skill")["view_count"] == process_count * iterations


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------



def test_restoring_from_archive_clears_timestamp(skills_home):
    from tools.skill_usage import set_state, get_record, STATE_ARCHIVED, STATE_ACTIVE
    set_state("x", STATE_ARCHIVED)
    assert get_record("x")["archived_at"] is not None
    set_state("x", STATE_ACTIVE)
    assert get_record("x")["archived_at"] is None


def test_archive_and_restore_key_on_skill_name_not_directory_name(skills_home):
    """`mlops/training/accelerate` is the skill `huggingface-accelerate`: archive lands under the NAME,
    and an older archive flattened under the directory name is still found by `restore_skill`."""
    from tools.skill_usage import archive_skill, mark_agent_created, restore_skill
    skills_dir = skills_home / "skills"
    d = skills_dir / "training" / "accelerate"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text("---\nname: huggingface-accelerate\ndescription: x\n---\n", encoding="utf-8")
    mark_agent_created("huggingface-accelerate")

    ok, msg = archive_skill("huggingface-accelerate")
    assert ok, msg
    assert (skills_dir / ".archive" / "huggingface-accelerate" / "SKILL.md").exists()
    ok, msg = restore_skill("huggingface-accelerate")
    assert ok, msg
    assert (skills_dir / "training" / "accelerate" / "SKILL.md").exists()

    # Legacy layout: archived under the directory name by an older build.
    (skills_dir / "training" / "accelerate").rename(skills_dir / ".archive" / "accelerate")
    ok, msg = restore_skill("huggingface-accelerate")
    assert ok, msg
    assert (skills_dir / "huggingface-accelerate" / "SKILL.md").exists()


def test_archive_restore_returns_skill_to_its_category(skills_home):
    """Archive records where the skill lived; restore puts it back there (#173170), recreating the
    category folder if it was removed while the skill was archived."""
    import shutil

    from tools.skill_usage import archive_skill, get_record, mark_agent_created, restore_skill
    skills_dir = skills_home / "skills"
    _write_skill(skills_dir, "foo", category="productivity")
    mark_agent_created("foo")

    ok, msg = archive_skill("foo")
    assert ok, msg
    assert get_record("foo")["archived_from"] == "productivity/foo"
    assert get_record("foo")["archived_generation"] == "foo"
    assert get_record("foo")["archive_generations"]["foo"]["archived_from"] == "productivity/foo"
    shutil.rmtree(skills_dir / "productivity")

    ok, msg = restore_skill("foo")
    assert ok, msg
    assert (skills_dir / "productivity" / "foo" / "SKILL.md").exists()
    assert not (skills_dir / "foo").exists()
    assert get_record("foo")["archived_from"] is None
    assert get_record("foo")["archived_generation"] is None
    assert get_record("foo")["archive_generations"] == {}


def test_restore_ignores_archived_from_outside_skills_tree(skills_home):
    """A tampered/stale ``archived_from`` never restores outside ``skills/`` or into ``.archive/``;
    the skill falls back to the flat layout."""
    from tools.skill_usage import archive_skill, load_usage, mark_agent_created, restore_skill, save_usage
    skills_dir = skills_home / "skills"
    _write_skill(skills_dir, "evil")
    mark_agent_created("evil")
    ok, msg = archive_skill("evil")
    assert ok, msg
    data = load_usage()
    data["evil"]["archived_from"] = "../outside"
    data["evil"]["archive_generations"]["evil"]["archived_from"] = "../outside"
    save_usage(data)

    ok, msg = restore_skill("evil")
    assert ok, msg
    assert (skills_dir / "evil" / "SKILL.md").exists()
    assert not (skills_home / "outside").exists()


def test_archive_refuses_half_move_when_folder_in_use(skills_home, monkeypatch):
    """A rename that fails for a reason other than cross-device (folder in use) must not fall back to
    copy-then-delete: that leaves the live folder empty and the only copy in the archive (#173170)."""
    from tools.skill_usage import archive_skill, mark_agent_created
    skills_dir = skills_home / "skills"
    _write_skill(skills_dir, "bar")
    mark_agent_created("bar")
    real_rename = Path.rename

    def in_use(self, target):
        if self.name == "bar":
            raise PermissionError(13, "folder in use")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", in_use)
    ok, msg = archive_skill("bar")
    assert not ok
    assert (skills_dir / "bar" / "SKILL.md").exists()
    assert not (skills_dir / ".archive" / "bar").exists()


def test_archive_cross_device_rename_still_falls_back_to_copy(skills_home, monkeypatch):
    """EXDEV is the one rename failure the copy fallback exists for; it must keep working."""
    import errno

    from tools.skill_usage import archive_skill, mark_agent_created, restore_skill
    skills_dir = skills_home / "skills"
    _write_skill(skills_dir, "baz")
    mark_agent_created("baz")
    real_rename = Path.rename

    def cross_device(self, target):
        if self.name == "baz":
            raise OSError(errno.EXDEV, "cross-device link")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", cross_device)
    ok, msg = archive_skill("baz")
    assert ok, msg
    assert (skills_dir / ".archive" / "baz" / "SKILL.md").exists()
    assert not (skills_dir / "baz").exists()
    monkeypatch.setattr(Path, "rename", real_rename)
    ok, msg = restore_skill("baz")
    assert ok, msg
    assert (skills_dir / "baz" / "SKILL.md").exists()


def test_restore_refuses_when_live_skill_with_same_name_exists(skills_home):
    """Restoring must not leave two live skills with one name, in either layout: a category
    archive with a new flat skill, or a legacy flat archive with a new category skill."""
    from tools.skill_usage import archive_skill, load_usage, mark_agent_created, restore_skill, save_usage
    skills_dir = skills_home / "skills"

    _write_skill(skills_dir, "foo", category="productivity")
    mark_agent_created("foo")
    ok, msg = archive_skill("foo")
    assert ok, msg
    _write_skill(skills_dir, "foo")  # new flat skill took the name
    ok, msg = restore_skill("foo")
    assert not ok
    assert (skills_dir / ".archive" / "foo" / "SKILL.md").exists()
    assert not (skills_dir / "productivity" / "foo").exists()

    _write_skill(skills_dir, "qux")
    mark_agent_created("qux")
    ok, msg = archive_skill("qux")
    assert ok, msg
    data = load_usage()
    data["qux"].update(archived_from=None, archived_generation=None, archive_generations={})  # legacy
    save_usage(data)
    _write_skill(skills_dir, "qux", category="productivity")
    ok, msg = restore_skill("qux")
    assert not ok
    assert (skills_dir / ".archive" / "qux" / "SKILL.md").exists()
    assert not (skills_dir / "qux").exists()


def test_archive_cross_device_partial_delete_rolls_back_and_retries(skills_home, monkeypatch):
    """F2: deleting the source fails after removing a support file. The live package
    is restored exact from the complete copy (verified), the copy is dropped, state
    stays active with no archive ledger entry, and the retry archives clean."""
    import errno
    import shutil

    from types import SimpleNamespace

    import hermes_cli.curator as curator_cli
    from tools import skill_ledger
    from tools.skill_usage import archive_skill, get_record, mark_agent_created, restore_skill
    skills_dir = skills_home / "skills"
    _write_skill(skills_dir, "baz")
    (skills_dir / "baz" / "references").mkdir()
    (skills_dir / "baz" / "references" / "notes.md").write_text("x", encoding="utf-8")
    mark_agent_created("baz")
    real_rename = Path.rename
    real_rmtree = shutil.rmtree

    def cross_device(self, target):
        if self.name == "baz":
            raise OSError(errno.EXDEV, "cross-device link")
        return real_rename(self, target)

    def partial_delete(path, *args, **kwargs):
        if Path(path) == skills_dir / "baz":
            (skills_dir / "baz" / "references" / "notes.md").unlink()
            raise PermissionError(13, "file in use")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(Path, "rename", cross_device)
    monkeypatch.setattr(shutil, "rmtree", partial_delete)
    assert curator_cli._cmd_archive(SimpleNamespace(skill="baz")) == 1
    assert (skills_dir / "baz" / "references" / "notes.md").read_text(encoding="utf-8") == "x"
    assert not (skills_dir / ".archive" / "baz").exists()
    record = get_record("baz")
    assert record["state"] == "active"
    assert record["interrupted_relocation"] is None
    assert [r for r in skill_ledger.list_entries(skill="baz") if r["action"] == "archive"] == []

    monkeypatch.setattr(Path, "rename", real_rename)
    monkeypatch.setattr(shutil, "rmtree", real_rmtree)
    assert curator_cli._cmd_archive(SimpleNamespace(skill="baz")) == 0
    assert (skills_dir / ".archive" / "baz" / "references" / "notes.md").exists()
    ok, msg = restore_skill("baz")
    assert ok, msg
    assert (skills_dir / "baz" / "references" / "notes.md").exists()


def test_restore_after_ledger_rollback_and_rearchive_resolves_live_skill(skills_home):
    """F1: archive -> ledger rollback (leaves an empty archive dir) -> edit -> archive
    -> restore must land the updated package live, not move the empty directory."""
    from types import SimpleNamespace

    import hermes_cli.curator as curator_cli
    from tools import skill_ledger
    from tools.skill_usage import _find_skill_dir, get_record, mark_agent_created

    skills_dir = skills_home / "skills"
    skill = _write_skill(skills_dir, "witness", category="alpha")
    (skill / "support.txt").write_text("first", encoding="utf-8")
    mark_agent_created("witness")

    assert curator_cli._cmd_archive(SimpleNamespace(skill="witness")) == 0
    entry = skill_ledger.list_entries(skill="witness")[0]
    ok, msg = skill_ledger.rollback_entry(entry["id"])
    assert ok, msg
    (skill / "support.txt").write_text("updated", encoding="utf-8")

    assert curator_cli._cmd_archive(SimpleNamespace(skill="witness")) == 0
    assert curator_cli._cmd_restore(SimpleNamespace(skill="witness")) == 0
    assert _find_skill_dir("witness") == skill
    assert (skill / "support.txt").read_text(encoding="utf-8") == "updated"
    assert get_record("witness")["interrupted_relocation"] is None


def test_restore_binds_bytes_to_their_own_generation_and_category(skills_home):
    """F1: two same-name generations from different categories — the bound (latest)
    generation restores its own bytes to its own category, and the older generation
    remains restorable to its category afterwards."""
    import shutil

    from tools.skill_usage import archive_skill, get_record, mark_agent_created, restore_skill

    skills_dir = skills_home / "skills"
    alpha = _write_skill(skills_dir, "witness", category="alpha")
    (alpha / "support.txt").write_text("first", encoding="utf-8")
    mark_agent_created("witness")
    ok, msg = archive_skill("witness")
    assert ok, msg

    beta = _write_skill(skills_dir, "witness", category="beta")
    (beta / "support.txt").write_text("second", encoding="utf-8")
    ok, msg = archive_skill("witness")
    assert ok, msg
    record = get_record("witness")
    assert record["archived_from"] == "beta/witness"
    assert record["archive_generations"][record["archived_generation"]]["archived_from"] == "beta/witness"
    assert record["archive_generations"]["witness"]["archived_from"] == "alpha/witness"

    ok, msg = restore_skill("witness")
    assert ok, msg
    assert (beta / "support.txt").read_text(encoding="utf-8") == "second"
    assert not alpha.exists()
    assert (skills_dir / ".archive" / "witness" / "support.txt").read_text(encoding="utf-8") == "first"

    shutil.rmtree(beta)
    ok, msg = restore_skill("witness")
    assert ok, msg
    assert (alpha / "support.txt").read_text(encoding="utf-8") == "first"
    assert get_record("witness")["archive_generations"] == {}


def test_restore_skips_empty_candidate_for_valid_timestamped_generation(skills_home):
    """F1: an empty exact-name directory never wins over a valid generation."""
    from tools.skill_usage import load_usage, mark_agent_created, restore_skill, save_usage

    skills_dir = skills_home / "skills"
    (skills_dir / ".archive" / "witness").mkdir(parents=True)
    generation = skills_dir / ".archive" / "witness-20260101000000"
    generation.mkdir(parents=True)
    (generation / "SKILL.md").write_text(
        "---\nname: witness\ndescription: x\n---\n", encoding="utf-8")
    (generation / "support.txt").write_text("updated", encoding="utf-8")
    mark_agent_created("witness")
    data = load_usage()
    data["witness"].update(state="archived", archived_from="alpha/witness")
    assert save_usage(data)

    ok, msg = restore_skill("witness")
    assert ok, msg
    assert (skills_dir / "alpha" / "witness" / "support.txt").read_text(encoding="utf-8") == "updated"


def test_restore_refuses_ambiguous_unbound_generations(skills_home):
    """F1: several valid generations with no binding — refuse, naming them, rather
    than pairing one generation's bytes with another's origin."""
    from tools.skill_usage import load_usage, mark_agent_created, restore_skill, save_usage

    skills_dir = skills_home / "skills"
    for dirname, body in (("witness", "first"), ("witness-20260101000000", "second")):
        generation = skills_dir / ".archive" / dirname
        generation.mkdir(parents=True)
        (generation / "SKILL.md").write_text(
            "---\nname: witness\ndescription: x\n---\n", encoding="utf-8")
        (generation / "support.txt").write_text(body, encoding="utf-8")
    mark_agent_created("witness")
    data = load_usage()
    data["witness"].update(state="archived", archived_from="beta/witness",
                           archived_generation=None, archive_generations={})
    assert save_usage(data)

    ok, msg = restore_skill("witness")
    assert not ok
    assert "multiple archived generations" in msg
    assert not (skills_dir / "beta" / "witness").exists()
    assert (skills_dir / ".archive" / "witness" / "support.txt").exists()
    assert (skills_dir / ".archive" / "witness-20260101000000" / "support.txt").exists()


def test_archive_origin_commit_failure_never_reports_success(skills_home, monkeypatch):
    """F3: failing the save that carries the origin (receipt or terminal commit)
    must not produce a successful archive that later restores flat."""
    from tools import skill_usage

    skills_dir = skills_home / "skills"
    skill = _write_skill(skills_dir, "witness", category="alpha")
    skill_usage.mark_agent_created("witness")
    real_save = skill_usage.save_usage
    failed = []

    def fail_origin_save(data):
        record = data.get("witness", {})
        if record.get("archived_from") and not failed:
            failed.append(True)
            return False
        return real_save(data)

    monkeypatch.setattr(skill_usage, "save_usage", fail_origin_save)
    ok, _msg = skill_usage.archive_skill("witness")
    assert not ok
    assert (skill / "SKILL.md").exists()
    assert skill_usage.get_record("witness")["state"] == "active"
    assert not (skills_dir / ".archive" / "witness").exists()

    monkeypatch.setattr(skill_usage, "save_usage", real_save)
    ok, msg = skill_usage.archive_skill("witness")
    assert ok, msg
    ok, msg = skill_usage.restore_skill("witness")
    assert ok, msg
    assert (skill / "SKILL.md").exists()
    assert not (skills_dir / "witness").exists()


def test_archive_terminal_commit_failure_compensates_the_move(skills_home, monkeypatch):
    """F3: if the terminal state+generation+origin commit fails after the move, the
    package is returned live and a retry archives/restores to the category."""
    from tools import skill_usage

    skills_dir = skills_home / "skills"
    skill = _write_skill(skills_dir, "witness", category="alpha")
    skill_usage.mark_agent_created("witness")
    real_save = skill_usage.save_usage
    failed = []

    def fail_terminal_save(data):
        record = data.get("witness", {})
        if record.get("state") == "archived" and record.get("interrupted_relocation") is None and not failed:
            failed.append(True)
            return False
        return real_save(data)

    monkeypatch.setattr(skill_usage, "save_usage", fail_terminal_save)
    ok, msg = skill_usage.archive_skill("witness")
    assert not ok
    assert "could not commit" in msg
    assert (skill / "SKILL.md").exists()
    assert not (skills_dir / ".archive" / "witness").exists()
    record = skill_usage.get_record("witness")
    assert record["state"] == "active"
    assert record["interrupted_relocation"] is None

    monkeypatch.setattr(skill_usage, "save_usage", real_save)
    import importlib
    importlib.reload(skill_usage)  # restart: recovery state comes from disk, not memory
    ok, msg = skill_usage.archive_skill("witness")
    assert ok, msg
    ok, msg = skill_usage.restore_skill("witness")
    assert ok, msg
    assert (skill / "SKILL.md").exists()
    assert not (skills_dir / "witness").exists()


def test_restore_terminal_commit_failure_compensates_the_move(skills_home, monkeypatch):
    """F3, restore side: a failed clear/state commit returns the package to its
    archive generation; the retry restores it to its category."""
    from tools import skill_usage

    skills_dir = skills_home / "skills"
    skill = _write_skill(skills_dir, "witness", category="alpha")
    skill_usage.mark_agent_created("witness")
    ok, msg = skill_usage.archive_skill("witness")
    assert ok, msg
    real_save = skill_usage.save_usage
    failed = []

    def fail_terminal_save(data):
        record = data.get("witness", {})
        if record.get("state") == "active" and record.get("interrupted_relocation") is None and not failed:
            failed.append(True)
            return False
        return real_save(data)

    monkeypatch.setattr(skill_usage, "save_usage", fail_terminal_save)
    ok, msg = skill_usage.restore_skill("witness")
    assert not ok
    assert "could not commit" in msg
    assert not skill.exists()
    assert (skills_dir / ".archive" / "witness" / "SKILL.md").exists()
    record = skill_usage.get_record("witness")
    assert record["state"] == "archived"
    assert record["archived_generation"] == "witness"
    assert record["interrupted_relocation"] is None

    monkeypatch.setattr(skill_usage, "save_usage", real_save)
    ok, msg = skill_usage.restore_skill("witness")
    assert ok, msg
    assert (skill / "SKILL.md").exists()


def test_restore_cross_device_partial_delete_rolls_back_and_retries(skills_home, monkeypatch):
    """F2, restore side: a partial delete of the archive source after the copy
    restores the archive package exact, drops the live copy, and retries clean."""
    import errno
    import shutil

    from tools.skill_usage import archive_skill, get_record, mark_agent_created, restore_skill

    skills_dir = skills_home / "skills"
    skill = _write_skill(skills_dir, "baz")
    (skill / "support.txt").write_text("x", encoding="utf-8")
    mark_agent_created("baz")
    ok, msg = archive_skill("baz")
    assert ok, msg
    archived = skills_dir / ".archive" / "baz"
    real_rename, real_rmtree = Path.rename, shutil.rmtree

    def cross_device(self, target):
        if self == archived:
            raise OSError(errno.EXDEV, "cross-device link")
        return real_rename(self, target)

    def partial_delete(path, *args, **kwargs):
        if Path(path) == archived:
            (archived / "support.txt").unlink()
            raise PermissionError(13, "file in use")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(Path, "rename", cross_device)
    monkeypatch.setattr(shutil, "rmtree", partial_delete)
    ok, _msg = restore_skill("baz")
    assert not ok
    assert (archived / "support.txt").read_text(encoding="utf-8") == "x"
    assert not skill.exists()
    assert get_record("baz")["state"] == "archived"

    monkeypatch.setattr(Path, "rename", real_rename)
    monkeypatch.setattr(shutil, "rmtree", real_rmtree)
    ok, msg = restore_skill("baz")
    assert ok, msg
    assert (skill / "support.txt").read_text(encoding="utf-8") == "x"


def test_interrupted_archive_receipt_reconciles_partial_live_copy(skills_home):
    """F2: a durable receipt identifies the complete archive and the partial live
    remainder; restore recovers the live package exact instead of refusing it as a
    duplicate, and archive finishes the move instead."""
    from tools.skill_usage import (
        archive_skill, get_record, load_usage, mark_agent_created, restore_skill, save_usage)

    skills_dir = skills_home / "skills"
    skill = _write_skill(skills_dir, "witness", category="alpha")
    (skill / "support.txt").write_text("complete", encoding="utf-8")
    mark_agent_created("witness")
    ok, msg = archive_skill("witness")
    assert ok, msg
    # Simulate the interrupted state: complete archive, partial live remainder, receipt.
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: witness\ndescription: test skill\n---\n\n# body\n", encoding="utf-8")
    data = load_usage()
    data["witness"].update(state="active", interrupted_relocation={
        "version": 1, "action": "archive", "source": "alpha/witness",
        "destination": ".archive/witness", "generation": "witness",
        "archived_from": "alpha/witness", "archived_at": data["witness"]["archived_at"],
        "previous_state": "active", "previous_archived_generation": None,
        "previous_archived_from": None, "previous_generation_entry": None})
    assert save_usage(data)

    ok, msg = restore_skill("witness")
    assert ok, msg
    assert (skill / "support.txt").read_text(encoding="utf-8") == "complete"
    assert not (skills_dir / ".archive" / "witness").exists()
    record = get_record("witness")
    assert record["state"] == "active"
    assert record["interrupted_relocation"] is None


def test_forget_removes_record(skills_home):
    from tools.skill_usage import bump_view, forget, load_usage
    bump_view("x")
    assert "x" in load_usage()
    forget("x")
    assert "x" not in load_usage()


# ---------------------------------------------------------------------------
# Provenance filter — the load-bearing safety check
# ---------------------------------------------------------------------------

def test_agent_created_excludes_bundled(skills_home):
    from tools.skill_usage import list_agent_created_skill_names, mark_agent_created
    skills_dir = skills_home / "skills"
    _write_skill(skills_dir, "bundled-skill", category="github")
    _write_skill(skills_dir, "my-skill")
    mark_agent_created("my-skill")
    # Seed a bundled manifest marking bundled-skill as upstream
    (skills_dir / ".bundled_manifest").write_text(
        "bundled-skill:abc123\n", encoding="utf-8",
    )
    names = list_agent_created_skill_names()
    assert "my-skill" in names
    assert "bundled-skill" not in names


def test_is_agent_created(skills_home):
    from tools.skill_usage import is_agent_created
    skills_dir = skills_home / "skills"
    (skills_dir / ".bundled_manifest").write_text("bundled:abc\n", encoding="utf-8")
    hub_dir = skills_dir / ".hub"
    hub_dir.mkdir()
    (hub_dir / "lock.json").write_text(
        json.dumps({"installed": {"hubbed": {}}}), encoding="utf-8",
    )
    assert is_agent_created("my-skill") is True
    assert is_agent_created("bundled") is False
    assert is_agent_created("hubbed") is False


# ---------------------------------------------------------------------------
# Archive / restore
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Telemetry vs curation — usage is tracked for ALL skills; curation is not
# ---------------------------------------------------------------------------


def test_end_to_end_telemetry_tracked_but_lifecycle_refused(skills_home):
    """The combined guarantee under decoupled telemetry/curation:

    - Usage telemetry (view/use/patch) IS recorded for bundled & hub skills.
    - Lifecycle mutations (set_state, set_pinned, archive) are REFUSED for them
      (with pruning off, the fixture default), so no state/pinned/archived flag
      lands and the directories stay on disk.
    """
    from tools.skill_usage import (
        bump_view, bump_use, bump_patch, set_state, set_pinned,
        archive_skill, load_usage, STATE_ACTIVE, STATE_STALE, STATE_ARCHIVED,
    )
    skills_dir = skills_home / "skills"
    _write_skill(skills_dir, "bundled-one")
    _write_skill(skills_dir, "hub-one")
    _write_skill(skills_dir, "mine")

    (skills_dir / ".bundled_manifest").write_text(
        "bundled-one:abc\n", encoding="utf-8",
    )
    hub = skills_dir / ".hub"
    hub.mkdir()
    (hub / "lock.json").write_text(
        json.dumps({"installed": {"hub-one": {}}}), encoding="utf-8",
    )

    for name in ("bundled-one", "hub-one"):
        bump_view(name)
        bump_use(name)
        bump_patch(name)
        set_state(name, STATE_STALE)
        set_state(name, STATE_ARCHIVED)
        set_pinned(name, True)
        ok, _msg = archive_skill(name)
        assert not ok, f"archive_skill(\"{name}\") should refuse"

    data = load_usage()
    # Telemetry landed for both.
    for name in ("bundled-one", "hub-one"):
        assert name in data, f"{name} telemetry should be recorded"
        assert data[name]["view_count"] == 1
        assert data[name]["use_count"] == 1
        assert data[name]["patch_count"] == 1
        # But lifecycle mutators were refused — state stays the default, never
        # archived/stale/pinned, and created_by is never agent.
        assert data[name]["state"] == STATE_ACTIVE
        assert data[name]["archived_at"] is None
        assert data[name]["pinned"] is False
        assert data[name].get("created_by") != "agent"

    # Directories must still be in place on disk.
    assert (skills_dir / "bundled-one" / "SKILL.md").exists()
    assert (skills_dir / "hub-one" / "SKILL.md").exists()

    # The agent-created skill can still be mutated normally.
    bump_view("mine")
    assert load_usage()["mine"]["view_count"] == 1


# ---------------------------------------------------------------------------
# Unmanaged enumeration + adoption
#
# A skill only becomes curator-managed when ``created_by: agent`` lands on its
# usage record, and that only happens for background-review creations. Records
# written before the marker existed carry no key at all, and every foreground
# `skill_manage(create)` leaves it unset — both are curation-eligible yet
# invisible to every automatic transition. These tests pin the contract that
# the blind spot is enumerable and that adoption is an explicit declaration:
# never inferred from telemetry, never silently reached by the curator.
# ---------------------------------------------------------------------------

def _seed_usage(skills_dir: Path, records: dict) -> None:
    (skills_dir / ".usage.json").write_text(
        json.dumps(records, indent=1), encoding="utf-8"
    )


def test_adopt_preserves_the_inactivity_clock(skills_home):
    """Adoption must not reset staleness — it hands over an EXISTING history.

    If adopting re-anchored the clock to now, every legacy skill would buy a
    fresh archive_after_days window, which is the opposite of what the user
    wants when they hand over a library they already stopped using.
    """
    from tools.skill_usage import adopt_skill, get_record, latest_activity_at

    skills_dir = skills_home / "skills"
    _write_skill(skills_dir, "legacy")
    _seed_usage(skills_dir, {
        "legacy": {
            "use_count": 5,
            "patch_count": 7,
            "last_used_at": "2026-04-29T00:00:00+00:00",
            "created_at": "2026-04-28T00:00:00+00:00",
        }
    })
    before = latest_activity_at(get_record("legacy"))

    ok, _msg = adopt_skill("legacy")
    assert ok is True
    rec = get_record("legacy")
    assert latest_activity_at(rec) == before
    assert rec["use_count"] == 5
    assert rec["patch_count"] == 7


@pytest.mark.parametrize("kind", ["bundled", "hub", "protected", "missing"])
def test_adopt_refuses_skills_the_user_does_not_own(skills_home, monkeypatch, kind):
    """Adoption writes a provenance claim, so it must refuse anything with an
    external owner rather than stamping a lie onto the record.

    ``prune_builtins`` is forced ON here (opt-in; the shipped default is off) because that
    is the configuration in which a bundled skill is otherwise curation-
    eligible. With it off, ``mark_agent_created``'s own eligibility gate would
    block the write and this test would pass without exercising adopt's guard
    at all.
    """
    from tools import skill_usage
    from tools.skill_usage import adopt_skill, load_usage

    monkeypatch.setattr(skill_usage, "_prune_builtins_enabled", lambda: True)

    skills_dir = skills_home / "skills"
    if kind == "bundled":
        name = "bundled-one"
        _write_skill(skills_dir, name)
        (skills_dir / ".bundled_manifest").write_text(f"{name}:abc\n", encoding="utf-8")
    elif kind == "hub":
        name = "hub-one"
        _write_skill(skills_dir, name)
        hub = skills_dir / ".hub"
        hub.mkdir()
        (hub / "lock.json").write_text(
            json.dumps({"installed": {name: {}}}), encoding="utf-8",
        )
    elif kind == "protected":
        # Shipped set is currently empty (plan graduated to a built-in
        # command) — stage a sentinel to exercise the mechanism.
        name = "sentinel-protected-skill"
        monkeypatch.setattr(skill_usage, "PROTECTED_BUILTIN_SKILLS", {name})
        _write_skill(skills_dir, name)
    else:
        name = "no-such-skill"

    ok, _msg = adopt_skill(name)
    assert ok is False
    assert load_usage().get(name, {}).get("created_by") != "agent"


def test_adopt_rejects_empty_name(skills_home):
    from tools.skill_usage import adopt_skill

    assert adopt_skill("")[0] is False


def test_foreground_create_stamps_learn_provenance_not_agent(skills_home):
    """A foreground create (e.g. /learn) gets a learning-signal marker ("learn"), never the
    curator-management opt-in ("agent") — /journey shows it, autonomous curation stays off."""
    from tools import skill_usage

    skill_usage.record_created("taught-skill", agent_created=False)
    rec = skill_usage.get_record("taught-skill")
    assert rec["created_by"] == "learn"
    assert not skill_usage.is_curator_managed("taught-skill")
    # And the background path is unchanged.
    skill_usage.record_created("agent-skill", agent_created=True)
    assert skill_usage.get_record("agent-skill")["created_by"] == "agent"
    assert skill_usage.is_curator_managed("agent-skill")


def test_skill_file_lock_is_reentrant_in_thread_and_exclusive_across_threads(tmp_path):
    """A nested acquire of the same lock path in one thread must not deadlock (an atomic
    skill_manage batch holds every target lock while its per-op calls re-acquire them), while a
    second thread still waits until the outer holder releases.
    """
    import threading
    from tools.skill_usage import skill_file_lock

    lock_path = tmp_path / ".locks" / "demo.lock"
    entered = threading.Event()
    other_done = threading.Event()

    def other():
        with skill_file_lock(lock_path):
            other_done.set()

    t = threading.Thread(target=other)
    with skill_file_lock(lock_path):
        with skill_file_lock(lock_path):  # re-entrant: returns immediately
            entered.set()
        t.start()
        assert not other_done.wait(timeout=0.2), "second thread acquired a held lock"
    t.join(timeout=2)
    assert entered.is_set() and other_done.is_set()


# ---------------------------------------------------------------------------
# Content lock (#25083): `locked` beside `pinned`; set_locked is not curation-gated and
# is_locked is strict so the write guard can fail closed on a corrupt sidecar.
# ---------------------------------------------------------------------------


def test_set_locked_round_trip_and_listing(skills_home):
    from tools import skill_usage as mod

    (skills_home / "skills" / "hand-written").mkdir()
    assert mod.is_locked("hand-written") is False  # no sidecar yet
    assert mod.set_locked("hand-written", True) is True  # hand-written: not curation-gated
    assert mod.is_locked("hand-written") is True
    assert mod.locked_skill_names() == ["hand-written"]
    assert mod.get_record("hand-written")["pinned"] is False  # pin axis untouched
    assert mod.set_locked("hand-written", False) is True
    assert mod.is_locked("hand-written") is False
    assert mod.locked_skill_names() == []


def test_is_locked_is_strict_on_a_corrupt_sidecar(skills_home):
    from tools import skill_usage as mod

    (skills_home / "skills" / ".usage.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):  # json.JSONDecodeError; load_usage() would return {} here
        mod.is_locked("anything")
    assert mod.locked_skill_names() == []  # the listing stays best-effort
    with pytest.raises(ValueError):  # ...while the guards' read refuses to guess
        mod.locked_skill_names(strict=True)


def test_is_locked_ignores_malformed_records_but_never_relaxes_a_truthy_flag(skills_home):
    from tools import skill_usage as mod

    (skills_home / "skills" / ".usage.json").write_text(
        json.dumps({"a": "junk", "b": {"locked": "yes"}, "c": {}}), encoding="utf-8")
    assert mod.is_locked("a") is False
    assert mod.is_locked("b") is True
    assert mod.is_locked("c") is False
    assert mod.is_locked("missing") is False


# --- Provenance index: reports must resolve the four lookups once, not per row ---
def test_reports_walk_the_skills_tree_once_not_per_row(skills_home, monkeypatch):
    """A report over N skills must not re-walk the tree N times.

    ``provenance()``/``is_curation_eligible()`` used to fetch hub, bundled and local/external
    answers per row, each with its own directory walk, so ``curated_report()`` was O(N²): 20.9 s
    for 155 rows over a 194-skill library before the index, 0.29 s after. The guard here is the
    invariant, not the clock: the walk count is independent of the number of skills.
    """
    from agent import skill_utils
    from tools import skill_usage as mod

    for i in range(8):
        _write_skill(skills_home / "skills", f"skill-{i}")
    (skills_home / "skills" / ".usage.json").write_text(
        json.dumps({f"skill-{i}": {"created_by": "agent"} for i in range(8)}), encoding="utf-8")

    calls = []
    real = skill_utils.iter_skill_index_files

    def _spy(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(skill_utils, "iter_skill_index_files", _spy)

    assert len(mod.usage_report()) == 8
    assert len(calls) <= 2, f"usage_report walked the skills tree {len(calls)}x for 8 rows"

    calls.clear()
    assert len(mod.curated_report()) == 8
    assert len(calls) <= 2, f"curated_report walked the skills tree {len(calls)}x for 8 rows"


@pytest.mark.parametrize("probe", ["skill-0", "bundle-one", "ghost"])
def test_provenance_index_matches_the_scalar_lookup(skills_home, probe):
    """The index is a cache, not a second opinion: it must agree with the per-name path exactly."""
    from tools import skill_usage as mod

    _write_skill(skills_home / "skills", "skill-0")
    (skills_home / "skills" / ".bundled_manifest").write_text("bundle-one:deadbeef\n", encoding="utf-8")

    index = mod._provenance_index()
    assert mod.provenance(probe, index=index) == mod.provenance(probe)


@pytest.mark.parametrize("probe", ["skill-0", "bundle-one", "ghost"])
def test_curation_eligible_index_matches_the_scalar_lookup(skills_home, probe):
    from tools import skill_usage as mod

    _write_skill(skills_home / "skills", "skill-0")
    (skills_home / "skills" / ".bundled_manifest").write_text("bundle-one:deadbeef\n", encoding="utf-8")

    index = mod._provenance_index()
    assert mod.is_curation_eligible(probe, index=index) == mod.is_curation_eligible(probe)


def test_usage_report_keeps_external_skills_distinct_from_local_copies(skills_home, monkeypatch):
    from agent import skill_utils
    from tools import skill_usage as mod

    local = skills_home / "skills"
    external = local / "mounted"
    monkeypatch.setattr(skill_utils, "get_external_skills_dirs", lambda: [external])
    monkeypatch.setattr(skill_utils, "get_all_skills_dirs", lambda: [local, external])
    _write_skill(external, "remote-only")
    _write_skill(external, "both")
    _write_skill(local, "both")
    owners = {r["name"]: r["provenance"] for r in mod.usage_report()}
    assert owners["remote-only"] == "external"
    assert owners["both"] == "agent"
    assert mod.list_unmanaged_skill_names() == ["both"]


def test_library_scans_look_up_external_roots_once_and_walk_once(skills_home, monkeypatch):
    """Unmanaged list, curator scan and learning graph cost the same lookups for 3 skills as for 12."""
    from agent import learning_graph, skill_utils
    from tools import skill_usage as mod

    counts = {"walks": 0, "roots": 0}
    walk, roots = skill_utils.iter_skill_index_files, skill_utils.get_project_skills_dirs

    def counted_walk(*args, **kwargs):
        counts["walks"] += 1
        return walk(*args, **kwargs)

    def counted_roots():
        counts["roots"] += 1
        return roots()

    monkeypatch.setattr(skill_utils, "iter_skill_index_files", counted_walk)
    monkeypatch.setattr(skill_utils, "get_project_skills_dirs", counted_roots)
    library = skills_home / "skills"
    scans = {"unmanaged": lambda: len(mod.list_unmanaged_skill_names()),
             "managed": lambda: len(mod.list_agent_created_skill_names()),
             "graph": lambda: len(learning_graph.build_skill_nodes([("profile", library)]))}

    def measure():
        seen = {}
        for label, scan in scans.items():
            counts.update(walks=0, roots=0)
            seen[label] = (scan(), dict(counts))
        return seen

    for i in range(3):
        _write_skill(library, f"skill-{i}")
    small = measure()
    for i in range(3, 12):
        _write_skill(library, f"skill-{i}")
    large = measure()

    assert (small["unmanaged"][0], large["unmanaged"][0]) == (3, 12)
    assert (small["graph"][0], large["graph"][0]) == (3, 12)
    assert {k: v[1] for k, v in small.items()} == {k: v[1] for k, v in large.items()}


def test_reports_over_local_skills_never_read_external_dirs(skills_home, monkeypatch):
    """A stale ``skills.external_dirs`` mount must not break (or slow) a report whose rows are all local."""
    from tools import skill_usage as mod

    for name in ("managed", "loose"):
        _write_skill(skills_home / "skills", name)
    mod.adopt_skill("managed")

    def stale_mount():
        raise OSError(116, "Stale file handle")

    monkeypatch.setattr(mod, "_external_skill_names", stale_mount)
    assert [r["name"] for r in mod.curated_report()] == ["managed"]
    assert mod.list_unmanaged_skill_names() == ["loose"]
    assert {r["name"]: r["provenance"] for r in mod.usage_report()} == {"managed": "agent", "loose": "agent"}
