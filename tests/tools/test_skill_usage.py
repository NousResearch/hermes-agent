"""Tests for tools/skill_usage.py — sidecar telemetry + provenance filtering."""

import json
import multiprocessing as mp
import os
import shutil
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

    # Legacy layout: archived under the directory name by an older build.
    (skills_dir / "huggingface-accelerate").rename(skills_dir / ".archive" / "accelerate")
    ok, msg = restore_skill("huggingface-accelerate")
    assert ok, msg
    assert (skills_dir / "huggingface-accelerate" / "SKILL.md").exists()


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


def test_shipped_skill_is_not_agent_created_without_manifest(skills_home, monkeypatch, tmp_path):
    from tools import skill_usage

    shipped = tmp_path / "shipped"
    _write_skill(shipped, "restored-skill")
    monkeypatch.setattr(skill_usage, "get_bundled_skills_dir", lambda _default: shipped)
    _write_skill(skills_home / "skills", "restored-skill")

    assert skill_usage.is_agent_created("restored-skill") is False
    assert skill_usage.provenance("restored-skill") == "bundled"


@pytest.mark.parametrize("customization", ["independent", "support-file"])
def test_same_named_user_skill_remains_local(skills_home, monkeypatch, tmp_path, customization):
    from tools import skill_usage

    shipped = tmp_path / "shipped"
    source = _write_skill(shipped, "github")
    local = _write_skill(skills_home / "skills", "github", category="legacy")
    (source / "reference.txt").write_text("shipped reference")
    (local / "reference.txt").write_text("shipped reference")
    if customization == "independent":
        (local / "SKILL.md").write_text("---\nname: github\n---\nMy independent skill\n")
    else:
        (local / "reference.txt").write_text("customized reference")
    monkeypatch.setattr(skill_usage, "get_bundled_skills_dir", lambda _default: shipped)

    assert skill_usage.provenance("github") == "agent"
    assert skill_usage.is_agent_created("github")
    assert skill_usage.is_curation_eligible("github")
    assert skill_usage.telemetry_provenance("github") == "local"
    assert [r["name"] for r in skill_usage.unmanaged_report()] == ["github"]
    assert skill_usage.adopt_skill("github")[0]
    assert "github" in skill_usage.list_agent_created_skill_names()
    assert skill_usage.archive_skill("github")[0]
    assert not local.exists()
    assert (skills_home / "skills" / ".archive" / "github" / "SKILL.md").exists()
    assert "github" not in skill_usage.read_suppressed_names()


def test_restored_package_matches_at_old_path_ignoring_runtime_cache(skills_home, monkeypatch, tmp_path):
    from tools import skill_usage

    shipped = tmp_path / "shipped"
    source = _write_skill(shipped, "restored", "current")
    local = _write_skill(skills_home / "skills", "restored", "legacy")
    for directory in (source, local):
        (directory / "reference.txt").write_text("same reference")
    (local / "__pycache__").mkdir()
    (local / "__pycache__" / "generated.pyc").write_bytes(b"runtime")
    monkeypatch.setattr(skill_usage, "get_bundled_skills_dir", lambda _default: shipped)

    assert skill_usage.provenance("restored") == "bundled"
    assert not skill_usage.is_curation_eligible("restored")
    assert skill_usage.telemetry_provenance("restored") == "installed"
    assert skill_usage.unmanaged_report() == []
    assert not skill_usage.adopt_skill("restored")[0]
    assert not skill_usage.archive_skill("restored")[0]
    assert local.exists()


def test_pristine_fallback_archive_preserves_suppression(skills_home, monkeypatch, tmp_path):
    from tools import skill_usage
    from tools import skills_sync

    shipped = tmp_path / "shipped"
    _write_skill(shipped, "restored")
    local = _write_skill(skills_home / "skills", "restored", "legacy")
    monkeypatch.setattr(skill_usage, "get_bundled_skills_dir", lambda _default: shipped)
    monkeypatch.setattr(skill_usage, "_prune_builtins_enabled", lambda: True)
    monkeypatch.setattr(skills_sync, "_get_bundled_dir", lambda: shipped)
    monkeypatch.setattr(skills_sync, "_get_optional_dir", lambda: tmp_path / "absent")
    monkeypatch.setattr(skills_sync, "_build_external_skill_index", lambda: set())

    assert skill_usage.archive_skill("restored")[0]
    assert not local.exists()
    assert "restored" in skill_usage.read_suppressed_names()
    assert skill_usage.get_record("restored")["state"] == skill_usage.STATE_ARCHIVED
    assert skills_sync.sync_skills(quiet=True)["suppressed"] == ["restored"]
    assert not (skills_home / "skills" / "restored").exists()
    assert skill_usage.restore_skill("restored")[0]
    assert "restored" not in skill_usage.read_suppressed_names()
    assert skill_usage.provenance("restored") == "bundled"


def test_reports_scan_bundled_tree_once_and_refresh_without_manifest(skills_home, monkeypatch, tmp_path):
    from tools import skill_usage

    shipped = tmp_path / "shipped"
    for i in range(30):
        _write_skill(shipped, f"restored-{i}")
        _write_skill(skills_home / "skills", f"restored-{i}")
        _write_skill(skills_home / "skills", f"custom-{i}")
    monkeypatch.setattr(skill_usage, "get_bundled_skills_dir", lambda _default: shipped)
    scans = []
    original = Path.rglob

    def counted(root, pattern):
        if root == shipped and pattern == "SKILL.md":
            scans.append(root)
        return original(root, pattern)

    monkeypatch.setattr(Path, "rglob", counted)
    rows = skill_usage.usage_report()
    assert len(rows) == 60
    assert len(scans) == 1
    assert sum(r["provenance"] == "bundled" for r in rows) == 30
    assert len(skill_usage.unmanaged_report()) == 30
    assert len(scans) == 2

    # In-place support-file edits do not change any manifest or root mtime.
    local = skills_home / "skills" / "restored-0"
    support = local / "reference.txt"
    support.write_text("user addition")
    assert next(r for r in skill_usage.usage_report() if r["name"] == "restored-0")["provenance"] == "agent"
    (shipped / "restored-0" / "reference.txt").write_text("user addition")
    assert skill_usage.provenance("restored-0") == "bundled"
    support.write_text("user revision")
    assert skill_usage.provenance("restored-0") == "agent"
    (skills_home / "skills" / ".bundled_manifest").write_text("restored-0:recorded\n")
    assert skill_usage.provenance("restored-0") == "bundled"
    (skills_home / "skills" / ".bundled_manifest").write_text("")
    assert skill_usage.provenance("restored-0") == "agent"
    (skills_home / "skills" / ".curator_suppressed").write_text("restored-0\n")
    assert skill_usage.provenance("restored-0") == "bundled"


def test_reports_are_per_call_not_cached_across_profiles(skills_home, monkeypatch, tmp_path):
    """Provenance is answered per call — no snapshot survives a report — so switching
    ``HERMES_HOME`` mid-process re-answers against the live profile's trees."""
    from tools import skill_usage

    shipped = tmp_path / "shipped"
    _write_skill(shipped, "shared")
    _write_skill(skills_home / "skills", "shared")
    other = tmp_path / "profile-b"
    local = _write_skill(other / "skills", "shared")
    (local / "SKILL.md").write_text("---\nname: shared\n---\nIndependent B\n")
    monkeypatch.setattr(skill_usage, "get_bundled_skills_dir", lambda _default: shipped)
    for home, expected in [(skills_home, "bundled"), (other, "agent"), (skills_home, "bundled")]:
        monkeypatch.setenv("HERMES_HOME", str(home))
        assert skill_usage.usage_report()[0]["provenance"] == expected


def test_customized_canonical_copy_with_pristine_legacy_copy_stays_local(skills_home, monkeypatch, tmp_path):
    """A pristine legacy copy must not lend bundled provenance to a customized canonical copy:
    the content fallback checks the EFFECTIVE copy only (#129599)."""
    from tools import skill_usage

    shipped = tmp_path / "shipped"
    source = _write_skill(shipped, "box")
    (source / "reference.txt").write_text("shipped reference")
    canonical = _write_skill(skills_home / "skills", "box")
    (canonical / "SKILL.md").write_text("---\nname: box\n---\nMy own take on box\n")
    legacy = _write_skill(skills_home / "skills", "box", category="legacy")
    (legacy / "reference.txt").write_text("shipped reference")
    monkeypatch.setattr(skill_usage, "get_bundled_skills_dir", lambda _default: shipped)

    assert skill_usage.provenance("box") == "agent"
    assert skill_usage.is_bundled("box") is False
    assert skill_usage.is_agent_created("box")
    assert [r["name"] for r in skill_usage.unmanaged_report()] == ["box"]

    shutil.rmtree(canonical)  # only the pristine legacy copy remains
    assert skill_usage.provenance("box") == "bundled"


def test_hub_owned_pristine_copy_is_not_content_proven(skills_home, monkeypatch, tmp_path):
    """Hub-owned install paths are excluded from the content fallback exactly as rename
    recovery excludes them: the hub owns that copy, not the bundled origin."""
    from tools import skill_usage
    from tools import skills_sync

    shipped = tmp_path / "shipped"
    _write_skill(shipped, "box")
    _write_skill(skills_home / "skills", "box")
    monkeypatch.setattr(skill_usage, "get_bundled_skills_dir", lambda _default: shipped)
    monkeypatch.setattr(skills_sync, "_read_hub_install_paths", lambda: {"box"})

    assert skill_usage.is_bundled("box") is False
    assert skill_usage.provenance("box") == "agent"


def test_recorded_name_does_not_walk_the_trees(skills_home, monkeypatch):
    """A recorded name answers from the manifest alone: content discovery is never reached."""
    from tools import skill_usage
    from tools import skills_sync

    skills_dir = skills_home / "skills"
    _write_skill(skills_dir, "box")
    (skills_dir / ".bundled_manifest").write_text("box:recorded\n", encoding="utf-8")

    def _no_walk(*_args, **_kwargs):
        raise AssertionError("recorded names must not discover the shipped tree")

    monkeypatch.setattr(skills_sync, "_discover_bundled_skills", _no_walk)
    assert skill_usage.is_bundled("box") is True
    assert skill_usage.provenance("box") == "bundled"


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
