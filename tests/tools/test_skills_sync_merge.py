"""Bundled updates reconcile a real temporary profile, never the live home."""
import json
from pathlib import Path
import shutil

import pytest

from tools import skills_sync as ss
from tools import skills_sync_merge as merge


def test_conflict_is_pending_outside_active_content_and_resolution_is_guarded(profile):
    home, source, local = profile
    ours = BASE.replace(b"first", b"my first")
    (local / "SKILL.md").write_bytes(ours)
    upstream = BASE.replace(b"first", b"upstream first")
    (source / "SKILL.md").write_bytes(upstream)
    origin = ss._read_manifest()["example"]
    result = ss.sync_skills(quiet=True)
    assert result["user_modified"] == ["example"]
    pending = merge.state_dir(home, "example") / "pending"
    assert pending.parent.name.startswith("example-")
    assert (pending / "local" / "SKILL.md").read_bytes() == ours
    assert (pending / "upstream" / "SKILL.md").read_bytes() == upstream
    assert (local / "SKILL.md").read_bytes() == ours
    assert ss._read_manifest()["example"] == origin
    (source / "SKILL.md").write_bytes(upstream + b"later\n")
    ss.sync_skills(quiet=True)
    assert (pending / "upstream" / "SKILL.md").read_bytes() == upstream
    (local / "SKILL.md").write_bytes(ours + b"new local edit\n")
    with pytest.raises(ValueError, match="changed"):
        merge.resolve_skill("example", "merged")
    (local / "SKILL.md").write_bytes(ours)
    accepted = upstream.replace(b"upstream first", b"combined first")
    (pending / "merged" / "SKILL.md").write_bytes(accepted)
    merge.resolve_skill("example", "merged")
    assert (local / "SKILL.md").read_bytes() == accepted
    assert not pending.exists()
    assert list(pending.parent.iterdir()) == [pending.parent / "base.json"]
    assert merge.resolve_skill("example", "merged") is False
    assert ss.sync_skills(quiet=True)["updated"] == ["example"]
    assert (local / "SKILL.md").read_bytes() == accepted + b"later\n"


BASE = b"---\nname: example\ndescription: Example\n---\nfirst\nsecond\nthird\nfourth\nfifth\n"


def test_pending_never_overwrites_even_if_local_reverts_to_old_base(profile):
    _home, source, local = profile
    (local / "SKILL.md").write_bytes(BASE.replace(b"first", b"mine"))
    (source / "SKILL.md").write_bytes(BASE.replace(b"first", b"theirs"))
    ss.sync_skills(quiet=True)
    (local / "SKILL.md").write_bytes(BASE)
    ss.sync_skills(quiet=True)
    assert (local / "SKILL.md").read_bytes() == BASE


@pytest.mark.parametrize("origin", ["", "unrecoverable-legacy-hash"])
def test_unknown_legacy_base_requires_explicit_reconciliation(profile, origin):
    home, source, local = profile
    merge_base = merge.state_dir(home, "example") / "base.json"
    merge_base.unlink()
    ss._write_manifest({"example": origin})
    ours = BASE.replace(b"first", b"mine")
    (local / "SKILL.md").write_bytes(ours)
    (source / "SKILL.md").write_bytes(BASE.replace(b"fifth", b"new fifth"))
    ss.sync_skills(quiet=True)
    assert ss._read_manifest()["example"] == origin
    pending = merge.state_dir(home, "example") / "pending"
    assert (pending / "merged" / "SKILL.md").read_bytes() == ours
    assert merge.resolve_skill("example", "local")
    assert (local / "SKILL.md").read_bytes() == ours


@pytest.fixture
def profile(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    source = tmp_path / "bundle" / "category" / "example"
    source.mkdir(parents=True)
    (source / "SKILL.md").write_bytes(BASE)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(ss, "_get_bundled_dir", lambda: source.parents[1])
    monkeypatch.setattr(ss, "_get_optional_dir", lambda: tmp_path / "no-optional")
    ss.sync_skills(quiet=True)
    return home, source, home / "skills" / "category" / "example"


def test_nonoverlapping_edits_merge_and_next_update_uses_upstream_base(profile):
    _home, source, local = profile
    (local / "SKILL.md").write_bytes(BASE.replace(b"first", b"my first"))
    upstream = BASE.replace(b"fifth", b"new fifth")
    (source / "SKILL.md").write_bytes(upstream)
    result = ss.sync_skills(quiet=True)
    assert result["updated"] == ["example"]
    assert (local / "SKILL.md").read_bytes() == upstream.replace(b"first", b"my first")
    assert ss._read_manifest()["example"] == ss.dir_hash(source)
    assert not ss.sync_skills(quiet=True)["updated"]
    (source / "SKILL.md").write_bytes(upstream.replace(b"third", b"new third"))
    assert ss.sync_skills(quiet=True)["updated"] == ["example"]
    assert (local / "SKILL.md").read_bytes() == upstream.replace(b"first", b"my first").replace(b"third", b"new third")


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize("conflict", [False, True])
def test_reconciliation_preserves_executable_helpers(profile, conflict):
    _home, source, local = profile
    helper = source / "run.sh"
    helper.write_bytes(b"#!/bin/sh\nprintf ok\\n\n")
    helper.chmod(0o755)
    ss.sync_skills(quiet=True)
    (local / "SKILL.md").write_bytes(BASE.replace(b"first", b"mine"))
    upstream = BASE.replace(b"first", b"theirs") if conflict else BASE.replace(b"fifth", b"theirs")
    (source / "SKILL.md").write_bytes(upstream)
    result = ss.sync_skills(quiet=True)
    if conflict:
        assert result["user_modified"] == ["example"]
        assert merge.resolve_skill("example", "merged")
    else:
        assert result["updated"] == ["example"]
    assert (local / "run.sh").stat().st_mode & 0o111 == 0o111
    assert (local / "run.sh").read_bytes() == helper.read_bytes()


@pytest.mark.platforms("linux", "macos")
def test_local_chmod_counts_as_an_edit_on_upstream_update(profile):
    _home, source, local = profile
    helper = source / "run.sh"
    helper.write_bytes(b"#!/bin/sh\n")
    helper.chmod(0o644)
    ss.sync_skills(quiet=True)
    (local / helper.name).chmod(0o744)
    (source / "SKILL.md").write_bytes(BASE.replace(b"first", b"latest"))

    assert ss.sync_skills(quiet=True)["updated"] == ["example"]
    assert (local / helper.name).stat().st_mode & 0o111 == 0o100


def test_restore_clears_pending_review_and_allows_next_update(profile):
    from tools.skills_sync_bundled_ops import reset_bundled_skill

    home, source, local = profile
    ours = BASE.replace(b"first", b"mine")
    (local / "SKILL.md").write_bytes(ours)
    (source / "SKILL.md").write_bytes(BASE.replace(b"first", b"theirs"))
    ss.sync_skills(quiet=True)
    pending = merge.state_dir(home, "example") / "pending"
    assert pending.exists()

    assert reset_bundled_skill("example", restore=True)["ok"]
    assert not pending.exists()
    assert list(pending.parent.iterdir()) == [pending.parent / "base.json"]
    next_bundle = BASE.replace(b"first", b"latest")
    (source / "SKILL.md").write_bytes(next_bundle)
    assert ss.sync_skills(quiet=True)["updated"] == ["example"]
    assert (local / "SKILL.md").read_bytes() == next_bundle


@pytest.mark.parametrize("bad_base", ["{broken", '{"origin": "broken", "files": []}'])
def test_invalid_baseline_only_blocks_its_own_skill(profile, caplog, bad_base):
    home, source, local = profile
    other = source.with_name("other")
    other.mkdir()
    other_base = BASE.replace(b"name: example", b"name: other")
    (other / "SKILL.md").write_bytes(other_base)
    ss.sync_skills(quiet=True)
    base = merge.state_dir(home, "example") / "base.json"
    base.write_text(bad_base, encoding="utf-8")
    ours = BASE.replace(b"first", b"mine")
    (local / "SKILL.md").write_bytes(ours)
    (source / "SKILL.md").write_bytes(BASE.replace(b"fifth", b"theirs"))
    next_other = other_base.replace(b"first", b"updated")
    (other / "SKILL.md").write_bytes(next_other)

    result = ss.sync_skills(quiet=True)
    assert result["user_modified"] == ["example"]
    assert result["updated"] == ["other"]
    assert (local.with_name("other") / "SKILL.md").read_bytes() == next_other
    assert "Cannot read bundled skill baseline for example" in caplog.text
    assert (local / "SKILL.md").read_bytes() == ours
    assert base.read_text(encoding="utf-8") == bad_base
    pending = base.parent / "pending" / "pending.json"
    assert json.loads(pending.read_text())["conflicts"] == ["unknown-base"]
    assert merge.resolve_skill("example", "local")
    assert list(base.parent.iterdir()) == [base]
    assert merge.load_base(home, "example", ss.dir_hash(source)) is not None


def test_file_additions_deletions_and_one_sided_binary_updates(profile):
    _home, source, local = profile
    (source / "removed.txt").write_bytes(b"remove me\n")
    (source / "asset.bin").write_bytes(b"\0old")
    ss.sync_skills(quiet=True)
    (local / "SKILL.md").write_bytes(BASE.replace(b"first", b"mine"))
    (local / "mine.txt").write_bytes(b"local only\n")
    (source / "removed.txt").unlink()
    (source / "asset.bin").write_bytes(b"\0new")
    (source / "added.txt").write_bytes(b"upstream only\n")
    assert ss.sync_skills(quiet=True)["updated"] == ["example"]
    assert not (local / "removed.txt").exists()
    assert (local / "asset.bin").read_bytes() == b"\0new"
    assert (local / "mine.txt").read_bytes() == b"local only\n"
    assert (local / "added.txt").read_bytes() == b"upstream only\n"


@pytest.mark.parametrize("base,ours,theirs", [
    (b"\0base", b"\0mine", b"\0theirs"),
    (b"base\n", None, b"changed\n"),
    (b"base\n", b"changed\n", None),
    (None, b"mine\n", b"theirs\n"),
])
def test_conflicting_file_operations_never_modify_active_tree(profile, base, ours, theirs):
    home, source, local = profile
    if base is not None:
        (source / "asset").write_bytes(base)
        ss.sync_skills(quiet=True)
    if ours is None:
        (local / "asset").unlink()
    else:
        (local / "asset").write_bytes(ours)
    if theirs is None:
        (source / "asset").unlink()
    else:
        (source / "asset").write_bytes(theirs)
    before = merge.read_tree(local)
    origin = ss._read_manifest()["example"]
    ss.sync_skills(quiet=True)
    assert merge.read_tree(local) == before
    assert ss._read_manifest()["example"] == origin
    assert (merge.state_dir(home, "example") / "pending").exists()


def test_file_directory_collision_is_pending_not_partial_update(profile):
    _home, source, local = profile
    (local / "extra").write_bytes(b"local file")
    (source / "extra").mkdir()
    (source / "extra" / "child").write_bytes(b"upstream child")
    assert ss.sync_skills(quiet=True)["user_modified"] == ["example"]
    assert (local / "extra").read_bytes() == b"local file"


def test_resolution_rejects_manifest_path_escape(profile):
    home, source, local = profile
    (local / "SKILL.md").write_bytes(BASE.replace(b"first", b"mine"))
    (source / "SKILL.md").write_bytes(BASE.replace(b"first", b"theirs"))
    ss.sync_skills(quiet=True)
    path = merge.state_dir(home, "example") / "pending" / "pending.json"
    data = json.loads(path.read_text())
    data["destination"] = "../outside"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unsafe"):
        merge.resolve_skill("example", "upstream")
    assert not (home / "outside").exists()


def test_profiles_have_separate_snapshot_bases(profile, tmp_path, monkeypatch):
    home, source, local = profile
    other = tmp_path / "other"
    monkeypatch.setenv("HERMES_HOME", str(other))
    ss.sync_skills(quiet=True)
    (local / "SKILL.md").write_bytes(BASE.replace(b"first", b"mine"))
    (source / "SKILL.md").write_bytes(BASE.replace(b"fifth", b"new fifth"))
    ss.sync_skills(quiet=True)
    assert (local / "SKILL.md").read_bytes() == BASE.replace(b"first", b"mine")
    assert ss._read_manifest()["example"] == ss.dir_hash(source)
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert ss.sync_skills(quiet=True)["updated"] == ["example"]


def test_explicit_refresh_discards_stale_review_and_reconciles_new_local_edits(profile):
    home, source, local = profile
    (local / "SKILL.md").write_bytes(BASE.replace(b"first", b"mine"))
    (source / "SKILL.md").write_bytes(BASE.replace(b"first", b"theirs"))
    ss.sync_skills(quiet=True)
    newer = BASE.replace(b"first", b"mine now")
    (local / "SKILL.md").write_bytes(newer)
    merge.refresh_pending("example")
    pending = merge.state_dir(home, "example") / "pending"
    assert (pending / "local" / "SKILL.md").read_bytes() == newer
    assert {p.name for p in pending.parent.iterdir()} == {"base.json", "pending"}
    assert merge.resolve_skill("example", "local")
    assert (local / "SKILL.md").read_bytes() == newer
    assert list(pending.parent.iterdir()) == [pending.parent / "base.json"]


@pytest.mark.platforms("windows")
def test_sync_does_not_write_through_category_junction(profile, tmp_path):
    import subprocess

    _home, source, local = profile
    category = local.parent
    outside = tmp_path / "outside"
    category.rename(outside)
    subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(category), str(outside)],
                   check=True, capture_output=True)
    upstream = BASE.replace(b"fifth", b"new fifth")
    (source / "SKILL.md").write_bytes(upstream)
    ss.sync_skills(quiet=True)
    assert (outside / "example" / "SKILL.md").read_bytes() == BASE


@pytest.mark.platforms("windows")
def test_resolution_rejects_category_junction_into_another_skill_tree(profile):
    import subprocess

    home, source, local = profile
    ours = BASE.replace(b"first", b"mine")
    (local / "SKILL.md").write_bytes(ours)
    (source / "SKILL.md").write_bytes(BASE.replace(b"first", b"theirs"))
    ss.sync_skills(quiet=True)
    category = local.parent
    other = home / "skills" / "other"
    category.rename(other)
    subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(category), str(other)],
                   check=True, capture_output=True)
    try:
        with pytest.raises(ValueError, match="linked"):
            merge.resolve_skill("example", "upstream")
        assert (other / "example" / "SKILL.md").read_bytes() == ours
        assert (merge.state_dir(home, "example") / "pending").exists()
    finally:
        category.rmdir()


def test_accept_local_ignores_editable_review_copy_and_preserves_active_bytes(profile):
    home, source, local = profile
    ours = b"\xef\xbb\xbf" + BASE.replace(b"first", b"mine").replace(b"\n", b"\r\n")
    (local / "SKILL.md").write_bytes(ours)
    (local / "asset.bin").write_bytes(b"\x00\xffcustom")
    (source / "SKILL.md").write_bytes(BASE.replace(b"first", b"theirs"))
    ss.sync_skills(quiet=True)
    before = merge.read_tree(local)
    pending = merge.state_dir(home, "example") / "pending"
    (pending / "local" / "SKILL.md").write_bytes(b"tampered review copy\n")
    (pending / "local" / "asset.bin").unlink()
    assert merge.resolve_skill("example", "local")
    assert merge.read_tree(local) == before
    assert ss._read_manifest()["example"] == ss.dir_hash(source)
    assert not pending.exists()


def test_unchanged_sync_does_not_rewrite_valid_snapshot(profile, monkeypatch):
    def unexpected_write(*args, **kwargs):
        pytest.fail("An unchanged upstream snapshot must not be rewritten")

    monkeypatch.setattr(merge, "atomic_write_text", unexpected_write)
    assert not ss.sync_skills(quiet=True)["updated"]


def test_failed_manifest_write_explains_refresh_recovery_and_preserves_evidence(profile, monkeypatch):
    home, source, local = profile
    ours = BASE.replace(b"first", b"mine")
    theirs = BASE.replace(b"first", b"theirs")
    (local / "SKILL.md").write_bytes(ours)
    (source / "SKILL.md").write_bytes(theirs)
    ss.sync_skills(quiet=True)
    origin = ss._read_manifest()["example"]
    pending = merge.state_dir(home, "example") / "pending"
    with monkeypatch.context() as failure:
        failure.setattr(ss, "_write_manifest", lambda entries: None)
        with pytest.raises(OSError, match=r"hermes skills resolve example --refresh"):
            merge.resolve_skill("example", "upstream")
    assert pending.exists()
    assert (pending / "local" / "SKILL.md").read_bytes() == ours
    assert (local / "SKILL.md").read_bytes() == theirs
    assert ss._read_manifest()["example"] == origin
    merge.refresh_pending("example")
    assert {p.name for p in pending.parent.iterdir()} == {"base.json", "pending"}
    assert merge.resolve_skill("example", "upstream")
    assert (local / "SKILL.md").read_bytes() == theirs
    assert ss._read_manifest()["example"] == ss.dir_hash(source)
    assert not pending.exists()
    assert list(pending.parent.iterdir()) == [pending.parent / "base.json"]


def test_exact_legacy_upstream_can_recover_base_for_next_merge(profile):
    home, source, local = profile
    (merge.state_dir(home, "example") / "base.json").unlink()
    (local / "SKILL.md").write_bytes(BASE.replace(b"first", b"mine"))
    ss.sync_skills(quiet=True)
    (source / "SKILL.md").write_bytes(BASE.replace(b"fifth", b"new fifth"))
    assert ss.sync_skills(quiet=True)["updated"] == ["example"]
    assert (local / "SKILL.md").read_bytes() == BASE.replace(b"first", b"mine").replace(b"fifth", b"new fifth")


def test_deleted_or_removed_skills_prune_state_and_slugs_are_safe(profile):
    from tools.skills_sync_bundled_ops import remove_pristine_bundled_skills

    home, source, local = profile
    assert merge.state_dir(home, "Google Workspace").name.startswith("google-workspace-")
    assert merge.state_dir(home, "CON").name.startswith("con-")
    assert merge.state_dir(home, "Foo").name.lower() != merge.state_dir(home, "foo").name.lower()
    assert (home / "skill-updates").resolve() in merge.state_dir(home, "../../etc/passwd").resolve().parents

    (local / "SKILL.md").write_bytes(BASE.replace(b"first", b"mine"))
    (source / "SKILL.md").write_bytes(BASE.replace(b"first", b"theirs"))
    ss.sync_skills(quiet=True)
    assert (merge.state_dir(home, "example") / "pending").exists()

    shutil.rmtree(local)
    ss.sync_skills(quiet=True)
    assert not merge.state_dir(home, "example").exists()
    assert not (home / "skill-updates").exists()

    other = source.with_name("other")
    other.mkdir()
    (other / "SKILL.md").write_bytes(BASE.replace(b"name: example", b"name: other"))
    ss.sync_skills(quiet=True)
    assert merge.state_dir(home, "other").exists()
    assert remove_pristine_bundled_skills()["removed"] == ["other"]
    assert not merge.state_dir(home, "other").exists()
    assert not (home / "skill-updates").exists()

    ss.sync_skills(quiet=True)
    archived = home / "skills" / ".archive" / "other"
    archived.parent.mkdir(parents=True, exist_ok=True)
    (home / "skills" / "category" / "other").rename(archived)
    remove_pristine_bundled_skills()
    assert merge.state_dir(home, "other").exists()

    moved_src = source.parents[1] / "cat1" / "moved"
    moved_src.mkdir(parents=True)
    (moved_src / "SKILL.md").write_bytes(BASE.replace(b"name: example", b"name: moved"))
    ss.sync_skills(quiet=True)
    (home / "skills" / "cat1" / "moved" / "SKILL.md").write_bytes(
        BASE.replace(b"name: example", b"name: moved").replace(b"first", b"mine"),
    )
    relocated_src = source.parents[1] / "cat2" / "moved"
    relocated_src.parent.mkdir(parents=True)
    moved_src.rename(relocated_src)
    ss.sync_skills(quiet=True)
    assert merge.state_dir(home, "moved").exists()


def test_inner_link_isolates_only_that_skill_during_sync(profile, tmp_path, caplog):
    import os
    import subprocess

    _home, source, local = profile
    other = source.with_name("other")
    other.mkdir()
    other_base = BASE.replace(b"name: example", b"name: other")
    (other / "SKILL.md").write_bytes(other_base)
    ss.sync_skills(quiet=True)

    outside = tmp_path / "outside"
    outside.mkdir()
    linked = local / "linked"
    if os.name == "nt":
        subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(linked), str(outside)],
                       check=True, capture_output=True)
    else:
        linked.symlink_to(outside)
    try:
        (source / "SKILL.md").write_bytes(BASE.replace(b"fifth", b"theirs"))
        next_other = other_base.replace(b"fifth", b"updated")
        (other / "SKILL.md").write_bytes(next_other)
        result = ss.sync_skills(quiet=True)
        assert result["user_modified"] == ["example"]
        assert result["updated"] == ["other"]
        assert (local.with_name("other") / "SKILL.md").read_bytes() == next_other
        assert (local / "SKILL.md").read_bytes() == BASE
        assert "Cannot reconcile bundled skill example" in caplog.text
    finally:
        if os.name == "nt" and linked.exists():
            os.rmdir(linked)
