"""Frozen contract: the staging anchor captured by the core (skills-staging, D6, §5.1/§5.2/§5.4).

Interface between ``hermes-agent`` and the harvest side (``hermes-optimizer``):

- ``approval.write_approval.stage_write(..., anchor=)`` writes ``anchor`` into the record verbatim,
  and adds no ``anchor`` field when it is ``None`` (memory records stay unchanged);
- ``stage_write(..., anchor_error=)`` writes the schema 1 capture-failure marker
  ``{"schema": 1, "reason": <code>}`` only when given, keeping pre-anchor records valid;
- ``tools.skill_manager_tool._skill_anchor(payload)`` captures schema 1: ``git_tree`` (skill dir in
  a git worktree), ``sha256`` (local skill, §5.2 digest) or ``absent`` (``create`` of a missing
  skill; one entry per batch target);
- any capture failure makes ``_skill_anchor`` return ``None`` and ``_skill_anchor_result`` return
  the explicit failure marker — staging never fails, the reason is logged at WARNING;
- ``apply_skill_pending`` ignores ``anchor`` (replay unchanged);
- ``_run_write_gate`` hands the capture to ``stage_write``.

The §5.2 reference vector is the shared proof with the harvest chain.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

import agent.skill_utils as su
from approval import write_approval as wa
from tools import skill_manager_tool as smt

# §5.2 reference vector — seed `demo`.
DEMO_SKILL_MD = "---\nname: demo\ndescription: Use when testing.\n---\n\n# Demo\n\n- alpha\n"
DEMO_NOTE_MD = "# note\n"
DEMO_DIGEST = "cfb979752e263a55b78243094dce9668b83cefa4add0b51d746e91274fff8ead"
DEMO_DIGEST_CHANGED = "9634ac74d95ec3b0371437d047a5d77cc915b3bc26faad41c8decef04756b56e"


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    (home / "skills").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    su._external_dirs_cache_clear()
    yield home
    su._external_dirs_cache_clear()


def _seed_local_skill(home: Path, name: str = "demo", note: str = DEMO_NOTE_MD) -> Path:
    skill_dir = home / "skills" / name
    (skill_dir / "references").mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(DEMO_SKILL_MD, encoding="utf-8")
    (skill_dir / "references" / "note.md").write_text(note, encoding="utf-8")
    return skill_dir


def _sha256_anchor(target: str, path: str, value: str) -> dict:
    return {"schema": 1, "repo_head": None,
            "targets": {target: {"kind": "sha256", "path": path, "value": value}}}


def _git(repo: Path, *args: str) -> str:
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
           "HOME": str(repo), "PATH": os.environ.get("PATH", "")}
    return subprocess.run([shutil.which("git"), "-C", str(repo), *args], check=True,
                          capture_output=True, text=True, env=env).stdout


# --- stage_write: anchor only when not None (§5.4) ---------------------------

def test_stage_write_persists_anchor_verbatim(hermes_home):
    anchor = _sha256_anchor("demo", "demo", DEMO_DIGEST)
    record = wa.stage_write("skills", {"action": "edit", "name": "demo"}, summary="s",
                            origin="foreground", anchor=anchor)
    assert record["anchor"] == anchor, (
        "stage_write must carry the anchor dict into the returned record unchanged")
    stored = wa.get_pending("skills", record["id"])
    assert stored["anchor"] == anchor, "the pending JSON file must hold the same anchor"


def test_stage_write_without_anchor_omits_the_field(hermes_home):
    record = wa.stage_write("memory", {"action": "add"}, summary="m", origin="foreground")
    assert "anchor" not in record, (
        "anchor=None must leave the record without an anchor field (memory records unchanged)")
    stored = wa.get_pending("memory", record["id"])
    assert "anchor" not in stored, "the pending JSON file must not carry an anchor field either"


def test_stage_write_persists_anchor_error_marker_verbatim(hermes_home):
    marker = {"schema": 1, "reason": "dirty_worktree"}
    record = wa.stage_write("skills", {"action": "edit", "name": "demo"}, summary="s",
                            origin="foreground", anchor_error=marker)
    assert "anchor" not in record, "a failed capture must not attach an anchor"
    assert record["anchor_error"] == marker, (
        "stage_write must carry the failure marker into the returned record unchanged")
    stored = wa.get_pending("skills", record["id"])
    assert stored["anchor_error"] == marker, "the pending JSON file must hold the same failure marker"


# --- _skill_anchor: git_tree (§5.1) ------------------------------------------

@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_skill_anchor_git_tree_in_a_worktree(hermes_home, tmp_path):
    repo = tmp_path / "repo"
    _seed_local_skill(repo, name="demo")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "seed demo")
    head = _git(repo, "rev-parse", "HEAD").strip()
    tree = _git(repo, "rev-parse", "HEAD:skills/demo").strip()
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {repo / 'skills'}\n", encoding="utf-8")
    su._external_dirs_cache_clear()

    anchor = smt._skill_anchor({"action": "patch", "name": "demo",
                                "old_string": "- alpha", "new_string": "- beta"})
    assert anchor == {"schema": 1, "repo_head": head,
                      "targets": {"demo": {"kind": "git_tree", "path": "skills/demo", "value": tree}}}, (
        f"skill dir inside a git worktree must anchor as git_tree (head={head}, tree={tree}): {anchor}")


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
@pytest.mark.platforms("posix")
def test_skill_anchor_rejects_tracked_symlink_in_git_worktree(hermes_home, tmp_path):
    repo = tmp_path / "repo"
    _seed_local_skill(repo, name="demo")
    outside = tmp_path / "outside.md"
    outside.write_text(DEMO_NOTE_MD, encoding="utf-8")
    link = repo / "skills" / "demo" / "references" / "note.md"
    link.unlink()
    link.symlink_to(outside)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "seed demo with tracked symlink")
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {repo / 'skills'}\n", encoding="utf-8")
    su._external_dirs_cache_clear()
    payload = {"action": "patch", "name": "demo",
               "old_string": "- alpha", "new_string": "- beta"}
    anchor = smt._skill_anchor(payload)
    assert anchor is None, (
        f"a tracked symlink inside a git skill must not anchor as git_tree: {anchor}")
    assert smt._skill_anchor_result(payload) == (
        None, {"schema": 1, "reason": "symlink"}), (
        "a tracked symlink inside a git skill must record symlink")


# --- _skill_anchor: sha256, the §5.2 reference vector ------------------------

def test_skill_anchor_local_sha256_reference_vector(hermes_home):
    _seed_local_skill(hermes_home)
    anchor = smt._skill_anchor({"action": "edit", "name": "demo"})
    assert anchor == _sha256_anchor("demo", "demo", DEMO_DIGEST), (
        f"local skill demo must anchor as sha256 with the §5.2 vector {DEMO_DIGEST}: {anchor}")


def test_skill_anchor_sha256_ignores_pycache(hermes_home):
    skill_dir = _seed_local_skill(hermes_home)
    (skill_dir / "__pycache__").mkdir()
    (skill_dir / "__pycache__" / "x.pyc").write_bytes(b"\x00pyc")
    anchor = smt._skill_anchor({"action": "edit", "name": "demo"})
    assert anchor == _sha256_anchor("demo", "demo", DEMO_DIGEST), (
        "a __pycache__ component must not change the §5.2 digest")


def test_skill_anchor_sha256_ignores_locks_dir(hermes_home):
    skill_dir = _seed_local_skill(hermes_home)
    (skill_dir / ".locks").mkdir()
    (skill_dir / ".locks" / "x.lock").write_text("held", encoding="utf-8")
    anchor = smt._skill_anchor({"action": "edit", "name": "demo"})
    assert anchor == _sha256_anchor("demo", "demo", DEMO_DIGEST), (
        "a .locks component must not change the §5.2 digest")


@pytest.mark.platforms("posix")
def test_skill_anchor_rejects_symlink_in_skill_tree(hermes_home):
    skill_dir = _seed_local_skill(hermes_home)
    real = hermes_home / "real-skill.md"
    real.write_text(DEMO_SKILL_MD, encoding="utf-8")
    (skill_dir / "SKILL.md").unlink()
    (skill_dir / "SKILL.md").symlink_to(real)
    anchor = smt._skill_anchor({"action": "edit", "name": "demo"})
    assert anchor is None, (
        "a symlinked SKILL.md must not hash as the empty-tree digest: fail closed")
    _, err = smt._skill_anchor_result({"action": "edit", "name": "demo"})
    assert err == {"schema": 1, "reason": "symlink"}, (
        f"a symlink in the skill tree must record the explicit symlink failure: {err}")


@pytest.mark.platforms("posix")
def test_skill_anchor_rejects_symlinked_skill_directory(hermes_home, tmp_path):
    outside = tmp_path / "elsewhere" / "demo"
    (outside / "references").mkdir(parents=True)
    (outside / "SKILL.md").write_text(DEMO_SKILL_MD, encoding="utf-8")
    (outside / "references" / "note.md").write_text(DEMO_NOTE_MD, encoding="utf-8")
    (hermes_home / "skills" / "demo").symlink_to(outside, target_is_directory=True)
    payload = {"action": "edit", "name": "demo"}
    assert smt._skill_anchor(payload) is None
    assert smt._skill_anchor_result(payload) == (
        None, {"schema": 1, "reason": "symlink"}), (
        "a skill directory that is a symlink must record symlink, not external_root")


def test_skill_anchor_sha256_tracks_note_change(hermes_home):
    _seed_local_skill(hermes_home, note="# note!\n")
    anchor = smt._skill_anchor({"action": "edit", "name": "demo"})
    assert anchor == _sha256_anchor("demo", "demo", DEMO_DIGEST_CHANGED), (
        "changing references/note.md to '# note!\\n' must yield the §5.2 second vector "
        f"{DEMO_DIGEST_CHANGED}: {anchor}")


# --- _skill_anchor: absent and batch targets (§5.1, §5.4) --------------------

def test_skill_anchor_absent_for_create(hermes_home):
    anchor = smt._skill_anchor({"action": "create", "name": "fresh", "content": DEMO_SKILL_MD})
    assert anchor == {"schema": 1, "repo_head": None,
                      "targets": {"fresh": {"kind": "absent", "path": "fresh"}}}, (
        f"create of a missing skill must anchor as absent with the targeted path: {anchor}")


def test_skill_anchor_batch_maps_each_target(hermes_home):
    ops = [{"action": "create", "name": "alpha", "content": DEMO_SKILL_MD},
           {"action": "create", "name": "beta", "content": DEMO_SKILL_MD}]
    anchor = smt._skill_anchor({"action": "batch", "operations": ops})
    assert anchor == {"schema": 1, "repo_head": None, "targets": {
        "alpha": {"kind": "absent", "path": "alpha"},
        "beta": {"kind": "absent", "path": "beta"}}}, (
        f"a batch must carry one target entry per operation target: {anchor}")


def test_skill_anchor_batch_dedupes_repeated_targets(hermes_home):
    _seed_local_skill(hermes_home)
    ops = [{"action": "patch", "name": "demo", "old_string": "- alpha", "new_string": "- beta"},
           {"action": "patch", "name": "demo", "old_string": "- beta", "new_string": "- gamma"}]
    anchor = smt._skill_anchor({"action": "batch", "operations": ops})
    assert anchor == _sha256_anchor("demo", "demo", DEMO_DIGEST), (
        f"two ops on the same skill must collapse to one target entry: {anchor}")


# --- capture failure never breaks staging (§5.1, §5.4) -----------------------

def test_skill_anchor_returns_none_when_capture_raises(hermes_home, monkeypatch):
    def boom(_name):
        raise RuntimeError("capture impossible")

    monkeypatch.setattr(smt, "_find_skill", boom)
    assert smt._skill_anchor({"action": "edit", "name": "demo"}) is None, (
        "any capture exception must make _skill_anchor return None")
    _, err = smt._skill_anchor_result({"action": "edit", "name": "demo"})
    assert err == {"schema": 1, "reason": "capture_error"}, (
        f"an unexpected capture exception must record capture_error: {err}")


def test_staging_survives_a_capture_failure(hermes_home, monkeypatch, caplog):
    (hermes_home / "config.yaml").write_text("skills:\n  write_approval: true\n", encoding="utf-8")

    def boom(_name):
        raise RuntimeError("capture impossible")

    monkeypatch.setattr(smt, "_skill_anchor_specs", boom)
    out = json.loads(smt.skill_manage(action="create", name="fresh", content=DEMO_SKILL_MD))
    assert out.get("staged") is True, f"staging must succeed even when the capture fails: {out}"
    record = wa.get_pending("skills", out["pending_id"])
    assert record is not None and "anchor" not in record, (
        f"a failed capture leaves the record without an anchor field: {record}")
    assert record.get("anchor_error") == {"schema": 1, "reason": "capture_error"}, (
        f"a failed capture must record the versioned failure marker: {record}")
    assert any("capture_error" in r.getMessage() and r.levelname == "WARNING" for r in caplog.records), (
        "a failed anchor capture must be logged at WARNING with its reason")


# --- wiring: _run_write_gate hands the captured anchor to stage_write --------

def test_gate_stages_the_captured_anchor(hermes_home):
    (hermes_home / "config.yaml").write_text("skills:\n  write_approval: true\n", encoding="utf-8")
    skill_dir = _seed_local_skill(hermes_home)
    out = json.loads(smt.skill_manage(action="patch", name="demo",
                                      old_string="- alpha", new_string="- beta"))
    assert out.get("staged") is True, f"skills.write_approval on must stage the write: {out}"
    record = wa.get_pending("skills", out["pending_id"])
    assert record["anchor"] == _sha256_anchor("demo", "demo", DEMO_DIGEST), (
        f"the staged record must carry the anchor captured before the write: {record}")
    assert "- alpha" in (skill_dir / "SKILL.md").read_text(encoding="utf-8"), (
        "staging must not touch the skill on disk")


# --- replay ignores anchor (§5.4) --------------------------------------------

def test_apply_skill_pending_replays_a_record_carrying_anchor(hermes_home):
    (hermes_home / "config.yaml").write_text("skills:\n  write_approval: true\n", encoding="utf-8")
    out = json.loads(smt.skill_manage(action="create", name="fresh", content=DEMO_SKILL_MD))
    assert out.get("staged") is True, f"skills.write_approval on must stage the create: {out}"
    record = wa.get_pending("skills", out["pending_id"])
    assert record["anchor"]["targets"]["fresh"] == {"kind": "absent", "path": "fresh"}, (
        f"staged create must anchor its target as absent: {record}")
    replay = json.loads(smt.apply_skill_pending(record["payload"], origin=record["origin"]))
    assert replay.get("success") is True, f"replay of the staged record must succeed: {replay}"
    written = hermes_home / "skills" / "fresh" / "SKILL.md"
    assert written.read_text(encoding="utf-8") == DEMO_SKILL_MD, (
        "replay must apply the payload unchanged")

    second = json.loads(smt.apply_skill_pending(
        {"action": "create", "name": "second", "content": DEMO_SKILL_MD, "anchor": record["anchor"]},
        origin=record["origin"]))
    assert second.get("success") is True, f"replay must ignore an anchor key in the payload: {second}"


# --- capture correctness against dirty trees, non-default roots and batches ---

def _git_skill_repo(hermes_home: Path, tmp_path: Path, repo_name: str = "repo",
                    skill_name: str = "demo") -> Path:
    repo = tmp_path / repo_name
    _seed_local_skill(repo, name=skill_name)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", f"seed {skill_name}")
    return repo


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_skill_anchor_returns_none_for_dirty_git_worktree(hermes_home, tmp_path):
    repo = _git_skill_repo(hermes_home, tmp_path)
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {repo / 'skills'}\n", encoding="utf-8")
    su._external_dirs_cache_clear()
    (repo / "skills" / "demo" / "references" / "note.md").write_text("# changed\n", encoding="utf-8")
    payload = {"action": "patch", "name": "demo",
               "old_string": "- alpha", "new_string": "- beta"}
    anchor = smt._skill_anchor(payload)
    assert anchor is None, (
        f"a tracked file modified after the commit must drop the anchor, not record HEAD: {anchor}")
    assert smt._skill_anchor_result(payload) == (
        None, {"schema": 1, "reason": "dirty_worktree"}), "dirty worktree must record its reason"


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_skill_anchor_returns_none_for_untracked_file_in_git_worktree(hermes_home, tmp_path):
    repo = _git_skill_repo(hermes_home, tmp_path)
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {repo / 'skills'}\n", encoding="utf-8")
    su._external_dirs_cache_clear()
    (repo / "skills" / "demo" / "references" / "new.md").write_text("# new\n", encoding="utf-8")
    payload = {"action": "patch", "name": "demo",
               "old_string": "- alpha", "new_string": "- beta"}
    anchor = smt._skill_anchor(payload)
    assert anchor is None, (
        f"an untracked file in a git skill must drop the anchor: {anchor}")
    assert smt._skill_anchor_result(payload) == (
        None, {"schema": 1, "reason": "dirty_worktree"}), "untracked file records dirty_worktree"


def test_skill_anchor_absent_for_create_honors_category(hermes_home):
    anchor = smt._skill_anchor({"action": "create", "name": "fresh",
                                "category": "ops", "content": DEMO_SKILL_MD})
    assert anchor == {"schema": 1, "repo_head": None,
                      "targets": {"fresh": {"kind": "absent", "path": "ops/fresh"}}}, (
        f"create in a category must anchor the category-qualified target path: {anchor}")


def test_skill_anchor_absent_for_create_honors_create_dir(hermes_home):
    shared = hermes_home / "shared-skills"
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  create_dir: {shared}\n", encoding="utf-8")
    anchor = smt._skill_anchor({"action": "create", "name": "fresh",
                                "category": "ops", "content": DEMO_SKILL_MD})
    assert anchor == {"schema": 1, "repo_head": None, "targets": {
        "fresh": {"kind": "absent", "path": "ops/fresh", "root": "create_dir"}}}, (
        f"create under skills.create_dir must name that root and a relative path: {anchor}")


def test_skill_anchor_existing_create_dir_skill_uses_create_dir_root(hermes_home):
    shared = hermes_home / "shared-skills"
    skill_dir = shared / "demo"
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(DEMO_SKILL_MD, encoding="utf-8")
    (skill_dir / "references" / "note.md").write_text(DEMO_NOTE_MD, encoding="utf-8")
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  create_dir: {shared}\n", encoding="utf-8")
    anchor = smt._skill_anchor({"action": "edit", "name": "demo"})
    assert anchor == {"schema": 1, "repo_head": None, "targets": {
        "demo": {"kind": "sha256", "path": "demo", "value": DEMO_DIGEST,
                 "root": "create_dir"}}}, (
        f"an existing create_dir skill must anchor relative to create_dir: {anchor}")


def test_skill_anchor_batch_honors_default_name(hermes_home):
    _seed_local_skill(hermes_home)
    anchor = smt._skill_anchor({"action": "batch", "name": "demo",
                                "operations": [{"action": "patch",
                                                "old_string": "- alpha", "new_string": "- beta"}]})
    assert anchor == _sha256_anchor("demo", "demo", DEMO_DIGEST), (
        f"a batch op without its own name must inherit the payload default name: {anchor}")


def test_skill_anchor_batch_create_uses_operation_category(hermes_home):
    anchor = smt._skill_anchor({"action": "batch", "name": "fresh",
                                "operations": [{"action": "create", "category": "ops",
                                                "content": DEMO_SKILL_MD}]})
    assert anchor == {"schema": 1, "repo_head": None,
                      "targets": {"fresh": {"kind": "absent", "path": "ops/fresh"}}}, (
        f"a batch create op must anchor its category-qualified path: {anchor}")


def test_gate_stages_batch_default_name_in_payload_and_anchor(hermes_home):
    (hermes_home / "config.yaml").write_text("skills:\n  write_approval: true\n", encoding="utf-8")
    _seed_local_skill(hermes_home)
    out = json.loads(smt.skill_manage(action="batch", name="demo", operations=[
        {"action": "patch", "old_string": "- alpha", "new_string": "- beta"}]))
    assert out.get("staged") is True, f"batch must stage with write_approval on: {out}"
    record = wa.get_pending("skills", out["pending_id"])
    assert record["payload"].get("name") == "demo", (
        f"staged batch payload must keep default_name for replay and anchoring: {record}")
    assert record["anchor"] == _sha256_anchor("demo", "demo", DEMO_DIGEST), (
        f"staged batch must anchor the default-name target: {record}")
    replay = json.loads(smt.apply_skill_pending(record["payload"], origin=record["origin"]))
    assert replay.get("success") is True, f"staged default-name batch must replay: {replay}"
    assert "- beta" in (hermes_home / "skills" / "demo" / "SKILL.md").read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_skill_anchor_returns_none_when_batch_spans_git_repos(hermes_home, tmp_path):
    repo1 = _git_skill_repo(hermes_home, tmp_path, "repo1", "alpha")
    repo2 = _git_skill_repo(hermes_home, tmp_path, "repo2", "beta")
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {repo1 / 'skills'}\n    - {repo2 / 'skills'}\n",
        encoding="utf-8")
    su._external_dirs_cache_clear()
    payload = {"action": "batch", "operations": [
        {"action": "patch", "name": "alpha", "old_string": "- alpha", "new_string": "- beta"},
        {"action": "patch", "name": "beta", "old_string": "- alpha", "new_string": "- beta"},
    ]}
    anchor = smt._skill_anchor(payload)
    assert anchor is None, (
        f"targets in two git repositories cannot share one repo_head; anchor must be omitted: {anchor}")
    assert smt._skill_anchor_result(payload) == (
        None, {"schema": 1, "reason": "multi_repo"}), "multi-repo targets record multi_repo"


# --- blockers: hardened git probes, ignored files, root skills, paths, limits ---

@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
@pytest.mark.platforms("posix")
def test_skill_anchor_never_executes_repo_fsmonitor(hermes_home, tmp_path):
    repo = _git_skill_repo(hermes_home, tmp_path)
    marker = tmp_path / "fsmonitor-ran"
    _git(repo, "config", "core.fsmonitor", f"touch {marker}")
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {repo / 'skills'}\n", encoding="utf-8")
    su._external_dirs_cache_clear()
    anchor = smt._skill_anchor({"action": "patch", "name": "demo",
                                "old_string": "- alpha", "new_string": "- beta"})
    assert anchor is not None and anchor["targets"]["demo"]["kind"] == "git_tree", (
        f"a clean repo skill must still capture its git_tree anchor: {anchor}")
    assert not marker.exists(), (
        "anchor capture ran git status with the repository's core.fsmonitor enabled")


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_skill_anchor_fully_ignored_skill_in_git_hermes_home_falls_back_to_sha256(hermes_home):
    _git(hermes_home, "init", "-q", "-b", "main")
    _git(hermes_home, "config", "core.autocrlf", "false")
    (hermes_home / ".gitignore").write_text("/skills/\n", encoding="utf-8")
    _git(hermes_home, "add", ".gitignore")
    _git(hermes_home, "commit", "-q", "-m", "ignore skills")
    _seed_local_skill(hermes_home)
    anchor = smt._skill_anchor({"action": "edit", "name": "demo"})
    assert anchor == _sha256_anchor("demo", "demo", DEMO_DIGEST), (
        f"a fully git-ignored local skill must fall back to the exact sha256 digest: {anchor}")


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_skill_anchor_partially_ignored_git_skill_records_failure(hermes_home, tmp_path):
    repo = _git_skill_repo(hermes_home, tmp_path)
    (repo / ".gitignore").write_text("skills/demo/references/extra.local.md\n", encoding="utf-8")
    (repo / "skills" / "demo" / "references" / "extra.local.md").write_text("# local\n", encoding="utf-8")
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {repo / 'skills'}\n", encoding="utf-8")
    su._external_dirs_cache_clear()
    payload = {"action": "patch", "name": "demo",
               "old_string": "- alpha", "new_string": "- beta"}
    assert smt._skill_anchor(payload) is None, (
        "a tracked skill with ignored files must not record a stale git_tree anchor")
    assert smt._skill_anchor_result(payload) == (
        None, {"schema": 1, "reason": "ignored_files"}), "partial ignored files record ignored_files"


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_skill_anchor_ignores_gitignored_pycache_and_locks_dirs(hermes_home, tmp_path):
    repo = _git_skill_repo(hermes_home, tmp_path)
    (repo / ".gitignore").write_text("__pycache__/\n.locks/\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-q", "-m", "ignore runtime dirs")
    head = _git(repo, "rev-parse", "HEAD").strip()
    tree = _git(repo, "rev-parse", "HEAD:skills/demo").strip()
    (repo / "skills" / "demo" / "references" / "__pycache__").mkdir()
    (repo / "skills" / "demo" / "references" / "__pycache__" / "x.pyc").write_bytes(b"\x00pyc")
    (repo / "skills" / "demo" / ".locks").mkdir()
    (repo / "skills" / "demo" / ".locks" / "x.lock").write_text("held", encoding="utf-8")
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {repo / 'skills'}\n", encoding="utf-8")
    su._external_dirs_cache_clear()
    payload = {"action": "patch", "name": "demo",
               "old_string": "- alpha", "new_string": "- beta"}
    anchor = smt._skill_anchor(payload)
    assert anchor == {"schema": 1, "repo_head": head,
                      "targets": {"demo": {"kind": "git_tree", "path": "skills/demo", "value": tree}}}, (
        f"ignored __pycache__/.locks directories must not block the git_tree anchor: {anchor}")
    assert smt._skill_anchor_result(payload) == (anchor, None)


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_skill_anchor_ignored_real_file_still_fails_with_pycache_present(hermes_home, tmp_path):
    repo = _git_skill_repo(hermes_home, tmp_path)
    (repo / ".gitignore").write_text(
        "__pycache__/\nskills/demo/references/extra.local.md\n", encoding="utf-8")
    (repo / "skills" / "demo" / "references" / "extra.local.md").write_text("# local\n", encoding="utf-8")
    (repo / "skills" / "demo" / "references" / "__pycache__").mkdir()
    (repo / "skills" / "demo" / "references" / "__pycache__" / "x.pyc").write_bytes(b"\x00pyc")
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {repo / 'skills'}\n", encoding="utf-8")
    su._external_dirs_cache_clear()
    payload = {"action": "patch", "name": "demo",
               "old_string": "- alpha", "new_string": "- beta"}
    assert smt._skill_anchor_result(payload) == (
        None, {"schema": 1, "reason": "ignored_files"}), (
        "a real ignored file beside an ignored __pycache__ still records ignored_files")


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_skill_anchor_repo_root_skill_uses_head_tree(hermes_home, tmp_path):
    ext = tmp_path / "ext"
    skill_dir = ext / "demo"
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(DEMO_SKILL_MD, encoding="utf-8")
    (skill_dir / "references" / "note.md").write_text(DEMO_NOTE_MD, encoding="utf-8")
    _git(skill_dir, "init", "-q", "-b", "main")
    _git(skill_dir, "config", "core.autocrlf", "false")
    _git(skill_dir, "add", "-A")
    _git(skill_dir, "commit", "-q", "-m", "seed root skill")
    head = _git(skill_dir, "rev-parse", "HEAD").strip()
    tree = _git(skill_dir, "rev-parse", "HEAD^{tree}").strip()
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {ext}\n", encoding="utf-8")
    su._external_dirs_cache_clear()
    anchor = smt._skill_anchor({"action": "patch", "name": "demo",
                                "old_string": "- alpha", "new_string": "- beta"})
    assert anchor == {"schema": 1, "repo_head": head,
                      "targets": {"demo": {"kind": "git_tree", "path": ".", "value": tree}}}, (
        f"a skill that is the repository root must anchor HEAD^{{tree}}: {anchor}")


def test_skill_anchor_rejects_traversal_create_name(hermes_home):
    (hermes_home / "config.yaml").write_text("skills:\n  write_approval: true\n", encoding="utf-8")
    payload = {"action": "create", "name": "../../evil", "content": DEMO_SKILL_MD}
    assert smt._skill_anchor(payload) is None, (
        "a traversal name must not produce an absent anchor path")
    assert smt._skill_anchor_result(payload) == (
        None, {"schema": 1, "reason": "invalid_target"}), "traversal target records invalid_target"
    out = json.loads(smt.skill_manage(action="create", name="../../evil", content=DEMO_SKILL_MD))
    assert out.get("staged") is True, f"the gate still stages the proposal for approval: {out}"
    record = wa.get_pending("skills", out["pending_id"])
    assert "anchor" not in record, f"no anchor path may be staged for a traversal name: {record}"
    assert record.get("anchor_error") == {"schema": 1, "reason": "invalid_target"}, (
        f"a traversal target must stage its failure reason: {record}")


def test_skill_anchor_external_root_records_failure(hermes_home, tmp_path):
    ext = tmp_path / "other-skills"
    skill_dir = ext / "demo"
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(DEMO_SKILL_MD, encoding="utf-8")
    (skill_dir / "references" / "note.md").write_text(DEMO_NOTE_MD, encoding="utf-8")
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {ext}\n", encoding="utf-8")
    su._external_dirs_cache_clear()
    payload = {"action": "edit", "name": "demo"}
    assert smt._skill_anchor(payload) is None
    assert smt._skill_anchor_result(payload) == (
        None, {"schema": 1, "reason": "external_root"}), "external non-git root records external_root"


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_skill_anchor_unverifiable_tree_records_failure(hermes_home, tmp_path, monkeypatch):
    repo = _git_skill_repo(hermes_home, tmp_path)
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {repo / 'skills'}\n", encoding="utf-8")
    su._external_dirs_cache_clear()
    real_run = smt._AnchorGit.run

    def fake_run(self, directory, *args, soft=False):
        if args[:2] == ("rev-parse", "HEAD:skills/demo"):
            return None
        return real_run(self, directory, *args, soft=soft)

    monkeypatch.setattr(smt._AnchorGit, "run", fake_run)
    payload = {"action": "patch", "name": "demo",
               "old_string": "- alpha", "new_string": "- beta"}
    assert smt._skill_anchor(payload) is None
    assert smt._skill_anchor_result(payload) == (
        None, {"schema": 1, "reason": "unverifiable_tree"}), "unresolvable tree records its reason"


def test_skill_anchor_records_timeout_when_capture_deadline_expires(hermes_home, monkeypatch):
    _seed_local_skill(hermes_home)
    monkeypatch.setattr(smt, "_ANCHOR_CAPTURE_TIMEOUT", -1.0)
    payload = {"action": "edit", "name": "demo"}
    assert smt._skill_anchor(payload) is None
    assert smt._skill_anchor_result(payload) == (
        None, {"schema": 1, "reason": "timeout"}), "an expired global deadline records timeout"


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_skill_anchor_records_timeout_when_git_status_times_out(hermes_home, tmp_path, monkeypatch):
    repo = _git_skill_repo(hermes_home, tmp_path)
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {repo / 'skills'}\n", encoding="utf-8")
    su._external_dirs_cache_clear()
    real_run = smt.subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if "status" in cmd:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(smt.subprocess, "run", fake_run)
    payload = {"action": "patch", "name": "demo",
               "old_string": "- alpha", "new_string": "- beta"}
    assert smt._skill_anchor(payload) is None, (
        "a git status timeout must fail closed, not record an anchor")
    assert smt._skill_anchor_result(payload) == (
        None, {"schema": 1, "reason": "timeout"}), "status timeout records timeout"


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_skill_anchor_falls_back_to_sha256_after_show_toplevel_timeout(hermes_home, monkeypatch):
    _seed_local_skill(hermes_home)
    real_run = smt.subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if "--show-toplevel" in cmd:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(smt.subprocess, "run", fake_run)
    anchor = smt._skill_anchor({"action": "edit", "name": "demo"})
    assert anchor == _sha256_anchor("demo", "demo", DEMO_DIGEST), (
        f"a --show-toplevel timeout falls back to the local sha256 anchor: {anchor}")


def test_git_rev_returns_none_on_timeout(hermes_home, tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="git", timeout=5)

    monkeypatch.setattr(smt.subprocess, "run", timeout)
    assert smt._git_rev(tmp_path, "rev-parse", "HEAD") is None, (
        "a git timeout must return None instead of blocking staging")
