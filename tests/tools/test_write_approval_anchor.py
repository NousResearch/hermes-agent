"""Frozen contract: the staging anchor captured by the core (skills-staging, D6, §5.1/§5.2/§5.4).

Interface between ``hermes-agent`` and the harvest side (``hermes-optimizer``):

- ``approval.write_approval.stage_write(..., anchor=)`` writes ``anchor`` into the record verbatim,
  and adds no ``anchor`` field when it is ``None`` (memory records stay unchanged);
- ``tools.skill_manager_tool._skill_anchor(payload)`` captures schema 1: ``git_tree`` (skill dir in
  a git worktree), ``sha256`` (local skill, §5.2 digest) or ``absent`` (``create`` of a missing
  skill; one entry per batch target);
- any capture exception makes ``_skill_anchor`` return ``None`` — staging never fails;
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
def test_skill_anchor_sha256_ignores_symlinks(hermes_home):
    skill_dir = _seed_local_skill(hermes_home)
    (skill_dir / "references" / "link.md").symlink_to(skill_dir / "SKILL.md")
    anchor = smt._skill_anchor({"action": "edit", "name": "demo"})
    assert anchor == _sha256_anchor("demo", "demo", DEMO_DIGEST), (
        "symlinks must be ignored by the §5.2 digest")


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


def test_staging_survives_a_capture_failure(hermes_home, monkeypatch):
    (hermes_home / "config.yaml").write_text("skills:\n  write_approval: true\n", encoding="utf-8")

    def boom(_name):
        raise RuntimeError("capture impossible")

    monkeypatch.setattr(smt, "_find_skill", boom)
    out = json.loads(smt.skill_manage(action="create", name="fresh", content=DEMO_SKILL_MD))
    assert out.get("staged") is True, f"staging must succeed even when the capture fails: {out}"
    record = wa.get_pending("skills", out["pending_id"])
    assert record is not None and "anchor" not in record, (
        f"a failed capture leaves the record without an anchor field: {record}")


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
