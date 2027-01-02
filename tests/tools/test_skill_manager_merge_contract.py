"""Frozen merge contract: origin/main's scripts/*.py syntax report meets the staging anchor.

Frozen before the merge of origin/main into feat/skills-staging-anchor (card T1). The merge
brings ``_attach_syntax_error`` to the skill manager while this branch already carries the
staging anchor; these five scenarios pin the behavior the merged tree must show:

- C1: a broken ``scripts/*.py`` helper is saved and reports ``syntax_error``;
- C2: the warning follows the last write (absent on valid, present on break, gone on repair);
- C3: ``templates/*.py`` and ``scripts/*.txt`` never carry ``syntax_error``;
- C4: a batch reports only the scripts it leaves broken;
- C5: one staged patch replays with the anchor captured and the broken script reported.

Only public keys and wire values are asserted; no source reading, no internal helper as oracle.
"""

import hashlib
import json
import os
from pathlib import Path

import pytest

import agent.skill_utils as su
from approval import write_approval as wa
from tools import skill_manager_tool as smt

SKILL_MD = (
    "---\nname: probe\ndescription: Use when testing the merge contract.\n---\n"
    "# Probe\n\nStep 1.\n"
)


@pytest.fixture
def probe_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    (home / "skills").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    su._external_dirs_cache_clear()
    yield home
    su._external_dirs_cache_clear()


@pytest.fixture
def probe_skill(probe_home):
    out = _skill_manage(action="create", name="probe", content=SKILL_MD)
    assert out.get("success") is True, f"creating the probe skill must succeed: {out}"
    return probe_home / "skills" / "probe"


def _skill_manage(**kwargs):
    return json.loads(smt.skill_manage(**kwargs))


def _section_5_2_digest(skill_dir: Path) -> str:
    """The §5.2 digest computed here: sha256 over ``<relposix>\\0<sha256 hex>\\n``, entries sorted
    by POSIX relative path; regular files only, symlinks ignored, ``__pycache__`` and ``.locks``
    skipped."""
    entries = []
    for dirpath, dirnames, filenames in os.walk(skill_dir, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".locks")
                       and not os.path.islink(os.path.join(dirpath, d))]
        for filename in filenames:
            full = Path(dirpath) / filename
            if full.is_symlink() or not full.is_file():
                continue
            entries.append((full.relative_to(skill_dir).as_posix(),
                            hashlib.sha256(full.read_bytes()).hexdigest()))
    entries.sort(key=lambda item: item[0])
    body = "".join(f"{rel}\0{digest}\n" for rel, digest in entries)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


# --- C1 ----------------------------------------------------------------------

def test_c1_broken_python_helper_is_saved_and_reported(probe_skill):
    broken = "x = 1\ndef f(:\n"
    out = _skill_manage(action="write_file", name="probe",
                        file_path="scripts/helper.py", file_content=broken)
    assert out.get("success") is True, f"write_file must save the helper even when broken: {out}"
    written = (probe_skill / "scripts" / "helper.py").read_text(encoding="utf-8")
    assert written == broken, f"the broken helper must be written verbatim, got {written!r}"
    assert "syntax_error" in out, f"a broken scripts/*.py must report syntax_error: {out}"
    for needle in ("scripts/helper.py", "line 2", "skill_manage(action='patch')"):
        assert needle in out["syntax_error"], (
            f"syntax_error must mention {needle!r}, got {out['syntax_error']!r}")


# --- C2 ----------------------------------------------------------------------

def test_c2_syntax_warning_never_stays_stale(probe_skill):
    valid = _skill_manage(action="write_file", name="probe",
                          file_path="scripts/warn.py", file_content="x = 1\n")
    assert valid.get("success") is True, f"writing a valid helper must succeed: {valid}"
    assert "syntax_error" not in valid, (
        f"a valid scripts/*.py must not carry a syntax_error key: {valid}")

    broken = _skill_manage(action="patch", name="probe", file_path="scripts/warn.py",
                           old_string="x = 1", new_string="def g(:\n")
    assert broken.get("success") is True, f"the patch must be applied anyway: {broken}"
    assert "syntax_error" in broken, (
        f"patching a script into a syntax error must report syntax_error: {broken}")
    assert "line 1" in broken["syntax_error"], (
        f"the report must point at line 1, got {broken['syntax_error']!r}")

    repaired = _skill_manage(action="patch", name="probe", file_path="scripts/warn.py",
                             old_string="def g(:", new_string="g = 1")
    assert repaired.get("success") is True, f"the repair patch must succeed: {repaired}"
    assert "syntax_error" not in repaired, (
        f"a repaired script must no longer carry a syntax_error key: {repaired}")


# --- C3 ----------------------------------------------------------------------

def test_c3_syntax_report_only_applies_to_scripts_python(probe_skill):
    template = _skill_manage(action="write_file", name="probe",
                             file_path="templates/t.py", file_content="x = {{ value }}\n")
    assert template.get("success") is True, f"writing a template must succeed: {template}"
    assert "syntax_error" not in template, (
        f"a templates/*.py file may hold placeholders and must not carry syntax_error: {template}")

    text = _skill_manage(action="write_file", name="probe",
                         file_path="scripts/note.txt", file_content="def f(:\n")
    assert text.get("success") is True, f"writing scripts/note.txt must succeed: {text}"
    assert "syntax_error" not in text, (
        f"only scripts/*.py is compile-checked, not scripts/*.txt: {text}")


# --- C4 ----------------------------------------------------------------------

def test_c4_batch_reports_only_the_scripts_it_leaves_broken(probe_skill):
    out = _skill_manage(action="", name="", operations=[
        {"action": "write_file", "name": "probe", "file_path": "scripts/fixed.py",
         "file_content": "def a(:\n"},
        {"action": "write_file", "name": "probe", "file_path": "scripts/broken.py",
         "file_content": "def b(:\n"},
        {"action": "write_file", "name": "probe", "file_path": "templates/t2.py",
         "file_content": "def c(:\n"},
        {"action": "patch", "name": "probe", "file_path": "./scripts/fixed.py",
         "old_string": "def a(:", "new_string": "a = 1\n"},
    ])
    assert out.get("success") is True, f"the batch must apply all four operations: {out}"
    flagged = [row["file_path"] for row in out["results"] if "syntax_error" in row]
    assert flagged == ["scripts/broken.py"], (
        f"only the script the batch leaves broken must carry syntax_error, got {flagged}: {out}")


# --- C5 ----------------------------------------------------------------------

def test_c5_staged_patch_keeps_anchor_and_reports_broken_script_on_replay(probe_home, probe_skill):
    seeded = _skill_manage(action="write_file", name="probe",
                           file_path="scripts/replay.py", file_content="ok = 1\n")
    assert seeded.get("success") is True, (
        f"with the gate closed the seed write must land directly: {seeded}")
    assert "syntax_error" not in seeded, (
        f"a valid replay script carries no syntax_error: {seeded}")
    replay_path = probe_skill / "scripts" / "replay.py"
    assert replay_path.read_text(encoding="utf-8") == "ok = 1\n", (
        "the seed write must have landed on disk while the gate was closed")

    (probe_home / "config.yaml").write_text(
        "skills:\n  write_approval: true\n", encoding="utf-8")

    staged = _skill_manage(action="patch", name="probe", file_path="scripts/replay.py",
                           old_string="ok = 1", new_string="def h(:\n")
    assert staged.get("staged") is True, (
        f"with skills.write_approval on the patch must stage: {staged}")
    pending_id = staged.get("pending_id")
    assert pending_id, f"a staged write must carry a pending_id: {staged}"

    record = wa.get_pending("skills", pending_id)
    assert record is not None, f"the pending record for {pending_id!r} must exist on disk"
    expected_digest = _section_5_2_digest(probe_skill)
    anchor = record.get("anchor")
    assert isinstance(anchor, dict) and anchor.get("schema") == 1, (
        f"the staged record must carry a schema 1 anchor: {record}")
    assert anchor.get("targets", {}).get("probe") == {
        "kind": "sha256", "path": "probe", "value": expected_digest}, (
        f"the anchor must pin probe to the §5.2 digest {expected_digest} of the skill before the "
        f"write: {anchor}")
    assert replay_path.read_text(encoding="utf-8") == "ok = 1\n", (
        "staging must leave the script untouched on disk")

    replay = json.loads(smt.apply_skill_pending(record["payload"], origin=record["origin"]))
    assert replay.get("success") is True, f"the replay of the staged patch must succeed: {replay}"
    assert "syntax_error" in replay, (
        f"the replayed write must report the broken script: {replay}")
    for needle in ("scripts/replay.py", "line 1"):
        assert needle in replay["syntax_error"], (
            f"the replay syntax_error must mention {needle!r}, got {replay['syntax_error']!r}")
    assert replay_path.read_text(encoding="utf-8") == "def h(:\n\n", (
        f"the replayed patch must write the broken script content, got "
        f"{replay_path.read_text(encoding='utf-8')!r}")
