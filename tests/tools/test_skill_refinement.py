"""Frozen background skill patches through the real skill_manage and /skills handlers."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from approval import write_approval as wa
from approval.refinement import guard
from hermes_cli.write_approval_commands import handle_pending_subcommand
from hermes_constants import get_hermes_home
from tests.tools.test_skill_background_review_scan import POISON, _dispatch, _origin
from tests.tools.test_write_approval import _set_approval
from tools import skill_manager_tool as manager
from tools.builtin.files import fuzzy
from tools.skill_manager_guards import mark_background_review_skill_read
from tools.skill_provenance import BACKGROUND_REVIEW
from utils import files

_ORIGINAL = "---\nname: handbook\ndescription: A guide to testing.\n---\n\nRun tests.\n"
_PATCH = {"action": "patch", "name": "guide", "old_string": "Run tests.", "new_string": "Run checks."}


@pytest.fixture
def guide():
    _set_approval(wa.SKILLS, True)
    path = get_hermes_home() / "skills" / "work" / "guide" / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(_ORIGINAL, encoding="utf-8")
    return path


def _review(guide, payload, *other_files):
    with _origin(BACKGROUND_REVIEW):
        for path in (guide, *other_files):
            mark_background_review_skill_read(path)
        return _dispatch(payload)


def _stage(guide, payload=_PATCH, *other_files):
    result = _review(guide, payload, *other_files)
    assert result.get("staged"), result
    return result["pending_id"]


def _command(verb, pid):
    return handle_pending_subcommand(wa.SKILLS, [verb, pid])


@pytest.mark.parametrize("name", ["work/guide", "handbook"])
def test_resolved_skill_accepts_category_and_display_names(guide, name):
    staged = _review(guide, {**_PATCH, "name": name})
    pid = staged["pending_id"]
    assert wa.get_pending(wa.SKILLS, pid)["refinement_candidate"]["id"] == staged["candidate_id"]
    assert guide.read_text(encoding="utf-8") == _ORIGINAL
    assert "Approved 1" in _command("approve", pid)
    assert guide.read_text(encoding="utf-8") == _ORIGINAL.replace("tests.", "checks.")
    assert not wa.get_pending(wa.SKILLS, pid)


def test_display_name_redirect_to_identical_file_is_refused(guide):
    pid = _stage(guide, {**_PATCH, "name": "handbook"})
    # An actual folder name takes precedence over a display name.
    other = guide.parents[2] / "handbook" / "SKILL.md"
    other.parent.mkdir()
    other.write_bytes(guide.read_bytes())
    assert "Approved 0" in _command("approve", pid)
    assert other.read_text(encoding="utf-8") == guide.read_text(encoding="utf-8") == _ORIGINAL


def test_staging_uses_the_bytes_that_produced_the_diff(guide, monkeypatch):
    before = hashlib.sha256(guide.read_bytes()).hexdigest()
    match = fuzzy.fuzzy_find_and_replace
    edited = _ORIGINAL + "Also run the slow suite.\n"

    def edit_during_match(*args, **kwargs):
        result = match(*args, **kwargs)
        guide.write_text(edited, encoding="utf-8")
        return result

    with monkeypatch.context() as mp:
        mp.setattr(fuzzy, "fuzzy_find_and_replace", edit_during_match)
        pid = _stage(guide)
    preview = _command("diff", pid)
    assert "-Run tests." in preview and "+Run checks." in preview and "slow suite" not in preview
    assert "Approved 0" in _command("approve", pid)
    assert guide.read_text(encoding="utf-8") == edited
    record = wa.get_pending(wa.SKILLS, pid)
    assert record["refinement_candidate"]["steps"][0]["base"] == before


def test_unapproved_match_result_never_reaches_disk(guide, monkeypatch):
    pid = _stage(guide)
    match = fuzzy.fuzzy_find_and_replace
    replace = files.atomic_replace

    def different_match(*args, **kwargs):
        text, *rest = match(*args, **kwargs)
        # Only the writer requests correction notes. Keep the preflight recheck unaltered.
        if "correction_notes" in kwargs:
            text += "Extra change.\n"
        return text, *rest

    def check_replace(source, target, *args, **kwargs):
        if target == guide:
            pytest.fail("published unapproved text")
        return replace(source, target, *args, **kwargs)

    monkeypatch.setattr(fuzzy, "fuzzy_find_and_replace", different_match)
    monkeypatch.setattr(files, "atomic_replace", check_replace)
    assert "Approved 0" in _command("approve", pid)
    assert guide.read_text(encoding="utf-8") == _ORIGINAL


def test_edit_during_prewrite_scan_survives(guide, monkeypatch):
    pid = _stage(guide)
    baseline = manager._scan_baseline
    edited = _ORIGINAL + "Concurrent user edit.\n"

    def user_edit(*args):
        result = baseline(*args)
        guide.write_text(edited, encoding="utf-8")
        return result

    monkeypatch.setattr(manager, "_scan_baseline", user_edit)
    assert "Approved 0" in _command("approve", pid)
    assert guide.read_text(encoding="utf-8") == edited


def test_external_patch_cannot_offer_local_snapshot_recovery(guide, tmp_path, monkeypatch):
    external = tmp_path / "external"
    external.mkdir()
    guide.parent.rename(external / "guide")
    moved = external / "guide" / "SKILL.md"
    monkeypatch.setattr("agent.skill_utils.get_external_skills_dirs", lambda: [external])
    result = _review(moved, _PATCH)
    assert not result["success"] and "external" in result["error"].lower()
    assert not wa.list_pending(wa.SKILLS)


def test_approval_requires_a_curator_backup(guide, monkeypatch):
    pid = _stage(guide)
    monkeypatch.setattr("agent.curator_backup.is_enabled", lambda: False)
    reply = _command("approve", pid)
    assert "Approved 0" in reply and "snapshot" in reply.lower()
    assert guide.read_text(encoding="utf-8") == _ORIGINAL
    assert wa.get_pending(wa.SKILLS, pid)


@pytest.mark.parametrize("batch", [False, True])
def test_approval_retains_mandatory_background_scan(guide, batch):
    original = _ORIGINAL.replace("\n", "\r\n").encode("utf-8-sig")
    guide.write_bytes(original)
    op = {**_PATCH, "new_string": POISON}
    pid = _stage(guide, {"operations": [op]} if batch else op)
    reply = _command("approve", pid)
    assert "Security scan" in reply and "Approved 0" in reply
    assert guide.read_bytes() == original
    assert wa.get_pending(wa.SKILLS, pid)


def test_batch_folds_patches_across_aliases_and_inherits_default_name(guide):
    guide.write_bytes(_ORIGINAL.replace("\n", "\r\n").encode("utf-8-sig"))
    pid = _stage(guide, {"name": "work/guide", "operations": [
        {"action": "patch", "old_string": "Run tests.", "new_string": "Run checks."},
        {**_PATCH, "name": "handbook", "old_string": "Run checks.", "new_string": "Run all checks."},
    ]})
    assert "+Run all checks." in _command("diff", pid)
    assert "Approved 1" in _command("approve", "all")
    assert guide.read_text(encoding="utf-8") == _ORIGINAL.replace("tests.", "all checks.")


def test_stale_batch_target_stops_the_entire_batch(guide):
    ref = guide.parent / "references" / "test.md"
    ref.parent.mkdir()
    ref.write_text("Run tests.\n", encoding="utf-8")
    pid = _stage(guide, {"operations": [_PATCH, {**_PATCH, "file_path": "references/test.md"}]}, ref)
    preview = _command("diff", pid)
    ref.write_text("Updated.\nRun tests.\n", encoding="utf-8")
    assert _command("diff", pid) == preview
    assert "Approved 0" in _command("approve", pid)
    assert guide.read_text(encoding="utf-8") == _ORIGINAL
    assert ref.read_text(encoding="utf-8") == "Updated.\nRun tests.\n"


def test_active_candidate_and_rejection_cover_aliases_across_call_shapes(guide):
    pid = _stage(guide, {"operations": [_PATCH]})
    other = {**_PATCH, "name": "handbook", "new_string": "Run the fast suite."}
    assert not _review(guide, other)["success"]
    assert [row["id"] for row in wa.list_pending(wa.SKILLS)] == [pid]
    assert "Rejected" in _command("reject", "all")
    assert "duplicate" in _review(guide, {**_PATCH, "name": "work/guide"})["error"].lower()
    assert "cooldown" in _review(guide, other)["error"].lower()
    assert not wa.list_pending(wa.SKILLS)


def test_mixed_background_batch_cannot_bypass_refinement(guide):
    write = {"action": "write_file", "name": "guide", "file_path": "references/new.md", "file_content": "Notes"}
    result = _review(guide, {"operations": [write, _PATCH]})
    assert not result["success"] and not wa.list_pending(wa.SKILLS)
    assert not (guide.parent / "references" / "new.md").exists()


@pytest.mark.parametrize("kind", ["foreground", "legacy", "rewrite"])
def test_ordinary_pending_writes_keep_their_existing_replay(guide, kind):
    if kind == "foreground":
        pid = _dispatch(_PATCH)["pending_id"]
    elif kind == "legacy":
        pid = wa.stage_write(wa.SKILLS, _PATCH, summary="legacy", origin=BACKGROUND_REVIEW)["id"]
    else:
        rewrite = {"action": "patch", "name": "guide", "content": _ORIGINAL.replace("tests.", "checks.")}
        pid = _review(guide, {"operations": [rewrite]})["pending_id"]
    assert "refinement_candidate" not in wa.get_pending(wa.SKILLS, pid)
    guide.write_text(_ORIGINAL + "Later edit.\n", encoding="utf-8")
    assert "Approved 1" in _command("approve", pid)
    text = guide.read_text(encoding="utf-8")
    assert "Run checks." in text and ("Later edit." in text) == (kind != "rewrite")


def test_parallel_approvals_publish_once(guide):
    pid = _stage(guide)
    barrier = Barrier(2)

    def approve():
        barrier.wait(timeout=10)
        return _command("approve", pid)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(approve) for _ in range(2)]
        replies = [future.result(timeout=30) for future in futures]
    assert sum("Approved 1" in reply for reply in replies) == 1, replies
    assert guide.read_text(encoding="utf-8") == _ORIGINAL.replace("tests.", "checks.")
    assert not wa.list_pending(wa.SKILLS)


@pytest.mark.parametrize(("section", "field", "value"), [
    ("payload", "new_string", "Run a different command."),
    ("refinement_candidate", "diff", "unreviewed"),
    ("refinement_candidate", "id", "damaged"),
    (None, "origin", "foreground"),
    (None, "refinement_candidate", None),
])
def test_damaged_candidate_cannot_replay_but_can_be_rejected(guide, section, field, value):
    pid = _stage(guide)
    record = wa.get_pending(wa.SKILLS, pid)
    target = record[section] if section else record
    if value is None:
        del target[field]
    else:
        target[field] = value
    files.atomic_json_write(wa._pending_path(wa.SKILLS, pid), record)
    assert "Approved 0" in _command("approve", pid)
    assert guide.read_text(encoding="utf-8") == _ORIGINAL
    assert "Rejected" in _command("reject", pid)
    assert not wa.list_pending(wa.SKILLS)
    assert "cooldown" in _review(guide, {**_PATCH, "new_string": "Next change."})["error"].lower()


def test_failed_receipt_after_commit_does_not_allow_replay(guide, monkeypatch):
    pid = _stage(guide)
    record = guard.record

    def no_receipt(candidate, outcome, **kwargs):
        if outcome == "applied":
            raise OSError("disk full")
        record(candidate, outcome, **kwargs)

    monkeypatch.setattr(guard, "record", no_receipt)
    assert "retained" in _command("approve", pid)
    assert "Run checks." in guide.read_text(encoding="utf-8")
    # Even restoring the original content cannot make the approval reusable.
    guide.write_text(_ORIGINAL, encoding="utf-8")
    assert "must not be retried" in _command("approve", pid)
    assert guide.read_text(encoding="utf-8") == _ORIGINAL
    assert "Rejected" in _command("reject", pid)


def test_late_blocked_scan_rolls_back_all_skills(guide):
    second = guide.parents[2] / "second" / "SKILL.md"
    second.parent.mkdir()
    second.write_text(_ORIGINAL.replace("handbook", "second"), encoding="utf-8")
    original = {path: path.read_bytes() for path in (guide, second)}
    pid = _stage(guide, {"operations": [_PATCH, {**_PATCH, "name": "second", "new_string": POISON}]}, second)
    result = _command("approve", pid)
    assert "Security scan" in result and "rolled back" in result, result
    assert {path: path.read_bytes() for path in original} == original
    assert "cooldown" in _command("approve", pid)
