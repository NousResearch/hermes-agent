"""skill_manage operations[] batch (#95681 arc, maintainer-approved).

Memory-tool pattern: several ops on ONE skill, atomically — create + N
supporting files, or SKILL.md + the script it references, in one call.
Any failure rolls the skill directory back to its pre-batch state.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

SK = (
    "---\nname: {n}\ndescription: Use when probing batch ops. Behavior.\n---\n"
    "# Probe\nStep 1.\n"
)


class TestSkillManageBatch(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp(prefix="skmbatch_t_")
        os.environ["HERMES_HOME"] = self.home
        os.environ["HERMES_YOLO_MODE"] = "1"
        os.makedirs(os.path.join(self.home, "skills"), exist_ok=True)
        # Re-import against the temp home (module caches SKILLS_DIR).
        import importlib

        import tools.skill_manager_tool as smt
        importlib.reload(smt)
        self.smt = smt

    def tearDown(self):
        shutil.rmtree(self.home, ignore_errors=True)

    def _call(self, name, ops):
        # Inject the per-op name (tests were written per-skill; the
        # interface is name-per-op, maintainer-directed).
        for op in ops:
            op.setdefault("name", name)
        return json.loads(self.smt.skill_manage(action="", name="", operations=ops))

    def test_rollback_after_display_name_change(self):
        from pathlib import Path

        folder = Path(self.home) / "skills" / "alpha"
        folder.mkdir()
        original = SK.format(n="first")
        (folder / "SKILL.md").write_text(original)
        (folder / "notes").write_text("keep")
        result = self._call("first", [
            dict(action="patch", old_string="name: first", new_string="name: fresh"),
            dict(action="patch", name="fresh", old_string="Step 1", new_string="Step 2"),
            dict(action="patch", name="fresh", old_string="missing", new_string="unused"),
        ])
        self.assertEqual(result["failed_index"], 2)
        self.assertEqual((folder / "SKILL.md").read_text(), original)
        self.assertEqual((folder / "notes").read_text(), "keep")

    def test_ambiguous_alias_cannot_expose_an_unsnapshotted_target(self):
        from pathlib import Path

        for name in ("alpha", "beta"):
            folder = Path(self.home) / "skills" / name
            folder.mkdir()
            (folder / "SKILL.md").write_text(SK.format(n="same"))
        result = self._call("alpha", [
            dict(action="patch", old_string="name: same", new_string="name: fresh"),
            dict(action="patch", name="same", old_string="Step 1", new_string="Step 2"),
        ])
        self.assertFalse(result["success"])
        for name in ("alpha", "beta"):
            path = Path(self.home) / "skills" / name / "SKILL.md"
            self.assertEqual(path.read_text(), SK.format(n="same"))

    def test_rollback_uses_actual_create_directory(self):
        from pathlib import Path

        shared = Path(self.home) / "shared"
        local = Path(self.home) / "skills"
        original = self.smt._skill_manage_from

        def change_config(payload, **kwargs):
            if payload["action"] == "create":
                (Path(self.home) / "config.yaml").write_text("skills:\n  create_dir: shared\n")
                (local / "alpha").mkdir()
                (local / "alpha" / "sentinel").write_text("keep")
            return original(payload, **kwargs)

        with patch.object(self.smt, "_skill_manage_from", change_config):
            result = self._call("alpha", [dict(action="create", content=SK.format(n="alpha")),
                                          dict(action="patch", old_string="missing", new_string="unused")])
        self.assertEqual(result["failed_index"], 1)
        self.assertFalse((shared / "alpha" / "SKILL.md").exists())
        self.assertEqual((local / "alpha" / "sentinel").read_text(), "keep")

    def test_display_name_transfer_cannot_redirect_a_pending_patch(self):
        from pathlib import Path

        root = Path(self.home) / "skills"
        for name, alias in (("alpha", "first"), ("beta", "second")):
            (root / name).mkdir()
            (root / name / "SKILL.md").write_text(SK.format(n=alias))
        result = self._call("alpha", [
            dict(action="patch", old_string="name: first", new_string="name: fresh"),
            dict(action="patch", name="beta", old_string="name: second", new_string="name: first"),
            dict(action="patch", name="first", old_string="Step 1", new_string="Step 2"),
        ])
        self.assertEqual(result["failed_index"], 2)
        self.assertEqual((root / "beta" / "SKILL.md").read_text(), SK.format(n="second"))
        self.assertEqual((root / "alpha" / "SKILL.md").read_text(), SK.format(n="first"))

    def test_rollback_keeps_independent_additions(self):
        from pathlib import Path

        root = Path(self.home) / "skills"
        for name in ("alpha", "gamma"):
            (root / name).mkdir()
            (root / name / "SKILL.md").write_text(SK.format(n=name))
        original = self.smt._skill_manage_from

        def add_notes(payload, **kwargs):
            result = original(payload, **kwargs)
            if payload["action"] == "create":
                for name in ("alpha", "gamma", "made"):
                    folder = root / name / "references"
                    folder.mkdir(exist_ok=True)
                    (folder / "other.md").write_text("keep")
            return result

        with patch.object(self.smt, "_skill_manage_from", add_notes):
            result = self._call("alpha", [
                dict(action="write_file", file_path="references/ours.md", file_content="undo"),
                dict(action="create", name="made", content=SK.format(n="made")),
                dict(action="patch", old_string="missing", new_string="unused"),
                dict(action="patch", name="gamma", old_string="Step", new_string="Phase"),
            ])
        self.assertEqual(result["failed_index"], 2)
        self.assertFalse((root / "made" / "SKILL.md").exists())
        self.assertFalse((root / "alpha" / "references" / "ours.md").exists())
        for name in ("alpha", "gamma", "made"):
            self.assertEqual((root / name / "references" / "other.md").read_text(), "keep")

    def test_rollback_tracks_both_aliases_and_linked_support_folders(self):
        from pathlib import Path

        root = Path(self.home) / "skills" / "alpha"
        root.mkdir()
        (root / "SKILL.md").write_text(SK.format(n="display"))
        (root / "scripts").mkdir()
        (root / "scripts" / "keep.md").write_text("keep")
        try:
            (root / "references").symlink_to("scripts", target_is_directory=True)
        except OSError:
            self.skipTest("directory symlinks unavailable")
        result = self._call("alpha", [
            dict(action="write_file", file_path="scripts/a.md", file_content="undo"),
            dict(action="write_file", name="display", file_path="scripts/b.md", file_content="undo"),
            dict(action="write_file", file_path="references/c.md", file_content="undo"),
            dict(action="patch", old_string="missing", new_string="unused"),
        ])
        self.assertEqual(result["failed_index"], 3)
        self.assertEqual(sorted(p.name for p in (root / "scripts").iterdir()), ["keep.md"])
        self.assertTrue((root / "references").is_symlink())

    def test_failed_create_cleanup_does_not_claim_success(self):
        from pathlib import Path

        original = Path.unlink
        marker = Path(self.home) / "skills" / "made" / "SKILL.md"

        def locked(path, *args, **kwargs):
            if path == marker:
                raise PermissionError("locked skill")
            return original(path, *args, **kwargs)

        with patch.object(Path, "unlink", locked):
            result = self._call("made", [dict(action="create", content=SK.format(n="made")),
                                         dict(action="write_file", file_path="references/a", file_content="undo"),
                                         dict(action="patch", old_string="missing", new_string="unused")])
        self.assertTrue(marker.exists())
        self.assertFalse((marker.parent / "references" / "a").exists())
        self.assertIn("ROLLBACK FAILED", result["error"])
        self.assertNotIn("all touched skills rolled back", result["error"])

    def test_rejected_support_write_restores_original_bytes(self):
        from pathlib import Path

        folder = Path(self.home) / "skills" / "alpha"
        (folder / "references").mkdir(parents=True)
        (folder / "SKILL.md").write_text(SK.format(n="alpha"))
        note = folder / "references" / "note.md"
        original = b"\xef\xbb\xbfkeep\r\nthis\r\n"
        note.write_bytes(original)
        with patch.object(self.smt, "_security_scan_skill", return_value="rejected"):
            result = self._call("alpha", [dict(action="write_file", file_path="references/note.md",
                                               file_content="proposed")])
        self.assertFalse(result["success"])
        self.assertEqual(note.read_bytes(), original)

    def test_snapshot_refuses_an_unreadable_known_skill(self):
        from pathlib import Path
        from tools.skill_manager_batch import _snapshot_skills

        root = Path(self.home) / "skills" / "alpha"
        root.mkdir()
        (root / "SKILL.md").write_text(SK.format(n="alpha"))
        original = os.stat

        def denied(path, *args, **kwargs):
            if path == root:
                raise PermissionError("cannot inspect known skill")
            return original(path, *args, **kwargs)

        with patch.object(os, "stat", denied):
            snapshots, error = _snapshot_skills(["alpha"], Path(self.home) / "backup", lambda _: {"path": root})
        self.assertIsNone(snapshots)
        self.assertIn("Could not snapshot", error)

    def test_snapshot_refuses_unreadable_external_marker(self):
        from pathlib import Path
        from tools.skill_manager_batch import _snapshot_skills

        root = Path(self.home) / "skills" / "alpha"
        root.mkdir()
        outside = Path(self.home) / "outside.md"
        outside.write_text(SK.format(n="alpha"))
        try:
            (root / "SKILL.md").symlink_to(outside)
        except OSError:
            self.skipTest("symlinks unavailable")
        original = os.stat

        def denied(path, *args, **kwargs):
            if path == outside:
                raise OSError("cannot inspect external marker")
            return original(path, *args, **kwargs)

        with patch.object(os, "stat", denied):
            snapshots, error = _snapshot_skills(["alpha"], Path(self.home) / "backup", lambda _: {"path": root})
        self.assertIsNone(snapshots)
        self.assertIn("Could not snapshot", error)

    def test_create_plus_files_atomic(self):
        r = self._call("probe", [
            {"action": "create", "content": SK.format(n="probe")},
            {"action": "write_file", "file_path": "references/a.md", "file_content": "a"},
            {"action": "write_file", "file_path": "scripts/r.py", "file_content": "pass"},
        ])
        self.assertTrue(r["success"], r)
        self.assertEqual(r["operations_applied"], 3)
        base = os.path.join(self.home, "skills", "probe")
        for rel in ("SKILL.md", "references/a.md", "scripts/r.py"):
            self.assertTrue(os.path.exists(os.path.join(base, rel)), rel)

    def test_advisory_findings_ride_on_the_op_result(self):
        # operations[] is the only call shape, so a finding the per-op handler attaches must
        # survive into the batch row or the linter is silent for every model call.
        from tools.skill_linter import _BODY_SOFT_BUDGET_CHARS
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        r = self._call("probe", [{"action": "patch", "old_string": "Step 1.",
                                  "new_string": "- rule; why.\n" * (_BODY_SOFT_BUDGET_CHARS // 12 + 1)}])
        self.assertTrue(r["success"], r)
        rules = {w["rule"] for w in r["results"][0]["lint_warnings"]}
        self.assertIn("oversized-body", rules)

    def test_midbatch_failure_rolls_back_existing_skill(self):
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        r = self._call("probe", [
            {"action": "patch", "old_string": "Step 1.", "new_string": "Step ONE."},
            {"action": "write_file", "file_path": "bad/nope.md", "file_content": "x"},
        ])
        self.assertFalse(r["success"])
        self.assertEqual(r["failed_index"], 1)
        content = open(os.path.join(self.home, "skills", "probe", "SKILL.md")).read()
        self.assertIn("Step 1.", content)       # patch undone
        self.assertNotIn("Step ONE.", content)

    def test_failed_create_batch_removes_partial_skill(self):
        r = self._call("fresh", [
            {"action": "create", "content": SK.format(n="fresh")},
            {"action": "write_file", "file_path": "../escape.md", "file_content": "x"},
        ])
        self.assertFalse(r["success"])
        self.assertFalse(os.path.exists(os.path.join(self.home, "skills", "fresh")))

    def test_validation_rules(self):
        # delete as SOLE op routes to the real delete (works)
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        r = self._call("probe", [{"action": "delete"}])
        self.assertTrue(r["success"], r)
        self.assertFalse(os.path.exists(os.path.join(self.home, "skills", "probe")))
        # delete mixed with other ops rejected
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        r = self._call("probe", [
            {"action": "patch", "old_string": "Step 1.", "new_string": "X."},
            {"action": "delete"},
        ])
        self.assertFalse(r["success"])
        self.assertIn("SOLE", r["error"])
        # create must be first
        r = self._call("x", [
            {"action": "write_file", "file_path": "references/a.md", "file_content": "a"},
            {"action": "create", "content": SK.format(n="x")},
        ])
        self.assertFalse(r["success"])
        # a non-string create category is a JSON error (never a TypeError) and, rejected
        # pre-effect, leaves no skill_batch_ snapshot tempdir behind.
        with tempfile.TemporaryDirectory(prefix="skmbatch_tmp_") as tmp, \
                patch.dict(os.environ, {"TMPDIR": tmp}), patch.object(tempfile, "tempdir", None):
            r = self._call("x", [{"action": "create", "content": SK.format(n="x"), "category": 5}])
            self.assertFalse(r["success"])
            self.assertIn("Category must be a string", r["error"])
            self.assertEqual(os.listdir(tmp), [])
        # empty / capped
        r = self._call("x", [])
        self.assertFalse(r["success"])
        r = self._call("x", [{"action": "patch"}] * 21)
        self.assertFalse(r["success"])
        self.assertIn("capped", r["error"])

    def test_intra_batch_conflict_guard(self):
        """Same-file double writes and post-edit full rewrites are always
        a confused plan under last-wins sequencing — rejected BEFORE any
        side effect. Patch chains and rewrite-first stay legal."""
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        # destructive op on an already-touched file: rejected — double
        # write, write+remove, patch-then-write, patch-then-remove, and a
        # path-spelling variant of the same file.
        self._call("probe", [{"action": "write_file",
                              "file_path": "references/c.md", "file_content": "seed"}])
        for ops in (
            [{"action": "write_file", "file_path": "references/a.md", "file_content": "1"},
             {"action": "write_file", "file_path": "references/a.md", "file_content": "2"}],
            [{"action": "write_file", "file_path": "references/b.md", "file_content": "x"},
             {"action": "remove_file", "file_path": "references/b.md"}],
            [{"action": "patch", "file_path": "references/c.md",
              "old_string": "seed", "new_string": "edited"},
             {"action": "write_file", "file_path": "references/c.md", "file_content": "CLOB"}],
            [{"action": "patch", "file_path": "references/c.md",
              "old_string": "seed", "new_string": "edited"},
             {"action": "remove_file", "file_path": "references/c.md"}],
            [{"action": "write_file", "file_path": "references/d.md", "file_content": "1"},
             {"action": "write_file", "file_path": "./references//d.md", "file_content": "2"}],
        ):
            r = self._call("probe", ops)
            self.assertFalse(r["success"], ops)
            self.assertIn("discard", r["error"])
        # ...and rejected pre-effect: c.md still holds its seed text.
        c_md = os.path.join(self.home, "skills", "probe", "references", "c.md")
        self.assertEqual(open(c_md).read(), "seed")
        # write-then-patch on one supporting file stays legal (additive).
        r = self._call("probe", [
            {"action": "write_file", "file_path": "references/e.md", "file_content": "base"},
            {"action": "patch", "file_path": "references/e.md",
             "old_string": "base", "new_string": "base+"},
        ])
        self.assertTrue(r["success"], r)
        # patch then full rewrite: rejected; rewrite-first: allowed
        r = self._call("probe", [
            {"action": "patch", "old_string": "Step 1.", "new_string": "P."},
            {"action": "patch", "content": SK.format(n="probe")},
        ])
        self.assertFalse(r["success"])
        self.assertIn("rewrite", r["error"])
        r = self._call("probe", [
            {"action": "patch", "content": SK.format(n="probe").replace("Step 1.", "F.")},
            {"action": "patch", "old_string": "F.", "new_string": "G."},
        ])
        self.assertTrue(r["success"], r)
        # patch chains stay legal
        r = self._call("probe", [
            {"action": "patch", "old_string": "G.", "new_string": "H."},
            {"action": "patch", "old_string": "H.", "new_string": "I."},
        ])
        self.assertTrue(r["success"], r)

    def test_cross_skill_batch_and_rollback(self):
        """Ops may target DIFFERENT skills; a late failure rolls back
        every touched skill, including removing a batch-created one — but a dir
        that pre-dated the batch (empty leftover create adopted) is never rmtree'd:
        every file the BATCH wrote there is undone, anything else survives."""
        self._call("alpha", [{"action": "create", "content": SK.format(n="alpha")}])
        gamma = os.path.join(self.home, "skills", "gamma")
        os.mkdir(gamma)  # empty pre-existing dir with no SKILL.md: create adopts it
        real_from = self.smt._skill_manage_from

        def drop_file_before_failing_op(payload, **kw):
            if payload.get("action") == "write_file":  # something lands mid-batch
                with open(os.path.join(gamma, "dropped.txt"), "w", encoding="utf-8") as fh:
                    fh.write("keep me")
            return real_from(payload, **kw)

        with patch.object(self.smt, "_skill_manage_from", side_effect=drop_file_before_failing_op):
            r = json.loads(self.smt.skill_manage(action="", name="", operations=[
                {"name": "alpha", "action": "patch",
                 "old_string": "Step 1.", "new_string": "Step A."},
                {"name": "beta", "action": "create", "content": SK.format(n="beta")},
                {"name": "gamma", "action": "create", "content": SK.format(n="gamma")},
                {"name": "gamma", "action": "write_file",
                 "file_path": "references/a.md", "file_content": "a"},
                {"name": "beta", "action": "write_file",
                 "file_path": "bad/nope.md", "file_content": "x"},
            ]))
        self.assertFalse(r["success"])
        self.assertEqual(r["failed_index"], 4)
        # alpha's patch undone; beta (batch-created) removed entirely.
        with open(os.path.join(self.home, "skills", "alpha", "SKILL.md"), encoding="utf-8") as fh:
            content = fh.read()
        self.assertIn("Step 1.", content)
        self.assertNotIn("Step A.", content)
        self.assertFalse(os.path.exists(os.path.join(self.home, "skills", "beta")))
        # gamma pre-existed: SKILL.md and the batch's references/a.md are undone (with the
        # dir that held it); the dir and the foreign file survive.
        self.assertTrue(os.path.isdir(gamma))
        with open(os.path.join(gamma, "dropped.txt"), encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "keep me")
        self.assertEqual(os.listdir(gamma), ["dropped.txt"])
        # Without a foreign file the adopted dir is left as create found it (empty -> gone),
        # so a retry create is not refused as "occupied".
        delta = os.path.join(self.home, "skills", "delta")
        os.mkdir(delta)
        r = self._call("delta", [
            {"action": "create", "content": SK.format(n="delta")},
            {"action": "write_file", "file_path": "references/a.md", "file_content": "a"},
            {"action": "write_file", "file_path": "bad/nope.md", "file_content": "x"},
        ])
        self.assertFalse(r["success"])
        self.assertFalse(os.path.exists(delta))
        r = self._call("delta", [{"action": "create", "content": SK.format(n="delta")}])
        self.assertTrue(r["success"], r)

    def test_failed_restore_never_destroys_the_skill(self):
        """Rollback used to rmtree the live skill directory BEFORE
        copytree restored the snapshot. When copytree failed (disk full,
        locked file) the except only appended a note and the finally then
        deleted the snapshot too: nothing survived. The broken state must
        be moved aside and only deleted once the restore succeeded."""
        from unittest.mock import patch as _patch

        import shutil as _shutil

        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        state = {"n": 0}
        real_copytree = _shutil.copytree

        def flaky_copytree(src, dst, *a, **k):
            state["n"] += 1
            if state["n"] == 2:  # call 1 snapshots, call 2 is the restore
                raise OSError("disk full")
            return real_copytree(src, dst, *a, **k)

        with _patch("shutil.copytree", side_effect=flaky_copytree):
            r = self._call("probe", [
                {"action": "patch",
                 "old_string": "Step 1.", "new_string": "Step ONE."},
                {"action": "write_file",
                 "file_path": "bad/nope.md", "file_content": "x"},
            ])
        self.assertFalse(r["success"], r)
        self.assertIn("ROLLBACK FAILED", r["error"])
        # The skill directory was NOT destroyed by the failed rollback:
        # the half applied state survives instead of nothing at all.
        skill_md = os.path.join(self.home, "skills", "probe", "SKILL.md")
        self.assertTrue(os.path.exists(skill_md))
        content = open(skill_md).read()
        self.assertIn("Step ONE.", content)

    def test_single_op_path_unchanged(self):
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        raw = self.smt.skill_manage(
            action="patch", name="probe",
            old_string="Step 1.", new_string="Step 1 (single).",
        )
        self.assertTrue(json.loads(raw)["success"])

    def test_batch_stages_as_one_pending_write_when_gated(self):
        """Approval gate: the whole batch stages as ONE pending record, and
        apply_skill_pending replays it (operations key round-trips)."""
        from unittest.mock import patch as _patch

        class _Decision:
            allow = False
            blocked = False
            message = "staged for review"

        staged = {}

        def fake_stage_write(area, payload, summary=None, origin=None):
            staged.update(payload=payload, summary=summary)
            return {"id": "pend_1"}

        import approval.write_approval as wa

        with _patch.object(wa, "evaluate_gate", return_value=_Decision()), \
             _patch.object(wa, "stage_write", side_effect=fake_stage_write):
            r = self._call("probe", [
                {"action": "create", "content": SK.format(n="probe")},
                {"action": "write_file", "file_path": "references/a.md",
                 "file_content": "a"},
            ])
        self.assertTrue(r.get("staged"), r)
        self.assertEqual(staged["payload"]["action"], "batch")
        self.assertEqual(len(staged["payload"]["operations"]), 2)
        # Replay applies the batch (gate bypassed inside).
        out = json.loads(self.smt.apply_skill_pending(staged["payload"]))
        self.assertTrue(out["success"], out)
        self.assertEqual(out["operations_applied"], 2)


if __name__ == "__main__":
    unittest.main()
