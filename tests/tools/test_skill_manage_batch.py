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
from contextlib import suppress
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

    def _fail_batch(self, ops):
        """Run ``ops`` on 'probe' followed by an op that always fails."""
        return self._call("probe", [*ops, {"action": "write_file", "file_path": "bad/nope.md",
                                           "file_content": "x"}])

    def _probe(self, *rel):
        return os.path.join(self.home, "skills", "probe", *rel)

    def test_rollback_with_a_process_holding_a_cwd_inside_the_skill(self):
        """The real bug: Windows can't rename a dir while a process has its cwd in it,
        so the old move-aside rollback died with ROLLBACK FAILED [WinError 5]."""
        import subprocess
        self._call("probe", [
            {"action": "create", "content": SK.format(n="probe")},
            {"action": "write_file", "file_path": "scripts/a.py", "file_content": "a"},
        ])
        holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                  cwd=self._probe("scripts"))
        try:
            r = self._fail_batch([
                {"action": "patch", "old_string": "Step 1.", "new_string": "Step ONE."},
                {"action": "write_file", "file_path": "scripts/a.py", "file_content": "CHANGED"},
                {"action": "write_file", "file_path": "references/new.md", "file_content": "n"},
            ])
        finally:
            holder.kill()
            holder.wait()
        self.assertNotIn("ROLLBACK FAILED", r["error"])
        with open(self._probe("SKILL.md"), encoding="utf-8") as fh:
            self.assertIn("Step 1.", fh.read())
        with open(self._probe("scripts", "a.py"), encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "a")
        self.assertFalse(os.path.exists(self._probe("references")))  # batch-added dir gone
        self.assertFalse(os.path.exists(self._probe() + ".rollback-broken"))
        # #118691: nothing parked as a sibling inside the skills root.
        self.assertEqual(sorted(n for n in os.listdir(os.path.join(self.home, "skills"))
                                if not n.startswith(".")), ["probe"])

    def test_rollback_never_moves_the_skill_dir(self):
        """#118691: the old rollback renamed the live dir to a `.rollback-broken` sibling INSIDE
        the skills root, where the loader offers it as a second skill if the process dies
        mid-restore. The restore must never rename the skill dir at all."""
        from pathlib import Path
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        renamed = []
        real_rename = Path.rename

        def spy(self_, target):
            renamed.append(str(target))
            return real_rename(self_, target)

        with patch("pathlib.Path.rename", spy):
            r = self._fail_batch([{"action": "patch", "old_string": "Step 1.",
                                   "new_string": "Step ONE."}])
        self.assertNotIn("ROLLBACK FAILED", r["error"])
        self.assertFalse([t for t in renamed if "rollback" in t], renamed)
        with open(self._probe("SKILL.md"), encoding="utf-8") as fh:
            self.assertIn("Step 1.", fh.read())

    def test_rollback_restores_a_removed_file(self):
        self._call("probe", [
            {"action": "create", "content": SK.format(n="probe")},
            {"action": "write_file", "file_path": "references/keep.md", "file_content": "k"},
        ])
        r = self._fail_batch([{"action": "remove_file", "file_path": "references/keep.md"}])
        self.assertNotIn("ROLLBACK FAILED", r["error"])
        with open(self._probe("references", "keep.md"), encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "k")

    def test_rollback_restores_a_read_only_file(self):
        """Windows refuses to replace or delete a read-only file."""
        import stat as _stat
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        md = self._probe("SKILL.md")
        added = self._probe("references", "added.md")
        real = self.smt._skill_manage_from

        def lock_files_before_rollback(payload, **kw):
            if payload.get("file_path") == "bad/nope.md":  # last op: rollback runs next
                os.chmod(md, _stat.S_IREAD)
                os.chmod(added, _stat.S_IREAD)
            return real(payload, **kw)

        try:
            with patch.object(self.smt, "_skill_manage_from", side_effect=lock_files_before_rollback):
                r = self._fail_batch([
                    {"action": "patch", "old_string": "Step 1.", "new_string": "Step ONE."},
                    {"action": "write_file", "file_path": "references/added.md", "file_content": "a"},
                ])
            self.assertNotIn("ROLLBACK FAILED", r["error"])
            with open(md, encoding="utf-8") as fh:
                self.assertIn("Step 1.", fh.read())
            self.assertFalse(os.path.exists(added))
        finally:
            with suppress(OSError):
                os.chmod(md, _stat.S_IWRITE | _stat.S_IREAD)

    def test_rollback_keeps_a_symlinked_file_a_symlink(self):
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        real_file = os.path.join(self.home, "shared.md")
        with open(real_file, "w", encoding="utf-8") as fh:
            fh.write("shared")
        os.makedirs(self._probe("references"))
        link = self._probe("references", "shared.md")
        try:
            os.symlink(real_file, link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available")
        r = self._fail_batch([{"action": "write_file", "file_path": "references/shared.md",
                               "file_content": "CHANGED"}])
        self.assertNotIn("ROLLBACK FAILED", r["error"])
        self.assertTrue(os.path.islink(link))
        with open(real_file, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "shared")

    def test_unrestorable_file_is_named_and_everything_else_restored(self):
        """A file another process holds exclusively can't be written by anyone. Rollback
        must restore every other file, name the stuck one, and keep the snapshot."""
        import tools.skill_manager_batch as smb
        self._call("probe", [
            {"action": "create", "content": SK.format(n="probe")},
            {"action": "write_file", "file_path": "references/locked.md", "file_content": "L"},
        ])
        real_write = smb.atomic_write_bytes

        def locked(path, *a, **k):
            if str(path).endswith("locked.md"):
                raise PermissionError(13, "file is locked")
            return real_write(path, *a, **k)

        with patch.object(smb, "atomic_write_bytes", side_effect=locked):
            r = self._fail_batch([
                {"action": "patch", "old_string": "Step 1.", "new_string": "Step ONE."},
                {"action": "write_file", "file_path": "references/locked.md", "file_content": "X"},
            ])
        self.assertIn("ROLLBACK FAILED", r["error"])
        self.assertIn("references/locked.md", r["error"])
        snap = r["error"].split("snapshot preserved at '")[1].split("'")[0]
        self.assertTrue(os.path.isfile(os.path.join(snap, "references", "locked.md")))
        with open(self._probe("SKILL.md"), encoding="utf-8") as fh:
            self.assertIn("Step 1.", fh.read())  # the restorable file WAS restored
        shutil.rmtree(os.path.dirname(snap), ignore_errors=True)

    def test_failed_restore_never_destroys_the_skill(self):
        """Rollback used to rmtree the live skill directory BEFORE restoring the snapshot;
        when the restore failed (disk full) nothing survived. A failed write must leave the
        skill dir and its files in place, and say so."""
        import tools.skill_manager_batch as smb

        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])

        with patch.object(smb, "atomic_write_bytes", side_effect=OSError(28, "disk full")):
            r = self._call("probe", [
                {"action": "patch",
                 "old_string": "Step 1.", "new_string": "Step ONE."},
                {"action": "write_file",
                 "file_path": "bad/nope.md", "file_content": "x"},
            ])
        self.assertFalse(r["success"], r)
        self.assertIn("ROLLBACK FAILED", r["error"])
        self.assertIn("disk full", r["error"])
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
