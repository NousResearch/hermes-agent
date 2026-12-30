"""skill_manage operations[] batch (#95681 arc, maintainer-approved).

Memory-tool pattern: several ops on ONE skill, atomically — create + N
supporting files, or SKILL.md + the script it references, in one call.
Any failure rolls the skill directory back to its pre-batch state.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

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

    def test_broken_python_helper_is_saved_and_reported(self):
        ran = os.path.join(self.home, "ran")
        good = f"open({ran!r}, 'w').close()\n"
        bad = good + "def f(:\n"
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])

        def flat(**kw):
            return json.loads(self.smt.skill_manage(name="probe", file_path="scripts/r.py", **kw))

        def batch(**kw):
            return self._call("probe", [{"file_path": "scripts/r.py", **kw}])["results"][0]

        for call in (flat, batch):
            self.assertNotIn("syntax_error", call(action="write_file", file_content=good))
            broken = call(action="patch", old_string=good, new_string=bad)
            self.assertTrue(broken["success"], broken)
            self.assertIn("scripts/r.py", broken["syntax_error"])
            self.assertIn("line 2", broken["syntax_error"])
            self.assertEqual(Path(self.home, "skills/probe/scripts/r.py").read_text(encoding="utf-8"), bad)
            self.assertNotIn("syntax_error", call(action="patch", old_string="def f(:", new_string="x = 1"))
            self.assertIn("syntax_error", call(action="write_file", file_content=bad))
        self.assertFalse(os.path.exists(ran), "the helper was executed")

    def test_batch_reports_only_the_scripts_it_leaves_broken(self):
        r = self._call("probe", [
            {"action": "create", "content": SK.format(n="probe")},
            {"action": "write_file", "file_path": "scripts/fixed.py", "file_content": "def f(:\n"},
            {"action": "write_file", "file_path": "scripts/broken.py", "file_content": "def g(:\n"},
            {"action": "write_file", "file_path": "templates/t.py", "file_content": "x = {{ value }}}\n"},
            {"action": "patch", "file_path": "./scripts/fixed.py", "old_string": "def f(:", "new_string": "x = 1"},
        ])
        self.assertTrue(r["success"], r)
        self.assertEqual([row["file_path"] for row in r["results"] if "syntax_error" in row],
                         ["scripts/broken.py"])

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

    def _seed(self, folder, label):
        path = Path(self.home, "skills", folder)
        path.mkdir(parents=True)
        (path / "SKILL.md").write_text(SK.format(n=label), encoding="utf-8")
        return path

    def test_failed_batch_leaves_no_history_or_patch_count(self):
        from tools import skill_ledger, skill_usage

        self._seed("probe", "probe")
        good = {"action": "patch", "old_string": "Step 1.", "new_string": "Step 2."}
        # The second name is longer than a filesystem allows: the op raises instead of returning an error.
        for bad in ("../escape.md", "references/" + "x" * 300):
            r = self._call("probe", [good, {"action": "write_file", "file_path": bad, "file_content": "x"}])
            self.assertEqual(r.get("failed_index"), 1, r)
            self.assertEqual(skill_ledger.list_entries("probe"), [])
            self.assertEqual(skill_usage.load_usage().get("probe", {}).get("patch_count", 0), 0)
        r = self._call("probe", [good, {**good, "old_string": "Step 2.", "new_string": "Step 3."}])
        self.assertTrue(r["success"], r)
        self.assertEqual(skill_usage.load_usage()["probe"]["patch_count"], 2)
        # Each committed step keeps its own rollback point.
        marker = Path(self.home, "skills", "probe", "SKILL.md")
        for entry, step in zip(skill_ledger.list_entries("probe"), ("Step 2.", "Step 1."), strict=True):
            self.assertTrue(skill_ledger.rollback_entry(entry["id"])[0])
            self.assertIn(step, marker.read_text(encoding="utf-8"))

    def test_undoing_a_display_rename_keeps_untouched_files(self):
        from tools import skill_ledger

        folder = self._seed("alpha", "first")
        note = folder / "references" / "note.md"
        note.parent.mkdir()
        note.write_text("before", encoding="utf-8")
        rename = {"action": "patch", "old_string": "name: first", "new_string": "name: fresh"}
        r = self._call("first", [rename, {"action": "write_file", "name": "alpha",
                                          "file_path": "references/note.md", "file_content": "later"}])
        self.assertTrue(r["success"], r)
        entry, = skill_ledger.list_entries("first")
        self.assertTrue(skill_ledger.rollback_entry(entry["id"])[0])
        self.assertIn("name: first", (folder / "SKILL.md").read_text(encoding="utf-8"))
        self.assertEqual(note.read_text(encoding="utf-8"), "later")
        # Without a before-image, undo would treat every file in the folder as new and delete it.
        capture, calls = skill_ledger.capture_before, []

        def fail_first(*args, **kwargs):
            calls.append(args)
            return None if len(calls) == 1 else capture(*args, **kwargs)

        with patch.object(skill_ledger, "capture_before", fail_first):
            self.assertTrue(self._call("first", [rename])["success"])
        self.assertEqual([e["id"] for e in skill_ledger.list_entries("first") if e["action"] == "patch"],
                         [entry["id"]])

    def test_failed_batch_undoes_writes_made_through_a_new_display_name(self):
        folder = Path(self.home, "skills", "cat", "foo")
        create = {"action": "create", "name": "foo", "category": "cat", "content": SK.format(n="bar")}
        write = {"action": "write_file", "file_path": "references/a.md", "file_content": "a"}
        # The last write fails after making its folder: its name is longer than a filesystem allows.
        for bad in ({"action": "patch", "old_string": "absent", "new_string": "x"},
                    {**write, "file_path": "scripts/" + "x" * 300}):
            folder.mkdir(parents=True, exist_ok=True)  # empty leftover: create adopts it
            r = self._call("bar", [create, write, bad])
            self.assertEqual(r["failed_index"], 2)
            self.assertIn("all touched skills rolled back", r["error"])
            self.assertFalse(folder.exists())
        self.assertTrue(self._call("foo", [create])["success"])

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

    def test_alias_cannot_clobber_an_earlier_write_but_can_patch_it(self):
        target = self._seed("work/sample", "display") / "references" / "a.md"
        first = {"action": "write_file", "file_path": "references/a.md", "file_content": "first"}
        for alias in ("work/sample", "display"):
            result = self._call("sample", [first, {**first, "name": alias, "file_content": "last"}])
            self.assertIn("silently discard", result.get("error", ""), result)
            self.assertFalse(target.exists())
        result = self._call("sample", [first, {"action": "patch", "name": "display",
            "file_path": first["file_path"], "old_string": "first", "new_string": "second"}])
        self.assertTrue(result["success"], result)
        self.assertEqual(target.read_text(encoding="utf-8"), "second")

    @pytest.mark.platforms("linux", "macos", "windows")
    def test_alias_preflight_tracks_new_skills_and_display_transfers(self):
        def create(name, label):
            return {"action": "create", "category": "work", "name": name, "content": SK.format(n=label)}

        def write(name, value, suffix=""):
            return {"action": "write_file", "name": name, "file_path": "references/a.md" + suffix,
                    "file_content": value}

        root = Path(self.home) / "skills/work"
        for alias in ("work/sample", "display"):
            result = self._call("", [create("sample", "display"), write("sample", "first"), write(alias, "last")])
            self.assertFalse(result["success"], result)
            self.assertFalse((root / "sample").exists())
        self.assertTrue(self._call("", [create("left", "oldalias"), create("right", "otheralias")])["success"])
        transfer = [{"action": "patch", "name": "left", "content": SK.format(n="freshalias")},
                    {"action": "patch", "name": "right", "content": SK.format(n="oldalias")}]
        result = self._call("", [write("right", "first"), *transfer, write("oldalias", "last")])
        self.assertFalse(result["success"], result)
        result = self._call("", [write("left", "first"), *transfer, write("oldalias", "last")])
        self.assertTrue(result["success"], result)
        self.assertEqual((root / "left/references/a.md").read_text(), "first")
        self.assertEqual((root / "right/references/a.md").read_text(), "last")
        result = self._call("", [write("right", "one"), write("oldalias", "two", " ")])
        if os.name == "nt":
            self.assertIn("silently discard", result.get("error", ""))
            self.assertEqual((root / "right/references/a.md").read_text(), "last")
        else:
            self.assertTrue(result["success"], result)
            self.assertEqual((root / "right/references/a.md ").read_text(), "two")

    def test_freed_display_name_cannot_reach_a_skill_the_batch_did_not_copy(self):
        markers = [self._seed(name, "same") / "SKILL.md" for name in ("alpha", "beta")]
        free = {"action": "patch", "name": "alpha", "old_string": "name: same", "new_string": "name: fresh"}
        edit = {"action": "patch", "name": "same", "old_string": "Step 1", "new_string": "Step 2"}
        r = self._call("", [free, edit])
        self.assertEqual(r.get("failed_index"), 1, r)
        self.assertIn("all touched skills rolled back", r["error"])
        for marker in markers:
            self.assertEqual(marker.read_text(encoding="utf-8"), SK.format(n="same"))
        # Named by its folder as well, beta is copied up front: the same edit goes through.
        note = {"action": "write_file", "name": "beta", "file_path": "references/a.md", "file_content": "a"}
        self.assertTrue(self._call("", [note, free, edit])["success"])
        self.assertIn("Step 2", markers[1].read_text(encoding="utf-8"))

    def test_replaced_text_never_lands_on_a_similar_untouched_lesson(self):
        lesson = "- Run the smoke tests with a 30 second timeout on the api service."
        sibling = "- Run the smoke tests with a 90 second timeout on the web service."
        path = self._seed("probe", "probe") / "SKILL.md"
        start = path.read_text(encoding="utf-8") + f"{lesson}\n{sibling}\n"
        later = {"action": "patch", "old_string": lesson, "new_string": lesson + " Record the result."}

        def run(first, *more, start=start):
            path.write_text(start, encoding="utf-8")
            r = self._call("probe", [{"action": "patch", "old_string": lesson, "new_string": first}, *more])
            return r, path.read_text(encoding="utf-8")

        for gone in ("", "- The api service has no smoke tests; open its health page."):
            r, text = run(gone, dict(later))
            self.assertEqual((r["success"], r.get("failed_index"), text), (False, 1, start), r)
        # An untouched lesson between two replacements is not part of either replacement.
        repeated = start + lesson + "\n"
        path.write_text(repeated, encoding="utf-8")
        r = self._call("probe", [{**later, "new_string": "- Use CI.", "replace_all": True}, dict(later)])
        self.assertEqual((r["success"], r.get("failed_index"), path.read_text(encoding="utf-8")), (False, 1, repeated), r)
        # The batch's own reworded line, and a typo that never was the replaced text, still match.
        tweaked = lesson.replace("30", "45")
        r, text = run(tweaked, dict(later), start=start.replace(sibling, "- Stop."))
        self.assertTrue(r["success"], r)
        self.assertIn(later["new_string"], text)
        r, text = run("- Gone.", {**later, "old_string": sibling.replace("second", "secnd")})
        self.assertTrue(r["success"], r)
        self.assertNotIn(sibling, text)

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

    def _fail_after_edits(self, *ops):
        return self._call("probe", [*ops, {"action": "write_file", "file_path": "bad/nope.md", "file_content": "x"}])

    def test_rollback_while_a_process_works_inside_the_skill(self):
        """Windows can't move a folder that is some process's working directory."""
        self._call("probe", [
            {"action": "create", "content": SK.format(n="probe")},
            {"action": "write_file", "file_path": "scripts/a.py", "file_content": "a"},
            {"action": "write_file", "file_path": "references/gone.md", "file_content": "g"}])
        probe = Path(self.home, "skills", "probe")
        holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], cwd=probe / "scripts")
        try:
            r = self._fail_after_edits(
                {"action": "patch", "old_string": "Step 1.", "new_string": "Step ONE."},
                {"action": "write_file", "file_path": "scripts/a.py", "file_content": "CHANGED"},
                {"action": "remove_file", "file_path": "references/gone.md"},
                {"action": "write_file", "file_path": "assets/new.md", "file_content": "n"})
        finally:
            holder.kill()
            holder.wait()
        self.assertIn("all touched skills rolled back", r["error"])
        self.assertEqual((probe / "SKILL.md").read_text(encoding="utf-8"), SK.format(n="probe"))
        self.assertEqual((probe / "scripts/a.py").read_text(encoding="utf-8"), "a")
        self.assertEqual((probe / "references/gone.md").read_text(encoding="utf-8"), "g")
        self.assertFalse((probe / "assets").exists())
        self.assertEqual([n for n in os.listdir(probe.parent) if "rollback" in n], [])

    def _with_unmovable_skill(self, *ops):
        """Runs a failing batch where the OS refuses to move the skill folder, on any platform."""
        real_rename = Path.rename

        def refuse(path, dst):
            if path.name == "probe":
                raise PermissionError(13, "in use")
            return real_rename(path, dst)

        with patch.object(Path, "rename", refuse):
            return self._fail_after_edits(*ops)

    def test_in_place_rollback_names_a_file_it_cannot_restore(self):
        import tools.skill_manager_batch as smb
        self._call("probe", [
            {"action": "create", "content": SK.format(n="probe")},
            {"action": "write_file", "file_path": "references/locked.md", "file_content": "L"}])
        real_write = smb.atomic_write_bytes

        def locked(path, *a, **k):
            if str(path).endswith("locked.md"):
                raise PermissionError(13, "file is locked")
            return real_write(path, *a, **k)

        with patch.object(smb, "atomic_write_bytes", side_effect=locked):
            r = self._with_unmovable_skill(
                {"action": "patch", "old_string": "Step 1.", "new_string": "Step ONE."},
                {"action": "write_file", "file_path": "references/locked.md", "file_content": "X"})
        self.assertIn("ROLLBACK FAILED", r["error"])
        self.assertIn("locked.md: ", r["error"])
        snap = Path(r["error"].split("snapshot preserved at '")[1].split("'")[0])
        self.addCleanup(shutil.rmtree, snap.parent, ignore_errors=True)
        self.assertEqual((snap / "references/locked.md").read_text(encoding="utf-8"), "L")
        # Every other file is back.
        self.assertEqual(Path(self.home, "skills/probe/SKILL.md").read_text(encoding="utf-8"), SK.format(n="probe"))

    def _in_place_rollback(self, during_batch, *ops):
        """``during_batch`` stands in for the program at work in the folder: it runs after the snapshot."""
        real_from = self.smt._skill_manage_from
        hooks = [during_batch]

        def act_then_run(payload, **kw):
            while hooks:
                hooks.pop()()
            return real_from(payload, **kw)

        with patch.object(self.smt, "_skill_manage_from", side_effect=act_then_run):
            return self._with_unmovable_skill(
                {"action": "patch", "old_string": "Step 1.", "new_string": "Step ONE."}, *ops)

    def _probe_and_outside(self):
        self._call("probe", [
            {"action": "create", "content": SK.format(n="probe")},
            {"action": "write_file", "file_path": "references/a.md", "file_content": "a"}])
        outside = Path(self.home, "outside")
        outside.mkdir()
        (outside / "keep.md").write_text("mine", encoding="utf-8")
        return Path(self.home, "skills", "probe"), outside

    def _link_dir(self, link, target, junction):
        if junction:
            if sys.platform != "win32":
                self.skipTest("junctions are Windows-only")
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
            return
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            self.skipTest("symlinks unavailable")

    def _check_links_are_not_followed(self, junction):
        probe, outside = self._probe_and_outside()
        old, new = probe / "assets", probe / "node_modules"
        self._link_dir(old, outside, junction)

        def program():
            self._link_dir(new, outside, junction)
            (outside / "keep.md").write_text("edited meanwhile", encoding="utf-8")
            (outside / "added.md").write_text("new", encoding="utf-8")

        r = self._in_place_rollback(program)
        self.assertIn("all touched skills rolled back", r["error"])
        self.assertEqual((outside / "keep.md").read_text(encoding="utf-8"), "edited meanwhile")
        self.assertEqual((outside / "added.md").read_text(encoding="utf-8"), "new")
        self.assertFalse(os.path.lexists(new))
        self.assertTrue(os.path.samefile(old, outside))
        self.assertEqual((probe / "SKILL.md").read_text(encoding="utf-8"), SK.format(n="probe"))

    def test_in_place_rollback_does_not_follow_symlinks(self):
        self._check_links_are_not_followed(junction=False)

    def test_in_place_rollback_does_not_follow_junctions(self):
        self._check_links_are_not_followed(junction=True)

    def test_in_place_rollback_puts_a_replaced_link_back(self):
        probe, outside = self._probe_and_outside()
        link = probe / "templates"
        self._link_dir(link, outside, junction=False)

        def program():
            link.unlink()
            link.mkdir()
            (link / "keep.md").write_text("batch", encoding="utf-8")

        r = self._in_place_rollback(program)
        self.assertIn("all touched skills rolled back", r["error"])
        self.assertTrue(link.is_symlink())
        self.assertEqual((outside / "keep.md").read_text(encoding="utf-8"), "mine")

    def test_in_place_rollback_survives_a_change_of_letter_case(self):
        probe, _ = self._probe_and_outside()
        for before, after in (("a.md", "A.md"), ("A.md", "a.md")):
            r = self._in_place_rollback(
                lambda a=after, b=before: os.rename(probe / "references" / b, probe / "references" / a))
            self.assertIn("all touched skills rolled back", r["error"])
            self.assertEqual(os.listdir(probe / "references"), [before])
            self.assertEqual((probe / "references" / before).read_text(encoding="utf-8"), "a")
            os.rename(probe / "references" / before, probe / "references" / after)

    def test_in_place_rollback_restores_an_external_skill_md_despite_a_locked_file(self):
        import tools.skill_manager_batch as smb
        probe, outside = self._probe_and_outside()
        real = outside / "SKILL.md"
        shutil.move(probe / "SKILL.md", real)
        try:
            (probe / "SKILL.md").symlink_to(real)
        except OSError:
            self.skipTest("symlinks unavailable")
        real_write = smb.atomic_write_bytes

        def locked(path, *a, **k):
            if str(path).endswith("a.md"):
                raise PermissionError(13, "file is locked")
            return real_write(path, *a, **k)

        with patch.object(smb, "atomic_write_bytes", side_effect=locked):
            r = self._in_place_rollback(
                lambda: (probe / "references/a.md").write_text("X", encoding="utf-8"))
        self.assertIn("ROLLBACK FAILED", r["error"])
        self.assertIn("a.md", r["error"])
        self.addCleanup(shutil.rmtree, Path(r["error"].split("snapshot preserved at '")[1].split("'")[0]).parent,
                        ignore_errors=True)
        self.assertEqual(real.read_text(encoding="utf-8"), SK.format(n="probe"))

    def test_an_interrupted_rollback_keeps_the_snapshot(self):
        import tools.skill_manager_batch as smb
        self._probe_and_outside()
        made = []
        real_mkdtemp = tempfile.mkdtemp

        def record(*a, **k):
            made.append(real_mkdtemp(*a, **k))
            return made[-1]

        with patch.object(tempfile, "mkdtemp", side_effect=record), \
                patch.object(smb, "_rollback", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self._fail_after_edits({"action": "patch", "old_string": "Step 1.", "new_string": "Step ONE."})
        snap = next(Path(d) for d in made if Path(d).name.startswith("skill_batch_"))
        self.addCleanup(shutil.rmtree, snap, ignore_errors=True)
        self.assertEqual((snap / "probe/SKILL.md").read_text(encoding="utf-8"), SK.format(n="probe"))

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
