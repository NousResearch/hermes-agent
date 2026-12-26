"""Tests for optional-skills/productivity/journal-append-only.

Uses only the standard library plus pytest, makes no network calls, and runs
every skill script as a subprocess with bytecode writing disabled. Compatible
with both `pytest` and `python -m unittest`.
"""

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_NAME = "journal-append-only"
SKILL_DIR = Path(__file__).resolve().parents[2] / "optional-skills" / "productivity" / SKILL_NAME
SCRIPTS = SKILL_DIR / "scripts"

SECTION_ORDER = [
    "## When to Use",
    "## Prerequisites",
    "## How to Run",
    "## Quick Reference",
    "## Procedure",
    "## Pitfalls",
    "## Verification",
]

ENTRY_UTC = "2026-12-22T16:20:00Z\n\nFirst entry body.\n"


def run_script(script, *args, skill_dir=SKILL_DIR, env_extra=None):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-B", str(Path(skill_dir) / "scripts" / script), *map(str, args)],
        capture_output=True, text=True, env=env, timeout=120,
    )
    try:
        receipt = json.loads(proc.stdout) if proc.stdout.strip() else None
    except ValueError:
        receipt = None
    return proc.returncode, receipt, proc.stdout, proc.stderr


def parse_frontmatter(text):
    assert text.startswith("---\n")
    end = text.index("\n---\n", 3)
    block = text[3:end]
    fields = {}
    for line in block.splitlines():
        m = re.match(r"^([A-Za-z_]+):\s*(.*)$", line)
        if m:
            fields[m.group(1)] = m.group(2).strip()
    fields["_block"] = block
    return fields


def listing(path):
    out = []
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            out.append(os.path.relpath(os.path.join(root, name), path))
    return sorted(out)


def load_common(skill_dir=SKILL_DIR):
    spec = importlib.util.spec_from_file_location("journal_common_under_test", Path(skill_dir) / "scripts" / "_common.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class JournalMixin:
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.skill = self.tmp / "skill" / SKILL_NAME
        shutil.copytree(SKILL_DIR, self.skill)
        self.work = self.tmp / "work"
        self.work.mkdir()
        self.log = self.work / "journal.md"
        self.log.write_bytes(b"2026-12-01\n\nOriginal text.\n")
        self.entry = self.work / "entry.md"
        self.entry.write_text(ENTRY_UTC, encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def append(self, *extra, skill_dir=SKILL_DIR, env_extra=None, entry=None):
        return run_script("journal_append.py", "--log", self.log, "--entry-file", entry or self.entry,
                          *extra, skill_dir=skill_dir, env_extra=env_extra)


class TestAuthoringStandards(unittest.TestCase):
    def setUp(self):
        self.text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
        self.fm = parse_frontmatter(self.text)

    def test_required_frontmatter(self):
        for key in ("name", "description", "version", "author", "license", "platforms"):
            self.assertIn(key, self.fm, key)
        self.assertIn("tags:", self.fm["_block"])

    def test_name_matches_directory(self):
        self.assertEqual(self.fm["name"], SKILL_DIR.name)

    def test_description_hardline(self):
        desc = self.fm["description"].strip().strip('"')
        self.assertLessEqual(len(desc), 60)
        self.assertTrue(desc.endswith("."))

    def test_author_and_license(self):
        self.assertEqual(self.fm["author"].strip('"'), "Anthony Meier (Different Breed Labs)")
        self.assertEqual(self.fm["license"], "Apache-2.0")

    def test_platforms_cross_platform(self):
        self.assertEqual(self.fm["platforms"], "[linux, macos, windows]")

    def test_no_related_skills_outside_nous_tree(self):
        self.assertNotIn("related_skills", self.fm["_block"])

    def test_section_order(self):
        positions = [self.text.index("\n" + s + "\n") for s in SECTION_ORDER]
        self.assertEqual(positions, sorted(positions))

    def test_prerequisites_python_313(self):
        prereq = self.text.split("## Prerequisites", 1)[1].split("## How to Run", 1)[0]
        self.assertIn("Python 3.13 or newer", prereq)
        self.assertNotIn("3.14", self.text)

    def test_no_gnu_coreutils_calls_in_scripts(self):
        for p in SCRIPTS.glob("*.py"):
            src = p.read_text(encoding="utf-8")
            for bad in ('"cp"', '"cmp"', '"stat"', '"sha256sum"'):
                self.assertNotIn(bad, src, f"{p.name} calls {bad}")

    def test_no_hardcoded_eastern_time(self):
        for p in list(SCRIPTS.glob("*.py")) + [SKILL_DIR / "SKILL.md"]:
            src = p.read_text(encoding="utf-8")
            self.assertNotIn("America/New_York", src, p.name)
            self.assertNotIn("zoneinfo", src, p.name)
            self.assertNotIn("finished_et", src, p.name)
        ja = (SCRIPTS / "journal_append.py").read_text(encoding="utf-8")
        self.assertNotIn("ET", re.search(r"DATE_HEADER = .*", ja).group(0))


class TestPortableHelpers(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.C = load_common()

    def tearDown(self):
        self._tmp.cleanup()

    def test_copy_new_file_copies_bytes_and_refuses_overwrite(self):
        src = self.tmp / "src.bin"
        data = bytes(range(256)) * 9000  # > 2 MiB, exercises chunking
        src.write_bytes(data)
        dst = self.tmp / "dst.bin"
        self.C.copy_new_file(str(src), str(dst))
        self.assertEqual(dst.read_bytes(), data)
        dst.write_bytes(b"keep me")
        with self.assertRaises(self.C.NoClobberError) as ctx:
            self.C.copy_new_file(str(src), str(dst))
        self.assertEqual(ctx.exception.exit_code, 4)
        self.assertEqual(dst.read_bytes(), b"keep me")

    def test_prefix_equal(self):
        a = self.tmp / "a"
        b = self.tmp / "b"
        base = bytes(range(256)) * 5000
        a.write_bytes(base)
        b.write_bytes(base + b"appended")
        self.assertTrue(self.C.prefix_equal(str(a), str(b), len(base)))
        self.assertTrue(self.C.prefix_equal(str(a), str(b), 0))
        changed = bytearray(base + b"appended")
        changed[len(base) - 1] ^= 0xFF
        b.write_bytes(bytes(changed))
        self.assertFalse(self.C.prefix_equal(str(a), str(b), len(base)))
        b.write_bytes(base[:10])
        self.assertFalse(self.C.prefix_equal(str(a), str(b), len(base)))
        self.assertTrue(self.C.files_equal(str(a), str(a)))
        self.assertFalse(self.C.files_equal(str(a), str(b)))

    def test_receipts_use_utc(self):
        rec = self.C.make_receipt("journal-append-only", "test")
        self.assertNotIn("finished_et", rec)
        self.assertRegex(rec["finished_utc_iso"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class TestAppend(JournalMixin, unittest.TestCase):
    def test_append_backs_up_and_preserves_prefix(self):
        original = self.log.read_bytes()
        rc, rec, out, err = self.append()
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["status"], "appended")
        self.assertEqual(rec["prefix_check"], "OK")
        self.assertEqual(rec["backup_n"], 1)
        backup = self.work / "journal.md.pre-append1"
        self.assertEqual(backup.read_bytes(), original)
        self.assertTrue(self.log.read_bytes().startswith(original))
        self.assertTrue(self.log.read_bytes().endswith(ENTRY_UTC.encode("utf-8")))
        self.assertNotIn("finished_et", rec)

    def test_monotonic_backup_numbering(self):
        self.assertEqual(self.append()[0], 0)
        rc, rec, _, _ = self.append()
        self.assertEqual(rc, 0)
        self.assertEqual(rec["backup_n"], 2)
        self.assertTrue((self.work / "journal.md.pre-append2").exists())

    def test_works_without_coreutils_on_path(self):
        empty = self.tmp / "empty_path"
        empty.mkdir()
        rc, rec, out, err = self.append(env_extra={"PATH": str(empty)})
        self.assertEqual(rc, 0, out + err)
        rc, rec, out, err = run_script("journal_check.py", "--log", self.log, "--backup",
                                       self.work / "journal.md.pre-append1", env_extra={"PATH": str(empty)})
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["prefix_check"], "OK")

    def test_existing_backup_never_overwritten(self):
        # Numbering is monotonic: an existing .pre-append1 makes the next backup .pre-append2,
        # and the existing backup is left byte-identical.
        (self.work / "journal.md.pre-append1").write_bytes(b"existing backup")
        rc, rec, out, err = self.append()
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["backup_n"], 2)
        self.assertEqual((self.work / "journal.md.pre-append1").read_bytes(), b"existing backup")

    def test_receipt_no_clobber_exit_4(self):
        # Receipt names carry a one-second UTC stamp. Pre-create the receipt names for this
        # second and the next few seconds; the append must refuse to overwrite (exit 4) and
        # every pre-created receipt must stay byte-identical.
        import datetime as dt
        rd = self.tmp / "receipts"
        rd.mkdir()
        now = dt.datetime.now(dt.timezone.utc)
        planted = []
        for k in range(0, 6):
            stamp = (now + dt.timedelta(seconds=k)).strftime("%Y%m%dT%H%M%SZ")
            f = rd / f"journal-append-only_{stamp}_append.receipt.json"
            f.write_bytes(b"existing receipt\n")
            planted.append(f)
        rc, rec, out, err = self.append("--receipt-dir", rd)
        self.assertEqual(rc, 4, out + err)
        self.assertIn("no-clobber", err)
        for f in planted:
            self.assertEqual(f.read_bytes(), b"existing receipt\n")
        self.assertEqual(len(list(rd.iterdir())), len(planted))

    def test_log_without_trailing_newline_gets_one_added(self):
        self.log.write_bytes(b"no trailing newline")
        rc, rec, out, err = self.append()
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(self.log.read_bytes(), b"no trailing newline\n" + ENTRY_UTC.encode("utf-8"))

    def test_log_starting_without_newline_but_ending_with_one(self):
        self.log.write_bytes(b"starts ok\nends ok\n")
        rc, _, out, err = self.append()
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(self.log.read_bytes(), b"starts ok\nends ok\n" + ENTRY_UTC.encode("utf-8"))

    def test_dated_headers_accepted_in_any_timezone(self):
        for i, header in enumerate([
            "2026-12-22",
            "2026-12-22T16:20:00Z",
            "2026-12-22 16:20 UTC",
            "2026-12-22 11:20 -05:00",
            "2026-12-22 11:20 AM ET (UTC-5)",
            "2026-12-22 09:20 PST",
        ]):
            with self.subTest(header=header):
                e = self.work / f"entry_{i}.md"
                e.write_text(header + "\n\nBody.\n", encoding="utf-8")
                rc, rec, out, err = self.append(entry=e)
                self.assertEqual(rc, 0, out + err)

    def test_undated_entry_refused_exit_2(self):
        e = self.work / "undated.md"
        e.write_text("No date here\n\nBody.\n", encoding="utf-8")
        before = self.log.read_bytes()
        rc, rec, _, _ = self.append(entry=e)
        self.assertEqual(rc, 2)
        self.assertEqual(self.log.read_bytes(), before)
        self.assertEqual(listing(self.work), ["entry.md", "journal.md", "undated.md"])

    def test_secret_in_entry_refused_and_log_unchanged(self):
        e = self.work / "secret.md"
        e.write_text("2026-12-22T16:20:00Z\n\ntoken hf_" + "A1b2C3d4E5f6G7h8I9j0" + "\n", encoding="utf-8")
        before = self.log.read_bytes()
        rc, rec, out, _ = self.append(entry=e)
        self.assertEqual(rc, 2, out)
        self.assertEqual(rec.get("stage_note"), "entry_scan")
        self.assertEqual(self.log.read_bytes(), before)

    def test_sealed_log_refused_exit_6(self):
        import hashlib
        digest = hashlib.sha256(self.log.read_bytes()).hexdigest()
        (self.work / "SHA256SUMS").write_text(f"{digest}  journal.md\n", encoding="utf-8")
        rc, rec, _, _ = self.append()
        self.assertEqual(rc, 6)

    def test_denylisted_log_refused_exit_6(self):
        denied = self.work / "harness.env"
        denied.write_bytes(b"2026-12-01\n")
        rc, rec, _, _ = run_script("journal_append.py", "--log", denied, "--entry-file", self.entry)
        self.assertEqual(rc, 6)

    def test_dry_run_creates_nothing(self):
        before_work = listing(self.work)
        before_tmp = listing(self.tmp)
        rc, rec, out, err = self.append("--dry-run", "--backup-dir", self.tmp / "nb", "--receipt-dir", self.tmp / "nr")
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["status"], "dry-run")
        self.assertEqual(listing(self.work), before_work)
        self.assertEqual(listing(self.tmp), before_tmp)

    def test_missing_backup_dir_created_on_real_append(self):
        bd = self.tmp / "backups" / "nested"
        rc, rec, out, err = self.append("--backup-dir", bd)
        self.assertEqual(rc, 0, out + err)
        self.assertTrue((bd / "journal.md.pre-append1").exists())

    def test_receipt_dir_written(self):
        rd = self.tmp / "receipts"
        rc, rec, out, err = self.append("--receipt-dir", rd)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(len(list(rd.glob("*.receipt.json"))), 1)


class TestCheck(JournalMixin, unittest.TestCase):
    def test_prefix_preserved(self):
        self.assertEqual(self.append()[0], 0)
        rc, rec, out, err = run_script("journal_check.py", "--log", self.log, "--backup",
                                       self.work / "journal.md.pre-append1")
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["status"], "preserved")

    def test_prefix_mismatch_exit_3(self):
        self.assertEqual(self.append()[0], 0)
        data = bytearray(self.log.read_bytes())
        data[0] ^= 0x01
        self.log.write_bytes(bytes(data))
        rc, rec, _, _ = run_script("journal_check.py", "--log", self.log, "--backup",
                                   self.work / "journal.md.pre-append1")
        self.assertEqual(rc, 3)
        self.assertEqual(rec["prefix_check"], "MISMATCH")

    def test_missing_backup_exit_6(self):
        rc, rec, _, _ = run_script("journal_check.py", "--log", self.log, "--backup", self.work / "nope")
        self.assertEqual(rc, 6)


DENYLIST_CASES = {
    "missing": None,
    "invalid_json": "{not json",
    "not_an_object": "[]",
    "no_patterns_key": '{"schema_version": "1"}',
    "patterns_not_a_list": '{"patterns": "*.env"}',
    "patterns_with_empty_string": '{"patterns": ["*.env", ""]}',
    "patterns_with_non_string": '{"patterns": ["*.env", 5]}',
}


class TestFailClosedDenylist(JournalMixin, unittest.TestCase):
    def test_every_script_fails_closed(self):
        for case, content in DENYLIST_CASES.items():
            for script in ("journal_append.py", "journal_check.py", "preflight_scan.py"):
                with self.subTest(case=case, script=script):
                    shutil.rmtree(self.skill)
                    shutil.copytree(SKILL_DIR, self.skill)
                    dl = self.skill / "references" / "denylist.json"
                    if content is None:
                        dl.unlink()
                    else:
                        dl.write_text(content, encoding="utf-8")
                    before = listing(self.work)
                    if script == "journal_append.py":
                        rc, rec, out, err = self.append(skill_dir=self.skill)
                    elif script == "journal_check.py":
                        rc, rec, out, err = run_script(script, "--log", self.log, "--backup", self.log,
                                                       skill_dir=self.skill)
                    else:
                        rc, rec, out, err = run_script(script, self.entry, "--profile", "internal-backup",
                                                       skill_dir=self.skill)
                    self.assertEqual(rc, 2, out + err)
                    self.assertIsNotNone(rec, out + err)
                    self.assertEqual(rec["exit_code"], 2)
                    self.assertEqual(rec["status"], "error")
                    self.assertIn("denylist unavailable", rec["error"])
                    self.assertEqual(listing(self.work), before)

    def test_dry_run_also_fails_closed(self):
        (self.skill / "references" / "denylist.json").unlink()
        rc, rec, out, err = self.append("--dry-run", skill_dir=self.skill)
        self.assertEqual(rc, 2, out + err)


if __name__ == "__main__":
    unittest.main()
