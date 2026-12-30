"""Tests for optional-skills/productivity/journal-append-only.

Uses only the standard library plus pytest, makes no network calls, and runs
every skill script as a subprocess with bytecode writing disabled. Compatible
with both `pytest` and `python -m unittest`.
"""

import datetime as dt
import hashlib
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

SECTION_ORDER = [
    "## When to Use",
    "## Prerequisites",
    "## How to Run",
    "## Quick Reference",
    "## Procedure",
    "## Pitfalls",
    "## Verification",
]

ENTRY_UTC = b"2026-12-22T16:20:00Z\n\nFirst entry body.\n"


def run_script(script, *args, skill_dir=SKILL_DIR, env_extra=None, stdin_bytes=None):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    if env_extra:
        env.update(env_extra)
    if stdin_bytes is not None:
        proc = subprocess.run(
            [sys.executable, "-B", str(Path(skill_dir) / "scripts" / script), *map(str, args)],
            input=stdin_bytes,
            capture_output=True,
            env=env,
            timeout=120,
            check=False,
        )
        stdout = proc.stdout.decode("utf-8", errors="replace")
        stderr = proc.stderr.decode("utf-8", errors="replace")
    else:
        proc = subprocess.run(
            [sys.executable, "-B", str(Path(skill_dir) / "scripts" / script), *map(str, args)],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )
        stdout = proc.stdout
        stderr = proc.stderr
    try:
        receipt = json.loads(stdout) if stdout.strip() else None
    except ValueError:
        receipt = None
    return proc.returncode, receipt, stdout, stderr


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
    assert spec is not None and spec.loader is not None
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
        self.entry.write_bytes(ENTRY_UTC)

    def tearDown(self):
        self._tmp.cleanup()

    def append(self, *extra, skill_dir=SKILL_DIR, env_extra=None, entry=None):
        return run_script(
            "journal_append.py",
            "--log",
            self.log,
            "--entry-file",
            entry or self.entry,
            *extra,
            skill_dir=skill_dir,
            env_extra=env_extra,
        )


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

    def test_prerequisites_python_311(self):
        prereq = self.text.split("## Prerequisites", 1)[1].split("## How to Run", 1)[0]
        self.assertIn("Python 3.11 or newer", prereq)
        self.assertNotIn("3.14", self.text)

    def test_skill_md_stage_note_and_no_skip_scan(self):
        self.assertNotIn("--skip-scan", self.text)
        self.assertNotIn("--scan-receipt", self.text)
        self.assertIn('stage_note: "entry_scan"', self.text)


class TestPortableHelpers(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.C = load_common()

    def tearDown(self):
        self._tmp.cleanup()

    def test_copy_new_file_copies_bytes_and_refuses_overwrite(self):
        src = self.tmp / "src.bin"
        data = bytes(range(256)) * 9000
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
        self.assertTrue(self.log.read_bytes().endswith(ENTRY_UTC))
        self.assertEqual(rec["entry_sha256"], hashlib.sha256(ENTRY_UTC).hexdigest())
        self.assertNotIn("finished_et", rec)

    def test_empty_log_first_append_succeeds(self):
        self.log.write_bytes(b"")
        rc, rec, out, err = self.append()
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["status"], "appended")
        self.assertEqual(rec["orig_bytes"], 0)
        self.assertEqual(rec["new_bytes"], len(ENTRY_UTC))
        self.assertEqual(rec["prefix_check"], "OK")
        backup = self.work / "journal.md.pre-append1"
        self.assertEqual(backup.read_bytes(), b"")
        self.assertEqual(self.log.read_bytes(), ENTRY_UTC)

    def test_skip_scan_flag_removed(self):
        rc, _, _, err = self.append("--skip-scan")
        self.assertEqual(rc, 2)
        self.assertIn("unrecognized arguments", err)

    def test_denylisted_entry_refused_before_reading(self):
        denied_entry = self.work / "secret.env"
        denied_entry.write_bytes(b"\xff\xfe not even utf8")
        before = self.log.read_bytes()
        rc, rec, _, _ = self.append(entry=denied_entry)
        self.assertEqual(rc, 6)
        self.assertIn("denylisted", rec["error"])
        self.assertEqual(self.log.read_bytes(), before)

    def test_monotonic_backup_numbering(self):
        self.assertEqual(self.append()[0], 0)
        rc, rec, _, _ = self.append()
        self.assertEqual(rc, 0)
        self.assertEqual(rec["backup_n"], 2)
        self.assertTrue((self.work / "journal.md.pre-append2").exists())

    def test_works_without_coreutils_on_path(self):
        empty = self.tmp / "empty_path"
        empty.mkdir()
        rc, _, out, err = self.append(env_extra={"PATH": str(empty)})
        self.assertEqual(rc, 0, out + err)
        rc, rec, out, err = run_script(
            "journal_check.py",
            "--log",
            self.log,
            "--backup",
            self.work / "journal.md.pre-append1",
            env_extra={"PATH": str(empty)},
        )
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["prefix_check"], "OK")

    def test_existing_backup_never_overwritten(self):
        (self.work / "journal.md.pre-append1").write_bytes(b"existing backup")
        rc, rec, out, err = self.append()
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["backup_n"], 2)
        self.assertEqual((self.work / "journal.md.pre-append1").read_bytes(), b"existing backup")

    def test_receipt_no_clobber_exit_4_does_not_mutate_log(self):
        rd = self.tmp / "receipts"
        rd.mkdir()
        now = dt.datetime.now(dt.UTC)
        planted = []
        for k in range(6):
            stamp = (now + dt.timedelta(seconds=k)).strftime("%Y%m%dT%H%M%SZ")
            f = rd / f"journal-append-only_{stamp}_append.receipt.json"
            f.write_bytes(b"existing receipt\n")
            planted.append(f)
        before_log = self.log.read_bytes()
        rc, rec, out, err = self.append("--receipt-dir", rd)
        self.assertEqual(rc, 4, out + err)
        self.assertIsNotNone(rec)
        self.assertFalse(rec["journal_modified"])
        self.assertEqual(self.log.read_bytes(), before_log)
        self.assertFalse((self.work / "journal.md.pre-append1").exists())
        for f in planted:
            self.assertEqual(f.read_bytes(), b"existing receipt\n")
        self.assertEqual(len(list(rd.iterdir())), len(planted))

    def test_invalid_receipt_dir_refused_before_mutating_log(self):
        bad_rd = self.tmp / "not_a_dir"
        bad_rd.write_bytes(b"file\n")
        before_log = self.log.read_bytes()
        rc, rec, out, err = self.append("--receipt-dir", bad_rd)
        self.assertEqual(rc, 2, out + err)
        self.assertIsNotNone(rec)
        self.assertFalse(rec["journal_modified"])
        self.assertEqual(self.log.read_bytes(), before_log)
        self.assertFalse((self.work / "journal.md.pre-append1").exists())

    def test_log_without_trailing_newline_gets_one_added(self):
        self.log.write_bytes(b"no trailing newline")
        rc, _, out, err = self.append()
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(self.log.read_bytes(), b"no trailing newline\n" + ENTRY_UTC)

    def test_log_starting_without_newline_but_ending_with_one(self):
        self.log.write_bytes(b"starts ok\nends ok\n")
        rc, _, out, err = self.append()
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(self.log.read_bytes(), b"starts ok\nends ok\n" + ENTRY_UTC)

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
                e.write_bytes((header + "\n\nBody.\n").encode("utf-8"))
                rc, _, out, err = self.append(entry=e)
                self.assertEqual(rc, 0, out + err)

    def test_undated_entry_refused_exit_2(self):
        e = self.work / "undated.md"
        e.write_bytes(b"No date here\n\nBody.\n")
        before = self.log.read_bytes()
        rc, _, _, _ = self.append(entry=e)
        self.assertEqual(rc, 2)
        self.assertEqual(self.log.read_bytes(), before)
        self.assertEqual(listing(self.work), ["entry.md", "journal.md", "undated.md"])

    def test_secret_in_entry_refused_and_log_unchanged(self):
        e = self.work / "secret.md"
        e.write_bytes(b"2026-12-22T16:20:00Z\n\ntoken hf_" + b"A1b2C3d4E5f6G7h8I9j0" + b"\n")
        before = self.log.read_bytes()
        rc, rec, out, _ = self.append(entry=e)
        self.assertEqual(rc, 2, out)
        self.assertEqual(rec["stage"], "append")
        self.assertEqual(rec.get("stage_note"), "entry_scan")
        self.assertEqual(self.log.read_bytes(), before)

    def test_sealed_log_refused_exit_6_all_formats(self):
        digest = hashlib.sha256(self.log.read_bytes()).hexdigest()
        for fmt in (f"{digest}  journal.md\n", f"{digest} *journal.md\n", f"{digest}  ./journal.md\n", f"{digest} *./journal.md\n"):
            with self.subTest(fmt=fmt.strip()):
                (self.work / "SHA256SUMS").write_bytes(fmt.encode("utf-8"))
                rc, rec, _, _ = self.append()
                self.assertEqual(rc, 6)
                self.assertIn("sealed", rec["error"])

    def test_denylisted_log_refused_exit_6(self):
        denied = self.work / "harness.env"
        denied.write_bytes(b"2026-12-01\n")
        rc, _, _, _ = run_script("journal_append.py", "--log", denied, "--entry-file", self.entry)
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
        rc, _, out, err = self.append("--backup-dir", bd)
        self.assertEqual(rc, 0, out + err)
        self.assertTrue((bd / "journal.md.pre-append1").exists())

    def test_receipt_dir_written(self):
        rd = self.tmp / "receipts"
        rc, _, out, err = self.append("--receipt-dir", rd)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(len(list(rd.glob("*.receipt.json"))), 1)


class TestCheck(JournalMixin, unittest.TestCase):
    def test_prefix_preserved(self):
        self.assertEqual(self.append()[0], 0)
        rc, rec, out, err = run_script(
            "journal_check.py", "--log", self.log, "--backup", self.work / "journal.md.pre-append1"
        )
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["status"], "preserved")

    def test_prefix_mismatch_exit_3(self):
        self.assertEqual(self.append()[0], 0)
        data = bytearray(self.log.read_bytes())
        data[0] ^= 0x01
        self.log.write_bytes(bytes(data))
        rc, rec, _, _ = run_script(
            "journal_check.py", "--log", self.log, "--backup", self.work / "journal.md.pre-append1"
        )
        self.assertEqual(rc, 3)
        self.assertEqual(rec["prefix_check"], "MISMATCH")

    def test_missing_backup_exit_6(self):
        rc, _, _, _ = run_script("journal_check.py", "--log", self.log, "--backup", self.work / "nope")
        self.assertEqual(rc, 6)

    def test_preflight_scan_stdin_mode(self):
        rc, rec, out, err = run_script(
            "preflight_scan.py", "--stdin", "--profile", "internal-backup", stdin_bytes=ENTRY_UTC
        )
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["status"], "clean")
        self.assertEqual(rec["files_scanned"], 1)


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
                        dl.write_bytes(content.encode("utf-8"))
                    before = listing(self.work)
                    if script == "journal_append.py":
                        rc, rec, out, err = self.append(skill_dir=self.skill)
                    elif script == "journal_check.py":
                        rc, rec, out, err = run_script(
                            script, "--log", self.log, "--backup", self.log, skill_dir=self.skill
                        )
                    else:
                        rc, rec, out, err = run_script(
                            script, self.entry, "--profile", "internal-backup", skill_dir=self.skill
                        )
                    self.assertEqual(rc, 2, out + err)
                    self.assertIsNotNone(rec, out + err)
                    self.assertEqual(rec["exit_code"], 2)
                    self.assertEqual(rec["status"], "error")
                    self.assertIn("denylist unavailable", rec["error"])
                    self.assertEqual(listing(self.work), before)

    def test_dry_run_also_fails_closed(self):
        (self.skill / "references" / "denylist.json").unlink()
        rc, _, out, err = self.append("--dry-run", skill_dir=self.skill)
        self.assertEqual(rc, 2, out + err)


class TestAuditRegressions(JournalMixin, unittest.TestCase):
    def _run_with_receipt_write_failure(self, *extra):
        wrapper = self.tmp / "inject_receipt_failure.py"
        wrapper.write_text(
            "import builtins, runpy, sys\n"
            "script = sys.argv[1]\n"
            "sys.argv = [script] + sys.argv[2:]\n"
            "real_open = builtins.open\n"
            "def failing_open(path, mode='r', *a, **k):\n"
            "    if isinstance(path, str) and path.endswith('append.receipt.json') and 'w' in mode:\n"
            "        raise OSError(28, 'injected write failure')\n"
            "    return real_open(path, mode, *a, **k)\n"
            "builtins.open = failing_open\n"
            "runpy.run_path(script, run_name='__main__')\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-B", str(wrapper), str(SKILL_DIR / "scripts" / "journal_append.py"),
             "--log", str(self.log), "--entry-file", str(self.entry), *map(str, extra)],
            capture_output=True, text=True, timeout=120, check=False,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        rec = json.loads(proc.stdout) if proc.stdout.strip() else None
        return proc.returncode, rec, proc.stdout, proc.stderr

    def test_receipt_write_failure_after_append_reports_journal_modified(self):
        rcpt = self.tmp / "receipts"
        rcpt.mkdir()
        rc, rec, out, err = self._run_with_receipt_write_failure("--receipt-dir", rcpt)
        self.assertEqual(rc, 1, out + err)
        self.assertNotIn("Traceback", err)
        self.assertIs(rec["journal_modified"], True)
        self.assertIs(rec["receipt_written"], False)
        self.assertEqual(rec["append_exit_code"], 0)
        self.assertIn(b"First entry body.", self.log.read_bytes())
        self.assertEqual(list(rcpt.iterdir()), [])

    def test_scanner_timeout_returns_json_and_leaves_log_unchanged(self):
        scanner = self.skill / "scripts" / "preflight_scan.py"
        scanner.write_bytes(b"import time\ntime.sleep(30)\n")
        ja = self.skill / "scripts" / "journal_append.py"
        ja.write_bytes(ja.read_bytes().replace(b"SCANNER_TIMEOUT_S = 120", b"SCANNER_TIMEOUT_S = 1"))
        before = self.log.read_bytes()
        rc, rec, out, err = self.append(skill_dir=self.skill)
        self.assertEqual(rc, 1, out + err)
        self.assertNotIn("Traceback", err)
        self.assertIn("timed out", rec["error"])
        self.assertIs(rec["journal_modified"], False)
        self.assertEqual(self.log.read_bytes(), before)

    def test_bare_denylisted_scan_target_skipped(self):
        for name in ("session.json", "auth.json", "state.db"):
            with self.subTest(name=name):
                target = self.work / name
                target.write_bytes(b"placeholder\n")
                rc, _, out, err = run_script("preflight_scan.py", name, "--profile", "internal-backup")
                self.assertEqual(rc, 4, out + err)

    def test_unwritable_backup_dir_leaves_no_reserved_receipt(self):
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root ignores directory permissions")
        parent = self.tmp / "ro"
        parent.mkdir()
        rcpt = self.tmp / "receipts"
        rcpt.mkdir()
        parent.chmod(0o555)
        try:
            rc, rec, out, err = self.append("--backup-dir", parent / "sub", "--receipt-dir", rcpt)
        finally:
            parent.chmod(0o755)
        self.assertEqual(rc, 2, out + err)
        self.assertNotIn("Traceback", err)
        self.assertIs(rec["journal_modified"], False)
        self.assertEqual(list(rcpt.iterdir()), [])

    def test_entry_symlink_to_denylisted_target_refused(self):
        target = self.work / "secret.env"
        target.write_bytes(ENTRY_UTC)
        link = self.work / "innocent.md"
        link.symlink_to(target)
        before = self.log.read_bytes()
        listing_before = listing(self.work)
        rc, rec, out, err = self.append(entry=link)
        self.assertEqual(rc, 6, out + err)
        self.assertIn("denylisted", rec["error"])
        self.assertEqual(self.log.read_bytes(), before)
        self.assertEqual(listing(self.work), listing_before)

        allowed = self.work / "allowed.md"
        allowed.symlink_to(self.entry)
        rc, _, out, err = self.append(entry=allowed)
        self.assertEqual(rc, 0, out + err)

if __name__ == "__main__":
    unittest.main()
