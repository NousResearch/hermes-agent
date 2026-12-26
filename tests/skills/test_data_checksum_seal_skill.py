"""Tests for optional-skills/data-science/data-checksum-seal.

Uses only the standard library plus pytest, makes no network calls, and runs
every skill script as a subprocess with bytecode writing disabled. Compatible
with both `pytest` and `python -m unittest`.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_NAME = "data-checksum-seal"
SKILL_DIR = Path(__file__).resolve().parents[2] / "optional-skills" / "data-science" / SKILL_NAME
SCRIPTS = SKILL_DIR / "scripts"
DENYLIST = SKILL_DIR / "references" / "denylist.json"

SECTION_ORDER = [
    "## When to Use",
    "## Prerequisites",
    "## How to Run",
    "## Quick Reference",
    "## Procedure",
    "## Pitfalls",
    "## Verification",
]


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
    """Minimal stdlib frontmatter reader for the flat fields these tests check."""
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


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def listing(path):
    out = []
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            out.append(os.path.relpath(os.path.join(root, name), path))
    return sorted(out)


class SkillCopyMixin:
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.skill = self.tmp / "skill" / SKILL_NAME
        shutil.copytree(SKILL_DIR, self.skill)

    def tearDown(self):
        self._tmp.cleanup()

    def make_bundle(self, name="bundle"):
        b = self.tmp / name
        b.mkdir()
        (b / "a.txt").write_text("alpha\nbeta\n", encoding="utf-8")
        (b / "b.json").write_text('{"k": 1}\n', encoding="utf-8")
        (b / "sub").mkdir()
        (b / "sub" / "c.md").write_text("# c\n", encoding="utf-8")
        return b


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
        self.assertIsNone(re.search(r"\b(powerful|comprehensive|seamless|revolutionary|cutting-edge|state-of-the-art)\b", desc, re.I))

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
        self.assertTrue(self.text.split("\n---\n", 1)[1].lstrip().startswith("# "))

    def test_prerequisites_python_313(self):
        prereq = self.text.split("## Prerequisites", 1)[1].split("## How to Run", 1)[0]
        self.assertIn("Python 3.13 or newer", prereq)
        self.assertNotIn("3.14", self.text)

    def test_no_machine_local_paths(self):
        self.assertIsNone(re.search(r"/home/(?!runner\b)[a-z0-9_-]+/|[A-Z]:\\+Users\\+(?!<)", self.text))

    def test_scripts_need_no_timezone_database(self):
        for p in SCRIPTS.glob("*.py"):
            src = p.read_text(encoding="utf-8")
            self.assertNotIn("zoneinfo", src, p.name)
            self.assertNotIn("America/New_York", src, p.name)


class TestSealAndVerify(SkillCopyMixin, unittest.TestCase):
    def test_seal_then_verify(self):
        b = self.make_bundle()
        rc, rec, out, err = run_script("seal_bundle.py", "--bundle", b)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["status"], "sealed")
        sums = (b / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        paths = [ln.split("  ", 1)[1] for ln in sums]
        self.assertNotIn("SHA256SUMS", paths)
        self.assertEqual(paths, sorted(paths, key=lambda p: p.encode("utf-8")))
        self.assertTrue(all(not p.startswith("/") for p in paths))
        self.assertEqual(sorted(paths), ["MANIFEST_bytes_lines.json", "MANIFEST_bytes_lines.md", "a.txt", "b.json", "sub/c.md"])
        self.assertEqual(rec["sums_sha256"], sha256_file(b / "SHA256SUMS"))
        self.assertNotIn("finished_et", rec)
        rc, rec, out, err = run_script("verify_bundle.py", "--bundle", b)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["summary"], "5/5 OK")

    def test_cross_check_portable(self):
        b = self.make_bundle()
        rc, rec, out, err = run_script("seal_bundle.py", "--bundle", b, "--cross-check")
        self.assertEqual(rc, 0, out + err)
        self.assertTrue(rec["gnu_cross_check"])
        self.assertIn("python-hashlib", rec["cross_check_tool"])

    def test_cross_check_without_coreutils_on_path(self):
        b = self.make_bundle()
        empty = self.tmp / "empty_path"
        empty.mkdir()
        rc, rec, out, err = run_script("seal_bundle.py", "--bundle", b, "--cross-check",
                                       env_extra={"PATH": str(empty)})
        self.assertEqual(rc, 0, out + err)
        self.assertTrue(rec["gnu_cross_check"])
        self.assertEqual(rec["cross_check_tool"], "python-hashlib")

    def test_tamper_detected(self):
        b = self.make_bundle()
        self.assertEqual(run_script("seal_bundle.py", "--bundle", b)[0], 0)
        data = bytearray((b / "a.txt").read_bytes())
        data[0] ^= 0x01
        (b / "a.txt").write_bytes(bytes(data))
        rc, rec, out, err = run_script("verify_bundle.py", "--bundle", b)
        self.assertEqual(rc, 3)
        self.assertIn({"path": "a.txt", "reason": "HASH_MISMATCH"}, rec["failed"])

    def test_unlisted_file_detected(self):
        b = self.make_bundle()
        self.assertEqual(run_script("seal_bundle.py", "--bundle", b)[0], 0)
        (b / "extra.txt").write_text("x\n", encoding="utf-8")
        rc, rec, _, _ = run_script("verify_bundle.py", "--bundle", b)
        self.assertEqual(rc, 3)
        self.assertEqual(rec["unlisted"], ["extra.txt"])
        rc, rec, _, _ = run_script("verify_bundle.py", "--bundle", b, "--allow-unlisted")
        self.assertEqual(rc, 0)

    def test_expect_sums_sha256(self):
        b = self.make_bundle()
        rc, rec, _, _ = run_script("seal_bundle.py", "--bundle", b)
        good = rec["sums_sha256"]
        self.assertEqual(run_script("verify_bundle.py", "--bundle", b, "--expect-sums-sha256", good)[0], 0)
        self.assertEqual(run_script("verify_bundle.py", "--bundle", b, "--expect-sums-sha256", "0" * 64)[0], 3)

    def test_missing_bundle_refused(self):
        rc, rec, _, _ = run_script("seal_bundle.py", "--bundle", self.tmp / "nope")
        self.assertEqual(rc, 6)

    def test_denylisted_file_refused_and_not_hashed(self):
        b = self.make_bundle()
        (b / "harness.env").write_text("PLACEHOLDER=1\n", encoding="utf-8")
        rc, rec, out, _ = run_script("seal_bundle.py", "--bundle", b)
        self.assertEqual(rc, 6)
        self.assertFalse((b / "SHA256SUMS").exists())

    def test_no_clobber_exit_4(self):
        b = self.make_bundle()
        self.assertEqual(run_script("seal_bundle.py", "--bundle", b)[0], 0)
        before = sha256_file(b / "SHA256SUMS")
        rc, rec, _, _ = run_script("seal_bundle.py", "--bundle", b)
        self.assertEqual(rc, 4)
        self.assertEqual(sha256_file(b / "SHA256SUMS"), before)

    def test_dry_run_writes_nothing(self):
        b = self.make_bundle()
        before = listing(b)
        rc, rec, out, err = run_script("seal_bundle.py", "--bundle", b, "--dry-run")
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rec["status"], "dry-run")
        self.assertEqual(listing(b), before)

    def test_receipt_dir_created_when_missing(self):
        b = self.make_bundle()
        rd = self.tmp / "new" / "receipts"
        rc, rec, out, err = run_script("seal_bundle.py", "--bundle", b, "--receipt-dir", rd)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(len(list(rd.glob("*.receipt.json"))), 1)


class TestCopyVerify(SkillCopyMixin, unittest.TestCase):
    def test_identical_copy_verified(self):
        src = self.make_bundle("src")
        self.assertEqual(run_script("seal_bundle.py", "--bundle", src)[0], 0)
        dst = self.tmp / "dst"
        shutil.copytree(src, dst)
        rc, rec, out, err = run_script("copy_verify.py", "--source", src, "--destination", dst)
        self.assertEqual(rc, 0, out + err)
        self.assertTrue(rec["copy_verified"])
        self.assertTrue(rec["python_recheck"]["ok"])

    def test_identical_copy_verified_without_coreutils(self):
        src = self.make_bundle("src")
        self.assertEqual(run_script("seal_bundle.py", "--bundle", src)[0], 0)
        dst = self.tmp / "dst"
        shutil.copytree(src, dst)
        empty = self.tmp / "empty_path"
        empty.mkdir()
        rc, rec, out, err = run_script("copy_verify.py", "--source", src, "--destination", dst,
                                       env_extra={"PATH": str(empty)})
        self.assertEqual(rc, 0, out + err)
        self.assertIsNone(rec["gnu"])

    def test_changed_copy_fails(self):
        src = self.make_bundle("src")
        self.assertEqual(run_script("seal_bundle.py", "--bundle", src)[0], 0)
        dst = self.tmp / "dst"
        shutil.copytree(src, dst)
        (dst / "b.json").write_text('{"k": 2}\n', encoding="utf-8")
        rc, rec, _, _ = run_script("copy_verify.py", "--source", src, "--destination", dst)
        self.assertEqual(rc, 3)
        self.assertFalse(rec["copy_verified"])

    def test_missing_destination_file_fails(self):
        src = self.make_bundle("src")
        self.assertEqual(run_script("seal_bundle.py", "--bundle", src)[0], 0)
        dst = self.tmp / "dst"
        shutil.copytree(src, dst)
        (dst / "sub" / "c.md").unlink()
        rc, rec, _, _ = run_script("copy_verify.py", "--source", src, "--destination", dst)
        self.assertEqual(rc, 3)


DENYLIST_CASES = {
    "missing": None,
    "invalid_json": "{not json",
    "not_an_object": "[]",
    "no_patterns_key": '{"schema_version": "1"}',
    "patterns_not_a_list": '{"patterns": "*.env"}',
    "patterns_with_empty_string": '{"patterns": ["*.env", ""]}',
    "patterns_with_non_string": '{"patterns": ["*.env", 5]}',
}


class TestFailClosedDenylist(SkillCopyMixin, unittest.TestCase):
    def _break(self, content):
        dl = self.skill / "references" / "denylist.json"
        if content is None:
            dl.unlink()
        else:
            dl.write_text(content, encoding="utf-8")

    def test_shipped_denylist_is_valid(self):
        doc = json.loads(DENYLIST.read_text(encoding="utf-8"))
        self.assertIsInstance(doc["patterns"], list)
        self.assertTrue(doc["patterns"])

    def test_every_script_fails_closed(self):
        for case, content in DENYLIST_CASES.items():
            for script in ("seal_bundle.py", "verify_bundle.py", "copy_verify.py"):
                with self.subTest(case=case, script=script):
                    shutil.rmtree(self.skill)
                    shutil.copytree(SKILL_DIR, self.skill)
                    self._break(content)
                    b = self.tmp / f"b_{case}_{script}"
                    b.mkdir()
                    (b / "a.txt").write_text("alpha\n", encoding="utf-8")
                    (b / "SHA256SUMS").write_text(f"{sha256_file(b / 'a.txt')}  a.txt\n", encoding="utf-8")
                    before = listing(b)
                    if script == "seal_bundle.py":
                        args = ["--bundle", b]
                    elif script == "verify_bundle.py":
                        args = ["--bundle", b]
                    else:
                        args = ["--source", b, "--destination", b]
                    rc, rec, out, err = run_script(script, *args, skill_dir=self.skill)
                    self.assertEqual(rc, 2, out + err)
                    self.assertIsNotNone(rec, out + err)
                    self.assertEqual(rec["exit_code"], 2)
                    self.assertEqual(rec["status"], "error")
                    self.assertIn("denylist unavailable", rec["error"])
                    self.assertEqual(listing(b), before)

    def test_dry_run_also_fails_closed(self):
        self._break(None)
        b = self.make_bundle()
        rc, rec, out, err = run_script("seal_bundle.py", "--bundle", b, "--dry-run", skill_dir=self.skill)
        self.assertEqual(rc, 2, out + err)


if __name__ == "__main__":
    unittest.main()
