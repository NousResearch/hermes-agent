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
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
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
        (b / "a.txt").write_bytes(b"alpha\nbeta\n")
        (b / "b.json").write_bytes(b'{"k": 1}\n')
        (b / "sub").mkdir()
        (b / "sub" / "c.md").write_bytes(b"# c\n")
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

    def test_prerequisites_python_311(self):
        prereq = self.text.split("## Prerequisites", 1)[1].split("## How to Run", 1)[0]
        self.assertIn("Python 3.11 or newer", prereq)
        self.assertNotIn("3.14", self.text)

    def test_no_machine_local_paths(self):
        self.assertIsNone(re.search(r"/home/(?!runner\b)[a-z0-9_-]+/|[A-Z]:\\+Users\\+(?!<)", self.text))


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
        self.assertRegex(rec["finished_utc_iso"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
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
        rc, rec, out, err = run_script(
            "seal_bundle.py", "--bundle", b, "--cross-check", env_extra={"PATH": str(empty)}
        )
        self.assertEqual(rc, 0, out + err)
        self.assertTrue(rec["gnu_cross_check"])
        self.assertEqual(rec["cross_check_tool"], "python-hashlib")

    def test_tamper_detected(self):
        b = self.make_bundle()
        self.assertEqual(run_script("seal_bundle.py", "--bundle", b)[0], 0)
        data = bytearray((b / "a.txt").read_bytes())
        data[0] ^= 0x01
        (b / "a.txt").write_bytes(bytes(data))
        rc, rec, _, _ = run_script("verify_bundle.py", "--bundle", b)
        self.assertEqual(rc, 3)
        self.assertIn({"path": "a.txt", "reason": "HASH_MISMATCH"}, rec["failed"])

    def test_unlisted_file_detected(self):
        b = self.make_bundle()
        self.assertEqual(run_script("seal_bundle.py", "--bundle", b)[0], 0)
        (b / "extra.txt").write_bytes(b"x\n")
        rc, rec, _, _ = run_script("verify_bundle.py", "--bundle", b)
        self.assertEqual(rc, 3)
        self.assertEqual(rec["unlisted"], ["extra.txt"])
        rc, _, _, _ = run_script("verify_bundle.py", "--bundle", b, "--allow-unlisted")
        self.assertEqual(rc, 0)

    def test_expect_sums_sha256(self):
        b = self.make_bundle()
        _, rec, _, _ = run_script("seal_bundle.py", "--bundle", b)
        good = rec["sums_sha256"]
        self.assertEqual(run_script("verify_bundle.py", "--bundle", b, "--expect-sums-sha256", good)[0], 0)
        self.assertEqual(run_script("verify_bundle.py", "--bundle", b, "--expect-sums-sha256", "0" * 64)[0], 3)

    def test_missing_bundle_refused(self):
        rc, _, _, _ = run_script("seal_bundle.py", "--bundle", self.tmp / "nope")
        self.assertEqual(rc, 6)

    def test_denylisted_file_refused_and_not_hashed(self):
        b = self.make_bundle()
        (b / "harness.env").write_bytes(b"PLACEHOLDER=1\n")
        rc, _, _, _ = run_script("seal_bundle.py", "--bundle", b)
        self.assertEqual(rc, 6)
        self.assertFalse((b / "SHA256SUMS").exists())

    def test_no_clobber_exit_4(self):
        b = self.make_bundle()
        self.assertEqual(run_script("seal_bundle.py", "--bundle", b)[0], 0)
        before = sha256_file(b / "SHA256SUMS")
        rc, _, _, _ = run_script("seal_bundle.py", "--bundle", b)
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
        rc, _, out, err = run_script("seal_bundle.py", "--bundle", b, "--receipt-dir", rd)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(len(list(rd.glob("*.receipt.json"))), 1)

    def test_cli_denylist_enforcement(self):
        b = self.make_bundle()
        secret_exc = self.tmp / "secret.env"
        secret_exc.write_bytes(b"*.tmp\n")
        rc, rec, _, _ = run_script("seal_bundle.py", "--bundle", b, "--exclude-file", secret_exc)
        self.assertEqual(rc, 6)
        self.assertIn("denylisted", rec["error"])
        self.assertFalse((b / "SHA256SUMS").exists())

        rc, rec, _, _ = run_script("seal_bundle.py", "--bundle", b, "--sums-name", "secret.env")
        self.assertEqual(rc, 6)
        self.assertIn("denylisted", rec["error"])
        self.assertFalse((b / "secret.env").exists())

        self.assertEqual(run_script("seal_bundle.py", "--bundle", b)[0], 0)
        rc, rec, _, _ = run_script("verify_bundle.py", "--bundle", b, "--manifest", secret_exc)
        self.assertEqual(rc, 6)
        self.assertIn("denylisted", rec["error"])

    def test_malformed_manifest_returns_json_exit_2(self):
        b = self.make_bundle()
        self.assertEqual(run_script("seal_bundle.py", "--bundle", b)[0], 0)
        bad_manifest = self.tmp / "bad_manifest.json"
        bad_manifest.write_bytes(b"{not-valid-json")
        rc, rec, out, err = run_script("verify_bundle.py", "--bundle", b, "--manifest", bad_manifest)
        self.assertEqual(rc, 2, out + err)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["exit_code"], 2)
        self.assertIn("malformed manifest", rec["error"])

    def test_verify_denylisted_listed_file_exits_6(self):
        b = self.make_bundle()
        (b / "secret.env").write_bytes(b"SECRET=1\n")
        sha = sha256_file(b / "secret.env")
        (b / "SHA256SUMS").write_bytes(f"{sha}  secret.env\n".encode())
        rc, rec, _, _ = run_script("verify_bundle.py", "--bundle", b)
        self.assertEqual(rc, 6)
        self.assertIn({"path": "secret.env", "reason": "DENYLISTED_NOT_OPENED"}, rec["failed"])

    def test_symlinks_refused_in_seal_and_verify(self):
        outside = self.tmp / "outside_dir"
        outside.mkdir()
        (outside / "x.txt").write_bytes(b"x\n")

        b_dir = self.make_bundle("sym_dir_bundle")
        try:
            os.symlink(outside, b_dir / "linked_dir", target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable on this platform")
        rc, rec, _, _ = run_script("seal_bundle.py", "--bundle", b_dir)
        self.assertEqual(rc, 2)
        self.assertIn("symbolic link", rec["error"])

        b_file = self.make_bundle("sym_file_bundle")
        os.symlink(outside / "x.txt", b_file / "link.txt")
        rc, rec, _, _ = run_script("seal_bundle.py", "--bundle", b_file)
        self.assertEqual(rc, 2)
        self.assertIn("symbolic link", rec["error"])

        sha = sha256_file(outside / "x.txt")
        (b_file / "SHA256SUMS").write_bytes(f"{sha}  link.txt\n".encode())
        rc, rec, _, _ = run_script("verify_bundle.py", "--bundle", b_file)
        self.assertEqual(rc, 3)
        self.assertIn({"path": "link.txt", "reason": "SYMLINK_REFUSED"}, rec["failed"])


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
        self.assertEqual(rec["python_recheck"]["checked"], 5)

    def test_identical_copy_verified_without_coreutils(self):
        src = self.make_bundle("src")
        self.assertEqual(run_script("seal_bundle.py", "--bundle", src)[0], 0)
        dst = self.tmp / "dst"
        shutil.copytree(src, dst)
        empty = self.tmp / "empty_path"
        empty.mkdir()
        rc, rec, out, err = run_script(
            "copy_verify.py", "--source", src, "--destination", dst, env_extra={"PATH": str(empty)}
        )
        self.assertEqual(rc, 0, out + err)
        self.assertIsNone(rec["gnu"])
        self.assertTrue(rec["python_recheck"]["ok"])

    def test_changed_copy_fails(self):
        src = self.make_bundle("src")
        self.assertEqual(run_script("seal_bundle.py", "--bundle", src)[0], 0)
        dst = self.tmp / "dst"
        shutil.copytree(src, dst)
        (dst / "b.json").write_bytes(b'{"k": 2}\n')
        rc, rec, _, _ = run_script("copy_verify.py", "--source", src, "--destination", dst)
        self.assertEqual(rc, 3)
        self.assertFalse(rec["copy_verified"])
        self.assertIn("b.json", rec["python_recheck"]["failed"])

    def test_missing_destination_file_fails(self):
        src = self.make_bundle("src")
        self.assertEqual(run_script("seal_bundle.py", "--bundle", src)[0], 0)
        dst = self.tmp / "dst"
        shutil.copytree(src, dst)
        (dst / "sub" / "c.md").unlink()
        rc, _, _, _ = run_script("copy_verify.py", "--source", src, "--destination", dst)
        self.assertEqual(rc, 3)

    def test_unlisted_destination_file_fails(self):
        src = self.make_bundle("src")
        self.assertEqual(run_script("seal_bundle.py", "--bundle", src)[0], 0)
        dst = self.tmp / "dst"
        shutil.copytree(src, dst)
        (dst / "sneaky_extra.txt").write_bytes(b"extra\n")
        rc, rec, _, _ = run_script("copy_verify.py", "--source", src, "--destination", dst)
        self.assertEqual(rc, 3)
        self.assertFalse(rec["copy_verified"])
        self.assertEqual(rec["unlisted_destination"], ["sneaky_extra.txt"])

    def test_same_size_source_tamper_fails(self):
        src = self.make_bundle("src")
        self.assertEqual(run_script("seal_bundle.py", "--bundle", src)[0], 0)
        dst = self.tmp / "dst"
        shutil.copytree(src, dst)
        (src / "b.json").write_bytes(b'{"k": 9}\n')
        rc, rec, _, _ = run_script("copy_verify.py", "--source", src, "--destination", dst)
        self.assertEqual(rc, 3)
        self.assertFalse(rec["copy_verified"])
        b_entry = next(f for f in rec["files"] if f["path"] == "b.json")
        self.assertFalse(b_entry["source_sha256_matches"])

    def test_denylisted_sums_name_refused_exit_6(self):
        src = self.make_bundle("src")
        self.assertEqual(run_script("seal_bundle.py", "--bundle", src)[0], 0)
        shutil.copyfile(src / "SHA256SUMS", src / "secret.env")
        dst = self.tmp / "dst"
        shutil.copytree(src, dst)
        rc, rec, _, _ = run_script("copy_verify.py", "--source", src, "--destination", dst, "--sums-name", "secret.env")
        self.assertEqual(rc, 6)
        self.assertIn("denylisted", rec["error"])

    def test_denylisted_listed_file_exits_6(self):
        src = self.make_bundle("src")
        (src / "secret.env").write_bytes(b"SECRET=1\n")
        sha = sha256_file(src / "secret.env")
        (src / "SHA256SUMS").write_bytes(f"{sha}  secret.env\n".encode())
        dst = self.tmp / "dst"
        shutil.copytree(src, dst)
        rc, rec, _, _ = run_script("copy_verify.py", "--source", src, "--destination", dst)
        self.assertEqual(rc, 6)
        self.assertFalse(rec["copy_verified"])
        self.assertTrue(rec["files"][0]["denylisted_not_opened"])

    def test_symlinked_listed_file_refused(self):
        outside = self.tmp / "outside.txt"
        outside.write_bytes(b"out\n")
        src = self.tmp / "sym_src"
        dst = self.tmp / "sym_dst"
        src.mkdir()
        dst.mkdir()
        try:
            os.symlink(outside, src / "link.txt")
            os.symlink(outside, dst / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable on this platform")
        sha = sha256_file(outside)
        (src / "SHA256SUMS").write_bytes(f"{sha}  link.txt\n".encode())
        (dst / "SHA256SUMS").write_bytes(f"{sha}  link.txt\n".encode())
        rc, rec, _, _ = run_script("copy_verify.py", "--source", src, "--destination", dst)
        self.assertEqual(rc, 3)
        self.assertFalse(rec["copy_verified"])
        self.assertTrue(rec["files"][0]["symlink_refused"])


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
            dl.write_bytes(content.encode("utf-8"))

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
                    (b / "a.txt").write_bytes(b"alpha\n")
                    (b / "SHA256SUMS").write_bytes(f"{sha256_file(b / 'a.txt')}  a.txt\n".encode())
                    before = listing(b)
                    if script in ("seal_bundle.py", "verify_bundle.py"):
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
        rc, _, out, err = run_script("seal_bundle.py", "--bundle", b, "--dry-run", skill_dir=self.skill)
        self.assertEqual(rc, 2, out + err)


class TestAuditRegressions(SkillCopyMixin, unittest.TestCase):
    BARE_DENYLISTED = ("session.json", "auth.json", "state.db", "state.db-wal",
                       "twin_model_presigned_url.txt", "NAME_CANDIDATES.md")

    def test_bare_denylisted_names_at_bundle_root_refused(self):
        for name in self.BARE_DENYLISTED:
            with self.subTest(name=name):
                b = self.make_bundle("b_" + name)
                (b / name).write_bytes(b"placeholder\n")
                rc, rec, out, err = run_script("seal_bundle.py", "--bundle", b)
                self.assertEqual(rc, 6, out + err)
                self.assertIn(name, rec["denied"])
                self.assertFalse((b / "SHA256SUMS").exists())

    def test_bare_denylisted_sums_name_refused(self):
        for name in ("session.json", "auth.json"):
            with self.subTest(name=name):
                b = self.make_bundle("s_" + name)
                rc, _, out, err = run_script("seal_bundle.py", "--bundle", b, "--sums-name", name)
                self.assertEqual(rc, 6, out + err)
                self.assertFalse((b / name).exists())

    def test_bare_denylisted_listed_file_verify_exits_6(self):
        b = self.make_bundle()
        (b / "session.json").write_bytes(b"placeholder\n")
        digest = sha256_file(b / "session.json")
        (b / "SHA256SUMS").write_bytes(f"{digest}  session.json\n".encode())
        rc, rec, out, err = run_script("verify_bundle.py", "--bundle", b)
        self.assertEqual(rc, 6, out + err)
        self.assertIn("DENYLISTED_NOT_OPENED", json.dumps(rec))

    def _fake_sha256sum(self, body):
        bindir = self.tmp / ("bin_" + str(len(list(self.tmp.iterdir()))))
        bindir.mkdir()
        tool = bindir / "sha256sum"
        tool.write_bytes(("#!/bin/sh\n" + body + "\n").encode("utf-8"))
        tool.chmod(0o755)
        return {"PATH": str(bindir)}

    def test_copy_verify_sha256sum_timeout_returns_json_failure(self):
        src = self.make_bundle("src")
        self.assertEqual(run_script("seal_bundle.py", "--bundle", src)[0], 0)
        dst = self.tmp / "dst"
        shutil.copytree(src, dst)
        env = self._fake_sha256sum("exec /bin/sleep 5")
        skill_copy = self.skill / "scripts" / "copy_verify.py"
        skill_copy.write_bytes(skill_copy.read_bytes().replace(b"SUBPROCESS_TIMEOUT_S = 300", b"SUBPROCESS_TIMEOUT_S = 1"))
        rc, rec, out, err = run_script("copy_verify.py", "--source", src, "--destination", dst, skill_dir=self.skill, env_extra=env)
        self.assertEqual(rc, 3, out + err)
        self.assertNotIn("Traceback", err)
        self.assertTrue(rec["gnu"]["timed_out"])
        self.assertFalse(rec["copy_verified"])

    def test_seal_cross_check_timeout_returns_json(self):
        b = self.make_bundle()
        env = self._fake_sha256sum("exec /bin/sleep 5")
        skill_copy = self.skill / "scripts" / "seal_bundle.py"
        skill_copy.write_bytes(skill_copy.read_bytes().replace(b"SUBPROCESS_TIMEOUT_S = 300", b"SUBPROCESS_TIMEOUT_S = 1"))
        rc, rec, out, err = run_script("seal_bundle.py", "--bundle", b, "--cross-check", skill_dir=self.skill, env_extra=env)
        self.assertEqual(rc, 0, out + err)
        self.assertNotIn("Traceback", err)
        self.assertIs(rec["gnu_cross_check"], False)

if __name__ == "__main__":
    unittest.main()
