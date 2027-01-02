#!/usr/bin/env python3
"""Negative control for the frontmatter auditor.

A corrected checker that reports ZERO findings has proved nothing about
sensitivity: repairing a checker's scope DROPS its finding count, and a
dropped count is exactly what a checker that has gone blind also prints.
The two are indistinguishable from the output. So plant a defect you know
is dead and prove the checker still reports it.

Two modes:

  --self-test
      Build a synthetic estate whose packages exercise every scope case
      (identical copies -> one group, divergent copies -> judged alone, a
      package held by one profile, an entry live only in a profile that
      does NOT hold it, an entry live in the profile that DOES hold it),
      run the auditor against it, and assert every verdict. No estate is
      touched.

  --root DIR [--root DIR ...] --package REL/SKILL.md
      Copy each root into a scratch directory, plant a dead entry in the
      COPY, run the auditor against the copies, and assert the planted
      defect is reported and that the LIVE trees' digests are unchanged.

The scratch directory is created with tempfile.mkdtemp, which Hermes does
NOT prune, so it is removed in a finally block. Do not leave it behind.

Run it with the interpreter that can run the auditor (the managed venv
under the hermes-agent checkout, when the auditor imports payload
modules):

    python3 scripts/negative-control-frontmatter.py --self-test
    python3 scripts/negative-control-frontmatter.py \
        --root ~/.hermes/skills \
        --root ~/.hermes/profiles/alpha/skills \
        --package creative/ascii-content/SKILL.md

Labels: --root accepts LABEL=PATH; otherwise the label is root0, root1, ...
Pass --repo when the auditor is given a repository tree.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

GHOST = "ghost-negative-control-no-such-skill"
COPY_IGNORE = shutil.ignore_patterns(".locks", "*.pyc", "__pycache__")

INLINE_RE = re.compile(r"^(?P<ind>[ \t]*)related_skills:[ \t]*\[(?P<items>[^\]]*)\][ \t]*$", re.MULTILINE)
BLOCK_RE = re.compile(r"^(?P<ind>[ \t]*)related_skills:[ \t]*$", re.MULTILINE)


_TIMEOUT = 60.0  # seconds; a hung child must not wedge the run


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_digest(root: pathlib.Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in pathlib.Path(root).rglob("*") if p.is_file()):
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def run_auditor(script, roots, out, repo=None):
    """roots: list of (label, path). Runs the auditor; returns its JSON."""
    cmd = [sys.executable, str(script)]
    if repo:
        cmd += ["--repo", str(repo)]
    for _label, path in roots:
        cmd += ["--root", str(path)]
    cmd += ["--json", "--out", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=_TIMEOUT)
    if not out.exists():
        raise SystemExit(
            "auditor produced no output (rc={})\ncmd: {}\n{}".format(proc.returncode, " ".join(cmd), (proc.stderr or "")[-2000:]))
    return json.loads(out.read_text())


def dead_findings(doc):
    """(package name, package path, detail) for every RELATED_DEAD_ENTRY."""
    rows = []
    for pkg in doc.get("packages", []):
        for finding in pkg.get("findings", []):
            if finding.get("code") == "RELATED_DEAD_ENTRY":
                rows.append((pkg.get("name", ""), pkg.get("path", ""),
                             finding.get("detail", "")))
    return rows


def profile_of(path, roots):
    p = str(path)
    best = None
    for label, root in roots:
        rs = str(root)
        if p.startswith(rs) and (best is None or len(rs) > len(best[1])):
            best = (label, rs)
    return best[0] if best else "?"


def live_names(root):
    """Frontmatter `name:` of every live SKILL.md under root (no .archive)."""
    out = set()
    for dp, dn, fns in os.walk(root):
        dn[:] = [d for d in dn if d != ".archive"]
        if "SKILL.md" not in fns:
            continue
        f = pathlib.Path(dp) / "SKILL.md"
        try:
            text = f.read_text()
        except OSError:
            continue
        if not text.startswith("---"):
            continue
        end = text.find("\n---", 3)
        if end == -1:
            continue
        m = re.search(r"^name:[ \t]*(.+?)[ \t]*$", text[3:end], re.MULTILINE)
        if m:
            out.add(m.group(1).strip().strip("\"'"))
    return out


def inject(path, ghost):
    """Plant `ghost` in a package's related_skills list, inline or block form."""
    text = path.read_text()
    m = INLINE_RE.search(text)
    if m:
        items = m.group("items").strip()
        new_items = (items + ", " + ghost) if items else ghost
        replacement = "{}related_skills: [{}]".format(m.group("ind"), new_items)
        path.write_text(text[:m.start()] + replacement + text[m.end():])
        return "inline"
    m = BLOCK_RE.search(text)
    if m:
        lines = text.splitlines(keepends=True)
        start = None
        for i, line in enumerate(lines):
            if line.strip() == m.group(0).strip():
                start = i
                break
        if start is None:
            raise SystemExit(f"related_skills block not found in {path}")
        last = start
        j = start + 1
        while j < len(lines) and re.match(r"^[ \t]*-[ \t]", lines[j]):
            last = j
            j += 1
        if last > start:
            head = re.match(r"^([ \t]*)-", lines[last])
            indent = head.group(1) if head else ""
        else:
            indent = m.group("ind") + "  "
        lines.insert(last + 1, f"{indent}- {ghost}\n")
        path.write_text("".join(lines))
        return "block"
    raise SystemExit(f"no related_skills list found in {path}")


def write_pkg(path, name, related, body="Synthetic package for scope testing.\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        "name: {}\n"
        'description: "Synthetic package for auditor scope testing."\n'
        "version: 1.0.0\n"
        "platforms: [linux, macos, windows]\n"
        "metadata:\n"
        "  hermes:\n"
        "    tags: [test]\n"
        "    related_skills: [{}]\n"
        "---\n\n# {}\n\n{}".format(name, ", ".join(related), name, body))


def build_synthetic(base):
    """The scope matrix. Returns the (label, root) list."""
    roots = []
    for label in ("pA", "pB", "pC"):
        r = base / label / "skills"
        (r).mkdir(parents=True, exist_ok=True)
        roots.append((label, r))
    a, b, c = (r for _l, r in roots)

    # identical copies -> ONE group; helper is live in NEITHER holder -> reported
    write_pkg(a / "creative/pkg-shared/SKILL.md", "pkg-shared", ["helper"])
    write_pkg(b / "creative/pkg-shared/SKILL.md", "pkg-shared", ["helper"])
    # held by one profile, helper live only elsewhere -> reported
    write_pkg(a / "creative/pkg-solo-a/SKILL.md", "pkg-solo-a", ["helper"])
    # held by one profile, helper live in ITS OWN profile -> NOT reported
    write_pkg(c / "creative/pkg-solo-c/SKILL.md", "pkg-solo-c", ["helper"])
    # entry live only in a profile that does NOT hold the package -> reported
    write_pkg(a / "creative/pkg-elsewhere/SKILL.md", "pkg-elsewhere", ["elsewhere-skill"])
    write_pkg(b / "creative/elsewhere-skill/SKILL.md", "elsewhere-skill", [])
    write_pkg(c / "creative/helper/SKILL.md", "helper", [])
    # held by one profile, entry live in that same profile -> NOT reported
    write_pkg(a / "creative/pkg-fine/SKILL.md", "pkg-fine", ["local-helper"])
    write_pkg(a / "creative/local-helper/SKILL.md", "local-helper", [])
    # identical copies, entry live in ONE member -> reported for both
    write_pkg(a / "creative/pkg-elsewhere-b/SKILL.md", "pkg-elsewhere-b", ["helper"])
    write_pkg(b / "creative/pkg-elsewhere-b/SKILL.md", "pkg-elsewhere-b", ["helper"])
    return roots


def self_test(auditor, repo):
    failures = []

    def check(label, cond, detail=""):
        print("   [{}] {}{}".format("PASS" if cond else "FAIL", label,
                                ("  -- " + detail) if detail else ""))
        if not cond:
            failures.append(label)

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="negative-control-selftest-"))
    try:
        roots = build_synthetic(tmp)
        doc = run_auditor(auditor, roots, tmp / "synthetic.json", repo)
        seen = {}
        for name, path, _detail in dead_findings(doc):
            seen.setdefault(name, set()).add(profile_of(path, roots))
        for key in sorted(seen):
            print(f"   reported: {key:<18} in {sorted(seen[key])}")

        check("identical copies -> one group, reported in both holders",
              seen.get("pkg-shared") == {"pA", "pB"}, str(seen.get("pkg-shared")))
        check("held by one profile, entry live only elsewhere -> reported",
              seen.get("pkg-solo-a") == {"pA"}, str(seen.get("pkg-solo-a")))
        check("held by one profile, entry live in ITS OWN profile -> not reported",
              "pkg-solo-c" not in seen, str(seen.get("pkg-solo-c")))
        check("entry live only in a NON-holding profile -> reported",
              seen.get("pkg-elsewhere") == {"pA"}, str(seen.get("pkg-elsewhere")))
        check("entry live in the holding profile -> not reported",
              "pkg-fine" not in seen, str(seen.get("pkg-fine")))
        check("identical copies, entry live in one member -> reported for both",
              seen.get("pkg-elsewhere-b") == {"pA", "pB"}, str(seen.get("pkg-elsewhere-b")))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n%s" % ("SELFTEST OK" if not failures else f"SELFTEST FAILED: {failures}"))
    return 0 if not failures else 1


def estate_mode(auditor, roots, package, repo):
    failures = []

    def check(label, cond, detail=""):
        print("   [{}] {}{}".format("PASS" if cond else "FAIL", label,
                                ("  -- " + detail) if detail else ""))
        if not cond:
            failures.append(label)

    before = {label: tree_digest(path) for label, path in roots}
    for label, path in roots:
        assert GHOST not in live_names(path), f"the ghost name is live in {path}"

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="negative-control-"))
    try:
        copies = []
        for label, path in roots:
            dst = tmp / label
            shutil.copytree(path, dst, symlinks=True, ignore=COPY_IGNORE)
            copies.append((label, dst))
        planted = []
        for label, dst in copies:
            target = dst / package
            if target.exists():
                form = inject(target, GHOST)
                planted.append((label, form))
        check("the defect was planted in a COPY", bool(planted), str(planted))

        doc = run_auditor(auditor, copies, tmp / "census.json", repo)
        rows = dead_findings(doc)
        hits = [r for r in rows if GHOST in r[2]]
        for name, path, detail in hits:
            print(f"   -> {name:<18} {profile_of(path, copies):<8} {detail[:110]}")
        check("the planted dead entry IS reported", bool(hits),
              f"{len(rows):d} dead finding(s) total")
        check("every planted finding names the planted entry",
              all(GHOST in r[2] for r in hits))
        check("the finding names the planted package",
              all(r[0] for r in hits))
        if planted:
            holders = {label for label, _f in planted}
            reported = {profile_of(path, copies) for _n, path, _d in hits}
            check("reported for the profiles that HOLD the package",
                  reported == holders, f"reported={sorted(reported)} holders={sorted(holders)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    for label, path in roots:
        after = tree_digest(path)
        check(f"{label} live tree unchanged", after == before[label], after[:16])

    print("\n%s" % ("NEGATIVE CONTROL PASSED" if not failures else f"NEGATIVE CONTROL FAILED: {failures}"))
    return 0 if not failures else 1


def parse_roots(items):
    roots = []
    for i, item in enumerate(items):
        if "=" in item:
            label, path = item.split("=", 1)
        else:
            label, path = f"root{i:d}", item
        roots.append((label, pathlib.Path(path).expanduser()))
    return roots


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--root", action="append", default=[], metavar="[LABEL=]DIR")
    ap.add_argument("--package", metavar="REL/SKILL.md",
                    help="path of the package to plant the defect in, relative to each root")
    ap.add_argument("--auditor", help="path to audit-skill-frontmatter.py "
                                      "(defaults to the one beside this script)")
    ap.add_argument("--repo", help="repository tree, when the auditor takes one")
    args = ap.parse_args()

    default_auditor = pathlib.Path(__file__).resolve().parent / "audit-skill-frontmatter.py"
    auditor = pathlib.Path(args.auditor).expanduser() if args.auditor else default_auditor
    if not auditor.exists():
        raise SystemExit(f"auditor not found: {auditor}")
    repo = pathlib.Path(args.repo).expanduser() if args.repo else None

    if args.self_test:
        print("=== negative control: synthetic scope matrix ===")
        return self_test(auditor, repo)

    if not args.root or not args.package:
        ap.error("--root and --package are required outside --self-test")
    print("=== negative control: planted defect on COPIES ===")
    return estate_mode(auditor, parse_roots(args.root), args.package, repo)


if __name__ == "__main__":
    raise SystemExit(main())
