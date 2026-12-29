#!/usr/bin/env python3
"""Verify a skill-propagation batch across Hermes profile trees.

A propagated finding is only landed when every touched file still parses and
every cross-skill pointer still resolves in the tree it landed in. This script
runs that battery and reports a verdict per file.

Checks
  1. Balanced Markdown fences, plus the heading(s) an unclosed fence swallows.
  2. Parseable SKILL.md frontmatter (name + description present).
  3. Every cross-skill path resolves -- resolved against the OWNING skill root.
  4. No duplicate `##` heading inside one file.

Usage
  verify-skill-propagation.py --profile default --profile beta
  verify-skill-propagation.py --profile beta --skill devops/openclaw
  verify-skill-propagation.py --profile beta --file /abs/path/SKILL.md
  verify-skill-propagation.py --self-test

Exit status is 0 when every check passed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import tempfile

FENCE = re.compile(r"^\s{0,3}```")
HEADING = re.compile(r"^(#{1,6})\s+\S")
H2 = re.compile(r"^##\s+\S")
FRONTMATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)

# One pass over every path pointer, in either form:
#   the `openclaw` skill's `references/x.md`   -> owner = "openclaw"
#   `references/x.md`                          -> owner = None (this skill)
# The possessive may be plain ("skill's"), bold ("skill**'s**") or curly.
# Requiring the apostrophe keeps "the `x` skill described in `references/y.md`"
# from being misread as a pointer OWNED by `x`.
OWNER = r"the\s+`([A-Za-z0-9._-]+)`\s+skill\s*(?:\*\*)?['\u2019]s(?:\*\*)?\s*"
PTR = re.compile(
    r"(?:" + OWNER + r")?"
    r"`(references/[^`]+|scripts/[^`]+)`",
    re.IGNORECASE,
)


def profile_root(name, home):
    """Skills root for a profile. `default` lives directly under ~/.hermes."""
    if name in ("default", ""):
        return os.path.join(home, "skills")
    return os.path.join(home, "profiles", name, "skills")


def skill_inventory(root):
    """Map skill name -> list of live skill dirs under root.

    `.archive/` is skipped: an archived skill is not loadable by name, so a
    pointer that resolves only into the archive is not a live pointer.
    """
    inv = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".archive"]
        if "SKILL.md" in filenames:
            inv.setdefault(os.path.basename(dirpath), []).append(dirpath)
    return inv


def skill_root_of(path):
    """Nearest ancestor dir of `path` that contains a SKILL.md."""
    path = os.path.abspath(path)
    d = os.path.dirname(path)
    while True:
        if os.path.exists(os.path.join(d, "SKILL.md")):
            return d
        nd = os.path.dirname(d)
        if nd == d:
            return os.path.dirname(path)
        d = nd


def fence_report(text):
    """Return (balanced, unclosed_opener_line, swallowed_headings)."""
    opened = None
    for i, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line):
            opened = None if opened is not None else i
    if opened is None:
        return True, None, []
    swallowed = []
    lines = text.splitlines()
    for i in range(opened, len(lines) + 1):
        m = HEADING.match(lines[i - 1])
        if m:
            swallowed.append((i, lines[i - 1].strip()[:60]))
    return False, opened, swallowed


def frontmatter_ok(path):
    """SKILL.md frontmatter must parse and carry name + description."""
    text = open(path, encoding="utf-8", errors="replace").read()
    m = FRONTMATTER.match(text)
    if not m:
        return False, "no frontmatter block"
    block = m.group(1)
    try:
        import yaml
    except ImportError:
        missing = [
            k for k in ("name", "description")
            if not re.search(rf"^{k}\s*:", block, re.MULTILINE)
        ]
        if missing:
            return False, "frontmatter missing " + ", ".join(missing)
        return True, ""
    try:
        data = yaml.safe_load(block) or {}
    except yaml.YAMLError as exc:
        return False, f"frontmatter does not parse: {exc}"
    if not isinstance(data, dict):
        return False, "frontmatter is not a mapping"
    missing = [k for k in ("name", "description") if not data.get(k)]
    if missing:
        return False, "frontmatter missing " + ", ".join(missing)
    return True, ""


def _resolves(rel, bases):
    """True when `rel` names a real file under one of `bases`."""
    return any(os.path.exists(os.path.join(b, rel)) for b in bases)


def _glob_matches(rel, bases):
    """True when a glob pattern matches at least one real file."""
    for b in bases:
        if glob.glob(os.path.join(b, rel)):
            return True
    return False


def _pointer_target(raw, bases):
    """The path a captured token really points at, and whether it resolves.

    A token may be a bare path, a path that wraps across lines, a COMMAND
    LINE (`scripts/x.py --self-test`), or a GLOB (`references/*.md`). Only
    the first is a single path: a command names its script as its first word,
    and a glob names a SET. Resolving the raw token as one path reports both
    as dangling when they are not.
    """
    collapsed = re.sub(r"\s+", "", raw)
    words = raw.split()
    first = words[0] if words else collapsed
    for cand in (collapsed, first):
        if _resolves(cand, bases):
            return cand, True
    if "*" in collapsed:
        # a glob is a SET, not one path: it resolves when it matches at
        # least one real file, and stays a finding when it matches none.
        return collapsed, _glob_matches(collapsed, bases)
    if len(words) > 1 and os.path.isdir(os.path.join(bases[0], os.path.dirname(first))):
        # a command line whose script is genuinely absent: report the
        # script, not the script-with-its-flags
        return first, False
    return collapsed, False


def check_links(path, inventory):
    """Resolve every cross-skill pointer in `path` against `inventory`.

    Returns (unresolved, intentionally_optional).
    """
    text = open(path, encoding="utf-8", errors="replace").read()
    flat = re.sub(r"\s+", " ", text)
    root = skill_root_of(path)
    unresolved, optional = [], []

    for m in PTR.finditer(flat):
        owner = m.group(1)
        raw = m.group(2)
        rel = re.sub(r"\s+", "", raw)  # a path may wrap across lines
        if "<" in rel:
            continue  # template placeholder, not a pointer
        if "\u2026" in rel or rel.endswith("/..."):
            continue  # ellipsis placeholder, not a pointer
        ctx = flat[max(0, m.start() - 600): m.end() + 600]
        if owner:
            bases = inventory.get(owner, [])
            if not bases:
                if "OPTIONAL" in ctx:
                    optional.append(rel)
                    continue
                unresolved.append(
                    f"the `{owner}` skill's {rel} (no live skill named {owner} here)"
                )
                continue
            target, ok = _pointer_target(raw, bases)
            if not ok:
                if "OPTIONAL" in ctx:
                    optional.append(target)
                    continue
                unresolved.append(f"the `{owner}` skill's {target}")
            continue
        # Unowned: relative to this file's own skill root, then its directory.
        target, ok = _pointer_target(raw, [root, os.path.dirname(path)])
        if ok:
            continue
        if "OPTIONAL" in ctx:
            optional.append(target)
            continue
        unresolved.append(target)

    return unresolved, optional


def duplicate_h2(text):
    seen, dups = {}, []
    for i, line in enumerate(text.splitlines(), 1):
        if H2.match(line):
            key = line.strip()
            if key in seen:
                dups.append(f"{key} (lines {seen[key]:d} and {i:d})")
            else:
                seen[key] = i
    return dups


def walk_md(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".archive"]
        for fn in sorted(filenames):
            if fn.endswith(".md"):
                out.append(os.path.join(dirpath, fn))
    return out


def profile_for(path, roots):
    """Which profile's skills root contains `path` (first match wins)."""
    ap = os.path.abspath(path)
    for name, root in roots:
        if ap.startswith(os.path.abspath(root) + os.sep):
            return name
    return None


def _collect_targets(name, root, skills, explicit, roots):
    """The files to check in one profile, plus any skip notices."""
    targets = []
    notices = []
    for s in skills:
        cand = os.path.join(root, s)
        if os.path.isdir(cand):
            targets.extend(walk_md(cand))
        else:
            notices.append(f"profile {name:<14} skip {s} (not found)")
    for f in explicit:
        if profile_for(f, roots) == name:
            targets.append(f)
    return sorted(set(targets)), notices


def _check_file(f, inventory):
    """(problems, conditional pointers) for one file."""
    problems = []
    text = open(f, encoding="utf-8", errors="replace").read()

    balanced, opener, swallowed = fence_report(text)
    if not balanced:
        detail = f"unclosed fence opened at line {opener:d}"
        if swallowed:
            detail += " swallows: " + "; ".join(
                f"L{i:d} {t}" for i, t in swallowed[:5])
        problems.append(detail)

    if os.path.basename(f) == "SKILL.md":
        ok, why = frontmatter_ok(f)
        if not ok:
            problems.append(why)

    unresolved, optional = check_links(f, inventory)
    if unresolved:
        problems.append("unresolved path(s): " + ", ".join(unresolved))

    dups = duplicate_h2(text)
    if dups:
        problems.append("duplicate ## heading(s): " + "; ".join(dups))

    return problems, optional


def _report_file(rel, problems, verbose):
    """Print one file's verdict; returns the number of failures it counts."""
    if problems:
        print(f"  FAIL {rel}")
        for p in problems:
            print(f"       {p}")
        return 1
    if verbose:
        print(f"  ok   {rel}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--profile", action="append", default=[],
                    help="profile name (default tree when omitted); repeatable")
    ap.add_argument("--skill", action="append", default=[],
                    help="skill path relative to the profile's skills root; repeatable")
    ap.add_argument("--file", action="append", default=[],
                    help="absolute path to a file to check; repeatable")
    ap.add_argument("--hermes-home", default=os.path.expanduser("~/.hermes"))
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="list files that passed, not only failures")
    ap.add_argument("--self-test", action="store_true",
                    help="run the built-in checker test and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    names = args.profile or ["default"]
    roots = [(n, profile_root(n, args.hermes_home)) for n in names]
    for name, root in roots:
        if not os.path.isdir(root):
            print(f"profile {name:<14} NO SKILLS ROOT at {root}")
            return 1

    explicit = [os.path.abspath(f) for f in args.file]
    failures = 0
    checked = 0
    optional_total = 0

    for f in explicit:
        if profile_for(f, roots) is None:
            print(f"note: {f} is outside the selected profiles")

    for name, root in roots:
        inventory = skill_inventory(root)
        targets, notices = _collect_targets(name, root, args.skill, explicit, roots)
        for notice in notices:
            print(notice)

        print()
        print(f"profile {name}  (skills root: {root}, {len(inventory):d} live skills)")
        if not targets:
            print("  no files selected")
            continue

        for f in targets:
            checked += 1
            problems, optional = _check_file(f, inventory)
            optional_total += len(optional)

            rel = os.path.relpath(f, root)
            failures += _report_file(rel, problems, args.verbose)
            if optional:
                print("  note {}: conditional pointer(s) {}".format(rel, ", ".join(optional)))

    print()
    print(f"checked {checked:d} file(s); {failures:d} failure(s); {optional_total:d} conditional pointer(s) annotated OPTIONAL")
    print("VERDICT: %s" % ("PASS" if failures == 0 else "FAIL"))
    return 0 if failures == 0 else 1


def self_test():
    """Prove the checker's decisions on a synthetic tree."""
    with tempfile.TemporaryDirectory() as tmp:
        home = os.path.join(tmp, "hermes")
        root = os.path.join(home, "skills")
        oc = os.path.join(root, "devops", "openclaw")
        os.makedirs(os.path.join(oc, "references"))
        os.makedirs(os.path.join(oc, "scripts"))
        open(os.path.join(oc, "SKILL.md"), "w").write(
            "---\nname: openclaw\ndescription: test\n---\n\n# OpenClaw\n\n"
            "## A. one\n\n```bash\nbash scripts/check-update-gate.sh\n```\n\n"
            "## B. two\n"
        )
        open(os.path.join(oc, "scripts", "check-update-gate.sh"), "w").write(
            "#!/bin/sh\nexit 0\n"
        )
        open(os.path.join(oc, "references", "topology.md"), "w").write(
            "# Topology\n\nSee the `openclaw` skill's "
            "`scripts/check-update-gate.sh` and `references/topology.md`.\n"
        )
        open(os.path.join(oc, "references", "broken.md"), "w").write(
            "# Broken\n\nMissing `references/nope.md` here.\n"
        )
        open(os.path.join(oc, "references", "swallowed.md"), "w").write(
            "# Swallowed\n\n```bash\nnever closed\n\n## Section Eight\n"
        )
        open(os.path.join(oc, "references", "template.md"), "w").write(
            "# Template\n\nWrite \"the owning skill's `scripts/<script>.sh`\".\n"
        )

        open(os.path.join(oc, "references", "cmdline.md"), "w").write(
            "# Cmdline\n\nRun `scripts/check-update-gate.sh --self-test` here.\n"
        )
        open(os.path.join(oc, "references", "cmdmissing.md"), "w").write(
            "# Cmdmissing\n\nRun `scripts/absent-gate.sh --self-test` here.\n"
        )
        open(os.path.join(oc, "references", "globset.md"), "w").write(
            "# Globset\n\nSee `references/*.md` for the set.\n"
        )
        open(os.path.join(oc, "references", "globnone.md"), "w").write(
            "# Globnone\n\nSee `references/nothing-*.md` here.\n"
        )
        open(os.path.join(oc, "references", "ellipsis.md"), "w").write(
            "# Ellipsis\n\nSee `scripts/\u2026` for the set.\n"
        )
        inv = skill_inventory(root)
        ok_links, _ = check_links(
            os.path.join(oc, "references", "topology.md"), inv)
        bad_links, _ = check_links(
            os.path.join(oc, "references", "broken.md"), inv)
        tmpl_links, _ = check_links(
            os.path.join(oc, "references", "template.md"), inv)
        cmd_links, _ = check_links(
            os.path.join(oc, "references", "cmdline.md"), inv)
        cmdmiss_links, _ = check_links(
            os.path.join(oc, "references", "cmdmissing.md"), inv)
        glob_links, _ = check_links(
            os.path.join(oc, "references", "globset.md"), inv)
        globnone_links, _ = check_links(
            os.path.join(oc, "references", "globnone.md"), inv)
        ell_links, _ = check_links(
            os.path.join(oc, "references", "ellipsis.md"), inv)
        balanced, opener, swallowed = fence_report(
            open(os.path.join(oc, "references", "swallowed.md")).read())

        checks = [
            ("owner pointer resolves", ok_links == []),
            ("missing pointer flagged", bad_links == ["references/nope.md"]),
            ("placeholder template skipped", tmpl_links == []),
            ("command line with a real script not flagged", cmd_links == []),
            ("command line with a missing script still flagged",
             cmdmiss_links == ["scripts/absent-gate.sh"]),
            ("glob matching a real file not flagged", glob_links == []),
            ("glob matching nothing still flagged",
             globnone_links == ["references/nothing-*.md"]),
            ("ellipsis placeholder skipped", ell_links == []),
            ("unclosed fence detected", balanced is False and opener == 3),
            ("swallowed heading found",
             any("Section Eight" in t for _, t in swallowed)),
        ]
        rc = 0
        for label, passed in checks:
            print("  {} {}".format("ok  " if passed else "FAIL", label))
            if not passed:
                rc = 1
        print("VERDICT: %s" % ("PASS" if rc == 0 else "FAIL"))
        return rc


if __name__ == "__main__":
    sys.exit(main())
