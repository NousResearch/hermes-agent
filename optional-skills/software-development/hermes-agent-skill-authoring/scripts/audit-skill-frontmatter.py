#!/usr/bin/env python3
"""Audit installed skill packages against the house frontmatter standard.

One pass over a skills tree reports, per live package:
  * description: present, <= 60 chars, single sentence, trailing period,
    quoted when it contains ':', and free of marketing terms
  * related_skills: house shape (nested under metadata.hermes), with every
    entry resolving in the repo AND live in every profile that holds an
    identical copy of this package
  * platforms: the declared list, plus platform evidence found in the
    package body that the declaration does not cover

Usage:
  audit-skill-frontmatter.py --root DIR [--root DIR ...] [--repo DIR]
                             [--skill NAME] [--json] [--out FILE]
  audit-skill-frontmatter.py --self-test

--root may be repeated: pass one --root per profile. A package is resolved
against the profiles that HOLD an identical copy of it, not against every
profile passed: a package that ships to one profile is resolved against that
profile alone, so a name that is live only in another profile is not a
defect. Identical copies shipped to several profiles form ONE group and every
entry must resolve in every member of that group -- an entry that resolves in
the repo but is archived-only in one of them is DEAD there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

DESC_MAX = 60
SCAN_CAP = 400_000

MARKETING = (
    "comprehensive", "powerful", "seamless", "ultimate", "robust",
    "effortless", "one-stop", "cutting-edge", "state-of-the-art",
    "blazing", "delve", "leverage", "supercharge", "all-in-one",
    "best-in-class", "world-class", "revolutionary", "game-changer",
    "next-generation", "industry-leading",
)

# Command-level evidence only: prose that merely MENTIONS a platform is not
# evidence that the package supports it, and flagging that produces noise.
PLATFORM_MARKERS = {
    "linux": (r"\bapt-get\b", r"\bapt\s+install\b", r"\byum\s+install\b"),
    "macos": (r"\bbrew\s+install\b", r"\bbrew\s+update\b"),
    "windows": (
        r"\bchoco\s+install\b",
        r"\bwinget\s+install\b",
        r"\bwsl\s+--install\b",
        r"\bPowerShell\b",
        r"\b[A-Za-z]:\\",
        r"\b[A-Za-z]:/(?:tmp|Users|home)\b",
    ),
}

_FM_OPEN = re.compile(r"\A\s*---\s*\n")
_FM_CLOSE = re.compile(r"^---\s*$", re.MULTILINE)


def split_frontmatter(text):
    """Return (frontmatter, body). Tolerant of a missing frontmatter block."""
    m = _FM_OPEN.match(text)
    if not m:
        return None, text
    close = _FM_CLOSE.search(text, m.end())
    if not close:
        return None, text
    return text[m.end():close.start()], text[close.end():]


def parse_frontmatter(fm):
    """Return (top-level fields, dotted nested fields) with raw string values."""
    data, nested = {}, {}
    stack = []
    for raw in fm.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        indent = len(raw) - len(raw.lstrip())
        key, _, value = stripped.partition(":")
        key, value = key.strip(), value.strip()
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = tuple(k for _, k in stack) + (key,)
        if value == "":
            stack.append((indent, key))
            continue
        if len(path) == 1:
            data[key] = value
        else:
            nested[".".join(path)] = value
    return data, nested


def as_str(value):
    if value is None:
        return ""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def as_list(value):
    if value is None:
        return []
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        return [x.strip().strip("'\"") for x in inner.split(",") if x.strip()]
    return [value] if value else []


def name_of(text):
    fm, _ = split_frontmatter(text)
    if fm is None:
        return None
    data, _ = parse_frontmatter(fm)
    return as_str(data.get("name")) or None


def index_root(root):
    """name -> package dir for every LIVE package under root (.archive skipped)."""
    root = pathlib.Path(root).expanduser()
    out = {}
    if not root.exists():
        return out
    for path in sorted(root.rglob("SKILL.md")):
        if ".archive" in path.parts:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        nm = name_of(text)
        if nm:
            out.setdefault(nm, path.parent)
    return out


def _finding(name, path, level, code, detail):
    return {"skill": name, "path": str(path), "level": level, "code": code,
            "detail": detail}


def _group_key(pkg):
    """Identity of one package COPY: its skill name plus the digest of its
    SKILL.md. Two profiles holding identical bytes ship the SAME copy and are
    resolved as one group; divergent copies are separate groups."""
    skill_file = pkg / "SKILL.md"
    try:
        raw = skill_file.read_bytes()
    except OSError:
        return (str(pkg), None)
    text = raw.decode("utf-8", errors="replace")
    return (name_of(text) or str(pkg), hashlib.sha256(raw).hexdigest())


def build_group_labels(roots):
    """roots: list of (label, root_path, index) -> {group_key: {labels}}."""
    groups = {}
    for label, root_path, _index in roots:
        for pkg in _packages(root_path):
            groups.setdefault(_group_key(pkg), set()).add(label)
    return groups


def group_for(pkg, roots, groups):
    """The (label, index) pairs of every profile holding an identical copy."""
    labels = sorted(groups.get(_group_key(pkg), ()))
    lookup = {label: index for label, _p, index in roots}
    return [(label, lookup[label]) for label in labels if label in lookup]


def _audit_description(name, skill_file, raw_desc):
    """Findings about the frontmatter description."""
    findings = []
    desc = as_str(raw_desc)
    quoted = len(raw_desc) >= 2 and raw_desc[0] in "\"'" and raw_desc[-1] == raw_desc[0]
    if not desc:
        findings.append(_finding(name, skill_file, "ERROR", "DESC_MISSING",
                                 "frontmatter has no description"))
        return findings
    if len(desc) > DESC_MAX:
        findings.append(_finding(name, skill_file, "ERROR", "DESC_LONG",
                                 f"description is {len(desc):d} chars (limit {DESC_MAX:d}): {desc!r}"))
    if not desc.endswith("."):
        findings.append(_finding(name, skill_file, "ERROR", "DESC_NO_PERIOD",
                                 f"description does not end with a period: {desc!r}"))
    if re.search(r"\.\s+[A-Z]", desc):
        findings.append(_finding(name, skill_file, "WARN", "DESC_MULTI_SENTENCE",
                                 f"description reads as more than one sentence: {desc!r}"))
    if ":" in desc and not quoted:
        level = "ERROR" if ": " in desc else "WARN"
        findings.append(_finding(name, skill_file, level, "DESC_UNQUOTED_COLON",
                                 f"description contains ':' and is not quoted: {desc!r}"))
    low = desc.lower()
    hits = [w for w in MARKETING if w in low]
    if hits:
        findings.append(_finding(name, skill_file, "ERROR", "DESC_MARKETING",
                                 "description uses marketing wording: {}".format(", ".join(hits))))
    return findings


def _audit_related(name, skill_file, data, nested, group, repo_index):
    """Findings about the related_skills entry."""
    findings = []
    flat = data.get("related_skills")
    house = nested.get("metadata.hermes.related_skills")
    if flat is not None:
        findings.append(_finding(name, skill_file, "ERROR", "RELATED_SHAPE_FLAT",
                                 "related_skills is top-level; the house form is "
                                 "metadata.hermes.related_skills"))
    entries = as_list(house) if house is not None else as_list(flat)
    for entry in entries:
        missing = [label for label, idx in group if entry not in idx]
        if missing:
            findings.append(_finding(name, skill_file, "ERROR", "RELATED_DEAD_ENTRY",
                                     "related_skills entry {!r} is not live in: {}".format(entry, ", ".join(missing))))
        if repo_index and entry not in repo_index:
            findings.append(_finding(name, skill_file, "WARN", "RELATED_REPO_MISSING",
                                     f"related_skills entry {entry!r} does not resolve in the repo"))
    return findings


def _audit_platforms(pkg, name, skill_file, body, platforms):
    """Findings about the declared platforms."""
    findings = []
    if not platforms:
        findings.append(_finding(name, skill_file, "INFO", "PLATFORMS_UNDECLARED",
                                 "platforms absent -> the loader treats the package "
                                 "as applying to every platform"))
        return findings
    declared = {p.strip().lower() for p in platforms}
    chunks, total = [body], len(body)
    for md in sorted(pkg.rglob("*.md")):
        if md.name == "SKILL.md":
            continue
        try:
            chunk = md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if total + len(chunk) > SCAN_CAP:
            break
        chunks.append(chunk)
        total += len(chunk)
    scan = "\n".join(chunks)
    evidence = set()
    for plat, patterns in PLATFORM_MARKERS.items():
        for pattern in patterns:
            if re.search(pattern, scan):
                evidence.add(plat)
                break
    uncovered = sorted(evidence - declared)
    if uncovered:
        findings.append(_finding(name, skill_file, "WARN",
                                 "PLATFORMS_UNDECLARED_EVIDENCE",
                                 "package body carries {} instructions but "
                                 "platforms declares: {}".format(", ".join(uncovered), ", ".join(sorted(declared)))))
    return findings


def audit_package(pkg, repo_index, group):
    """group: (label, index) pairs for every profile holding an IDENTICAL
    copy of this package. The copy ships to all of them, so every entry must
    resolve in every one of them."""
    skill_file = pkg / "SKILL.md"
    try:
        text = skill_file.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"name": pkg.name, "path": str(pkg), "platforms": [],
                "findings": [_finding(pkg.name, skill_file, "ERROR",
                                      "UNREADABLE", str(exc))]}
    fm, body = split_frontmatter(text)
    if fm is None:
        return {"name": pkg.name, "path": str(pkg), "platforms": [],
                "findings": [_finding(pkg.name, skill_file, "ERROR",
                                      "NO_FRONTMATTER",
                                      "file does not open with a --- frontmatter block")]}
    data, nested = parse_frontmatter(fm)
    name = as_str(data.get("name")) or pkg.name

    findings = _audit_description(name, skill_file, data.get("description", ""))
    findings += _audit_related(name, skill_file, data, nested, group, repo_index)
    platforms = as_list(data.get("platforms"))
    findings += _audit_platforms(pkg, name, skill_file, body, platforms)

    return {"name": name, "path": str(pkg),
            "platforms": platforms, "findings": findings}


def _packages(root):
    root = pathlib.Path(root).expanduser()
    if not root.exists():
        return []
    found = []
    for path in sorted(root.rglob("SKILL.md")):
        if ".archive" in path.parts:
            continue
        found.append(path.parent)
    return found


def _self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)
        repo = base / "repo"
        for nm in ("demo-a", "demo-b"):
            pkg = repo / "optional-skills" / nm
            pkg.mkdir(parents=True)
            (pkg / "SKILL.md").write_text(
                f"---\nname: {nm}\ndescription: Do a thing.\n---\n\n# {nm}\n",
                encoding="utf-8")
        repo_idx = index_root(repo)
        assert "demo-a" in repo_idx, repo_idx

        good = ("---\n"
                "name: demo-a\n"
                "description: Do a thing.\n"
                "platforms: [linux, macos]\n"
                "metadata:\n"
                "  hermes:\n"
                "    related_skills: [demo-b]\n"
                "---\n\n# demo-a\n")
        r1, r2 = base / "r1", base / "r2"
        for root in (r1, r2):
            (root / "demo-a").mkdir(parents=True)
            (root / "demo-a" / "SKILL.md").write_text(good, encoding="utf-8")
        # demo-b is live in r2 and archived-only in r1
        (r2 / "demo-b").mkdir(parents=True)
        (r2 / "demo-b" / "SKILL.md").write_text(
            "---\nname: demo-b\ndescription: Do a thing.\n---\n\n# demo-b\n",
            encoding="utf-8")
        arch = r1 / ".archive" / "demo-b"
        arch.mkdir(parents=True)
        (arch / "SKILL.md").write_text(
            "---\nname: demo-b\ndescription: Do a thing.\n---\n\n# demo-b\n",
            encoding="utf-8")

        bad = ("---\n"
               "name: bad-skill\n"
               "description: A comprehensive and powerful guide: covering "
               "everything you need to know.\n"
               "platforms: [linux]\n"
               "related_skills: [ghost]\n"
               "---\n\n# bad\n\nInstall with choco install thing. Use d:/tmp.\n")  # no-tmp: ok — fixture body for the negative-control audit, not a real scratch path
        (r1 / "bad-skill").mkdir(parents=True)
        (r1 / "bad-skill" / "SKILL.md").write_text(bad, encoding="utf-8")

        idx1, idx2 = index_root(r1), index_root(r2)
        assert "demo-b" not in idx1, "an archived copy must not count as live"
        assert "demo-b" in idx2, idx2
        assert "ghost" not in idx1 and "ghost" not in idx2

        roots = [("r1", r1, idx1), ("r2", r2, idx2)]
        groups = build_group_labels(roots)
        res = audit_package(r1 / "demo-a", repo_idx,
                            group_for(r1 / "demo-a", roots, groups))
        codes = {f["code"] for f in res["findings"]}
        assert "DESC_LONG" not in codes, res
        assert "RELATED_DEAD_ENTRY" in codes, res
        dead = next(f for f in res["findings"] if f["code"] == "RELATED_DEAD_ENTRY")
        assert "demo-b" in dead["detail"], dead

        res = audit_package(r1 / "bad-skill", repo_idx,
                            group_for(r1 / "bad-skill", roots, groups))
        codes = {f["code"] for f in res["findings"]}
        for want in ("DESC_LONG", "DESC_MARKETING", "DESC_UNQUOTED_COLON",
                     "RELATED_SHAPE_FLAT", "RELATED_DEAD_ENTRY",
                     "PLATFORMS_UNDECLARED_EVIDENCE"):
            assert want in codes, (want, res)

        # A package that ships to ONE profile is resolved against that profile
        # alone: a name that is live only in ANOTHER profile is not a defect.
        (r1 / "r1-only").mkdir(parents=True)
        (r1 / "r1-only" / "SKILL.md").write_text(
            "---\nname: r1-only\ndescription: Do a thing.\n---\n\n# r1-only\n",
            encoding="utf-8")
        (r2 / "r2-only").mkdir(parents=True)
        (r2 / "r2-only" / "SKILL.md").write_text(
            "---\nname: r2-only\ndescription: Do a thing.\n---\n\n# r2-only\n",
            encoding="utf-8")
        idx1, idx2 = index_root(r1), index_root(r2)
        assert "r1-only" in idx1 and "r1-only" not in idx2, idx2
        assert "r2-only" in idx2 and "r2-only" not in idx1, idx1

        solo = ("---\n"
                "name: solo-skill\n"
                "description: Do a thing.\n"
                "platforms: [linux]\n"
                "metadata:\n"
                "  hermes:\n"
                "    related_skills: [r1-only]\n"
                "---\n\n# solo\n")
        (r1 / "solo-skill").mkdir(parents=True)
        (r1 / "solo-skill" / "SKILL.md").write_text(solo, encoding="utf-8")
        roots = [("r1", r1, idx1), ("r2", r2, idx2)]
        groups = build_group_labels(roots)
        res = audit_package(r1 / "solo-skill", repo_idx,
                            group_for(r1 / "solo-skill", roots, groups))
        codes = {f["code"] for f in res["findings"]}
        assert "RELATED_DEAD_ENTRY" not in codes, res

        # DIVERGENT copies of one package are separate groups: each copy is
        # resolved against its own profile, so neither flags the other's name.
        for root, dep, tag in ((r1, "r1-only", "a"), (r2, "r2-only", "b")):
            (root / "variant").mkdir(parents=True)
            (root / "variant" / "SKILL.md").write_text(
                "---\nname: variant\ndescription: Do a thing.\nplatforms: [linux]\n"
                f"metadata:\n  hermes:\n    related_skills: [{dep}]\n---\n\n# variant {tag}\n", encoding="utf-8")
        groups = build_group_labels(roots)
        for root in (r1, r2):
            res = audit_package(root / "variant", repo_idx,
                                group_for(root / "variant", roots, groups))
            codes = {f["code"] for f in res["findings"]}
            assert "RELATED_DEAD_ENTRY" not in codes, res

        # IDENTICAL copies shipped to two profiles are ONE group: a name that
        # is live in only one of them is DEAD in the other.
        for root in (r1, r2):
            (root / "shared").mkdir(parents=True)
            (root / "shared" / "SKILL.md").write_text(
                "---\nname: shared\ndescription: Do a thing.\nplatforms: [linux]\n"
                "metadata:\n  hermes:\n    related_skills: [r2-only]\n---\n\n# shared\n",
                encoding="utf-8")
        groups = build_group_labels(roots)
        res = audit_package(r1 / "shared", repo_idx,
                            group_for(r1 / "shared", roots, groups))
        codes = {f["code"] for f in res["findings"]}
        assert "RELATED_DEAD_ENTRY" in codes, res
    print("SELFTEST OK")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", default=[])
    parser.add_argument("--repo")
    parser.add_argument("--skill")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        _self_test()
        return 0
    if not args.root:
        parser.error("--root is required (or use --self-test)")

    repo_idx = index_root(args.repo) if args.repo else {}
    roots = []
    for raw_root in args.root:
        root = pathlib.Path(raw_root).expanduser()
        roots.append((str(root), root, index_root(root)))
    groups = build_group_labels(roots)

    results, lines = [], []
    for _label, root, _index in roots:
        for pkg in _packages(root):
            res = audit_package(pkg, repo_idx, group_for(pkg, roots, groups))
            if args.skill and res["name"] != args.skill:
                continue
            results.append(res)
            if args.json:
                continue
            lines.append("-- {}  ({})".format(res["name"], res["path"]))
            lines.append("   platforms: %s"
                         % (", ".join(res["platforms"]) if res["platforms"]
                            else "(absent -> all platforms)"))
            for f in res["findings"]:
                lines.append("   {} {}  {}".format(f["level"], f["code"], f["detail"]))
            if not res["findings"]:
                lines.append("   OK")

    errors = sum(1 for r in results for f in r["findings"] if f["level"] == "ERROR")
    total = sum(len(r["findings"]) for r in results)
    if args.json:
        payload = {"packages": results, "findings": total, "errors": errors}
        text = json.dumps(payload, indent=2, sort_keys=True)
    else:
        lines.append("")
        lines.append(f"{len(results):d} package(s) scanned, {total:d} finding(s), {errors:d} error(s)")
        text = "\n".join(lines)
    if args.out:
        out = pathlib.Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
