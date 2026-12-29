#!/usr/bin/env python3
"""Compare an installed skill package with its upstream source.

Upstream renames a skill's directory and its frontmatter `name:` independently,
and the installed tree may carry a third naming again, so the upstream path is
resolved by reading `name:` out of every upstream `*/SKILL.md` at a candidate
revision -- never guessed from the installed directory name. A revision that no
longer holds the skill (upstream dropped it) is handled by trying the drop
commit's parent.

Usage:
  diff-installed-vs-upstream.py --skill NAME [--repo DIR] [--root DIR]
                                [--rev REV] [--drop-rev COMMIT] [--out FILE]
  diff-installed-vs-upstream.py --self-test

  --repo       hermes-agent checkout (default: ~/.hermes/hermes-agent)
  --root       installed skills root (default: ~/.hermes/skills)
  --rev        revision holding the upstream copy (default: HEAD)
  --drop-rev   commit that DROPPED the upstream package; its parent is tried
               as a second candidate revision
  --out        write the report here as well as to stdout
"""

from __future__ import annotations

import argparse
import difflib
import pathlib
import re
import subprocess
import sys
import tempfile

_NAME_RE = re.compile(r"^name:\s*(.+?)\s*$", re.MULTILINE)
_FM_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)
_DIFF_CAP = 14


_TIMEOUT = 60.0  # seconds; a hung child must not wedge the run


def _git(repo, *args):
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=False, timeout=_TIMEOUT,
    )
    return proc.stdout


def frontmatter_name(text):
    """The frontmatter `name:` of a SKILL.md, or None."""
    if not text:
        return None
    match = _FM_RE.match(text)
    block = match.group(1) if match else text[:2000]
    found = _NAME_RE.search(block)
    if not found:
        return None
    return found.group(1).strip().strip("\"'")


def upstream_index(repo, rev):
    """name -> repo path, for every */SKILL.md present at rev."""
    index = {}
    for path in _git(repo, "ls-tree", "-r", "--name-only", rev).splitlines():
        if not path.endswith("/SKILL.md"):
            continue
        body = _git(repo, "show", f"{rev}:{path}")
        if not body:  # an empty read means the path is absent at this revision
            continue
        name = frontmatter_name(body)
        if name:
            index.setdefault(name, path)
    return index


def installed_packages(root, skill):
    """Every installed package directory whose frontmatter name matches."""
    found = []
    root = pathlib.Path(root)
    if not root.exists():
        return found
    for path in root.rglob("SKILL.md"):
        if ".archive" in path.parts:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if frontmatter_name(text) == skill:
            found.append(path.parent)
    return found


def compare(repo, root, skill, rev="HEAD", drop_rev=None):
    """Return a report string comparing the installed package with upstream."""
    revs = [rev]
    if drop_rev:
        revs.append(f"{drop_rev}^")
    packages = installed_packages(root, skill)
    if not packages:
        raise SystemExit(f"no installed package named {skill!r} under {root}")
    if len(packages) > 1:
        raise SystemExit(
            "duplicate installed names for "
            f"{skill!r}: {[str(p) for p in packages]} -- resolve before comparing"
        )
    pkg = packages[0]
    installed = {}
    for path in sorted(pkg.rglob("*")):
        if path.is_file():
            installed[str(path.relative_to(pkg))] = path.read_text(
                encoding="utf-8", errors="replace"
            )

    lines = [f"installed package: {pkg}  ({len(installed)} files)"]

    chosen = None
    for candidate in revs:
        index = upstream_index(repo, candidate)
        if skill in index:
            chosen = (candidate, index[skill])
            break
    if chosen is None:
        lines.append(f"upstream source NOT FOUND for {skill!r} at {revs}")
        return "\n".join(lines)

    found_rev, upath = chosen
    base = upath.rsplit("/", 1)[0]
    upstream = {}
    for candidate in _git(repo, "ls-tree", "-r", "--name-only", found_rev, base).splitlines():
        if candidate.startswith(base + "/") and candidate.endswith(".md"):
            upstream[candidate[len(base) + 1:]] = _git(
                repo, "show", f"{found_rev}:{candidate}"
            )

    lines.append(f"upstream revision: {found_rev}   path: {upath}")
    lines.append(f"upstream files: {len(upstream)}")
    lines.append(
        f"installed-only: {sorted(set(installed) - set(upstream)) or 'none'}"
    )
    lines.append(f"upstream-only: {sorted(set(upstream) - set(installed)) or 'none'}")
    for name in sorted(set(installed) & set(upstream)):
        if installed[name] == upstream[name]:
            continue
        diff = [
            d
            for d in difflib.unified_diff(
                installed[name].split("\n"),
                upstream[name].split("\n"),
                lineterm="",
                n=0,
            )
            if d[:1] in "+-" and not d.startswith(("+++", "---"))
        ]
        lines.append(f"--- {name}: {len(diff)} changed lines")
        for entry in diff[:_DIFF_CAP]:
            lines.append("    " + entry[:140])
        if len(diff) > _DIFF_CAP:
            lines.append(f"    ...(+{len(diff) - _DIFF_CAP} more changed lines)")
    return "\n".join(lines)


def _self_test():
    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)
        repo = base / "repo"
        pkg = repo / "optional-skills" / "demo"
        (pkg / "references").mkdir(parents=True)
        (pkg / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: A demo skill.\n---\n\n"
            "# Demo\n\noriginal line\n",
            encoding="utf-8",
        )
        (pkg / "references" / "a.md").write_text("alpha\n", encoding="utf-8")
        git_env = ["-c", "user.email=t@example.com", "-c", "user.name=t"]
        subprocess.run(["git", "init", "-q", str(repo)], check=True, timeout=_TIMEOUT)
        subprocess.run(
            ["git", "-C", str(repo), "add", "-A"], check=True, timeout=_TIMEOUT
        )
        subprocess.run(
            ["git", "-C", str(repo), *git_env, "commit", "-q", "-m", "init"],
            check=True, timeout=_TIMEOUT,
        )
        subprocess.run(
            ["git", "-C", str(repo), "rm", "-rq", "optional-skills/demo"],
            check=True, timeout=_TIMEOUT,
        )
        subprocess.run(
            ["git", "-C", str(repo), *git_env, "commit", "-q", "-m", "drop"],
            check=True, timeout=_TIMEOUT,
        )
        drop = _git(repo, "rev-parse", "HEAD").strip()

        root = base / "skills"
        inst = root / "mlops" / "demo-renamed"
        (inst / "references").mkdir(parents=True)
        (inst / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: A demo skill.\n---\n\n"
            "# Demo\n\nlocal line\n",
            encoding="utf-8",
        )
        (inst / "references" / "a.md").write_text("alpha\n", encoding="utf-8")
        (inst / "references" / "extra.md").write_text("extra\n", encoding="utf-8")

        local = root / "mlops" / "local-only"
        local.mkdir(parents=True)
        (local / "SKILL.md").write_text(
            "---\nname: local-only-skill\ndescription: A local skill.\n---\n\n# Local\n",
            encoding="utf-8",
        )

        # HEAD no longer holds the package; the drop commit's parent does.
        report = compare(repo, root, "demo-skill", rev="HEAD", drop_rev=drop)
        assert "upstream revision:" in report, report
        assert f"upstream revision: {drop}^" in report, report
        assert "changed lines" in report, report
        assert "installed-only: ['references/extra.md']" in report, report
        assert "upstream-only: none" in report, report

        # An installed package with no upstream source is reported, not guessed.
        missing = compare(repo, root, "local-only-skill", rev="HEAD")
        assert "NOT FOUND" in missing, missing

        # A duplicate installed name is refused rather than silently compared.
        (inst / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: A demo skill.\n---\n\n# Demo\n",
            encoding="utf-8",
        )
        dup = root / "mlops" / "demo-copy"
        dup.mkdir(parents=True)
        (dup / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: A demo skill.\n---\n\n# Demo\n",
            encoding="utf-8",
        )
        try:
            compare(repo, root, "demo-skill", rev="HEAD", drop_rev=drop)
        except SystemExit as exc:
            assert "duplicate installed names" in str(exc), exc
        else:
            raise AssertionError("duplicate installed name was not refused")
    print("SELFTEST OK")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill")
    parser.add_argument("--repo", default="~/.hermes/hermes-agent")
    parser.add_argument("--root", default="~/.hermes/skills")
    parser.add_argument("--rev", default="HEAD")
    parser.add_argument("--drop-rev")
    parser.add_argument("--out")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        _self_test()
        return 0
    if not args.skill:
        parser.error("--skill is required (or use --self-test)")
    report = compare(
        pathlib.Path(args.repo).expanduser(),
        pathlib.Path(args.root).expanduser(),
        args.skill,
        rev=args.rev,
        drop_rev=args.drop_rev,
    )
    if args.out:
        out = pathlib.Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
