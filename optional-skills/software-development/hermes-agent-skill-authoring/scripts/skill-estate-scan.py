#!/usr/bin/env python3
"""Scan a Hermes skill estate for over-cap SKILL.md files and per-profile presence.

Usage:
    python3 scripts/skill-estate-scan.py [--profile NAME ...] [--skill NAME]
                                          [--skills-root PATH ...]
                                          [--near N] [--cap N]

Answers two questions at once, which is why it exists:

  1. Which live SKILL.md files are OVER the write cap (default 100,000 chars)?
     A request to trim a scope names a SCOPE, not a skill -- the file that is
     over cap in a sibling profile is often a DIFFERENT skill than the one
     under discussion, and copying a trim into the scope instead of scanning
     it hides that.

  2. For a named skill, which profiles hold a LIVE copy, which hold only an
     ARCHIVED copy, and which hold none? Same name != same file: a sibling may
     be a different generation, or absent entirely.

Prints, per profile: over-cap files, near-cap files, the named skill's status
with its size and headroom, and the profile's live-skill count.

Stdlib only; runs on /usr/bin/python3 (macOS CommandLineTools Python 3.9).
"""

import argparse
import os
import sys

CAP = 100000
HERMES_HOME = os.path.expanduser("~/.hermes")
DEFAULT_PROFILE_ROOT = os.path.join(HERMES_HOME, "skills")
PROFILE_HOME = os.path.join(HERMES_HOME, "profiles")


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def profile_roots(args):
    """Return [(label, skills_root)] for the profiles in scope."""
    roots = []
    if args.skills_root:
        for path in args.skills_root:
            roots.append((os.path.basename(os.path.normpath(path)) or path, path))
        return roots
    if args.profile:
        for name in args.profile:
            if name == "default":
                roots.append(("default", DEFAULT_PROFILE_ROOT))
            else:
                roots.append((name, os.path.join(PROFILE_HOME, name, "skills")))
        return roots
    # No explicit scope: every profile that exists.
    if os.path.isdir(DEFAULT_PROFILE_ROOT):
        roots.append(("default", DEFAULT_PROFILE_ROOT))
    if os.path.isdir(PROFILE_HOME):
        for name in sorted(os.listdir(PROFILE_HOME)):
            path = os.path.join(PROFILE_HOME, name, "skills")
            if os.path.isdir(path):
                roots.append((name, path))
    return roots


def live_skill_files(root):
    """Every non-archived SKILL.md under root."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".archive"]
        if "SKILL.md" in filenames:
            yield os.path.join(dirpath, "SKILL.md")


def archived_skill_dirs(root):
    """Every archived SKILL.md under root, as (dir, path)."""
    archive_root = os.path.join(root, ".archive")
    if not os.path.isdir(archive_root):
        return
    for dirpath, _dirnames, filenames in os.walk(archive_root):
        if "SKILL.md" in filenames:
            yield dirpath, os.path.join(dirpath, "SKILL.md")


def frontmatter_name(path):
    """Read the `name:` field from a SKILL.md frontmatter block."""
    text = read_text(path)
    if not text.startswith("---"):
        return ""
    end = text.find("\n---", 3)
    if end == -1:
        return ""
    for line in text[3:end].split("\n"):
        if line.startswith("name:"):
            value = line.split(":", 1)[1].strip()
            return value.strip("\"'")
    return ""


def report(args):
    cap = args.cap
    near = args.near
    roots = profile_roots(args)
    if not roots:
        print("no profile skill roots found")
        return 0

    total_over = 0
    for label, root in roots:
        if not os.path.isdir(root):
            print(f"== {label}: MISSING ROOT {root}")
            continue

        over = []
        near_cap = []
        count = 0
        for skill_md in live_skill_files(root):
            count += 1
            size = len(read_text(skill_md))
            rel = os.path.relpath(skill_md, root)
            if size > cap:
                over.append((size, rel))
            elif size > cap - near:
                near_cap.append((size, rel))

        print(f"== {label} ({root})")
        print(f"   live skills: {count:d}")
        print(f"   OVER CAP (>{cap:d}): {len(over):d}")
        for size, rel in sorted(over, reverse=True):
            print(f"     {size:7d}  +{size - cap:<6d}  {rel}")
        if near_cap:
            print(f"   near cap (within {near:d}): {len(near_cap):d}")
            for size, rel in sorted(near_cap, reverse=True):
                print(f"     {size:7d}  headroom {cap - size:<6d}  {rel}")
        total_over += len(over)

        if args.skill:
            live = None
            for skill_md in live_skill_files(root):
                name = frontmatter_name(skill_md)
                if name == args.skill or os.path.basename(os.path.dirname(skill_md)) == args.skill:
                    live = skill_md
                    break
            if live:
                size = len(read_text(live))
                print(f"   skill '{args.skill}': LIVE {os.path.relpath(live, root)} ({size:d} chars, headroom {cap - size:+d})")
            else:
                archived = []
                for adir, apath in archived_skill_dirs(root):
                    name = frontmatter_name(apath)
                    if name == args.skill or os.path.basename(adir) == args.skill:
                        archived.append(os.path.relpath(apath, root))
                if archived:
                    print("   skill '{}': ARCHIVED-ONLY {}".format(args.skill, ", ".join(archived)))
                else:
                    print(f"   skill '{args.skill}': ABSENT")
        print()

    print(f"TOTAL over-cap live SKILL.md across scope: {total_over:d}")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="append",
                        help="profile name (default, or a profile under ~/.hermes/profiles)")
    parser.add_argument("--skills-root", action="append",
                        help="explicit skills root, overriding --profile")
    parser.add_argument("--skill", help="report this skill's live/archived/ABSENT status per profile")
    parser.add_argument("--near", type=int, default=3000,
                        help="report live files within N chars of the cap (default 3000)")
    parser.add_argument("--cap", type=int, default=CAP,
                        help="the write cap in chars (default 100000)")
    args = parser.parse_args(argv[1:])
    return report(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
