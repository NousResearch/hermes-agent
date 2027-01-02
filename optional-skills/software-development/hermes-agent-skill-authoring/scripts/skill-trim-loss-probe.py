#!/usr/bin/env python3
"""Report distinctive tokens a SKILL.md trim dropped.

Scans every line the trim removed for the tokens it carried -- a backticked
code span, a compound identifier, an absolute path -- and probes each against
the skill's CURRENT pool (SKILL.md plus every text file under references/ and
scripts/). A token found nowhere in the pool is a CANDIDATE loss: prose
noise, or the only place a function name, a threshold, a tag shape or a file
path was written down.

A hand-written list of claims to preserve covers the claims you THOUGHT of.
The ones you did not think of are exactly the ones a trim drops silently.

Usage:
    python3 scripts/skill-trim-loss-probe.py <skill-dir> --baseline <pre-trim SKILL.md>

Stdlib only; runs on /usr/bin/python3 (macOS CommandLineTools Python 3.9).
"""

import argparse
import os
import re
import sys

BACKTICK = re.compile(r"`([^`\n]+)`")
COMPOUND = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:[._/+-][A-Za-z0-9_./+-]*)+")
ABSPATH = re.compile(r"/(?:Users|home|opt|tmp|private|var)/[^\s`\"')]*")

TEXT_SUFFIXES = (".md", ".sh", ".py", ".txt", ".json", ".yaml", ".yml", ".cfg", ".toml")

# Prose that survives a trim as ordinary English: a hyphen or a dot alone
# does not make a word an identifier.
STOPWORDS = frozenset(
    """
    re-checks re-check e.g i.e etc
    """.split()
)


def candidate_tokens(text):
    """Return {token: first line carrying it} for the distinctive tokens in text."""
    found = {}
    for line in text.split("\n"):
        tokens = []
        tokens.extend(m.group(1) for m in BACKTICK.finditer(line))
        tokens.extend(m.group(0) for m in COMPOUND.finditer(line))
        tokens.extend(m.group(0) for m in ABSPATH.finditer(line))
        for tok in tokens:
            tok = tok.strip().rstrip(".,;:)")
            if len(tok) < 5:
                continue
            if tok.lower() in STOPWORDS:
                continue
            if not tok.startswith("/"):
                marked = any(c in tok for c in "_./+-") or any(c.isdigit() for c in tok)
                if not marked:
                    continue
            found.setdefault(tok, line)
    return found


def read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


def collect_pool(skill_dir):
    """Return the concatenated text of every readable text file in the skill."""
    chunks = []
    for dirpath, dirnames, filenames in os.walk(skill_dir):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            if name.endswith(TEXT_SUFFIXES):
                body = read_text(os.path.join(dirpath, name))
                if body:
                    chunks.append(body)
    return "\n".join(chunks)


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def main(argv):
    parser = argparse.ArgumentParser(description="Probe a SKILL.md trim for dropped tokens.")
    parser.add_argument("skill_dir", help="the skill directory that was trimmed")
    parser.add_argument("--baseline", required=True, help="path to the pre-trim SKILL.md")
    args = parser.parse_args(argv)

    skill_md = os.path.join(args.skill_dir, "SKILL.md")
    current = read_text(skill_md)
    baseline = read_text(args.baseline)
    if not current:
        sys.stderr.write(f"no readable SKILL.md at {skill_md}\n")
        return 2
    if not baseline:
        sys.stderr.write(f"no readable baseline at {args.baseline}\n")
        return 2

    current_lines = set(current.split("\n"))
    removed = [l for l in baseline.split("\n") if l.strip() and l not in current_lines]
    pool = collect_pool(args.skill_dir)
    norm_pool = normalize(pool)

    dropped, variants = [], []
    for tok, line in sorted(candidate_tokens("\n".join(removed)).items()):
        if tok in pool:
            continue
        norm = normalize(tok)
        if norm and norm in norm_pool:
            variants.append((tok, line))
        else:
            dropped.append((tok, line))

    print(f"removed lines:  {len(removed):d}")
    print(f"pool size:      {len(pool):d} chars across {args.skill_dir}")
    print(f"candidates:     {len(dropped):d}")
    print(f"variants:       {len(variants):d}")

    if variants:
        print("\nSURVIVES IN ANOTHER FORM -- confirm the claim itself survived:")
        for tok, line in variants:
            print(f"  {tok}")
            print(f"      was in: {line.strip()[:160]}")

    if dropped:
        print("\nNOT FOUND ANYWHERE -- each is either prose noise or a real loss:")
        for tok, line in dropped:
            print(f"  {tok}")
            print(f"      was in: {line.strip()[:160]}")
        print("\nCLASSIFY EACH CANDIDATE before counting it as a loss.")
    else:
        print("\nno candidate losses.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
