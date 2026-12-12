"""Sample installed release baselines by creation time, from v1.0.0 on."""
import argparse
import json
import re
import subprocess
from pathlib import Path

# The earliest release an update test starts from. Every release since is in scope;
# the CalVer and 0.x releases before it are out of support, so their legs cost
# runner time and flake budget on upgrades nobody makes any more.
FLOOR_TAG = "v1.0.0"


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True, encoding="utf-8", timeout=120)


def pick_tags(repo: Path, count: int, candidate: str = "") -> list[str]:
    """Sample baselines from the floor up to, never including, ``candidate``.

    ``candidate`` is the tag under test (a claim like ``rc.3-v1.0.2`` or a release
    tag). A baseline must be an older release: one cut before the candidate, on a
    different commit. The candidate's published alias shares its commit, and a
    retry of an older claim would otherwise "update" from a newer release.
    """
    if not 1 <= count <= 10:
        raise ValueError("Tag count must be between one and ten")
    # Enumerate origin's tags without fetching any ref: ls-remote lists refs
    # only. The wire protocol cannot match tighter than a glob, so the
    # version-scheme filter stays here.
    raw = _git(repo, "ls-remote", "--refs", "--tags", "origin", "v*")
    tags = [line.split("\t")[1].removeprefix("refs/tags/") for line in raw.splitlines()]
    tags = [tag for tag in tags if re.fullmatch(r"v\d+\.\d+\.\d+(?:\.\d+)?", tag)]
    if FLOOR_TAG not in tags:
        raise ValueError(f"Floor release {FLOOR_TAG} is not on origin")
    # Creation dates live inside the tag objects, which ls-remote cannot read:
    # date sort keys resolve against the local object store and fail loudly
    # when an object is absent. Fetch exactly the release tags and the
    # candidate -- never the canary and backup refs a full --tags fetch would
    # pull -- so a checkout with no tags at all still gets the same order.
    wanted = sorted({*tags, *([candidate] if candidate else [])})
    _git(repo, "fetch", "--quiet", "--no-tags", "origin", *(f"+refs/tags/{tag}:refs/tags/{tag}" for tag in wanted))
    # Order the just-fetched refs by creation date locally: no second remote
    # query to fail or to diverge from what the fetch stored above. The
    # peeled %(*objectname) is an annotated tag's commit and empty for a
    # lightweight tag, whose %(objectname) is the commit itself.
    raw = _git(repo, "for-each-ref", "--sort=creatordate", "--format=%(refname:short) %(*objectname)%(objectname)",
               *(f"refs/tags/{tag}" for tag in wanted))
    rows = [line.split(" ", 1) for line in raw.splitlines()]
    commit = {name: oid[:40] for name, oid in rows}
    ordered = [name for name, _ in rows]
    if candidate:
        # Cut at the candidate on the full chronology, before the floor: a candidate
        # older than the floor then keeps no baseline rather than newer releases.
        cut = ordered.index(candidate) if candidate in ordered else len(ordered)
        ordered = [tag for tag in ordered[:cut] if commit[tag] != commit[candidate]]
    # Chronology, not version order: CalVer names (v2026.x) compare above v1.0.0.
    ordered = ordered[ordered.index(FLOOR_TAG):] if FLOOR_TAG in ordered else []
    if not ordered:
        raise ValueError(f"No release older than {candidate} since {FLOOR_TAG}")
    if len(ordered) <= count:
        return ordered
    if count == 1:
        return [ordered[-1]]
    return [ordered[(slot * (len(ordered) - 1) * 2 + count - 1) // ((count - 1) * 2)] for slot in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--exclude-ref", default="", help="the candidate tag; only older releases are sampled")
    args = parser.parse_args()
    print(json.dumps(pick_tags(args.repo, args.count, args.exclude_ref)))


if __name__ == "__main__":
    main()
