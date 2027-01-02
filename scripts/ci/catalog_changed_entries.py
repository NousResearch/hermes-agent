#!/usr/bin/env python3
"""List the catalog entry files a plugin or agent catalog PR adds or changes, for the pinned-source gate.

Runs on the ``pull_request`` merge commit: HEAD diffed against its first parent is exactly what
the PR would land. Anything else is refused rather than silently diffing a single commit.

Admission PRs must be data-only: the gate's own enforcement code (the workflow, the validator,
the composite actions, the built hermes) resolves from the PR checkout, so an entry PR that also
touches tooling could neuter the gate vetting it. Contributor email maps are data the gate never
executes; README/policy/CI PRs with no entry change skip this check.

``--catalog agent-catalog`` lists agent entries. An agent whose package lives in this
repository (``bundled/<name>/``) is listed when that package changes too, and is exempt from the
data-only rule: it has no outside source, and the trusted-tier gate asks a named maintainer for it.

Writes ``files`` (newline-separated entry paths, empty when none) to ``$GITHUB_OUTPUT``.
Exit 0 = listed, 1 = not a merge commit or a non-data path in an entry PR, other = git failed.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

_REMOVED_LIST = re.compile(r"/removed\.yaml$")
_EMAILS = "contributors/emails"
_BUNDLED = "agent-catalog/bundled/"  # packages Nous hosts


_GIT_SECONDS = 900


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], stdout=subprocess.PIPE, check=True, timeout=_GIT_SECONDS).stdout


def _git_lines(*args: str) -> list[str]:
    # git quotes unusual path bytes itself (core.quotePath), so its output is ASCII.
    out = _git(*args).decode("utf-8")
    return out.rstrip("\n").split("\n") if out.strip("\n") else []


def changed_entries(catalog: str) -> list[str]:
    # Added + modified + renamed + typechanged entry files only; deletions and removed.yaml have
    # nothing to clone. A rename or file->symlink change that slipped past this list would skip
    # the supply-chain gate.
    changed = _git_lines("diff", "--name-only", "--diff-filter=AMRT", "HEAD^1", "HEAD",
                         "--", f"{catalog}/*.yaml", f"{catalog}/*.yml")
    changed = [path for path in changed if not _REMOVED_LIST.search(path)]
    # The YAML inside a bundled package is not an entry.
    return [path for path in changed if not path.lstrip('"').startswith(_BUNDLED)]


def changed_bundles() -> list[str]:
    """The agent entries whose package under ``bundled/`` changed, deletions included."""
    # -z: git's quoting would hide the directory of a file whose own name is not ASCII.
    changed = _git("diff", "--name-only", "-z", "--no-renames", "HEAD^1", "HEAD", "--", _BUNDLED)
    names = {path.removeprefix(_BUNDLED).split("/")[0]
             for path in changed.decode("utf-8", "replace").split("\0") if path}
    return [entry for name in sorted(names) if os.path.isfile(entry := f"agent-catalog/{name}.yaml")]


def _has_outside_source(entry: str) -> bool:
    """False only for an agent packaged in this repository. A plugin entry always has one."""
    catalog, _, name = entry.rpartition("/")
    return catalog != "agent-catalog" or not os.path.isdir(_BUNDLED + os.path.splitext(name)[0])


def non_data_paths(catalog: str) -> list[str]:
    return [path for path in _git_lines("diff", "--name-only", "HEAD^1", "HEAD")
            if not path.startswith((f"{catalog}/", f"{_EMAILS}/"))]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List the catalog entries a PR changes.")
    parser.add_argument("--catalog", choices=("plugin-catalog", "agent-catalog"), default="plugin-catalog")
    catalog = parser.parse_args(argv).catalog
    merge = subprocess.run(["git", "rev-parse", "-q", "--verify", "HEAD^2"],
                           stdout=subprocess.DEVNULL, check=False, timeout=_GIT_SECONDS)
    if merge.returncode != 0:
        print("::error::expected the pull_request merge commit as HEAD")
        return 1
    try:
        changed = changed_entries(catalog)
        outside = non_data_paths(catalog) if any(map(_has_outside_source, changed)) else []
        if catalog == "agent-catalog":
            changed += [entry for entry in changed_bundles() if entry not in changed]
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    if outside:
        print(f"::error::catalog entry PRs may only touch {catalog}/** and "
              f"{_EMAILS}/**, found:")
        # Filenames are PR-controlled; a newline in one could smuggle a workflow command into
        # the log.
        print(" ".join(outside))
        return 1

    listed = "\n".join(changed)
    print("Changed catalog entries:")
    print(listed or "<none>", flush=True)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8", newline="\n") as output:
        output.write(f"files<<__EOF__\n{listed}\n__EOF__\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
