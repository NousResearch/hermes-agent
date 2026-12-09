"""The ``plan/plan`` step: base release, version, tags and the variants still to build.

Reads git metadata only: a bare repository under ``$RUNNER_TEMP/meta.git`` fetched without
trees, tags or credentials (the upstream repository is public; fork heads are served through
it), with hooks off and the file transport refused. No file of the PR is checked out. The
registry answer is advisory: a variant whose tag is present is not built; absent or unknown
(an error) is built, and the publish step decides again before any write.
"""
from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

from scripts.ci.docker_preview import actions, base, pr, registry, tags

UPSTREAM_URL = "https://github.com/NousResearch/hermes-agent"
VARIANTS = ("slim", "desktop")
_GIT_TIMEOUT_SECONDS = 600

Runner = Callable[[list[str]], None]


def run_git(argv: list[str]) -> None:
    subprocess.run(argv, check=True, timeout=_GIT_TIMEOUT_SECONDS, env={"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin:/bin"})


def fetch_metadata(run: Runner, meta: Path, head_sha: str) -> None:
    """main, the release tags and ``head_sha`` into the bare repository ``meta``: commits only."""
    run(["git", "init", "--quiet", "--bare", str(meta)])
    run(["git", "-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=never", "-C", str(meta), "fetch", "--quiet",
         "--filter=tree:0", "--no-tags", UPSTREAM_URL, "+refs/heads/main:refs/heads/main", "+refs/tags/v*:refs/tags/v*",
         head_sha])


def variants_to_build(transport: registry.Transport, slim: str, desktop: str) -> list[str]:
    """Each variant whose tag is not known to be present, in the order slim, desktop."""
    missing = []
    for variant, tag in zip(VARIANTS, (slim, desktop), strict=True):
        try:
            present = registry.head_manifest(transport, tag) is not None
        except registry.RegistryError as error:
            print(f"{variant}: the registry could not be read ({error}); building it")
            present = False
        if not present:
            missing.append(variant)
    return missing


def main(env: Mapping[str, str], *, run: Runner = run_git, transport: registry.Transport | None = None) -> int:
    number, head_sha, temp = env.get("PR", ""), env.get("HEAD_SHA", ""), env.get("RUNNER_TEMP", "")
    if pr.PR_PATTERN.fullmatch(number) is None or pr.SHA_PATTERN.fullmatch(head_sha) is None or not temp:
        actions.annotate("error", "Preview plan refused", "PR, HEAD_SHA or RUNNER_TEMP is not valid")
        return 1
    meta = Path(temp) / "meta.git"
    fetch_metadata(run, meta, head_sha)
    try:
        release = base.base_release(meta, head_sha, "main")
        version = base.dev_version_at(meta, head_sha)
    except base.NoReleaseTag:
        actions.annotate("error", "Preview plan refused",
                         f"no release tag reachable from PR #{number}'s merge-base with main")
        return 1
    slim = tags.render(release, int(number), head_sha)
    desktop = tags.require_preview(f"{slim}-desktop").tag
    missing = variants_to_build(transport or registry.https_transport(), slim, desktop)
    actions.write_outputs(env, {
        "base": release,
        "version": version,
        "distance": str(base.distance_at(meta, head_sha)),
        "commit-date": str(base.commit_date(meta, head_sha)),
        "slim-tag": slim,
        "desktop-tag": desktop,
        "variants": json.dumps(missing, separators=(",", ":")),
    })
    print(f"PR #{number} at {head_sha}: base {release}, version {version}, to build: {', '.join(missing) or 'nothing'}")
    return 0
