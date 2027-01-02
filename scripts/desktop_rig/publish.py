"""``publish``: shots to a public gist, raw URLs verified, a main|head table, optionally into a PR body.

Gists reject binary files through the API, so PNGs go in over the gist's git remote; the table
links each file's commit-pinned ``raw_url`` (it never changes under a later push).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

from scripts.desktop_rig.rig import Run
from scripts.desktop_rig.shoot import LATEST

BEGIN, END = "<!-- desktop-rig:shots -->", "<!-- /desktop-rig:shots -->"
INFOGRAPHIC = "## Infographic"


def _sh(*argv: str, cwd: Path | None = None) -> str:
    return subprocess.run(argv, cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8",
                          timeout=600).stdout.strip()


def _create_gist(run: Run) -> str:
    readme = run.dir / "gist-README.md"
    readme.write_text(f"Desktop screenshots from desktop-rig run `{run.id}`.\n", encoding="utf-8")
    url = _sh("gh", "gist", "create", "--public", "-d", f"desktop-rig shots ({run.id})", str(readme)).splitlines()[-1]
    return url.rstrip("/").rsplit("/", 1)[-1]


def _push_files(run: Run, gist_id: str, files: list[Path]) -> None:
    clone = run.dir / f"gist-{gist_id}"
    if not clone.exists():
        _sh("git", "clone", "--quiet", f"https://gist.github.com/{gist_id}.git", str(clone))
    for png in files:
        shutil.copy2(png, clone / png.name)
    _sh("git", "add", "--all", cwd=clone)
    if _sh("git", "status", "--porcelain", cwd=clone):
        _sh("git", "commit", "--quiet", "-m", f"desktop-rig {run.id}", cwd=clone)
    # Unconditional: a commit whose push failed last time must still reach the gist.
    _sh("git", "push", "--quiet", "origin", "HEAD", cwd=clone)


def _raw_urls(gist_id: str, names: list[str]) -> dict[str, str]:
    files = json.loads(_sh("gh", "api", f"gists/{gist_id}"))["files"]
    urls = {name: files[name]["raw_url"] for name in names if name in files}
    missing = sorted(set(names) - set(urls))
    if missing:
        raise SystemExit(f"gist {gist_id} lacks {missing} after the push")
    for url in urls.values():
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-15"}), timeout=30) as resp:
            if resp.status not in (200, 206):
                raise SystemExit(f"{url} answered {resp.status}")
    return urls


def table(urls: dict[str, str], legs: list[str]) -> str:
    """One row per shot name, one column per leg (``<leg>-<name>.png``)."""
    names = sorted({name[len(leg) + 1:].removesuffix(".png") for name in urls for leg in legs if name.startswith(f"{leg}-")})
    lines = [f"| shot | {' | '.join(legs)} |", "|---" * (len(legs) + 1) + "|"]
    for name in names:
        cells = [f"![{leg} {name}]({urls[f'{leg}-{name}.png']})" if f"{leg}-{name}.png" in urls else "—" for leg in legs]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(lines)


def merged_body(original: str, block: str) -> str:
    section = f"{BEGIN}\n{block}\n{END}"
    if BEGIN in original and END in original:
        head, rest = original.split(BEGIN, 1)
        body = head + section + rest.split(END, 1)[1]
    else:
        body = original.rstrip() + "\n\n" + section + "\n"
    if INFOGRAPHIC in original and INFOGRAPHIC not in body:
        raise SystemExit(f"refusing: the edited body would drop the '{INFOGRAPHIC}' section")
    return body


def apply_to_pr(run: Run, pr: str, block: str) -> None:
    original = _sh("gh", "pr", "view", pr, "--json", "body", "-q", ".body")
    body_file = run.dir / f"pr-{pr}-body.md"
    (run.dir / f"pr-{pr}-body.orig.md").write_text(original, encoding="utf-8")
    body_file.write_text(merged_body(original, block), encoding="utf-8")
    _sh("gh", "pr", "edit", pr, "--body-file", str(body_file))


def publish(run: Run, gist_id: str | None, legs: list[str], pr: str | None) -> dict:
    latest = run.dir / "shots" / LATEST
    if not latest.exists():
        raise SystemExit(f"no completed `shoot` attempt under {latest.parent}; run `shoot` first")
    files = [Path(path) for path in json.loads(latest.read_text(encoding="utf-8-sig"))["shots"]]
    if not files:
        raise SystemExit(f"the last `shoot` ({latest}) took no shots")
    gist_id = gist_id or _create_gist(run)
    _push_files(run, gist_id, files)
    urls = _raw_urls(gist_id, [f.name for f in files])
    block = table(urls, legs)
    if pr:
        apply_to_pr(run, pr, block)
    return {"gist": f"https://gist.github.com/{gist_id}", "urls": urls, "markdown": block, "pr_updated": pr}
