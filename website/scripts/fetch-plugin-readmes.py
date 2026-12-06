#!/usr/bin/env python3
"""Probe whether each subdir catalog entry's README exists at its pin, scheduled-run only.

Writes ``website/static/api/plugin-readmes.json``::

    {"fetched_at": "<ISO-8601 UTC>", "entries": {
        "owner/repo@<40-hex sha>|<subdir>": {"subdir_readme": 200 | 404,
                                             "root_readme": 200 | 404 | null}, ...}}

``extract-plugins.py`` reads this cache to resolve ``readmeUrl``: a subdir README that 404s
at the pin falls back to the repo-root README when the cache says that one is 200. The root
is only probed when the subdir README 404s (``null`` = never needed), so this stays a handful
of HEAD requests per affected entry instead of two per catalog entry.

Rate-limit discipline follows fetch-plugin-stars.py: GitHub is only ever consulted from the
scheduled ``skills-index.yml`` run (``--probe``). Docs deploys run without ``--probe`` and
NEVER probe: they reuse the scheduled artifact, else the live site's copy (one CDN GET), else
whatever is on disk, else an empty cache (extract-plugins.py then emits today's subdir URLs).

The cache key contains the immutable pinned sha, so a stored 200/404 can never go stale — a
re-pin is a new key that simply misses until the next scheduled probe, and the cache only
grows (previous keys are kept even when an entry leaves the catalog). Any probe failure keeps
the previous row for that key instead of regressing a known answer, and a wholly failed probe
keeps the previous cache and its ``fetched_at`` untouched.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, UTC
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Run as `python website/scripts/fetch-plugin-readmes.py`, so sys.path[0] is this directory and the
# repo-root `hermes_yaml` shim is not importable without this (same trap as fetch-plugin-stars.py).
sys.path.insert(0, str(REPO_ROOT))
import hermes_yaml as yaml

DEFAULT_CATALOG_DIR = REPO_ROOT / "plugin-catalog"
DEFAULT_OUTPUT = REPO_ROOT / "website" / "static" / "api" / "plugin-readmes.json"
LIVE_URL = "https://hermes-agent.nousresearch.com/docs/api/plugin-readmes.json"
# Keep in sync with extract-plugins.py's _FORGE_REPO_RE / readme_url (separate scripts, run standalone).
_FORGE_REPO_RE = re.compile(r"^https://(github\.com|gitlab\.com)/([^/\s]+)/([^/\s#?]+?)(?:\.git)?/?$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_WORKERS = 8


def _log(msg: str) -> None:
    print(f"[fetch-plugin-readmes] {msg}", file=sys.stderr)


def _readme_urls(repo: str, sha: str, subdir: str) -> tuple[str, str] | None:
    """``(subdir_url, root_url)`` at the pin for GitHub/GitLab repos; None for other forges."""
    m = _FORGE_REPO_RE.match(repo)
    if not m:
        return None
    host, owner, name = m.groups()
    subdir = subdir.strip("/")
    if host == "github.com":
        return (f"https://raw.githubusercontent.com/{owner}/{name}/{sha}/{subdir}/README.md",
                f"https://raw.githubusercontent.com/{owner}/{name}/{sha}/README.md")
    return (f"https://gitlab.com/{owner}/{name}/-/raw/{sha}/{subdir}/README.md",
            f"https://gitlab.com/{owner}/{name}/-/raw/{sha}/README.md")


def _cache_key(repo: str, sha: str, subdir: str) -> str | None:
    """``owner/repo@<sha>|<subdir>`` — extract-plugins.py's readme_cache_key (keep in sync)."""
    m = _FORGE_REPO_RE.match(repo)
    if not m:
        return None
    _host, owner, name = m.groups()
    return f"{owner}/{name}@{sha}|{subdir.strip('/')}"


def catalog_targets(catalog_dir: Path) -> list[tuple[str, str, str]]:
    """``(key, subdir_url, root_url)`` per probed entry: subdir set, ``readme`` not opted out.

    Entries without a subdir have no fallback question to answer (their README is the root
    one), and ``readme: false`` entries render no pane, so neither is probed.
    """
    targets: dict[str, tuple[str, str, str]] = {}
    for path in sorted(catalog_dir.glob("*.yaml")):
        if path.name == "removed.yaml":
            continue
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (yaml.YAMLError, OSError):
            continue
        if not isinstance(raw, dict) or raw.get("readme") is False:
            continue
        repo = str(raw.get("repo") or "").strip()
        sha = str(raw.get("sha") or "").strip().lower()
        subdir = str(raw.get("subdir") or "").strip()
        if not subdir or not _SHA_RE.match(sha):
            continue
        urls = _readme_urls(repo, sha, subdir)
        key = _cache_key(repo, sha, subdir)
        if urls and key:
            targets[key] = (key, urls[0], urls[1])
    return [targets[key] for key in sorted(targets)]


def _http_json(url: str, timeout: float = 15.0):
    req = urllib.request.Request(url, headers={"User-Agent": "hermes-agent-docs"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _valid_entries(raw) -> dict[str, dict]:
    """Normalize a cached ``entries`` mapping; malformed rows are dropped, never fatal."""
    entries: dict[str, dict] = {}
    if not isinstance(raw, dict):
        return entries
    for key, probe in raw.items():
        if not isinstance(probe, dict):
            continue
        row = {}
        for field in ("subdir_readme", "root_readme"):
            value = probe.get(field)
            row[field] = value if isinstance(value, int) and not isinstance(value, bool) else None
        entries[str(key)] = row
    return entries


def load_previous(output: Path, live_url: str | None) -> dict:
    """Newest of {live site copy, on-disk copy}; ``{}`` when neither exists."""
    candidates: list[dict] = []
    if live_url:
        try:
            data = _http_json(live_url)
            if isinstance(data, dict) and isinstance(data.get("entries"), dict):
                candidates.append(data)
        except (urllib.error.URLError, OSError, ValueError) as e:
            _log(f"live cache unavailable ({e}); continuing without it")
    if output.is_file():
        try:
            data = json.loads(output.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), dict):
                candidates.append(data)
        except (OSError, ValueError):
            pass
    return max(candidates, key=lambda d: str(d.get("fetched_at") or ""), default={})


def _head_status(url: str, timeout: float = 15.0) -> int | None:
    """HTTP status of a HEAD request; 404 is an answer, anything else inconclusive is None."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "hermes-agent-docs"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code if e.code == 404 else None
    except (urllib.error.URLError, OSError):
        return None


def _probe_target(target: tuple[str, str, str]) -> tuple[str, dict]:
    key, subdir_url, root_url = target
    subdir_status = _head_status(subdir_url)
    if subdir_status == 200:
        return key, {"subdir_readme": 200, "root_readme": None}
    if subdir_status == 404:
        return key, {"subdir_readme": 404, "root_readme": _head_status(root_url)}
    return key, {"subdir_readme": None, "root_readme": None}


def _definitive(row: dict) -> bool:
    """A row extract-plugins.py can act on: subdir known, and root known when it matters."""
    if row.get("subdir_readme") not in (200, 404):
        return False
    return row["subdir_readme"] == 200 or row.get("root_readme") in (200, 404)


def probe_readmes(targets: list[tuple[str, str, str]], previous: dict[str, dict],
                  workers: int = _WORKERS) -> tuple[dict[str, dict], bool]:
    """HEAD-probe every target -> ``(entries, probed_anything_definitive)``.

    Previous rows are the floor: a key whose fresh probe is inconclusive keeps its previous
    row, and keys no longer in the catalog are retained (immutable-sha keys never go stale,
    so the cache only grows).
    """
    merged = dict(previous)
    if not targets:
        return merged, True
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        probed_rows = list(pool.map(_probe_target, targets))
    probed = False
    for key, row in probed_rows:
        if _definitive(row):
            merged[key] = row
            probed = True
        elif key not in merged:
            merged[key] = row  # partial answer; extract-plugins.py fail-opens on non-200s
    return merged, probed


def main(catalog_dir: Path = DEFAULT_CATALOG_DIR, output: Path = DEFAULT_OUTPUT,
         probe: bool = False, live_url: str | None = LIVE_URL, workers: int = _WORKERS) -> int:
    previous = load_previous(output, live_url)
    prev_entries = _valid_entries(previous.get("entries"))
    output.parent.mkdir(parents=True, exist_ok=True)

    if not probe:
        output.write_text(json.dumps(previous or {"fetched_at": None, "entries": {}},
                                     separators=(",", ":"), sort_keys=True), encoding="utf-8")
        print(f"Reused plugin README cache from {previous.get('fetched_at')} "
              f"({len(prev_entries)} entries, no GitHub probes)")
        return 0

    targets = catalog_targets(catalog_dir)
    entries, probed = probe_readmes(targets, prev_entries, workers=workers)
    fetched_at = datetime.now(UTC).isoformat() if probed else previous.get("fetched_at")
    output.write_text(json.dumps({"fetched_at": fetched_at, "entries": entries},
                                 separators=(",", ":"), sort_keys=True), encoding="utf-8")
    if not probed:
        print(f"::warning::plugin README probe failed; reused {len(prev_entries)} cached entries "
              f"from {fetched_at}, {len(targets)} catalog entries unprobed")
        print(f"Probe failed; wrote {len(prev_entries)} cached entries (as of {fetched_at}) to {output}")
        return 0
    fallbacks = sum(1 for row in entries.values()
                    if row.get("subdir_readme") == 404 and row.get("root_readme") == 200)
    print(f"Probed {len(targets)} subdir entries, wrote {len(entries)} cache entries "
          f"({fallbacks} root-README fallbacks) to {output}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-dir", type=Path, default=DEFAULT_CATALOG_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--probe", action="store_true",
                        help="HEAD-probe GitHub/GitLab raw READMEs; only the scheduled skills-index run does this")
    parser.add_argument("--no-live", action="store_true", help="do not consult the live site's cache")
    parser.add_argument("--workers", type=int, default=_WORKERS, help="HEAD thread pool size")
    args = parser.parse_args()
    sys.exit(main(catalog_dir=args.catalog_dir, output=args.output, probe=args.probe,
                  live_url=None if args.no_live else LIVE_URL, workers=args.workers))
