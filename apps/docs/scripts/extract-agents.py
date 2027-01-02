#!/usr/bin/env python3
"""Build the Marketplace agent feeds from agent-catalog/*.yaml, without network access.

agents.json is the camelCase page model, agents-meta.json its counts, and
agent-catalog.json the validated snake_case previews and removal list for installed clients.
A missing catalog produces empty feeds, not a failed docs build.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from scripts import agent_catalog_manifest, validate_agent_catalog as schema

DEFAULT_CATALOG_DIR = REPO_ROOT / "agent-catalog"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "apps" / "docs" / "public" / "api"


def _log(msg: str) -> None:
    print(f"[extract-agents] {msg}", file=sys.stderr)


def maintainer_slug(maintainer: str) -> str:
    """Use the same Marketplace author URL segment as the plugin feed."""
    return (
        re.sub(r"[^a-z0-9._-]+", "-", maintainer.strip().lower()).strip("-")
        or "unknown"
    )


def load_git_dates(catalog_dir: Path) -> dict[str, dict[str, str]]:
    """Walk committer dates newest first; a shallow clone cannot give reliable dates."""
    if not catalog_dir.is_dir():
        return {}
    # A partial checkout must not try to acquire missing blobs for rename detection.
    env = {**os.environ, "GIT_NO_LAZY_FETCH": "1"}
    try:
        shallow = subprocess.run(
            ["git", "rev-parse", "--is-shallow-repository"],
            cwd=catalog_dir,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        if shallow.stdout.strip() == "true":
            return {}
        log = subprocess.run(
            [
                "git",
                "log",
                "--format=%x00%cI",
                "--name-status",
                "--relative",
                "-M",
                "--",
                ".",
            ],
            cwd=catalog_dir,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        _log(f"git history unavailable, skipping addedAt/updatedAt ({exc})")
        return {}

    dates: dict[str, dict[str, str]] = {}
    aliases: dict[str, str] = {}
    when = ""
    for line in log.stdout.splitlines():
        if line.startswith("\x00"):
            when = line[1:].strip()
            continue
        parts = line.split("\t")
        if len(parts) < 2 or not when:
            continue
        # A thin listing needn't change when its skills, jobs or manifest change.
        bundle = re.fullmatch(r"bundled/([a-z0-9_-]+)/.+", parts[-1])
        if bundle:
            listing = bundle[1] + ".yaml"
            name = aliases.get(listing, listing)
            dates.setdefault(name, {"addedAt": when, "updatedAt": when})
            continue
        if "/" in parts[-1] or not parts[-1].endswith(".yaml"):
            continue
        name = aliases.get(parts[-1], parts[-1])
        if parts[0].startswith("R") and len(parts) == 3:
            aliases[parts[1]] = name
        dates.setdefault(name, {"addedAt": when, "updatedAt": when})["addedAt"] = when
    return dates


def load_featured(curation_file: Path | None = None) -> list[str]:
    path = (
        curation_file or REPO_ROOT / "apps" / "shared" / "src" / "catalog-curation.json"
    )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    featured = data.get("featured") if isinstance(data, dict) else None
    picks = featured.get("agents") if isinstance(featured, dict) else None
    return [p for p in picks if isinstance(p, str)] if isinstance(picks, list) else []


def _read_mapping(path: Path) -> dict | None:
    try:
        raw = schema.load_yaml(path)
        if not isinstance(raw, dict):
            _log(f"skipping {path.name}: not a mapping")
            return None
        # Unrecognized YAML values must not break serialization of the entire live feed.
        json.dumps(raw, allow_nan=False)
        return raw
    except (OSError, RecursionError, TypeError, ValueError) as exc:
        _log(f"skipping {path.name}: unreadable YAML ({exc})")
        return None


load_removed = schema.load_removed


def load_raw_entries(catalog_dir: Path) -> list[dict]:
    """Skip malformed entries in both feeds, preserving the loader's snake_case schema."""
    entries = []
    for path in sorted(catalog_dir.glob("*.yaml")):
        if path.name == "removed.yaml":
            continue
        raw = _read_mapping(path)
        if raw is None:
            continue
        # A bad cosmetic field shouldn't take an otherwise installable agent off the site.
        for key, message in schema.cosmetic_errors(raw).items():
            _log(f"{path.name}: dropping invalid {key} ({message})")
            del raw[key]
        preview, errors, _ = schema.resolve_entry(raw, path)
        if errors:
            _log(f"skipping {path.name}: {'; '.join(errors)}")
            continue
        entries.append(preview)
    return entries


def _copy_avatar(catalog_dir: Path, output_dir: Path, name: str) -> str:
    source = catalog_dir / "bundled" / name / "avatar.webp"
    if not source.is_file():
        return ""
    dest = output_dir / "agent-art" / f"{name}.webp"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    return f"/docs/api/agent-art/{name}.webp"


def _playbooks(bundle: Path) -> list[dict]:
    """Read only the frontmatter, in stable skill-directory order."""
    playbooks = []
    for path in sorted((bundle / "skills").glob("*/SKILL.md")):
        try:
            fields = agent_catalog_manifest.skill_metadata(path)
        except (OSError, ValueError) as exc:
            _log(f"skipping {path}: unreadable skill frontmatter ({exc})")
            continue
        name = fields.get("name") if isinstance(fields, dict) else None
        if not isinstance(name, str) or not schema.NAME_RE.match(name):
            _log(f"skipping {path}: invalid playbook name")
            continue
        playbook = {"name": name}
        if isinstance(fields.get("description"), str):
            playbook["description"] = fields["description"]
        playbooks.append(playbook)
    return playbooks


def _enrich_bundle(bundle: Path, raw: dict) -> dict:
    """Fill omissions on a page-only copy. Explicit empty lists override the bundle."""
    manifest = _read_mapping(bundle / "agent.yaml") or {}
    keys = ("job", "not_my_job", "connectors", "plugins", "mcp_servers", "env_requires")
    entry = {key: manifest[key] for key in keys if key in manifest}
    entry.update(raw)
    if "playbooks" not in raw:
        entry["playbooks"] = _playbooks(bundle)
    if "routines" not in raw:
        # A bundled prompt is for the scheduler, not the public listing.
        public = ("id", "name", "schedule", "description", "deliver")
        entry["routines"] = [
            {key: routine[key] for key in public if key in routine}
            for routine in manifest.get("routines", [])
        ]
    return entry


def load_catalog_entries(
    catalog_dir: Path,
    dates: dict[str, dict[str, str]] | None = None,
    *,
    raw_entries: list[dict] | None = None,
    output_dir: Path | None = None,
) -> list[dict]:
    """Build page entries, optionally copying bundled artwork into the export."""
    if raw_entries is None:
        raw_entries = load_raw_entries(catalog_dir)
    featured = {name: rank for rank, name in enumerate(load_featured(), 1)}
    entries = []
    for raw in raw_entries:
        name = raw["name"]
        sha = raw.get("sha", "")
        bundled = raw.get("bundled", False)
        bundle = catalog_dir / "bundled" / name
        if bundled and (bundle / "agent.yaml").is_file():
            raw = _enrich_bundle(bundle, raw)
        history = (dates or {}).get(f"{name}.yaml", {})
        entry = {
            "name": name,
            "title": raw["title"],
            "description": raw["description"],
            "instructions": raw.get("instructions", ""),
            "job": raw.get("job", ""),
            "notMyJob": raw.get("not_my_job", ""),
            "tier": raw["tier"],
            "category": raw["category"],
            "maintainer": raw["maintainer"],
            "maintainerSlug": maintainer_slug(raw["maintainer"]),
            "repo": raw.get("repo", ""),
            "sha": sha,
            "shaShort": sha[:7],
            "subdir": raw.get("subdir", ""),
            "bundled": bundled,
            "version": raw.get("version", ""),
            "requiresHermes": raw.get("requires_hermes", ""),
            "docsUrl": raw.get("docs_url", ""),
            "image": raw.get("image", ""),
            "avatarPath": _copy_avatar(catalog_dir, output_dir, name)
            if bundled and output_dir
            else "",
            "toolsets": raw["toolsets"],
            "connectors": raw.get("connectors", []),
            "plugins": raw.get("plugins", []),
            "mcpServers": raw.get("mcp_servers", []),
            "envRequires": raw.get("env_requires", []),
            "playbooks": raw.get("playbooks", []),
            "routines": raw.get("routines", []),
            "starters": raw.get("starters", []),
            "tags": raw.get("tags", []),
            "pack": raw.get("pack", ""),
            "featured": featured.get(name),
            "addedAt": history.get("addedAt"),
            "updatedAt": history.get("updatedAt"),
        }
        if raw.get("manifest_version", 1) != 1:
            entry["manifestVersion"] = raw["manifest_version"]
        entries.append(entry)
    return entries


def main(
    catalog_dir: Path = DEFAULT_CATALOG_DIR, output_dir: Path = DEFAULT_OUTPUT_DIR
) -> int:
    if not catalog_dir.is_dir():
        _log(
            f"agent-catalog directory not found at {catalog_dir}; emitting empty catalog"
        )
    try:
        removed = load_removed(catalog_dir)
    except (OSError, ValueError) as exc:
        _log(f"cannot publish with an invalid removal list: {exc}")
        return 1
    raw = load_raw_entries(catalog_dir)
    entries = load_catalog_entries(
        catalog_dir, load_git_dates(catalog_dir), raw_entries=raw, output_dir=output_dir
    )
    by_tier = Counter(e["tier"] for e in entries)
    by_category = Counter(e["category"] for e in entries)
    meta = {
        "generatedAt": datetime.now(UTC).isoformat(),
        "total": len(entries),
        "byTier": {tier: by_tier[tier] for tier in schema.CATALOG_TIERS},
        "byCategory": {
            c: by_category[c] for c in schema.CATALOG_CATEGORIES if by_category[c]
        },
        "removedCount": len(removed),
    }
    live = {"generated_at": meta["generatedAt"], "entries": raw, "removed": removed}
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in (
        ("agents.json", entries),
        ("agents-meta.json", meta),
        ("agent-catalog.json", live),
    ):
        with (output_dir / filename).open("w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"), ensure_ascii=False)
    print(
        f"Extracted {len(entries)} agent catalog entries ({len(removed)} removed) to {output_dir / 'agents.json'}"
    )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-dir", type=Path, default=DEFAULT_CATALOG_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    sys.exit(main(catalog_dir=args.catalog_dir, output_dir=args.output_dir))
