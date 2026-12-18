#!/usr/bin/env python3
"""Pre-seed the Playwright browsers an OLD install.sh would download, in the leg's own HOME.

Installers before the PM-managed Chromium run ``npx playwright install chromium`` under a 600 s
timeout with stderr discarded. Their Playwright (< 1.60) extracts with extract-zip, which never
returns on Node >= 24.16 and Node 26 (microsoft/playwright#40724, #41000): the zip downloads in
about a second, then every macOS leg from such a tag waited out the full 600 s. OLD's browser
is not what an update leg tests, so this lays the same browsers down first (native unzip) and
OLD's own ``playwright install`` finds them complete and returns.

Playwright itself names what to fetch: ``playwright-core@<OLD's pin> install --dry-run chromium``
prints each browser's install directory and download URLs for this host and HOME. A browser
counts as installed when its directory holds ``INSTALLATION_COMPLETE``, the marker Playwright
writes after its own extraction.

Best effort: on any failure the leg runs exactly as before (OLD downloads its own browser).

Usage: seed_playwright_browsers.py --repo <git dir> --commit <OLD sha> [--npx npx]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

MARKER = "INSTALLATION_COMPLETE"
_URL_KEYS = ("Download url:", "Download fallback")


@dataclass(frozen=True)
class Browser:
    location: Path
    urls: tuple[str, ...]


def parse_dry_run(text: str) -> list[Browser]:
    """Browsers in ``playwright install --dry-run`` output, deduplicated by install location."""
    browsers: dict[Path, list[str]] = {}
    location: Path | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("Install location:"):
            location = Path(line.split(":", 1)[1].strip())
            browsers.setdefault(location, [])
        elif location is not None and line.startswith(_URL_KEYS):
            url = line.split(":", 1)[1].strip()
            if url not in browsers[location]:
                browsers[location].append(url)
    return [Browser(path, tuple(urls)) for path, urls in browsers.items() if urls]


def old_playwright(repo: str, commit: str) -> str | None:
    """OLD's pinned playwright-core, or None when OLD's installer never runs ``playwright install``."""
    def show(path: str) -> str:
        return subprocess.run(["git", "-C", repo, "show", f"{commit}:{path}"],
                              capture_output=True, text=True, check=True).stdout

    if "npx playwright install" not in show("scripts/install.sh"):
        return None
    lock = json.loads(show("package-lock.json"))
    return lock.get("packages", {}).get("node_modules/playwright-core", {}).get("version")


def _download(urls: tuple[str, ...], archive: Path) -> None:
    for url in urls:
        result = subprocess.run(["curl", "-fsSL", "--retry", "4", "--retry-all-errors", "--retry-delay", "3",
                                 "--connect-timeout", "20", "--max-time", "300", "-o", str(archive), url], check=False)
        if result.returncode == 0:
            return
        print(f"  {url}: curl exit {result.returncode}", file=sys.stderr)
    raise RuntimeError(f"every url failed: {', '.join(urls)}")


def _extract(archive: Path, location: Path) -> None:
    # Playwright unpacks the zip's top-level folder into the install directory; ditto keeps the
    # app bundle's symlinks and modes on macOS.
    location.mkdir(parents=True, exist_ok=True)
    command = (["ditto", "-x", "-k", str(archive), str(location)] if sys.platform == "darwin"
               else ["unzip", "-q", "-o", str(archive), "-d", str(location)])
    subprocess.run(command, check=True)


def seed(browsers: list[Browser]) -> None:
    with tempfile.TemporaryDirectory(prefix="pw-seed-") as scratch:
        for browser in browsers:
            if (browser.location / MARKER).is_file():
                print(f"  already present: {browser.location}")
                continue
            archive = Path(scratch) / f"{browser.location.name}.zip"
            _download(browser.urls, archive)
            _extract(archive, browser.location)
            (browser.location / MARKER).touch()
            print(f"  seeded {browser.location}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--npx", default="npx")
    args = parser.parse_args()
    try:
        version = old_playwright(args.repo, args.commit)
        if not version:
            print("OLD's installer does not run playwright install; nothing to seed")
            return 0
        dry_run = subprocess.run([args.npx, "-y", f"playwright-core@{version}", "install", "--dry-run", "chromium"],
                                 capture_output=True, text=True, timeout=300, check=True,
                                 env={**os.environ, "npm_config_update_notifier": "false"})
        browsers = parse_dry_run(dry_run.stdout)
        if not browsers:
            raise RuntimeError(f"playwright-core@{version} --dry-run listed no browsers:\n{dry_run.stdout}")
        print(f"seeding playwright-core@{version} browsers for OLD's installer:")
        seed(browsers)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"::warning::Playwright browser seed skipped; OLD's installer downloads its own: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
