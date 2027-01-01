"""Mirror the docs catalog feeds released clients fetch to the public R2 origin.

The Deploy Site workflow builds and validates the catalog feeds (``FEEDS``) for GitHub Pages; this
uploads the same bytes to ``api/<name>`` in the release bucket (served by CDN77 at
CLOUDFLARE_R2_PUBLIC_URL). The workflow then purges what the run changed, as the release
workflows do: ``python -m scripts.releases.cdn77 purge --since <run creation>``.

    python -m scripts.releases.catalog_feeds publish --dir <catalogs dir>

Env: the usual CLOUDFLARE_R2_* set (see scripts/releases/r2.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.releases import r2

FEEDS = ("model-catalog.json", "plugin-catalog.json", "skills-index.json", "plugins.json",
         "plugin-stars.json", "revoked-skills.json", "agent-catalog.json", "agents.json")


def feed_keys() -> list[str]:
    return [r2.CATALOG_PREFIX + name for name in FEEDS]


def publish(directory: Path) -> list[str]:
    """Upload every feed in ``directory``; returns the keys written.

    All feeds are checked before the first upload, so a broken build replaces neither."""
    files = [directory / name for name in FEEDS]
    for file in files:
        # Released clients parse these; a truncated or missing feed must not reach the origin.
        json.loads(file.read_bytes())
    creds, base, bucket = r2.credentials()
    now = r2.amz_timestamp()
    for key, file in zip(feed_keys(), files):
        r2.put_object(creds, base, bucket, key, str(file), now, "application/json")
    return feed_keys()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="scripts.releases.catalog_feeds",
                                     description=(__doc__ or "").split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("publish", help="upload the catalog feeds to R2")
    cmd.add_argument("--dir", required=True, type=Path, help="directory holding the built feeds")
    args = parser.parse_args(argv)
    publish(args.dir)


if __name__ == "__main__":
    main()
