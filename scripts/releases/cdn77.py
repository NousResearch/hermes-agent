"""Purge the CDN77 cache for the public R2 objects a release run wrote.

The public download origin (CLOUDFLARE_R2_PUBLIC_URL) is CDN77 in front of the R2 bucket, so a
mutable object (feeds, channel heads and aliases, downloads pages, APT indexes) keeps being served
stale after a release overwrites it. R2 is the source of truth for *what changed*: every object
the run wrote has a LastModified at or after the run's creation, whichever job wrote it
(``put_object``, server-side ``copy_object``, the sequencer, a re-run attempt). The purge lists
``releases/`` and purges those objects' URL paths, so it needs no per-job bookkeeping and a quiet
run (nothing published) purges nothing.

Immutable and private objects (``r2.cache_control_for``) are never overwritten, so a CDN copy of
them cannot be stale and they are not purged.

    python -m scripts.releases.cdn77 purge --since <ISO-8601 run creation> [--dry-run]
    python -m scripts.releases.cdn77 purge-keys [--dry-run] KEY...
    python -m scripts.releases.cdn77 prefetch --tag <archive ref> FILE...

``purge-keys`` purges exactly the named keys, for a job that overwrites a known set of objects
outside ``releases/`` (deploy-site.yml's ``catalogs/`` feeds).

``prefetch`` asks CDN77 to pull freshly staged immutable objects into its cache, so the first
runner that downloads them (the arm64 acceptance leg on a slow link) never waits on a cold
origin fill. It is best-effort: any failure warns and exits 0.

Env: CDN77_API_TOKEN (secret) and CDN77_CDN_ID (the CDN Resource id) select the resource; with
either unset the command warns and exits 0, so an unprovisioned environment does not fail a
release. The R2 credentials are the usual CLOUDFLARE_R2_* set.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from datetime import datetime, UTC
from urllib.parse import urlparse

from scripts.releases import r2

API = "https://api.cdn77.com/v3"
# CDN77 accepts 2000 paths per purge request and 20 requests per 5 minutes per account.
MAX_PATHS = 2000
_RETRYABLE = frozenset({429, 500, 502, 503, 504})
_ATTEMPTS = 3
# Everything a release writes to the public origin lives under this prefix.
PREFIX = "releases/"


def parse_since(value: str) -> int:
    """Epoch seconds of an ISO-8601 timestamp (``Z`` or an offset; naive means UTC)."""
    moment = datetime.fromisoformat(value)
    return int((moment if moment.tzinfo else moment.replace(tzinfo=UTC)).timestamp())


def _never_overwritten(key: str) -> bool:
    control = r2.cache_control_for(key) or ""
    return "immutable" in control or "private" in control


def updated_keys(listing: dict, since: int) -> list[str]:
    """Keys written at or after ``since`` that a CDN may hold an older copy of."""
    modified = listing["lastModified"]
    return sorted(
        key for key in listing["keys"]
        if modified.get(key, 0) >= since and not _never_overwritten(key)
    )


def url_paths(keys: list[str], public_base: str) -> list[str]:
    """The request path CDN77 caches each key under: the public URL minus its origin."""
    return [urlparse(r2.public_url_for(public_base, key)).path for key in keys]


def batches(paths: list[str], size: int = MAX_PATHS) -> Iterator[list[str]]:
    for start in range(0, len(paths), size):
        yield paths[start:start + size]


def _send(request: urllib.request.Request) -> dict:
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read() or b"{}")


def purge_paths(
    cdn_id: str,
    token: str,
    paths: list[str],
    *,
    send: Callable[[urllib.request.Request], dict] = _send,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Queue one purge job for ``paths`` (at most MAX_PATHS); retry throttling and 5xx."""
    return _job(cdn_id, token, "purge/paths", paths, send=send, sleep=sleep)


def _job(cdn_id: str, token: str, kind: str, paths: list[str], *,
         send: Callable[[urllib.request.Request], dict], sleep: Callable[[float], None]) -> dict:
    """Queue one CDN77 ``kind`` job (purge or prefetch) for ``paths``; retry throttling and 5xx."""
    request = urllib.request.Request(
        f"{API}/cdn/{cdn_id}/job/{kind}",
        data=json.dumps({"paths": paths}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            return send(request)
        except urllib.error.HTTPError as err:
            if err.code not in _RETRYABLE or attempt == _ATTEMPTS:
                body = err.read().decode(errors="replace")[:500]
                raise RuntimeError(f"CDN77 {kind.split('/')[0]} failed: HTTP {err.code} {body}") from err
            sleep(10.0 * attempt)
    raise AssertionError("unreachable")


def prefetch(
    tag: str,
    filenames: list[str],
    *,
    send: Callable[[urllib.request.Request], dict] = _send,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Warm the CDN for staged objects of one archive; never raises (a cold cache is only slower)."""
    token, cdn_id = os.environ.get("CDN77_API_TOKEN", ""), os.environ.get("CDN77_CDN_ID", "")
    if not (token and cdn_id):
        print("::warning::CDN77 prefetch skipped: CDN77_API_TOKEN and CDN77_CDN_ID are not both set")
        return 0
    paths = url_paths([r2.staging_key_for(tag, os.path.basename(name)) for name in filenames],
                      r2.public_base_url())
    try:
        job = _job(cdn_id, token, "prefetch", paths, send=send, sleep=sleep)
    except (RuntimeError, OSError) as err:
        print(f"::warning::CDN77 prefetch not queued ({err}); the first download fills the cache")
        return 0
    print(f"OK cdn77: prefetch job {job.get('id', '?')} queued for {len(paths)} paths")
    return len(paths)


def _target(dry_run: bool) -> tuple[str, str] | None:
    """(cdn_id, token) to purge with; None (after a warning) when unprovisioned and not a dry run."""
    token, cdn_id = os.environ.get("CDN77_API_TOKEN", ""), os.environ.get("CDN77_CDN_ID", "")
    if not dry_run and not (token and cdn_id):
        print("::warning::CDN77 purge skipped: CDN77_API_TOKEN and CDN77_CDN_ID are not both set")
        return None
    return cdn_id, token


def _purge_all(target: tuple[str, str], paths: list[str], *, dry_run: bool,
               send: Callable[[urllib.request.Request], dict]) -> int:
    for path in paths:
        print(f"purge {path}")
    if dry_run:
        return len(paths)
    for chunk in batches(paths):
        job = purge_paths(*target, chunk, send=send)
        ignored = job.get("ignored_paths") or []
        print(f"OK cdn77: purge job {job.get('id', '?')} queued for {len(chunk)} paths")
        if ignored:
            print(f"::warning::CDN77 ignored {len(ignored)} paths: {ignored[:5]}")
    return len(paths)


def purge(
    since: int,
    *,
    dry_run: bool = False,
    send: Callable[[urllib.request.Request], dict] = _send,
) -> int:
    """Purge every mutable R2 object written since ``since``; returns how many paths."""
    target = _target(dry_run)
    if target is None:
        return 0
    keys = updated_keys(r2.list_objects(PREFIX), since)
    paths = url_paths(keys, r2.public_base_url())
    if not paths:
        print("CDN77: no mutable R2 object changed since the run began; nothing to purge")
        return 0
    return _purge_all(target, paths, dry_run=dry_run, send=send)


def purge_keys(
    keys: list[str],
    *,
    dry_run: bool = False,
    send: Callable[[urllib.request.Request], dict] = _send,
) -> int:
    """Purge the public URL paths of exactly ``keys``; returns how many paths."""
    target = _target(dry_run)
    if target is None:
        return 0
    return _purge_all(target, url_paths(sorted(set(keys)), r2.public_base_url()), dry_run=dry_run, send=send)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="scripts.releases.cdn77", description=(__doc__ or "").split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("purge", help="purge the objects written since a run began")
    cmd.add_argument("--since", required=True, help="ISO-8601 time; objects modified at or after it are purged")
    cmd.add_argument("--dry-run", action="store_true", help="list the paths without calling CDN77")
    exact = sub.add_parser("purge-keys", help="purge exactly the named object keys")
    exact.add_argument("--dry-run", action="store_true", help="list the paths without calling CDN77")
    exact.add_argument("keys", nargs="+", help="object keys, e.g. catalogs/model-catalog.json")
    warm = sub.add_parser("prefetch", help="warm the CDN for freshly staged archive objects")
    warm.add_argument("--tag", required=True, help="archive ref the files were staged under")
    warm.add_argument("files", nargs="+", help="staged files (their basenames are the object names)")
    args = parser.parse_args(argv)
    if args.command == "prefetch":
        prefetch(args.tag, args.files)
        return
    if args.command == "purge-keys":
        purge_keys(args.keys, dry_run=args.dry_run)
        return
    purge(parse_since(args.since), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
